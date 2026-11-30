"""Call the inference server directly; Django-Q owns the caption jobs.

Only rendered thumbnails are read here. Sending image bytes instead of a local
path means inference needs neither the photo library nor protected_media mounted.
"""

import base64
import json
import logging
import time
from collections.abc import Callable
from io import BytesIO
from typing import TypeAlias

import requests
from django.conf import settings
from PIL import Image

from api.runtime.http_timeouts import CONNECT_TIMEOUT

logger = logging.getLogger(__name__)

JsonValue: TypeAlias = (
    str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]
)

CAPTION_SYSTEM_PROMPT = """Describe the image in one plain-English paragraph.
Identify visible objects thoroughly.
Transcribe visible text, using an empty list when none is visible."""

CAPTION_RESPONSE_FORMAT: dict[str, JsonValue] = {
    "type": "json_schema",
    "json_schema": {
        "name": "caption",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "caption": {"type": "string"},
                "objects": {"type": "array", "items": {"type": "string"}},
                "texts": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["caption", "objects", "texts"],
            "additionalProperties": False,
        },
    },
}


class InferenceError(ValueError):
    """An upstream error carried in a JSON or SSE body, even with HTTP 200."""

    def __init__(self, error: object) -> None:
        code: object = None
        message = error
        if isinstance(error, dict):
            code = error.get("code")
            message = error.get("message")
        if isinstance(code, str) and len(code) == 3 and code.isdecimal():
            code = int(code)
        self.retryable = isinstance(code, int) and (code == 429 or 500 <= code < 600)
        detail = " ".join(message.split())[:500] if isinstance(message, str) else ""
        super().__init__(
            f"Caption inference error: {detail or 'unspecified upstream error'}"
        )


def _image_url(image_path: str) -> str:
    with Image.open(image_path) as source, source.convert("RGB") as image:
        image.thumbnail((1024, 1024))
        with BytesIO() as buffer:
            image.save(buffer, format="JPEG", quality=90)
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _payload(image_path: str) -> dict[str, JsonValue]:
    return {
        "model": settings.VLM_MODEL_NAME,
        "messages": [
            {"role": "system", "content": CAPTION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": _image_url(image_path)}}
                ],
            },
        ],
        "stream": True,
        "temperature": settings.CAPTION_MODEL_TEMPERATURE,
        "max_tokens": settings.CAPTION_MODEL_MAX_TOKENS,
        "response_format": CAPTION_RESPONSE_FORMAT,
    }


def _content(body: object, field: str) -> str:
    if not isinstance(body, dict):
        raise ValueError("Caption inference returned a non-object response")
    if body.get("error") is not None:
        raise InferenceError(body["error"])
    if field == "delta" and body.get("choices") is None:
        # Proxies may interleave loading/progress, usage or timing events.
        # Only stream metadata is optional; a JSON completion must have choices.
        logger.debug("Ignoring caption stream metadata with keys %s", sorted(body))
        return ""
    if not isinstance(body.get("choices"), list):
        raise ValueError("Caption inference returned no choices")
    choices = body["choices"]
    if not choices:  # Streaming usage-only events have no choices.
        return ""
    choice = choices[0]
    if not isinstance(choice, dict):
        raise ValueError("Caption inference returned an invalid choice")
    if choice.get("finish_reason") in ("length", "content_filter"):
        raise ValueError("Caption inference did not finish its response")
    message = choice.get(field)
    if field == "delta" and (message is None or message == {}):
        message = choice.get("message") or message
        if message is None and choice.get("finish_reason") == "stop":
            return ""
    if not isinstance(message, dict):
        raise ValueError("Caption inference returned no message")
    content = message.get("content")
    # Reasoning is deliberately not used as a caption, even if it contains JSON.
    if content is None:
        return ""
    if not isinstance(content, str):
        raise ValueError("Caption inference returned non-text content")
    return content


def _stream_content(
    response: requests.Response, check_cancelled: Callable[[], None] | None
) -> str:
    parts: list[str] = []
    event_type = ""
    deadline = time.monotonic() + settings.CAPTION_MODEL_TIMEOUT_SEC
    for line in response.iter_lines(decode_unicode=True):
        if check_cancelled is not None:
            check_cancelled()
        if time.monotonic() >= deadline:
            raise requests.Timeout("Caption inference exceeded its time limit")
        if not isinstance(line, str):
            continue
        if not line:
            event_type = ""
            continue
        if line.startswith("event:"):
            event_type = line.removeprefix("event:").strip()
            continue
        if not line.startswith("data:"):
            continue
        data = line.removeprefix("data:").strip()
        if not data:
            continue
        if data == "[DONE]":
            break
        body: object = json.loads(data)
        if event_type == "error":
            raise InferenceError(
                body.get("error", body) if isinstance(body, dict) else body
            )
        parts.append(_content(body, "delta"))
    return "".join(parts)


def _read_reply(
    response: requests.Response, check_cancelled: Callable[[], None] | None
) -> tuple[str, str]:
    response.encoding = "utf-8"
    if "application/json" in response.headers.get("Content-Type", "").lower():
        content = _content(response.json(), "message")
    else:
        content = _stream_content(response, check_cancelled)
    if not content.strip():
        raise ValueError("Caption inference returned no caption content")
    body: object = json.loads(content)
    if not isinstance(body, dict) or not isinstance(body.get("caption"), str):
        raise ValueError("Caption inference returned no caption")
    things: list[str] = []
    for field in ("objects", "texts"):
        values = body.get(field)
        if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
            raise ValueError(f"Caption inference returned invalid {field}")
        things.extend(value.strip() for value in values if value.strip())
    caption = body["caption"].strip()
    if not caption and not things:
        raise ValueError("Caption inference returned no caption or Things")
    return caption, ", ".join(things)


def _retryable(error: requests.RequestException | InferenceError) -> bool:
    if isinstance(error, InferenceError):
        return error.retryable
    failed = error.response
    return failed is None or failed.status_code >= 500 or failed.status_code == 429


def generate(
    image_path: str, *, check_cancelled: Callable[[], None] | None = None
) -> tuple[str, str]:
    """Generate both outputs with bounded, cancellation-aware network retries."""
    if check_cancelled is not None:
        check_cancelled()
    payload = _payload(image_path)
    attempts = settings.CAPTION_MODEL_RETRIES + 1
    for attempt in range(attempts):
        if check_cancelled is not None:
            check_cancelled()
        try:
            with requests.post(
                settings.INFERENCE_URL,
                json=payload,
                stream=True,
                timeout=(CONNECT_TIMEOUT, settings.CAPTION_MODEL_TIMEOUT_SEC),
            ) as response:
                response.raise_for_status()
                return _read_reply(response, check_cancelled)
        except (
            InferenceError,
            requests.Timeout,
            requests.ConnectionError,
            requests.HTTPError,
            requests.exceptions.ChunkedEncodingError,
        ) as error:
            if attempt + 1 == attempts or not _retryable(error):
                raise
            if check_cancelled is not None:
                check_cancelled()
            delay = settings.CAPTION_MODEL_RETRY_BACKOFF * 2**attempt
            logger.warning("Caption inference failed, retrying in %.1f seconds", delay)
            time.sleep(delay)
    raise RuntimeError("Caption inference exhausted its retries")
