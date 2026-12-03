"""The direct inference protocol, image encoding, cancellation and retries."""

import base64
import json
import tempfile
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, call, patch

import requests
from django.test import SimpleTestCase, override_settings
from PIL import Image

from api.classification import caption_generator
from api.models.long_running_job import JobCancelledError


def _response(
    body: str, content_type: str = "text/event-stream", status: int = 200
) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response.headers["Content-Type"] = content_type
    response._content = body.encode("utf-8")
    response._content_consumed = True
    return response


def _event(delta: dict[str, object], finish_reason: str | None = None) -> str:
    return (
        "data: "
        + json.dumps(
            {"choices": [{"delta": delta, "finish_reason": finish_reason}]},
            ensure_ascii=False,
        )
        + "\n\n"
    )


def _answer() -> requests.Response:
    content = json.dumps({"caption": "A dog", "objects": ["dog", "park"], "texts": []})
    return _response(_event({"content": content}) + "data: [DONE]\n\n")


@override_settings(CAPTION_MODEL_RETRIES=0)
class GenerateCaptionTest(SimpleTestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.image_path = str(Path(directory.name) / "photo.webp")
        with Image.new("RGBA", (2048, 1024), (255, 0, 0, 128)) as image:
            image.save(self.image_path)

    def test_sends_thumbnail_bytes_directly_with_the_existing_prompt_and_schema(
        self,
    ) -> None:
        with (
            patch.object(
                caption_generator.requests, "post", return_value=_answer()
            ) as post,
            patch.object(caption_generator.requests, "get") as get,
        ):
            self.assertEqual(
                ("A dog", "dog, park"), caption_generator.generate(self.image_path)
            )
        get.assert_not_called()
        self.assertEqual(
            "http://inference:8081/v1/chat/completions", post.call_args.args[0]
        )
        self.assertEqual((5, 900), post.call_args.kwargs["timeout"])
        self.assertTrue(post.call_args.kwargs["stream"])
        payload = post.call_args.kwargs["json"]
        self.assertEqual("Qwen3.5-9B-GGUF", payload["model"])
        self.assertEqual(0, payload["temperature"])
        self.assertEqual(1024, payload["max_tokens"])
        self.assertEqual(
            caption_generator.CAPTION_RESPONSE_FORMAT, payload["response_format"]
        )
        self.assertEqual(
            {"role": "system", "content": caption_generator.CAPTION_SYSTEM_PROMPT},
            payload["messages"][0],
        )
        url = payload["messages"][1]["content"][0]["image_url"]["url"]
        self.assertTrue(url.startswith("data:image/jpeg;base64,"))
        with Image.open(BytesIO(base64.b64decode(url.split(",", 1)[1]))) as image:
            self.assertEqual("JPEG", image.format)
            self.assertEqual("RGB", image.mode)
            self.assertEqual((1024, 512), image.size)
        self.assertNotIn("file_path", payload)
        self.assertNotIn("file_ext", payload)

    @override_settings(
        INFERENCE_URL="http://custom:8080/v1/chat/completions",
        VLM_MODEL_NAME="custom-vision-model",
        CAPTION_MODEL_TEMPERATURE=0.4,
        CAPTION_MODEL_MAX_TOKENS=512,
        CAPTION_MODEL_TIMEOUT_SEC=40,
    )
    def test_custom_inference_configuration_is_used(self) -> None:
        with patch.object(
            caption_generator.requests, "post", return_value=_answer()
        ) as post:
            caption_generator.generate(self.image_path)
        self.assertEqual(
            "http://custom:8080/v1/chat/completions", post.call_args.args[0]
        )
        self.assertEqual((5, 40), post.call_args.kwargs["timeout"])
        payload = post.call_args.kwargs["json"]
        self.assertEqual("custom-vision-model", payload["model"])
        self.assertEqual(0.4, payload["temperature"])
        self.assertEqual(512, payload["max_tokens"])

    def test_unicode_stream_is_combined_without_reasoning_or_usage_events(self) -> None:
        content = json.dumps(
            {
                "caption": " A café in 東京 ",
                "objects": [" café ", ""],
                "texts": ["你好"],
            },
            ensure_ascii=False,
        )
        body = ": heartbeat\n\n" + _event({"role": "assistant"})
        body += _event({"reasoning_content": '{"caption":"Not the answer"}'})
        body += _event({"content": content[:25]})
        body += _event({"content": content[25:]})
        body += _event({}, finish_reason="stop")
        body += 'data: {"choices":[],"usage":{"total_tokens":123}}\n\n'
        body += "data: [DONE]\n\n"
        with patch.object(
            caption_generator.requests, "post", return_value=_response(body)
        ):
            self.assertEqual(
                ("A café in 東京", "café, 你好"),
                caption_generator.generate(self.image_path),
            )

    def test_metadata_events_without_choices_do_not_abort_the_caption(self) -> None:
        content = json.dumps(
            {"caption": "A café", "objects": ["café"], "texts": ["你好"]},
            ensure_ascii=False,
        )
        body = 'event: status\ndata: {"status":"loading","progress":0.5}\n\n'
        body += "data:\n\n"
        body += _event({"content": content[:20]})
        body += 'data: {"usage":{"completion_tokens":10}}\n\n'
        body += 'data: {"choices":null,"usage":{"completion_tokens":11}}\n\n'
        body += _event({"content": content[20:]})
        body += 'data: {"timings":{"predicted_ms":123}}\n\n'
        body += "data: [DONE]\n\n"
        with patch.object(
            caption_generator.requests, "post", return_value=_response(body)
        ):
            self.assertEqual(
                ("A café", "café, 你好"),
                caption_generator.generate(self.image_path),
            )

    def test_streamed_message_objects_and_null_final_deltas_are_supported(self) -> None:
        content = json.dumps({"caption": "A dog", "objects": ["dog"], "texts": []})
        body = (
            "data: "
            + json.dumps({"choices": [{"delta": {}, "message": {"content": content}}]})
            + "\n\n"
        )
        body += 'data: {"choices":[{"delta":null,"finish_reason":"stop"}]}\n\n'
        body += "data: [DONE]\n\n"
        with patch.object(
            caption_generator.requests, "post", return_value=_response(body)
        ):
            self.assertEqual(
                ("A dog", "dog"), caption_generator.generate(self.image_path)
            )

    def test_a_metadata_only_stream_does_not_produce_a_caption(self) -> None:
        with (
            patch.object(
                caption_generator.requests,
                "post",
                return_value=_response(
                    'data: {"status":"loading"}\n\ndata: [DONE]\n\n'
                ),
            ),
            self.assertRaisesRegex(ValueError, "no caption content"),
        ):
            caption_generator.generate(self.image_path)

    def test_error_events_are_not_ignored_even_after_valid_caption_content(
        self,
    ) -> None:
        content = json.dumps({"caption": "Not saved", "objects": [], "texts": []})
        for error in (
            'data: {"error":{"code":400,"message":"Unsupported image input"}}\n\n',
            'event: error\ndata: {"code":400,"message":"Unsupported image input"}\n\n',
        ):
            with (
                self.subTest(error=error),
                patch.object(
                    caption_generator.requests,
                    "post",
                    return_value=_response(
                        _event({"content": content}) + error + "data: [DONE]\n\n"
                    ),
                ),
                self.assertRaisesRegex(ValueError, "Unsupported image input"),
            ):
                caption_generator.generate(self.image_path)

    def test_nonstreaming_errors_preserve_the_upstream_reason(self) -> None:
        response = _response(
            '{"error":{"code":400,"message":"Unsupported image input"}}',
            content_type="application/json",
        )
        with (
            patch.object(caption_generator.requests, "post", return_value=response),
            self.assertRaisesRegex(ValueError, "Unsupported image input"),
        ):
            caption_generator.generate(self.image_path)

    @override_settings(CAPTION_MODEL_RETRIES=1, CAPTION_MODEL_RETRY_BACKOFF=0.1)
    def test_transient_errors_inside_a_successful_http_stream_are_retried(self) -> None:
        for code in (429, 500, 503, "503"):
            failed = _response(
                "data: "
                + json.dumps(
                    {
                        "error": {
                            "code": code,
                            "message": "Model temporarily unavailable",
                        }
                    }
                )
                + "\n\n"
            )
            with (
                self.subTest(code=code),
                patch.object(
                    caption_generator.requests, "post", side_effect=[failed, _answer()]
                ) as post,
                patch.object(caption_generator.time, "sleep") as sleep,
                patch.object(failed, "close", wraps=failed.close) as close,
            ):
                self.assertEqual(
                    ("A dog", "dog, park"), caption_generator.generate(self.image_path)
                )
            self.assertEqual(2, post.call_count)
            sleep.assert_called_once_with(0.1)
            close.assert_called_once()

    @override_settings(CAPTION_MODEL_RETRIES=2)
    def test_permanent_stream_errors_are_not_retried(self) -> None:
        with (
            patch.object(
                caption_generator.requests,
                "post",
                return_value=_response(
                    'data: {"error":{"code":400,"message":"Unsupported image input"}}\n\n'
                ),
            ) as post,
            patch.object(caption_generator.time, "sleep") as sleep,
            self.assertRaisesRegex(ValueError, "Unsupported image input"),
        ):
            caption_generator.generate(self.image_path)
        post.assert_called_once()
        sleep.assert_not_called()

    def test_nonstreaming_openai_response_is_also_supported(self) -> None:
        body = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {"caption": "A café", "objects": [], "texts": ["Open"]}
                        )
                    }
                }
            ]
        }
        response = _response(json.dumps(body), content_type="application/json")
        with patch.object(caption_generator.requests, "post", return_value=response):
            self.assertEqual(
                ("A café", "Open"), caption_generator.generate(self.image_path)
            )

    @override_settings(CAPTION_MODEL_RETRIES=2)
    def test_malformed_or_empty_model_output_is_not_saved_or_retried(self) -> None:
        for content in (
            "not JSON",
            "[]",
            '{"caption":null,"objects":[],"texts":[]}',
            '{"caption":"A dog","objects":"dog","texts":[]}',
            '{"caption":"A dog","objects":[42],"texts":[]}',
            '{"caption":"A dog","objects":[]}',
            '{"caption":" ","objects":[],"texts":[]}',
        ):
            with (
                self.subTest(content=content),
                patch.object(
                    caption_generator.requests,
                    "post",
                    return_value=_response(_event({"content": content})),
                ) as post,
                self.assertRaises(ValueError),
            ):
                caption_generator.generate(self.image_path)
            post.assert_called_once()

    def test_truncation_refuses_even_an_apparently_complete_json_object(self) -> None:
        content = json.dumps({"caption": "A dog", "objects": [], "texts": []})
        with (
            patch.object(
                caption_generator.requests,
                "post",
                return_value=_response(
                    _event({"content": content}, finish_reason="length")
                ),
            ),
            self.assertRaisesRegex(ValueError, "did not finish"),
        ):
            caption_generator.generate(self.image_path)

    def test_reasoning_alone_is_never_used_as_a_caption(self) -> None:
        content = json.dumps({"caption": "Thinking", "objects": [], "texts": []})
        with (
            patch.object(
                caption_generator.requests,
                "post",
                return_value=_response(_event({"reasoning_content": content})),
            ),
            self.assertRaises(ValueError),
        ):
            caption_generator.generate(self.image_path)

    def test_missing_image_fails_before_contacting_inference(self) -> None:
        with (
            patch.object(caption_generator.requests, "post") as post,
            self.assertRaises(OSError),
        ):
            caption_generator.generate(self.image_path + ".missing")
        post.assert_not_called()

    def test_connection_error_propagates_without_an_unbounded_retry(self) -> None:
        with (
            patch.object(
                caption_generator.requests, "post", side_effect=requests.ConnectionError
            ) as post,
            patch.object(caption_generator.time, "sleep") as sleep,
            self.assertRaises(requests.ConnectionError),
        ):
            caption_generator.generate(self.image_path)
        post.assert_called_once()
        sleep.assert_not_called()

    @override_settings(CAPTION_MODEL_RETRIES=1, CAPTION_MODEL_RETRY_BACKOFF=0.1)
    def test_transient_http_errors_retry_and_close_the_failed_response(self) -> None:
        for status in (429, 500, 503, 504):
            failed = _response("busy", status=status)
            with (
                self.subTest(status=status),
                patch.object(
                    caption_generator.requests, "post", side_effect=[failed, _answer()]
                ) as post,
                patch.object(failed, "close", wraps=failed.close) as close,
                patch.object(caption_generator.time, "sleep") as sleep,
            ):
                self.assertEqual(
                    ("A dog", "dog, park"), caption_generator.generate(self.image_path)
                )
            self.assertEqual(2, post.call_count)
            close.assert_called_once()
            sleep.assert_called_once_with(0.1)

    @override_settings(CAPTION_MODEL_RETRIES=2, CAPTION_MODEL_RETRY_BACKOFF=0.1)
    def test_timeouts_use_exponential_backoff(self) -> None:
        with (
            patch.object(
                caption_generator.requests,
                "post",
                side_effect=[requests.Timeout(), requests.Timeout(), _answer()],
            ) as post,
            patch.object(caption_generator.time, "sleep") as sleep,
        ):
            caption_generator.generate(self.image_path)
        self.assertEqual(3, post.call_count)
        self.assertEqual([call(0.1), call(0.2)], sleep.call_args_list)

    @override_settings(CAPTION_MODEL_RETRIES=1)
    def test_an_interrupted_stream_is_retried(self) -> None:
        interrupted = _answer()
        with (
            patch.object(
                interrupted,
                "iter_lines",
                side_effect=requests.exceptions.ChunkedEncodingError,
            ),
            patch.object(
                caption_generator.requests, "post", side_effect=[interrupted, _answer()]
            ) as post,
            patch.object(caption_generator.time, "sleep"),
        ):
            self.assertEqual(
                ("A dog", "dog, park"), caption_generator.generate(self.image_path)
            )
        self.assertEqual(2, post.call_count)

    def test_malformed_completion_envelopes_are_rejected(self) -> None:
        for body in (
            [],
            {},
            {"choices": "invalid"},
            {"choices": [None]},
            {"choices": [{}]},
            {"choices": [{"delta": {"content": ["invalid"]}}]},
        ):
            with (
                self.subTest(body=body),
                patch.object(
                    caption_generator.requests,
                    "post",
                    return_value=_response("data: " + json.dumps(body) + "\n\n"),
                ),
                self.assertRaises(ValueError),
            ):
                caption_generator.generate(self.image_path)

    @override_settings(CAPTION_MODEL_RETRIES=2)
    def test_other_client_errors_are_not_retried(self) -> None:
        for status in (400, 401, 404, 422):
            with (
                self.subTest(status=status),
                patch.object(
                    caption_generator.requests,
                    "post",
                    return_value=_response("invalid", status=status),
                ) as post,
                patch.object(caption_generator.time, "sleep") as sleep,
                self.assertRaises(requests.HTTPError),
            ):
                caption_generator.generate(self.image_path)
            post.assert_called_once()
            sleep.assert_not_called()

    def test_cancellation_before_encoding_skips_the_request(self) -> None:
        check = Mock(side_effect=JobCancelledError("cancelled"))
        with (
            patch.object(caption_generator.requests, "post") as post,
            self.assertRaises(JobCancelledError),
        ):
            caption_generator.generate(self.image_path, check_cancelled=check)
        post.assert_not_called()

    @override_settings(CAPTION_MODEL_RETRIES=2)
    def test_cancelled_retry_does_not_send_another_request(self) -> None:
        check = Mock(side_effect=[None, None, JobCancelledError("cancelled")])
        with (
            patch.object(
                caption_generator.requests, "post", side_effect=requests.Timeout
            ) as post,
            patch.object(caption_generator.time, "sleep") as sleep,
            self.assertRaises(JobCancelledError),
        ):
            caption_generator.generate(self.image_path, check_cancelled=check)
        post.assert_called_once()
        sleep.assert_not_called()

    def test_cancellation_during_streaming_closes_the_response(self) -> None:
        response = _answer()
        check = Mock(side_effect=[None, None, JobCancelledError("cancelled")])
        with (
            patch.object(caption_generator.requests, "post", return_value=response),
            patch.object(response, "close", wraps=response.close) as close,
            self.assertRaises(JobCancelledError),
        ):
            caption_generator.generate(self.image_path, check_cancelled=check)
        close.assert_called_once()

    @override_settings(CAPTION_MODEL_TIMEOUT_SEC=1)
    def test_an_active_stream_still_has_a_total_read_deadline(self) -> None:
        with (
            patch.object(caption_generator.requests, "post", return_value=_answer()),
            patch.object(caption_generator, "time") as clock,
            self.assertRaises(requests.Timeout),
        ):
            clock.monotonic.side_effect = [0, 2]
            caption_generator.generate(self.image_path)
