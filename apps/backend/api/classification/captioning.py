"""Generate captions and Things through the inference server."""

import logging
import time
from uuid import UUID

from django.db import transaction

from api.classification import caption_generator
from api.jobs.queue import caption_inference_slot
from api.models.long_running_job import JobCancelledError, LongRunningJob
from api.models.photo_caption import PhotoCaption
from api.photos.loaded_picture import still_the_loaded_picture
from api.runtime.features import feature_enabled

logger = logging.getLogger(__name__)


class CaptionError(RuntimeError):
    pass


def captioning_available() -> bool:
    return feature_enabled("IMAGE_CAPTIONING")


def caption_photo(caption: PhotoCaption) -> str | None:
    if not generate_external_caption(caption):
        with transaction.atomic():
            if not still_the_loaded_picture(caption.photo):
                return None
        raise CaptionError(
            f"photo {caption.photo.image_hash} has no thumbnail to caption"
        )
    return str((caption.captions_json or {}).get("im2txt", ""))


def generate_photo_caption(caption: PhotoCaption, commit: bool = True) -> bool:
    """The manual caption action: regenerate caption and Things in the database.

    Captioning Model is a legacy setting; inference owns its model and no
    local model download is a prerequisite for this request.
    """
    if not feature_enabled("IMAGE_CAPTIONING"):
        return False
    try:
        return generate_external_caption(caption, commit=commit)
    except Exception:
        logger.exception(
            "Could not generate caption and Things for photo %s", caption.photo_id
        )
        return False


def generate_external_caption(
    caption: PhotoCaption,
    commit: bool = True,
    *,
    force: bool = True,
    job_id: UUID | str | None = None,
) -> bool:
    """Store both outputs without writing to media files or sidecars.

    Automatic jobs use ``force=False`` to reuse complete outputs. The manual
    action explicitly regenerates. A reply is merged into the latest row so
    an edit made while inference ran is kept.
    """
    caption_on = feature_enabled("IMAGE_CAPTIONING")
    tags_on = feature_enabled("SCENE_CLASSIFICATION")
    if not caption_on and not tags_on:
        return False

    last_checked: float | None = None

    def check_cancelled(*, force: bool = False) -> None:
        nonlocal last_checked
        if job_id is None:
            return
        now = time.monotonic()
        if (
            not force
            and last_checked is not None
            and (now - last_checked < LongRunningJob.CANCEL_CHECK_SECONDS)
        ):
            return
        last_checked = now
        if LongRunningJob.objects.filter(job_id=str(job_id), cancelled=True).exists():
            raise JobCancelledError(str(job_id))

    with caption_inference_slot(check_cancelled):
        if commit and not caption._state.adding:
            # Another queued task may have completed this photo while we waited.
            caption.refresh_from_db(fields=["captions_json"])
        existing = caption.captions_json or {}
        infer = (
            force
            or (caption_on and not existing.get("im2txt"))
            or (tags_on and existing.get("im2txt_tag") is None)
        )
        if not infer:
            return True

        image_path = caption.resolve_thumbnail_path()
        if image_path is None:
            return False
        text, tags = caption_generator.generate(image_path, check_cancelled=check_cancelled)
        check_cancelled(force=True)
        text = text.replace("<start>", "").replace("<end>", "").strip()
        if caption_on and not text:
            raise RuntimeError("Inference returned no caption")

        if not commit:
            _apply_reply(caption, (text, tags), (caption_on, tags_on))
            return True

        with transaction.atomic():
            current = PhotoCaption.objects.select_for_update().get(pk=caption.pk)
            check_cancelled(force=True)
            _apply_reply(current, (text, tags), (caption_on, tags_on))
            current.save(update_fields=["captions_json", "updated_at"])
            caption.captions_json = current.captions_json
    return True


def _apply_reply(
    caption: PhotoCaption, reply: tuple[str, str], enabled: tuple[bool, bool]
) -> None:
    captions = dict(caption.captions_json or {})
    if enabled[0]:
        captions["im2txt"] = reply[0]
    caption.captions_json = captions
    if enabled[1]:
        caption.store_caption_generator_tags(reply[1], commit=False)
    caption.recreate_search_captions()
