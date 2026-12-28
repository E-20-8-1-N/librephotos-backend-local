"""Captions and Things come from Cetapod.

Cetapod's indexer captions every photo and video with its vision model and
sends the caption and its Things here (``POST /api/cetapod/caption/``,
``BackendSetCaptionView``). LibrePhotos
makes no inference call of its own: its caption and Things jobs are gone, and
the Gallery asks Cetapod's board, not LibrePhotos, to caption a photo first.
"""

from django.db import transaction

from api.models.photo import Photo
from api.models.photo_caption import PhotoCaption


def store_caption(photo: Photo, caption: str, things: list[str]) -> None:
    """Cetapod's caption as ``im2txt`` and its Things as the photo's Things.

    The user's own ``user_caption`` is never touched. Merged into the row as
    it is now, so a caption the user saves meanwhile is kept.
    """
    with transaction.atomic():
        current, _created = PhotoCaption.objects.select_for_update().get_or_create(
            photo=photo
        )
        captions = dict(current.captions_json or {})
        captions["im2txt"] = caption
        current.captions_json = captions
        current.store_cetapod_things(things, commit=False)
        current.save()
