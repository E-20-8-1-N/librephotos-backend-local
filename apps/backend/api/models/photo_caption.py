from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

from django.core.exceptions import ObjectDoesNotExist
from django.db import models, transaction
from django.db.models import Q
from django.utils import timezone

import api.models
from api.search.semantic import OPENCLIP, TAG_THING_TYPE

if TYPE_CHECKING:
    from django.db.models import QuerySet

    from api.models.album_thing import AlbumThing

logger = logging.getLogger(__name__)

# The thing type of Cetapod's Things albums; the value predates Cetapod
# sending them, and stays so the existing albums keep their things.
CETAPOD_THING_TYPE = "caption_generator_tag"


class PhotoCaption(models.Model):
    """Model for handling image captions and related functionality"""

    photo = models.OneToOneField(
        "Photo",
        on_delete=models.CASCADE,
        related_name="caption_instance",
        primary_key=True,
    )
    captions_json = models.JSONField(blank=True, null=True, db_index=True)

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "api_photo_caption"

    def __str__(self) -> str:
        return f"Captions for {self.photo.image_hash}"

    def resolve_thumbnail_path(self) -> str | None:
        """Path of the big thumbnail, or None when it is missing or unreadable"""
        # The reverse one-to-one raises when the photo has no Thumbnail row; that
        # is the "missing" case, not an error.
        try:
            thumbnail = self.photo.thumbnail
        except ObjectDoesNotExist:
            logger.warning("No thumbnail available for photo %s", self.photo.image_hash)
            return None

        if not thumbnail.thumbnail_big:
            logger.warning("No thumbnail available for photo %s", self.photo.image_hash)
            return None

        try:
            return thumbnail.thumbnail_big.path
        except Exception:
            logger.warning(
                "Cannot access thumbnail path for photo %s", self.photo.image_hash
            )
            return None

    def set_captions(
        self,
        values: Mapping[str, object | None],
        reindex: bool = True,
    ) -> dict[str, object]:
        with transaction.atomic():
            row, _ = PhotoCaption.objects.select_for_update().get_or_create(
                photo_id=self.photo_id
            )
            previous = dict(row.captions_json or {})
            self.captions_json = _merged_captions(previous, values)
            if reindex:
                self.recreate_search_captions()
            PhotoCaption.objects.filter(pk=row.pk).update(
                captions_json=self.captions_json, updated_at=timezone.now()
            )
        return previous

    def apply_user_caption(
        self,
        caption: str,
        also: Mapping[str, str | None] | None = None,
    ) -> str:
        """Set ``user_caption`` and everything that hangs off it.

        The single code path for the lightbox caption, whether the user typed it
        (``api.metadata.edits.set_caption``) or it was imported from the file's
        description (``api.metadata.photo_reader.extract_exif_data``): either way it is
        reindexed for search and its #hashtags are synced to hashtag albums.
        Returns the caption as stored.
        """
        return self.replace_user_caption(caption, also)[0]

    def replace_user_caption(
        self, caption: str, also: Mapping[str, str | None] | None = None
    ) -> tuple[str, str]:
        caption = caption.replace("<start>", "").replace("<end>", "").strip()
        previous = self.set_captions({**(also or {}), "user_caption": caption})
        self._sync_hashtag_album_things(caption)
        old = previous.get("user_caption")
        return caption, old if isinstance(old, str) else ""

    def _photo_album_things(self, thing_types: Iterable[str]) -> QuerySet[AlbumThing]:
        """AlbumThings of the given types that own this photo, for this owner"""
        return api.models.album_thing.AlbumThing.objects.filter(
            Q(photos__in=[self.photo])
            & Q(thing_type__in=thing_types)
            & Q(owner=self.photo.owner)
        ).all()

    def _sync_hashtag_album_things(self, caption: str) -> None:
        """Add album things for hashtags in the caption, drop the ones gone from it"""
        hashtags = [
            word for word in caption.split() if word.startswith("#") and len(word) > 1
        ]

        for hashtag in hashtags:
            album_thing = api.models.album_thing.get_album_thing(
                title=hashtag,
                owner=self.photo.owner,
                thing_type="hashtag_attribute",
            )
            if album_thing.photos.filter(image_hash=self.photo.image_hash).count() == 0:
                album_thing.photos.add(self.photo)
                album_thing.save()

        for album_thing in self._photo_album_things(["hashtag_attribute"]):
            if album_thing.title not in caption:
                album_thing.photos.remove(self.photo)
                album_thing.save()

    def recreate_search_captions(self) -> None:
        """Rebuild the photo's search index with this caption row's captions.

        ``PhotoSearch.recreate_search_captions`` reads ``photo.caption_instance``
        of its own ``photo``. An existing search row loads that photo, and so
        the caption, from the database, which still holds the caption being
        replaced; both are pointed at this instance instead.
        """
        from api.models.photo_search import PhotoSearch

        photo = self.photo
        photo.caption_instance = self
        search_instance, created = PhotoSearch.objects.get_or_create(photo=photo)
        search_instance.photo = photo
        search_instance.recreate_search_captions()
        search_instance.save()

    def store_tags(self, tags: Iterable[str]) -> None:
        """File OpenCLIP's tags for this photo: ``captions_json``, the search
        captions and the photo's tag albums."""
        tags_result = {"tags": list(tags)}
        self.set_captions({OPENCLIP: tags_result})
        self._update_tag_album_things(tags_result)

    def store_cetapod_things(self, things: Iterable[str], commit: bool = True) -> None:
        """Cetapod's Things for this photo: ``captions_json["im2txt_tag"]``, the
        search captions and the photo's Things albums."""
        titles = list(dict.fromkeys(thing.strip() for thing in things if thing.strip()))
        if self.captions_json is None:
            self.captions_json = {}
        self.captions_json["im2txt_tag"] = ", ".join(titles)
        api.models.album_thing.set_photo_album_things(
            self.photo, titles, CETAPOD_THING_TYPE
        )
        self.recreate_search_captions()
        if commit:
            self.save()

    def _update_tag_album_things(self, tag_result: dict[str, list[str]] | None) -> None:
        """Replace this photo's OpenCLIP tag-album memberships."""
        tags = (tag_result or {}).get("tags", [])
        api.models.album_thing.set_photo_album_things(self.photo, tags, TAG_THING_TYPE)


def _merged_captions(
    captions: Mapping[str, object] | None, values: Mapping[str, object | None]
) -> dict[str, object]:
    merged = dict(captions or {})
    for key, value in values.items():
        if value is None:
            merged.pop(key, None)
        else:
            merged[key] = value
    return merged
