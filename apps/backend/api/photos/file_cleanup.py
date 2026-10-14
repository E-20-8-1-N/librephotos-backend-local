from __future__ import annotations

import logging
import os
import time

from django.conf import settings
from django.db import models

from api.models.photo import Photo
from api.models.thumbnail import (
    STAGED_THUMBNAIL_DIR,
    Thumbnail,
    thumbnail_file_paths,
    thumbnail_path,
)
from api.sharing.copies import delete_copies
from api.video import transcode_cache

logger = logging.getLogger(__name__)


def delete_thumbnail_files(photo_hash: str) -> None:
    """Remove every thumbnail file named after ``photo_hash``, and the copies
    without metadata made for library shares (#2731)."""
    delete_copies(photo_hash)
    paths = set(thumbnail_file_paths(photo_hash))
    # Older scans could leave an animated preview in the big-thumbnail folder.
    paths.update(
        path.removesuffix(".webp") + ".mp4"
        for path in tuple(paths)
        if path.endswith(".webp")
    )
    for path in paths:
        if os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                logger.error("could not remove thumbnail %s", path)
    remove_staged_thumbnails(photo_hash)


STAGED_MAX_AGE_SECONDS = 60 * 60


def _staged_entries() -> list[os.DirEntry[str]]:
    folder = os.path.dirname(thumbnail_path(STAGED_THUMBNAIL_DIR, "x", ""))
    try:
        return list(os.scandir(folder))
    except OSError:
        return []


def remove_staged_thumbnails(photo_hash: str) -> None:
    for entry in _staged_entries():
        if entry.name.startswith(f"{photo_hash}."):
            _remove_quietly(entry.path)


def remove_abandoned_staged_thumbnails(now: float | None = None) -> None:
    cutoff = (time.time() if now is None else now) - STAGED_MAX_AGE_SECONDS
    for entry in _staged_entries():
        try:
            abandoned = entry.stat().st_mtime < cutoff
        except OSError:
            continue
        if abandoned:
            _remove_quietly(entry.path)


def _remove_quietly(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        logger.warning("could not remove staged thumbnail %s", path)


def delete_unreferenced_photo_files(photo_hash: str) -> None:
    """Clean a bulk-deleted photo's thumbnails, even without a Thumbnail row.

    Called after commit: another photo or thumbnail may still use these files.
    Original media and sidecars are left on disk.
    """
    if Photo.objects.filter(image_hash=photo_hash).exists():
        return
    names = [
        os.path.relpath(path, settings.MEDIA_ROOT)
        for path in thumbnail_file_paths(photo_hash)
    ]
    names.extend(
        [
            name.removesuffix(".webp") + ".mp4"
            for name in names
            if name.endswith(".webp")
        ]
    )
    if Thumbnail.objects.filter(
        models.Q(thumbnail_big__in=names)
        | models.Q(square_thumbnail__in=names)
        | models.Q(square_thumbnail_small__in=names)
    ).exists():
        return
    delete_thumbnail_files(photo_hash)
    transcode_cache.discard(photo_hash)
