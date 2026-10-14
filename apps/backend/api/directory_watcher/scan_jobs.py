"""
Main scan jobs for photo discovery and processing.

This module contains the core scan_photos function that implements the
two-phase scan architecture to avoid race conditions with RAW+JPEG grouping.
"""

import datetime
import itertools
import logging
import os
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any, NamedTuple
from uuid import UUID

from django import db
from django.conf import settings
from django.core.paginator import Paginator
from django.db import transaction
from django.db.models import Q

from api.classification.captioning import uses_caption_generator
from api.directory_watcher.file_grouping import (
    get_file_grouping_key,
    get_sidecar_grouping_keys,
    select_main_file,
)
from api.directory_watcher.file_handlers import handle_file_group, handle_new_image
from api.directory_watcher.missing_guard import (
    library_root_problem,
    too_many_missing,
    unavailable_folders,
)
from api.directory_watcher.mount_watch import MountWatch
from api.directory_watcher.other_drives import OtherDrives, remember_drives
from api.directory_watcher.processing_jobs import (
    THUMBNAIL_NOT_READY,
    add_geolocation,
    generate_im2txt_captions,
    generate_ocr,
    generate_tags,
    ocr_has_work,
    probe_videos,
    queue_ocr_followup,
    scan_faces,
    videos_to_probe,
)
from api.directory_watcher.repair_jobs import repair_ungrouped_file_variants
from api.directory_watcher.utils import (
    CANCELLATION_CHECK_INTERVAL,
    SkippedDirectory,
    arrived_at,
    finish_job_if_complete,
    is_job_cancelled,
    record_held_back,
    record_skipped_directories,
    update_job_result,
    update_scan_counter,
    walk_directory,
    walk_files,
)
from api.jobs.payload import Queueable
from api.jobs.queue import (
    JobStep,
    Task,
    enqueue_chain,
    enqueue_followup,
    enqueue_pieces,
)
from api.jobs.worker import checkpoint
from api.metadata import takeout
from api.metadata.reader import existing_sidecars
from api.mime import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, extension
from api.models import File, FileCopy, LongRunningJob, Photo, Thumbnail, User
from api.models.album_thing import (
    AlbumThing,
    album_thing_ids_for_photos,
    refresh_album_thing_photo_counts,
)
from api.models.file import hash_owner_part
from api.models.tag import refresh_tag_photo_counts, tag_ids_for_photos
from api.photos import indexed_mtimes
from api.photos.allowed_folders import own_data_folders
from api.photos.file_cleanup import delete_unreferenced_photo_files
from api.photos.files import (
    delete_unreferenced_files,
    detach_missing_files,
    missing_files,
    missing_on_disk,
    stand_in_for_gone_main_files,
)
from api.photos.media_files import is_metadata
from api.photos.paths import (
    excluded_folders,
    folder_path_q,
    is_valid_path,
    library_folder_paths,
    library_of,
    library_roots,
    nextcloud_media_root,
)
from api.runtime.features import feature_enabled
from api.runtime.ml_models import missing_models_prerequisites
from api.search.embedding_jobs import batch_calculate_clip_embedding
from api.search.semantic import semantic_shares_tagger
from api.stacks.new_bursts import has_new_photos, stack_new_bursts_job
from api.thumbnails import render
from api.video import color

logger = logging.getLogger(__name__)


# Number of file groups whose known-paths are resolved in a single DB query
# during scan Phase 1. Larger batches mean fewer round-trips (faster start-up)
# but a bigger transient ``known_paths`` set; ~10k groups is the knee where the
# per-batch query cost stops shrinking, while keeping the transient set tiny
# (well under 2 MB) regardless of total library size.
_PATH_PREFETCH_BATCH = 10000
_BULK_DELETE_BATCH_SIZE = 500

# A file group: its (directory, basename) key and the paths in it.
_FileGroup = tuple[tuple[str, str], list[str]]


class KnownFile(NamedTuple):
    """A path the scan has read before, as ``_known_paths`` finds it.

    ``hash`` is its own ``File`` row's (None for an exact copy, which shares
    the row of the file it copies), ``indexed`` what the scan saw of it when
    it read it (``api.photos.indexed_mtimes``; None when nothing is recorded).
    """

    hash: str | None = None
    indexed: indexed_mtimes.Observed | None = None
    read_at: datetime.datetime | None = None


# The known paths among a batch of scanned paths.
KnownPaths = Mapping[str, KnownFile]

# What the scan sees of a media file that has no record yet.
_Unrecorded = tuple[str, indexed_mtimes.Observed]


def _modified_after(mtime: float, time: datetime.datetime | None) -> bool:
    """Whether the modification time ``mtime`` (seconds) is later than ``time``."""
    # Callers pass the started_at of the baseline scan. A None would have made
    # the comparison below raise TypeError, so it is an invariant violation.
    assert time is not None
    # An aware UTC moment: without ``tz``, fromtimestamp gives the host's local
    # wall-clock time, which is not UTC on Windows (#2193).
    return datetime.datetime.fromtimestamp(mtime, tz=datetime.UTC) > time


def _file_was_modified_after(filepath: str, time: datetime.datetime | None) -> bool:
    """Check if a file was modified after a given time."""
    try:
        modified = os.path.getmtime(filepath)
    except OSError:
        return False
    return _modified_after(modified, time)


def _takeout_json_changed(
    path: str, read_at: datetime.datetime | None, last_scan: LongRunningJob | None
) -> bool:
    if read_at is None:
        return last_scan is not None and _file_was_modified_after(
            path, last_scan.started_at
        )
    try:
        return _modified_after(arrived_at(os.stat(path)), read_at)
    except OSError:
        return False


def _changed_since_read(
    path: str, known: KnownFile, last_scan: LongRunningJob | None
) -> bool:
    """Whether the known file ``path`` or one of its sidecars changed since it was read.

    With a record (#2296), what is on disk now is compared with it: another
    modification time, a new sidecar or a removed one is a change, a write
    LibrePhotos recorded is not. A file gone since the walk is no change.
    Without one, a file or sidecar modified after the baseline scan started
    is a change: that scan read each file some time after its walk, so a
    file edited while it ran may have been read before the edit (#2192).
    """
    if known.indexed is not None:
        seen = indexed_mtimes.observe(path)
        return seen.mtime_ns is not None and seen != known.indexed
    if last_scan is None:
        return False
    files_to_check = [path, *existing_sidecars(path)]
    return any(
        _file_was_modified_after(p, last_scan.started_at) for p in files_to_check
    )


def _recorded_sidecars(paths: list[str], known: KnownPaths) -> set[str]:
    """The ``sidecar_key`` of every sidecar the records of the group's files name.

    Such a sidecar is compared through its media file's record, also when
    the scan never attached it (LibrePhotos wrote it after the last scan).
    """
    names: set[str] = set()
    for path in paths:
        entry = known.get(path)
        if entry is not None and entry.indexed is not None:
            names.update(entry.indexed.sidecars)
    return names


def _group_needs_processing(
    paths: list[str],
    known: KnownPaths,
    full_scan: bool,
    last_scan: LongRunningJob | None,
) -> bool:
    """Return True if any file in a (directory, basename) group must be processed.

    Takes the already-known file paths (resolved one batch at a time by the
    caller) so the "do we have this file?" test is an in-memory lookup
    instead of one ``Photo.objects.filter(files__path=path).exists()`` query
    per file (a round-trip per file — 100k+ on a large library, the dominant
    cost of scan start-up). ``known`` only needs to cover this group's paths.

    The change check (and the sidecar paths it stats) is only reached for a
    file we already have, on an incremental scan with a baseline — i.e. the
    only case where "did it change since it was read?" is the deciding
    question (``_changed_since_read``). A sidecar named in the record of one
    of the group's media files is checked with that file.

    A Google Takeout JSON in the group (``_attach_takeout_json``) is never a
    known file. LibrePhotos never writes it, so it counts by its modified time
    against the start of the baseline scan: editing it, or adding it after the
    photo was scanned, reads the photo again (#2270).
    """
    if full_scan or not last_scan:
        return bool(paths)
    return _group_changed(paths, known, last_scan)


def _group_changed(
    paths: list[str], known: KnownPaths, last_scan: LongRunningJob | None
) -> bool:
    recorded_sidecars = _recorded_sidecars(paths, known)
    takeout_json = [path for path in paths if takeout.is_takeout_candidate(path)]
    for path in paths:
        if path in takeout_json:
            continue
        if is_metadata(path) and indexed_mtimes.sidecar_key(path) in recorded_sidecars:
            continue
        if path not in known:
            return True
        if _changed_since_read(path, known[path], last_scan):
            return True
    entries = [known[path] for path in paths if path in known]
    read_at = min((entry.read_at for entry in entries if entry.read_at), default=None)
    return any(_takeout_json_changed(path, read_at, last_scan) for path in takeout_json)


def _unrecorded_and_unchanged(
    paths: list[str], known: KnownPaths, last_scan: LongRunningJob
) -> list[_Unrecorded]:
    """What is on disk for the group's media files that have no record yet.

    For a group the scan leaves alone, and only what was not modified after
    the baseline scan started, judged by this observation itself: the record
    it becomes then says what that scan read (#2296). A library indexed
    before the record existed gets it on its first incremental scan, so
    LibrePhotos' writes after that do not make the next scan read the photos
    again.
    """
    found: list[_Unrecorded] = []
    for path in paths:
        entry = known.get(path)
        if entry is None or entry.hash is None or entry.indexed is not None:
            continue
        if is_metadata(path):
            continue
        seen = indexed_mtimes.observe(path)
        if seen.mtime_ns is None:
            continue
        times = [seen.mtime_ns, *seen.sidecars.values()]
        if not any(_modified_after(ns / 1e9, last_scan.started_at) for ns in times):
            found.append((path, seen))
    return found


def _record_unchanged(found: list[_Unrecorded]) -> None:
    """Store the records ``_unrecorded_and_unchanged`` found, in a few queries."""
    if not found:
        return
    rows = File.objects.in_bulk([path for path, _ in found], field_name="path")
    updated: list[File] = []
    for path, seen in found:
        row = rows.get(path)
        if row is not None:
            row.indexed_mtime_ns = seen.mtime_ns
            row.indexed_sidecar_mtimes = dict(seen.sidecars)
            updated.append(row)
    File.objects.bulk_update(
        updated, ["indexed_mtime_ns", "indexed_sidecar_mtimes"], batch_size=500
    )


def _select_groups_to_process(
    group_items: list[_FileGroup],
    known_paths_for: Callable[[list[str]], KnownPaths],
    full_scan: bool,
    last_scan: LongRunningJob | None,
    batch_size: int = _PATH_PREFETCH_BATCH,
) -> list[_FileGroup]:
    """Pick the file groups that need processing, resolving known paths in batches.

    ``group_items`` is ``list(file_groups.items())`` — (group_key, paths) pairs.
    ``known_paths_for(batch_paths)`` returns the subset of those paths already in
    the DB; the caller injects the actual query. Resolving known paths one batch
    of groups at a time (instead of loading every known path up front) bounds
    memory to a single batch — important on very large libraries in
    constrained-RAM environments — while still replacing the old per-file
    ``Photo...exists()`` round-trip with one query per ``batch_size`` groups.
    Whole groups are always kept within a batch, so the per-batch known set
    covers every path each group needs to check. The groups left alone that
    have no record yet get one (``_unrecorded_and_unchanged``).
    """
    if full_scan or last_scan is None:
        # Every group is processed regardless of what's already known, so the
        # known-path lookup is never consulted — skip the DB queries entirely.
        return list(group_items)

    groups_to_process: list[_FileGroup] = []
    for start in range(0, len(group_items), batch_size):
        batch = group_items[start : start + batch_size]
        batch_paths = [path for _, paths in batch for path in paths]
        known_paths = known_paths_for(batch_paths)
        unrecorded: list[_Unrecorded] = []
        for group_key, paths in batch:
            if _group_needs_processing(paths, known_paths, full_scan, last_scan):
                groups_to_process.append((group_key, paths))
            else:
                unrecorded += _unrecorded_and_unchanged(paths, known_paths, last_scan)
        _record_unchanged(unrecorded)
    return groups_to_process


def changed_groups(
    paths: list[str],
    last_scan: LongRunningJob | None,
    looks_unchanged: Callable[[list[str], KnownPaths], bool],
) -> Iterator[list[str]]:
    groups = list(_partition_scan_paths(paths)[0].values())
    for start in range(0, len(groups), _PATH_PREFETCH_BATCH):
        batch = groups[start : start + _PATH_PREFETCH_BATCH]
        known = _known_paths([path for group in batch for path in group])
        for group in batch:
            if not looks_unchanged(group, known) and _group_changed(
                group, known, last_scan
            ):
                yield group


def _sidecar_needs_reading(
    path: str, full_scan: bool, last_scan: LongRunningJob | None
) -> bool:
    if full_scan or last_scan is None:
        return True
    return (
        any(
            _file_was_modified_after(p, last_scan.started_at)
            for p in [path, *existing_sidecars(path)]
        )
        or not Photo.objects.filter(files__path=path).exists()
    )


def _sidecars_to_read(
    paths: list[str],
    full_scan: bool,
    last_scan: LongRunningJob | None,
    job_id: UUID | str,
) -> list[str]:
    found: list[str] = []
    for index, path in enumerate(paths):
        if index % CANCELLATION_CHECK_INTERVAL == 0:
            checkpoint()
            if is_job_cancelled(job_id):
                return []
        if _sidecar_needs_reading(path, full_scan, last_scan):
            found.append(path)
    return found


def backfill_missing_aspect_ratios(user: User) -> int:
    """Recalculate aspect ratios for photos that have a thumbnail but no ratio.

    Every grid view filters on ``thumbnail__aspect_ratio__isnull=False``, so a
    photo without one is invisible in the UI with no other symptom — the library
    just looks short. Returns the number of photos still missing an aspect ratio
    after this pass, and logs a warning when that number is non-zero.
    """
    photos_with_missing_aspect_ratio = Photo.objects.owned_by(user).filter(
        Q(thumbnail__isnull=False)
        & Q(thumbnail__thumbnail_big__isnull=False)
        & Q(thumbnail__aspect_ratio__isnull=True)
    )
    if not photos_with_missing_aspect_ratio.exists():
        return 0

    logger.info(
        "Found %s photos with missing aspect ratios",
        photos_with_missing_aspect_ratio.count(),
    )
    for photo in photos_with_missing_aspect_ratio:
        try:
            thumbnail = getattr(photo, "thumbnail", None)
            if thumbnail and isinstance(thumbnail, Thumbnail):
                render.calculate_aspect_ratio(thumbnail)
        except Exception as e:
            logger.exception(
                "Could not calculate aspect ratio for photo %s: %s",
                photo.image_hash,
                str(e),
            )

    # ``.all()`` re-queries: iterating above cached the pre-repair rows.
    still_missing = photos_with_missing_aspect_ratio.all().count()
    if still_missing:
        logger.warning(
            "%s photos still have no aspect ratio after the repair "
            "pass; they will not appear in the timeline or album views until it "
            "can be calculated",
            still_missing,
        )
    return still_missing


class _ScanRoots(NamedTuple):
    """The folders a scan walks, and what keeps some of them out."""

    #: The folders to walk; none for a scan of chosen files.
    roots: list[str]
    #: A scan of the whole library: every folder of it (#123).
    library_scan: bool
    #: Library folders left out because they cannot be read (#123).
    unavailable: list[SkippedDirectory]
    #: Why the library cannot be scanned at all (#2195), or None.
    problem: str | None = None


def _scan_roots(
    user: User,
    scan_directory: str,
    scan_files: list[str],
    folders: list[str] | None = None,
) -> _ScanRoots:
    """The folders a scan of ``scan_directory`` walks.

    A scan of the scan directory is a library scan: it walks the further
    library folders too (#123). One of those that is missing or looks
    unmounted is left out and listed, and the scan goes on; the scan
    directory itself refuses the whole scan (``library_root_problem``).
    """
    if scan_files:
        return _ScanRoots([], False, [])
    if scan_directory != user.scan_directory:
        return _ScanRoots([scan_directory], False, [])
    problem = library_root_problem(user, scan_directory)
    if problem is not None:
        return _ScanRoots([], True, [], problem)
    roots = [scan_directory]
    unavailable: list[SkippedDirectory] = []
    for folder in library_folder_paths(user) if folders is None else folders:
        folder_problem = library_root_problem(user, folder, "The library folder")
        if folder_problem is None:
            roots.append(folder)
        else:
            unavailable.append(SkippedDirectory(folder, folder_problem))
    return _ScanRoots(roots, True, unavailable)


def _discover_scan_paths(
    roots: list[str], scan_files: list[str], excluded: list[str]
) -> tuple[list[str], list[SkippedDirectory]]:
    """Collect every candidate file path, either from an explicit list or a walk.

    Also returns the subdirectories the walk had to skip because they could
    not be listed. A folder in the explicit list is walked (#2727); without a
    list, every folder of ``roots`` is. Nothing below a folder the user left
    out of their library (``excluded``, #791) is collected.
    """
    photo_list: list[str] = []
    if scan_files:
        return photo_list, walk_files(scan_files, photo_list, excluded=excluded)
    skipped: list[SkippedDirectory] = []
    for root in roots:
        left_out = [*excluded, *left_out_folders(root)]
        skipped += walk_directory(root, photo_list, excluded=left_out)
    return photo_list, skipped


def left_out_folders(root: str) -> list[str]:
    return [*_other_downloads(root), *_own_data_in(root)]


def _own_data_in(root: str) -> list[str]:
    return [folder for folder in own_data_folders() if not is_valid_path(root, folder)]


def _other_downloads(root: str) -> list[str]:
    downloads = nextcloud_media_root()
    real_root = os.path.realpath(root)
    if not is_valid_path(real_root, os.path.realpath(downloads)):
        return [downloads]
    try:
        names = sorted(os.listdir(downloads))
    except OSError:
        return []
    folders = [os.path.join(downloads, name) for name in names]
    return [
        folder
        for folder in folders
        if not is_valid_path(real_root, os.path.realpath(folder))
    ]


def _partition_scan_paths(
    photo_list: list[str], walked: bool = True
) -> tuple[dict[tuple[str, str], list[str]], list[str]]:
    """Split discovered paths into (directory, basename) file groups and metadata.

    Grouping RAW+JPEG variants together is what lets Phase 2 create one Photo per
    group. An XMP sidecar joins the group of the media file it describes, so it
    is attached in the same task that creates that Photo instead of racing it.
    Only sidecars whose media file is not part of this scan are returned as
    ``metadata_paths``: their Photo, if any, already exists.

    A Google Takeout JSON joins the group of its media file too
    (``_attach_takeout_json``); one that describes no file here (an album's
    ``metadata.json``) is dropped. ``walked``: ``photo_list`` holds every
    file of its directories, so no directory needs listing again.
    """
    file_groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    sidecar_paths: list[str] = []
    takeout_names: dict[str, list[str]] = defaultdict(list)
    for path in dict.fromkeys(photo_list):
        if is_metadata(path):
            sidecar_paths.append(path)
        elif takeout.is_takeout_candidate(path):
            directory, name = os.path.split(path)
            takeout_names[directory].append(name)
        else:
            file_groups[get_file_grouping_key(path)].append(path)

    metadata_paths: list[str] = []
    for path in sidecar_paths:
        group_key = next(
            (k for k in get_sidecar_grouping_keys(path) if k in file_groups), None
        )
        if group_key is None:
            metadata_paths.append(path)
        else:
            file_groups[group_key].append(path)
    _attach_takeout_json(file_groups, takeout_names if walked else None)
    return file_groups, metadata_paths


def _takeout_lookup_order(paths: list[str]) -> list[str]:
    """The group's media files in the order the main file is picked
    (``select_main_file``): images, then videos, then the rest, by path."""

    def rank(path: str) -> tuple[int, str]:
        ext = extension(path)
        kind = 0 if ext in IMAGE_EXTENSIONS else 1 if ext in VIDEO_EXTENSIONS else 2
        return kind, path

    return sorted((path for path in paths if not is_metadata(path)), key=rank)


def _attach_takeout_json(
    file_groups: dict[tuple[str, str], list[str]],
    walked_names: dict[str, list[str]] | None,
) -> None:
    """Add the Google Takeout JSON of each file group to its paths (#2270).

    ``walked_names`` holds the JSON names of every walked directory, so none
    is listed again; without it (a scan of chosen files) each directory of the
    groups is listed once.
    """
    known = (
        None
        if walked_names is None
        else {
            directory: walked_names.get(directory, []) for directory, _ in file_groups
        }
    )
    with takeout.directory_listings(known):
        for paths in file_groups.values():
            found = takeout.takeout_json_path(_takeout_lookup_order(paths))
            if found is not None:
                paths.append(found)


def _known_paths(batch_paths: list[str]) -> dict[str, KnownFile]:
    """The paths among *batch_paths* that belong to a photo whose metadata was read.

    Each with its ``File`` row's hash and what the scan recorded of it.

    A photo whose metadata read failed (``metadata_read_at`` is None) counts as
    unknown, so an incremental scan reads it again (#2271); its thumbnails are
    kept, ``generate_thumbnail`` skips the ones that exist. So does a photo
    whose thumbnails are not ready (``needs_thumbnails``): a render or an
    aspect ratio that failed is tried again, or the photo stays in no grid.

    An exact copy of such a photo's file is known too, through its
    ``FileCopy`` (#2417), while the file it copies is still on disk: when that
    one is gone, the scan reads the copy again and it takes the file over.
    """
    known = {
        path: KnownFile(file_hash, indexed_mtimes.recorded(mtime_ns, sidecars), read_at)
        for path, file_hash, mtime_ns, sidecars, read_at in Photo.objects.filter(
            files__path__in=batch_paths, metadata_read_at__isnull=False
        )
        .exclude(THUMBNAIL_NOT_READY)
        .values_list(
            "files__path",
            "files__hash",
            "files__indexed_mtime_ns",
            "files__indexed_sidecar_mtimes",
            "metadata_read_at",
        )
    }
    copies = (
        FileCopy.objects.filter(
            path__in=batch_paths,
            file__missing=False,
            file__photo__metadata_read_at__isnull=False,
        )
        .values_list("path", "file__path")
        .distinct()
    )
    for path, original in copies:
        if path not in known and os.path.exists(original):
            known[path] = KnownFile()
    return known


def _has_video(paths: list[str]) -> bool:
    return any(extension(path) in VIDEO_EXTENSIONS for path in paths)


def _videos_first(groups: list[_FileGroup]) -> list[_FileGroup]:
    """The file groups with a video first, otherwise in walk order.

    A video takes far longer than a photo (ffmpeg thumbnails, probing, often
    tens of seconds), and the walk tends to reach them last, so the scan ended
    with a few workers on videos and the rest idle. Queued first, they run
    alongside the photos (the Rust experiment's scan: +9.5% files/s).
    """
    return sorted(groups, key=lambda group: not _has_video(group[1]))


def _queue_scan_work(
    user: User,
    groups_to_process: list[_FileGroup],
    metadata_paths: list[str],
    job_id: UUID | str,
    force_files: bool = False,
    library: str = "",
    inline_image_processing: bool = False,
    inline_workers: int = 4,
) -> None:
    """Queue the file groups and the sidecars whose photo is not in this scan.

    Sidecars of photos in this scan travel inside their file group, so the
    remaining ones have nothing to wait for and are queued directly.
    ``force_files``: the groups rebuild their thumbnails too (a rescan of
    chosen photos, #2214).
    """
    group_options: dict[str, Queueable] = {"library": library} if library else {}
    if force_files:
        group_options["rebuild_thumbnails"] = True
    if inline_image_processing:
        # SQLite serializes writes; separate concurrent connections would only
        # contend. PostgreSQL retains the fork's concurrent thumbnail pipeline.
        workers = 1 if db.connection.vendor == "sqlite" else max(1, inline_workers)
        inline_groups = _videos_first(groups_to_process)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, len(inline_groups), workers):
                checkpoint()
                if is_job_cancelled(job_id):
                    return
                futures = [
                    pool.submit(
                        _process_group_inline,
                        user,
                        paths,
                        job_id,
                        force_files,
                        library,
                    )
                    for _, paths in inline_groups[start : start + workers]
                ]
                for future in futures:
                    future.result()
        for path in metadata_paths:
            checkpoint()
            if is_job_cancelled(job_id):
                return
            handle_new_image(user, path, job_id)
        return
    groups = (
        Task(handle_file_group, (user, paths, job_id), group_options)
        for _, paths in _videos_first(groups_to_process)
    )
    if metadata_paths:
        logger.info(
            "Processing %s metadata files for photos outside this scan",
            len(metadata_paths),
        )
    sidecars = (Task(handle_new_image, (user, path, job_id)) for path in metadata_paths)
    enqueue_pieces(job_id, itertools.chain(groups, sidecars))


def _process_group_inline(
    user: User,
    paths: list[str],
    job_id: UUID | str,
    rebuild_thumbnails: bool,
    library: str,
) -> None:
    try:
        handle_file_group(user, paths, job_id, rebuild_thumbnails, library)
    finally:
        db.connections.close_all()


# Key in the scan job's ``result`` holding what its follow-ups need. The scan
# job only finishes in whichever worker completes its last file group, long
# after ``scan_photos`` has returned, so this is how that worker learns them.
_FOLLOWUPS_KEY = "followups"


def _remember_followups(
    lrj: LongRunningJob,
    user: User,
    full_scan: bool,
    library_scan: bool,
    skipped_directories: bool = False,
    force_im2txt: bool = False,
    left_out: bool = False,
) -> None:
    """Store what the follow-up jobs and later scans need.

    Call before any scan work is queued. A scan of the user's whole library
    is marked as a library scan: only such a scan can be the change baseline
    of the next incremental one (``LongRunningJob.baselines``).
    """
    result: dict[str, Any] = dict(lrj.result) if isinstance(lrj.result, dict) else {}
    scan_missing = bool(full_scan or library_scan)
    if skipped_directories:
        # The files under a skipped folder were not seen. They may not even be
        # reachable for the existence check, which would flag them all
        # missing, and a change to them is not picked up by this scan, so it
        # cannot be the baseline of the next incremental one either.
        if scan_missing:
            logger.warning(
                "job %s: skipping the missing-file check, the scan skipped a directory",
                lrj.job_id,
            )
        scan_missing = False
        library_scan = False
    if library_scan and not left_out:
        result[LongRunningJob.LIBRARY_SCAN] = True
    _store_followups(
        lrj, user, result, bool(full_scan), scan_missing, force_im2txt=force_im2txt
    )


def remember_import_followups(lrj: LongRunningJob, user: User) -> None:
    """Store the follow-ups of an import that only adds files: the Nextcloud scan.

    Call before the import counts its first file. It is no library scan, so
    never the change baseline of the local scan (``LongRunningJob.baselines``),
    and it does not look for missing files: the Nextcloud scan flags the files
    the server stopped listing itself (``detach_deleted_files``).
    """
    result: dict[str, Any] = dict(lrj.result) if isinstance(lrj.result, dict) else {}
    _store_followups(lrj, user, result, full_scan=False, scan_missing=False)


def _store_followups(
    lrj: LongRunningJob,
    user: User,
    result: dict[str, Any],
    full_scan: bool,
    scan_missing: bool,
    force_im2txt: bool = False,
) -> None:
    result[_FOLLOWUPS_KEY] = {
        "full_scan": full_scan,
        "force_im2txt": force_im2txt,
        # if the scan type is not the default user scan directory, or if it is
        # specified as only scanning specific files, there is no need to rescan
        # fully for missing photos.
        "scan_missing_photos": scan_missing,
        "photo_count_before": Photo.objects.owned_by(user).count(),
    }
    lrj.set_result(result)


def queue_scan_followups(job_id: UUID | str) -> None:
    """Queue a finished scan's follow-up jobs.

    Called once, by whoever finished the scan job (see
    ``utils.finish_job_if_complete``): the follow-ups work out what to do when
    they start, so starting them while photos were still being ingested left
    those photos for the next scan.
    """
    # Read back from the job's JSON result, so the values stay untyped here.
    options: dict[str, Any] = {}

    def take_options(result: dict[str, Any], job: LongRunningJob) -> None:
        options.clear()
        options.update(result.pop(_FOLLOWUPS_KEY, None) or {})

    job = update_job_result(job_id, take_options)
    if job is None or not options:
        return
    user = job.started_by

    added_photo_count = (
        Photo.objects.owned_by(user).count() - options["photo_count_before"]
    )
    logger.info("Added %s photos", added_photo_count)

    _queue_followup_jobs(user, options["full_scan"], options["scan_missing_photos"], options.get("force_im2txt", False))
    _queue_burst_followup(user)


def _queue_burst_followup(user: User) -> None:
    if has_new_photos(user):
        enqueue_followup(
            user, LongRunningJob.JOB_DETECT_STACKS, stack_new_bursts_job, user
        )


def _queue_followup_jobs(
    user: User, full_scan: bool, scan_missing: bool, force_im2txt: bool = False
) -> None:
    """Queue the jobs that run once the scan's own work is done."""
    if scan_missing:
        enqueue_followup(
            user, LongRunningJob.JOB_SCAN_MISSING_PHOTOS, scan_missing_photos, user
        )

    # Run repair job to fix any previously ungrouped file variants
    # This handles race conditions from previous scans and incremental adds
    enqueue_followup(
        user,
        LongRunningJob.JOB_REPAIR_FILE_VARIANTS,
        repair_ungrouped_file_variants,
        user,
    )

    # Only while there is something to do, so a library whose videos have all
    # been probed -- or that has none -- does not get an empty job every scan.
    if color.can_probe() and videos_to_probe(user).exists():
        enqueue_followup(user, LongRunningJob.JOB_PROBE_VIDEOS, probe_videos, user)

    downloads = missing_models_prerequisites(user)
    tags = tag_steps(user)
    if tags and not downloads:
        enqueue_chain(user, tags, exclusive=False)
    if feature_enabled("REVERSE_GEOCODING"):
        enqueue_followup(
            user,
            LongRunningJob.JOB_ADD_GEOLOCATION,
            add_geolocation,
            user,
            full_scan=full_scan,
        )
    # Inference returns captions and Things together. Every scan queues
    # one combined job after thumbnails/metadata finish, without a special flag.
    enqueue_followup(
        user, LongRunningJob.JOB_GENERATE_IM2TXT, generate_im2txt_captions, user
    )

    if downloads:
        enqueue_chain(
            user,
            recognition_steps(user, tags, full_scan),
            prerequisites=downloads,
            exclusive=False,
            continue_on_error=True,
        )
        return
    enqueue_chain(user, _search_and_face_steps(user, tags, full_scan), exclusive=False)

    if ocr_has_work(user):
        queue_ocr_followup(user)


def tag_steps(user: User) -> list[JobStep]:
    if not (
        semantic_shares_tagger()
        or (uses_caption_generator() and feature_enabled("SCENE_CLASSIFICATION"))
    ):
        return []
    return [JobStep(LongRunningJob.JOB_GENERATE_TAGS, generate_tags, (user,))]


def _search_and_face_steps(
    user: User, tags: list[JobStep], full_scan: bool
) -> list[JobStep]:
    steps = [
        JobStep(
            LongRunningJob.JOB_CALCULATE_CLIP_EMBEDDINGS,
            batch_calculate_clip_embedding,
            (user,),
            {"wait_for_tags": bool(tags)},
        )
    ]
    if feature_enabled("FACE_DETECTION"):
        steps.append(
            JobStep(
                LongRunningJob.JOB_SCAN_FACES,
                scan_faces,
                (user,),
                {"full_scan": full_scan},
            )
        )
    return steps


def recognition_steps(
    user: User, tags: list[JobStep], full_scan: bool = False
) -> list[JobStep]:
    steps = tags + _search_and_face_steps(user, tags, full_scan)
    if ocr_has_work(user):
        steps.append(JobStep(LongRunningJob.JOB_GENERATE_OCR, generate_ocr, (user,)))
    return steps


def scan_photos(
    user: User,
    full_scan: bool,
    job_id: UUID | str,
    scan_directory: str = "",
    scan_files: list[str] | None = None,
    force_files: bool = False,
    force_im2txt: bool = False,
    inline_image_processing: bool = False,
    inline_workers: int = 4,
) -> None:
    """
    Two-phase scan to avoid race conditions with RAW+JPEG grouping.

    Phase 1: Collect all files and group by (directory, basename)
             - IMG_001.jpg, IMG_001.CR2, IMG_001.xmp -> one group
               (IMG_001.jpg.xmp joins it too)
             - IMG_002.jpg -> separate group

    Phase 2: Process each group sequentially, creating one Photo per group
             with all file variants attached.

    This eliminates the race condition where concurrent processing of
    RAW and JPEG files could create separate Photos.

    Args:
        user: The user performing the scan
        full_scan: If True, rescan all files; otherwise only new/modified
        job_id: Job ID for tracking progress
        scan_directory: Directory to scan (defaults to user's scan_directory;
            a scan of it walks every further library folder too, #123)
        scan_files: Optional list of specific files to scan
        force_files: Read every file of ``scan_files`` again, also the ones
            that did not change, and rebuild their thumbnails (#2214). The
            follow-up jobs still only cover what is new (``full_scan`` stays
            as given), and like any scan of chosen files it is not the change
            baseline of the next scan (``_remember_followups``).
    """
    if scan_files is None:
        scan_files = []
    # Only a list of files is ever forced: a forced walk would read the whole
    # library again without being a full scan.
    force_files = force_files and bool(scan_files)
    thumbnail_dirs = [
        os.path.join(settings.MEDIA_ROOT, "square_thumbnails"),
        os.path.join(settings.MEDIA_ROOT, "thumbnails_big"),
    ]
    for directory in thumbnail_dirs:
        os.makedirs(directory, exist_ok=True)

    lrj = LongRunningJob.claim(user, LongRunningJob.JOB_SCAN_PHOTOS, job_id)
    if lrj is None:
        return

    try:
        if scan_directory == "":
            scan_directory = user.scan_directory
        folders = library_folder_paths(user)
        library = library_of(user, folders).version()
        scan_roots = _scan_roots(user, scan_directory, scan_files, folders)
        if scan_roots.problem is not None:
            # A scan of an unmounted library would flag every photo missing.
            logger.warning(
                "job %s: not scanning, the scan directory looks unmounted", job_id
            )
            lrj.fail(error=scan_roots.problem)
            return
        others = OtherDrives(user)
        roots = [root for root in scan_roots.roots if not others.hold(root)]
        files_here = [path for path in scan_files if not others.hold(path)]
        remember_drives(user, roots)
        photo_list, skipped = _discover_scan_paths(
            roots, files_here, excluded_folders(user)
        )
        files_found = len(photo_list)
        last_scan = LongRunningJob.baseline_for(user, LongRunningJob.JOB_SCAN_PHOTOS)

        # === PHASE 1: Group files by (directory, basename) ===
        # This ensures RAW+JPEG pairs are processed together, eliminating race conditions
        file_groups, metadata_paths = _partition_scan_paths(
            photo_list, walked=not scan_files
        )

        # Determine which groups need processing.
        #
        # The "do we already have this file?" test is answered from the DB in
        # BATCHES rather than one query per file: for each batch of groups we
        # fetch the known paths among that batch in a single ``files__path__in``
        # query, decide the batch, then discard the set. This keeps the win of
        # the original change (one round-trip per ~10k groups instead of a
        # ``Photo...exists()`` per file — 30-35x faster scan start-up on a large
        # library) while bounding memory to one batch. Loading every known path
        # at once would be O(library) and, on top of the already-resident
        # ``file_groups``, could spike RAM on very large collections in
        # constrained-RAM environments (e.g. ~725 MB at 5M photos vs <2 MB here).
        groups_to_process = _select_groups_to_process(
            list(file_groups.items()), _known_paths, full_scan or force_files, last_scan
        )

        metadata_paths = _sidecars_to_read(
            metadata_paths, full_scan or force_files, last_scan, job_id
        )

        # Progress target is number of groups (not individual files)
        # Each group = one Photo with potentially multiple file variants
        total_groups = len(groups_to_process) + len(metadata_paths)
        _remember_followups(
            lrj,
            user,
            full_scan,
            scan_roots.library_scan,
            bool(skipped),
            force_im2txt,
            left_out=bool(others.places),
        )
        lrj.update_progress(current=0, target=total_groups)
        # A library folder that cannot be read is listed like a folder the
        # walk skipped, but does not stop the missing-file check: that check
        # leaves the photos in it alone (``scan_missing_photos``).
        record_skipped_directories(job_id, skipped + scan_roots.unavailable)
        record_held_back(
            job_id, others.notices([*scan_roots.roots, *scan_files], "scanned")
        )
        db.connections.close_all()

        logger.info(
            "Grouped %s files into %s groups, %s need processing",
            files_found,
            len(file_groups),
            len(groups_to_process),
        )

        # === PHASE 2: Process each file group ===
        # Process groups sequentially to avoid race conditions
        # Each group creates one Photo with all file variants
        _queue_scan_work(
            user,
            groups_to_process,
            metadata_paths,
            job_id,
            force_files,
            library,
            inline_image_processing,
            inline_workers,
        )

        logger.info("Scanned %s files in : %s", files_found, scan_directory)

        # If no files were queued for processing (empty directory or all files
        # already processed) no worker will ever finish the job, so finish it
        # here; that also queues the follow-up jobs. Otherwise the worker that
        # completes the last queued item does both.
        finish_job_if_complete(job_id)

        logger.info("Finished updating album things")

        # Check for photos with missing aspect ratios but existing thumbnails
        backfill_missing_aspect_ratios(user)

    except Exception as e:
        logger.exception("An error occurred: ")
        lrj.fail(error=e)


class _MissingTally:
    def __init__(self, unavailable: list[str], watch: MountWatch) -> None:
        self.unavailable = unavailable
        self.watch = watch
        self.missing: dict[UUID, dict[str, str]] = {}
        self.file_counts: dict[UUID, int] = {}
        self.with_media: set[UUID] = set()
        self.doomed: dict[UUID, list[str]] = {}

    @property
    def photos_with_files(self) -> int:
        return len(self.file_counts.keys() | self.with_media)

    @property
    def would_lose_all(self) -> int:
        losing = {
            pk for pk, gone in self.missing.items() if len(gone) == self.file_counts[pk]
        }
        return len(losing | self.doomed.keys())

    def _checked(self, file: File) -> bool:
        return self._checked_path(file.path)

    def _checked_path(self, path: str) -> bool:
        return not any(is_valid_path(path, root) for root in self.unavailable)

    def check(self, photo: Photo) -> None:
        files = list(photo.files.all())
        media = {
            file.pk: file
            for file in (*files, photo.main_file)
            if file is not None and file.type != File.METADATA_FILE
        }
        if media:
            self.with_media.add(photo.pk)
            if missing_on_disk(photo):
                self.doomed[photo.pk] = [file.path for file in media.values()]
        if not files:
            return
        self.file_counts[photo.pk] = len(files)
        unreadable: list[File] = []
        gone = missing_files(photo, unreadable=unreadable)
        for file in files:
            if file in unreadable:
                self.watch.saw_unreadable(file.path)
                continue
            self.watch.counted(file.path, file not in gone, photo.added_on)
            if file not in gone:
                self.watch.saw_on_disk(file.path, photo.added_on)
        checked = {file.pk: file.path for file in gone if self._checked(file)}
        if checked:
            self.missing[photo.pk] = checked

    def leave_out_unmounted(self) -> None:
        self.watch.check(
            [
                *(path for gone in self.missing.values() for path in gone.values()),
                *(path for paths in self.doomed.values() for path in paths),
            ]
        )
        for pk in list(self.missing):
            kept = {
                file_pk: path
                for file_pk, path in self.missing[pk].items()
                if self.watch.holder(path) is None
            }
            if kept:
                self.missing[pk] = kept
            else:
                del self.missing[pk]
        for pk, paths in list(self.doomed.items()):
            if not all(
                self._checked_path(path) and self.watch.holder(path) is None
                for path in paths
            ):
                del self.doomed[pk]

    def delete_doomed(self, user: User, job_id: UUID) -> int | None:
        photo_ids = list(self.doomed)
        deleted = 0
        for start in range(0, len(photo_ids), _BULK_DELETE_BATCH_SIZE):
            if is_job_cancelled(job_id):
                logger.info("Scan missing photos job cancelled")
                return None
            batch = photo_ids[start : start + _BULK_DELETE_BATCH_SIZE]
            self.watch.check([path for pk in batch for path in self.doomed[pk]])
            deleted += _bulk_delete_photos(
                [
                    pk
                    for pk in batch
                    if all(self.watch.holder(path) is None for path in self.doomed[pk])
                ],
                user,
            )
        return deleted


def scan_missing_photos(user: User, job_id: UUID) -> None:
    """
    Delete photos whose media files no longer exist, and clean their thumbnails.

    Every photo is checked before anything changes: when the scan directory
    looks unmounted, or too much of the library would lose all its files
    (``missing_guard``), the job fails and detaches nothing. The one change
    the check itself makes is to let an exact copy on disk take over a file
    whose own path is gone (``missing_files``, #2417): such a photo is not
    missing, and does not count towards the guard. The files in a further
    library folder that looks unmounted are not flagged (#123).

    Args:
        user: The user whose photos to check
        job_id: Job ID for tracking progress
    """
    lrj = LongRunningJob.claim(user, LongRunningJob.JOB_SCAN_MISSING_PHOTOS, job_id)
    if lrj is None:
        return
    try:
        # Again: the mount can drop between the scan and this follow-up.
        problem = (
            library_root_problem(user, user.scan_directory)
            if user.scan_directory
            else None
        )
        if problem is not None:
            logger.warning(
                "job %s: not checking for missing files, the scan directory"
                " looks unmounted",
                job_id,
            )
            lrj.fail(error=problem)
            return

        existing_photos = (
            Photo.objects.owned_by(user)
            .order_by("image_hash")
            .select_related("main_file")
            .prefetch_related("files")
        )
        paginator = Paginator(existing_photos, 5000)
        # A step per page checked, and one for detaching what is missing.
        lrj.update_progress(current=0, target=paginator.num_pages + 1)
        unavailable = unavailable_folders(user)
        others = OtherDrives(user)
        watch = MountWatch(user, library_roots(user))
        tally = _MissingTally([*unavailable, *others.places], watch)
        for page in range(1, paginator.num_pages + 1):
            if is_job_cancelled(job_id):
                logger.info("Scan missing photos job cancelled")
                return
            for existing_photo in paginator.page(page).object_list:
                tally.check(existing_photo)
            update_scan_counter(job_id)

        tally.leave_out_unmounted()
        watch.remember()
        problem = too_many_missing(tally.would_lose_all, tally.photos_with_files)
        if problem is not None:
            logger.warning(
                "job %s: not detaching %s missing photos of %s",
                job_id,
                tally.would_lose_all,
                tally.photos_with_files,
            )
            lrj.fail(error=problem)
            return

        _detach_missing(tally.missing, watch, job_id)
        record_held_back(
            job_id,
            [
                *(
                    f"{folder} looks unmounted; nothing was marked missing there"
                    for folder in unavailable
                ),
                *others.notices(library_roots(user), "marked missing"),
                *watch.notices("marked missing"),
            ],
        )
        stand_in_for_gone_main_files(Photo.objects.owned_by(user))
        deleted_count = tally.delete_doomed(user, job_id)
        if deleted_count is None or not _record_deleted_photos(job_id, deleted_count):
            return
        update_scan_counter(job_id)
        logger.info("Finished checking paths for missing photos")
    except Exception as e:
        logger.exception("An error occurred: ")
        lrj.fail(error=e)


def _record_deleted_photos(job_id: UUID, deleted: int) -> bool:
    def add(result: dict[str, Any], job: LongRunningJob) -> None:
        result["deleted_photos"] = deleted

    return update_job_result(job_id, add, unfinished_only=True) is not None


def _bulk_delete_photos(photo_ids: Sequence[UUID], user: User) -> int:
    """Delete a user's missing Photo rows by primary key and clean derived files.

    Recheck disk presence so a file that reappeared while the scan ran survives.
    Cascades remove related rows; counts/covers and disk cleanup need explicit
    refreshes, including thumbnails left by a scan with no Thumbnail row.
    """
    with transaction.atomic():
        candidates = (
            Photo.objects.owned_by(user)
            .filter(pk__in=photo_ids)
            .select_related("main_file")
            .prefetch_related("files")
        )
        missing = [photo for photo in candidates if missing_on_disk(photo)]
        if not missing:
            return 0
        photos = Photo.objects.owned_by(user).filter(
            pk__in=[photo.pk for photo in missing]
        )
        album_ids = album_thing_ids_for_photos(photos)
        tag_ids = tag_ids_for_photos(photos)
        photos.delete()
        refresh_album_thing_photo_counts(album_ids)
        for album in AlbumThing.objects.filter(pk__in=album_ids):
            album.update_default_cover_photo()
        refresh_tag_photo_counts(tag_ids)
        for photo_hash in {photo.image_hash for photo in missing}:
            transaction.on_commit(partial(delete_unreferenced_photo_files, photo_hash))
    logger.info("Deleted %s missing photos for user %s", len(missing), user.pk)
    return len(missing)


def delete_removed_path(user: User, path: str, job_id: UUID | str) -> None:
    """Apply a filesystem removal notification to its user's recorded path.

    This is a confirmed, path-scoped event, so it also handles removal of the
    last file or of a whole folder without treating an empty home as a lost
    mount. Full library scans keep their separate missing-library guards.
    """
    job = LongRunningJob.claim(user, LongRunningJob.JOB_DELETE_MISSING_PHOTOS, job_id)
    if job is None:
        return
    if os.path.isfile(path):
        job.update_progress(current=0, target=0)
        job.complete(result={"deleted_photos": 0, "deleted_files": 0})
        return

    real_home = os.path.realpath(user.scan_directory)
    recorded_path = os.path.join(
        os.path.abspath(user.scan_directory), os.path.relpath(path, real_home)
    )
    aliases = {os.path.abspath(path), os.path.normpath(recorded_path)}
    owned = Photo.objects.owned_by(user)
    matches = _removed_path_query(
        (
            "files__path",
            "main_file__path",
            "files__copies__path",
            "main_file__copies__path",
        ),
        aliases,
    )
    selected_ids = list(owned.filter(matches).distinct().values_list("pk", flat=True))
    file_ids = set(
        File.objects.filter(
            Q(photo__pk__in=selected_ids) | Q(main_photo__pk__in=selected_ids)
        ).values_list("pk", flat=True)
    )
    for file in File.objects.filter(
        _removed_path_query(("path", "copies__path"), aliases)
    ).distinct():
        if hash_owner_part(file.hash) == str(user.pk):
            file_ids.add(file.pk)

    job.update_progress(current=0, target=len(selected_ids))
    deleted = 0
    with transaction.atomic():
        embedded = set(
            File.embedded_media.through.objects.filter(
                to_file_id__in=file_ids
            ).values_list("to_file_id", flat=True)
        )
        # The same original-file locks as import: a file re-added while its
        # notification waits is rechecked before its Photo can be removed.
        list(
            File.objects.select_for_update()
            .filter(pk__in=file_ids - embedded)
            .order_by("hash")
        )
        photos = (
            owned.filter(pk__in=selected_ids)
            .select_related("main_file")
            .prefetch_related("files")
        )
        for index, photo in enumerate(photos, start=1):
            job.stop_if_cancelled()
            detach_missing_files(photo)
            if missing_on_disk(photo):
                deleted += _bulk_delete_photos([photo.pk], user)
            elif photo.main_file is None or not os.path.isfile(photo.main_file.path):
                originals = [
                    file
                    for file in photo.files.all()
                    if file.type != File.METADATA_FILE
                    and file.pk not in embedded
                    and os.path.isfile(file.path)
                ]
                main_file = select_main_file(originals)
                if main_file is not None:
                    photo.main_file = main_file
                    photo.video = main_file.type == File.VIDEO
                    photo.save(update_fields=["main_file", "video", "last_modified"])
            job.update_progress(current=index)
        for copy in FileCopy.objects.filter(file_id__in=file_ids).filter(
            _removed_path_query(("path",), aliases)
        ):
            if not os.path.isfile(copy.path):
                copy.delete()
        deleted_files = delete_unreferenced_files(file_ids)
    job.complete(result={"deleted_photos": deleted, "deleted_files": deleted_files})


def _removed_path_query(lookups: Sequence[str], paths: set[str]) -> Q:
    """Exact file paths or directory descendants, without sibling-prefix matches."""
    query = Q()
    for lookup in lookups:
        for path in paths:
            query |= Q(**{lookup: path}) | folder_path_q(lookup, path)
    return query


def _detach_missing(
    missing: dict[UUID, dict[str, str]], watch: MountWatch, job_id: UUID
) -> None:
    photo_ids = list(missing)
    for start in range(0, len(photo_ids), 1000):
        if is_job_cancelled(job_id):
            logger.info("Scan missing photos job cancelled")
            return
        batch = photo_ids[start : start + 1000]
        photos = Photo.objects.filter(pk__in=batch).prefetch_related("files")
        unreadable: list[File] = []
        gone = {
            photo: missing_files(
                photo, among=set(missing[photo.pk].values()), unreadable=unreadable
            )
            for photo in photos
        }
        for file in unreadable:
            watch.saw_unreadable(file.path)
        watch.check(file.path for files in gone.values() for file in files)
        for photo, files in gone.items():
            kept = [file for file in files if watch.holder(file.path) is None]
            if kept:
                detach_missing_files(photo, kept)
