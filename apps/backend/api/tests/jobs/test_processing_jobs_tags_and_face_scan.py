"""Characterization tests for directory_watcher.processing_jobs (unit 5).

Pins the CURRENT behaviour of ``scan_faces`` before refactoring. These tests deliberately assert what the code does today,
including a couple of quirks that are called out in comments.
"""

import uuid
from datetime import timedelta
from unittest.mock import patch

import requests
from django.test import TestCase
from django.utils import timezone

from api.directory_watcher import processing_jobs
from api.directory_watcher.processing_jobs import scan_faces
from api.models import LongRunningJob, Photo
from api.tests.queue_recorder import run_queued
from api.tests.utils import (
    create_test_photo,
    create_test_user,
)


def _job(job_id):
    return LongRunningJob.objects.get(job_id=str(job_id))


def _read_faces(photo):
    Photo.objects.filter(pk=photo.pk).update(faces_scanned_at=timezone.now())


class ScanFacesCharacterizationTest(TestCase):
    """Pin current behaviour of ``scan_faces``."""

    def setUp(self):
        self.user = create_test_user()
        self.job_id = uuid.uuid4()

    def _patches(self):
        """Patch the two tail calls made after the main loop."""
        return (
            patch.object(processing_jobs, "generate_face_embeddings"),
            patch.object(processing_jobs, "_queue_face_followups"),
        )

    def test_extracts_faces_for_each_photo_and_finishes_job(self):
        photos = [create_test_photo(owner=self.user) for _ in range(2)]
        embed, cluster = self._patches()

        with (
            embed as mock_embed,
            cluster as mock_cluster,
            patch.object(
                processing_jobs, "extract_faces", side_effect=_read_faces
            ) as extract,
        ):
            scan_faces(self.user, self.job_id)
            run_queued()

        self.assertEqual(extract.call_count, 2)
        job = _job(self.job_id)
        self.assertEqual(job.job_type, LongRunningJob.JOB_SCAN_FACES)
        self.assertEqual(job.progress_target, 2)
        self.assertEqual(job.progress_current, 2)
        # The job is finished by update_scan_counter(), not by scan_faces.
        self.assertTrue(job.finished)
        self.assertFalse(job.failed)

        # No face needs an encoding; clustering runs afterwards, here, under
        # a row reserved like a user's start (test_job_exclusivity).
        mock_embed.assert_not_called()
        mock_cluster.assert_called_once()

        self.assertEqual(len(photos), 2)

    def test_no_photos_completes_job_and_skips_embedding_and_clustering(self):
        embed, cluster = self._patches()

        with embed as mock_embed, cluster as mock_cluster:
            scan_faces(self.user, self.job_id)
            run_queued()

        job = _job(self.job_id)
        self.assertEqual(job.progress_target, 0)
        self.assertTrue(job.finished)
        self.assertFalse(job.failed)
        # Early ``return`` skips the tail calls entirely.
        mock_embed.assert_not_called()
        mock_cluster.assert_not_called()

    def test_photo_without_thumbnail_row_is_excluded(self):
        photo = create_test_photo(owner=self.user)
        photo.thumbnail.delete()
        embed, cluster = self._patches()

        with (
            embed,
            cluster,
            patch.object(processing_jobs, "extract_faces") as extract,
        ):
            scan_faces(self.user, self.job_id)
            run_queued()

        extract.assert_not_called()
        self.assertEqual(_job(self.job_id).progress_target, 0)

    def test_other_users_photos_are_not_scanned(self):
        other = create_test_user()
        create_test_photo(owner=other)
        embed, cluster = self._patches()

        with (
            embed,
            cluster,
            patch.object(processing_jobs, "extract_faces") as extract,
        ):
            scan_faces(self.user, self.job_id)
            run_queued()

        extract.assert_not_called()
        self.assertEqual(_job(self.job_id).progress_target, 0)

    def test_per_photo_failure_is_recorded_and_loop_continues(self):
        create_test_photo(owner=self.user)
        create_test_photo(owner=self.user)
        embed, cluster = self._patches()

        with (
            embed,
            cluster,
            patch.object(
                processing_jobs,
                "extract_faces",
                side_effect=[ValueError("bad face"), None],
            ) as extract,
        ):
            scan_faces(self.user, self.job_id)
            run_queued()

        self.assertEqual(extract.call_count, 2)
        job = _job(self.job_id)
        self.assertEqual(job.progress_current, 2)
        self.assertTrue(job.finished)
        # One error out of two is under the sticky-failure threshold.
        self.assertFalse(job.failed)
        self.assertEqual(job.result["status"], "partial_failure")
        self.assertEqual(job.result["error_count"], 1)
        self.assertIn("bad face", job.result["error"])

    def test_single_photo_failing_stays_below_sticky_failure_floor(self):
        """Even 1-of-1 failing does not set job.failed (absolute floor is 10)."""
        create_test_photo(owner=self.user)
        embed, cluster = self._patches()

        with (
            embed,
            cluster,
            patch.object(
                processing_jobs, "extract_faces", side_effect=RuntimeError("nope")
            ),
        ):
            scan_faces(self.user, self.job_id)
            run_queued()

        job = _job(self.job_id)
        self.assertTrue(job.finished)
        self.assertFalse(job.failed)
        self.assertEqual(job.result["status"], "partial_failure")
        self.assertEqual(job.result["error_count"], 1)

    def test_cancelled_job_stops_before_extraction_and_skips_tail_calls(self):
        create_test_photo(owner=self.user)
        embed, cluster = self._patches()

        with (
            embed as mock_embed,
            cluster as mock_cluster,
            patch.object(processing_jobs, "extract_faces") as extract,
            patch.object(processing_jobs, "is_job_cancelled", return_value=True),
        ):
            scan_faces(self.user, self.job_id)
            run_queued()

        extract.assert_not_called()
        mock_embed.assert_not_called()
        mock_cluster.assert_not_called()
        job = _job(self.job_id)
        self.assertEqual(job.progress_target, 1)
        self.assertFalse(job.finished)

    def test_unexpected_error_fails_job_and_skips_tail_calls(self):
        """#2199: a job that failed before its photo loop clusters nothing."""
        create_test_photo(owner=self.user)
        embed, cluster = self._patches()

        with (
            embed as mock_embed,
            cluster as mock_cluster,
            patch.object(
                processing_jobs.db.connections,
                "close_all",
                side_effect=RuntimeError("boom"),
            ),
            patch.object(processing_jobs, "extract_faces") as extract,
        ):
            scan_faces(self.user, self.job_id)  # must not raise
            run_queued()

        extract.assert_not_called()
        job = _job(self.job_id)
        self.assertTrue(job.failed)
        self.assertTrue(job.finished)
        self.assertEqual(job.result, {"status": "failed", "error": "boom"})
        mock_embed.assert_not_called()
        mock_cluster.assert_not_called()

    def _completed_face_scan_an_hour_ago(self):
        last = LongRunningJob.create_job(
            user=self.user,
            job_type=LongRunningJob.JOB_SCAN_FACES,
            start_now=True,
        )
        last.started_at = timezone.now() - timedelta(hours=1)
        last.save(update_fields=["started_at"])
        last.complete()

    def test_incremental_scan_only_processes_photos_not_scanned_yet(self):
        """#2199: what was scanned decides, not when the photo was added."""
        self._completed_face_scan_an_hour_ago()
        now = timezone.now()
        scanned = create_test_photo(owner=self.user)
        Photo.objects.filter(pk=scanned.pk).update(
            added_on=now - timedelta(hours=2), faces_scanned_at=now
        )
        # Added before the last scan, which failed on it or never got to it.
        missed = create_test_photo(owner=self.user)
        Photo.objects.filter(pk=missed.pk).update(added_on=now - timedelta(hours=2))
        new = create_test_photo(owner=self.user)

        embed, cluster = self._patches()
        seen = []
        with (
            embed,
            cluster,
            patch.object(
                processing_jobs,
                "extract_faces",
                autospec=True,
                side_effect=lambda s: seen.append(s.pk),
            ),
        ):
            scan_faces(self.user, self.job_id, full_scan=False)
            run_queued()

        self.assertCountEqual(seen, [missed.pk, new.pk])

    def test_full_scan_covers_photos_already_scanned(self):
        self._completed_face_scan_an_hour_ago()
        scanned = create_test_photo(owner=self.user)
        Photo.objects.filter(pk=scanned.pk).update(faces_scanned_at=timezone.now())
        create_test_photo(owner=self.user)

        embed, cluster = self._patches()
        with (
            embed,
            cluster,
            patch.object(processing_jobs, "extract_faces") as extract,
        ):
            scan_faces(self.user, self.job_id, full_scan=True)
            run_queued()

        self.assertEqual(extract.call_count, 2)

    def test_scan_stops_when_the_face_service_stays_unreachable(self):
        """#2199: one job error, not a timeout for every photo left."""
        limit = processing_jobs.FACE_SERVICE_UNREACHABLE_LIMIT
        for _ in range(limit + 2):
            create_test_photo(owner=self.user)
        embed, cluster = self._patches()

        with (
            embed as mock_embed,
            cluster as mock_cluster,
            patch.object(
                processing_jobs,
                "extract_faces",
                side_effect=requests.ConnectionError("Connection refused"),
            ) as extract,
        ):
            scan_faces(self.user, self.job_id)
            run_queued()

        self.assertEqual(extract.call_count, limit)
        job = _job(self.job_id)
        self.assertTrue(job.failed)
        self.assertIn("Face service unreachable", job.result["error"])
        mock_embed.assert_not_called()
        mock_cluster.assert_not_called()

    def test_a_reachable_photo_resets_the_unreachable_count(self):
        limit = processing_jobs.FACE_SERVICE_UNREACHABLE_LIMIT
        for _ in range(limit + 1):
            create_test_photo(owner=self.user)
        down = requests.ConnectionError("Connection refused")
        answers = [down] * (limit - 1) + [None, down]
        embed, cluster = self._patches()

        with (
            embed,
            cluster,
            patch.object(
                processing_jobs, "extract_faces", side_effect=answers
            ) as extract,
        ):
            scan_faces(self.user, self.job_id)
            run_queued()

        self.assertEqual(extract.call_count, limit + 1)
        self.assertNotIn("Face service unreachable", _job(self.job_id).result["error"])
