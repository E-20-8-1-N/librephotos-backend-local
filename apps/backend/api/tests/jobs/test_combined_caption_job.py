"""Scan follow-up selects missing outputs, without metadata persistence retries."""

import uuid
from collections.abc import Callable
from unittest.mock import patch

import requests
from constance.test import override_config
from django.test import TestCase, override_settings

from api.directory_watcher.processing_jobs import (
    generate_im2txt_captions,
    generate_im2txt_job,
)
from api.models import LongRunningJob
from api.tests.utils import create_test_job, create_test_photo, create_test_user


class CombinedCaptionJobTest(TestCase):
    def setUp(self) -> None:
        self.user = create_test_user()

    @override_config(CAPTIONING_MODEL="None")
    def test_only_missing_outputs_are_selected_regardless_of_legacy_write_markers(
        self,
    ) -> None:
        caption_missing = create_test_photo(
            owner=self.user,
            captions_json={"im2txt_tag": "cat"},
        )
        tags_missing = create_test_photo(
            owner=self.user,
            captions_json={"im2txt": "A cat"},
        )
        create_test_photo(
            owner=self.user,
            captions_json={
                "im2txt": "A cat",
                "im2txt_tag": "cat",
                "generated_metadata_pending": True,
            },
        )
        create_test_photo(
            owner=self.user,
            captions_json={
                "im2txt": "Done",
                "im2txt_tag": "",
            },
        )
        create_test_photo(owner=create_test_user())
        with patch("api.directory_watcher.processing_jobs.enqueue_task") as enqueue:
            generate_im2txt_captions(self.user, uuid.uuid4())
        self.assertEqual(
            {caption_missing.pk, tags_missing.pk},
            {call.args[1] for call in enqueue.call_args_list},
        )

    def test_a_worker_calls_inference_for_both_outputs_once(self) -> None:
        photo = create_test_photo(owner=self.user)
        job_id = uuid.uuid4()
        with patch("api.directory_watcher.processing_jobs.enqueue_task"):
            generate_im2txt_captions(self.user, job_id)
        with patch(
            "api.classification.caption_generator.generate",
            return_value=("A cat", "cat, sofa"),
        ) as generate:
            generate_im2txt_job(photo.pk, job_id)
        generate.assert_called_once()
        photo.refresh_from_db()
        self.assertEqual("A cat", photo.caption_instance.captions_json["im2txt"])
        self.assertEqual(
            "cat, sofa", photo.caption_instance.captions_json["im2txt_tag"]
        )
        job = LongRunningJob.objects.get(job_id=job_id)
        self.assertTrue(job.finished)
        self.assertEqual(1, job.progress_current)

    def test_a_cancelled_queued_job_does_not_call_inference_or_update_progress(
        self,
    ) -> None:
        photo = create_test_photo(owner=self.user)
        job = create_test_job(
            started_by=self.user,
            job_type=LongRunningJob.JOB_GENERATE_IM2TXT,
            progress_target=1,
        )
        job.cancel()
        with patch("api.classification.caption_generator.generate") as generate:
            generate_im2txt_job(photo.pk, job.job_id)
        generate.assert_not_called()
        job.refresh_from_db()
        self.assertEqual(0, job.progress_current)

    def test_cancellation_during_inference_discards_the_result(self) -> None:
        photo = create_test_photo(owner=self.user)
        job = create_test_job(
            started_by=self.user,
            job_type=LongRunningJob.JOB_GENERATE_IM2TXT,
            progress_target=1,
        )

        def reply(path: str, *, check_cancelled: Callable[[], None]) -> tuple[str, str]:
            job.cancel()
            return "Not saved", "cat"

        with patch("api.classification.caption_generator.generate", side_effect=reply):
            generate_im2txt_job(photo.pk, job.job_id)
        photo.refresh_from_db()
        self.assertIsNone(photo.caption_instance.captions_json)
        job.refresh_from_db()
        self.assertTrue(job.cancelled)
        self.assertEqual(0, job.progress_current)
        self.assertEqual({"status": "cancelled"}, job.result)

    def test_overlapping_jobs_reuse_saved_outputs(self) -> None:
        photo = create_test_photo(owner=self.user)
        jobs = [
            create_test_job(
                started_by=self.user,
                job_type=LongRunningJob.JOB_GENERATE_IM2TXT,
                progress_target=1,
            )
            for _ in range(2)
        ]
        with patch(
            "api.classification.caption_generator.generate",
            return_value=("A cat", "cat"),
        ) as generate:
            for job in jobs:
                generate_im2txt_job(photo.pk, job.job_id)
        generate.assert_called_once()
        for job in jobs:
            job.refresh_from_db()
            self.assertTrue(job.finished)
            self.assertEqual(1, job.progress_current)

    def test_failed_inference_is_counted_and_the_next_scan_can_retry_the_photo(
        self,
    ) -> None:
        photo = create_test_photo(owner=self.user)
        job = create_test_job(
            started_by=self.user,
            job_type=LongRunningJob.JOB_GENERATE_IM2TXT,
            progress_target=1,
        )
        with patch(
            "api.classification.caption_generator.generate",
            side_effect=requests.Timeout,
        ):
            generate_im2txt_job(photo.pk, job.job_id)
        job.refresh_from_db()
        self.assertTrue(job.finished)
        self.assertEqual(1, job.progress_current)
        self.assertEqual(1, job.result["error_count"])
        with patch("api.directory_watcher.processing_jobs.enqueue_task") as enqueue:
            generate_im2txt_captions(self.user, uuid.uuid4())
        enqueue.assert_called_once()
        self.assertEqual(photo.pk, enqueue.call_args.args[1])

    @override_settings(FEATURE_IMAGE_CAPTIONING=False)
    def test_scene_classification_alone_still_queues_the_combined_worker(self) -> None:
        photo = create_test_photo(owner=self.user)
        with patch("api.directory_watcher.processing_jobs.enqueue_task") as enqueue:
            generate_im2txt_captions(self.user, uuid.uuid4())
        enqueue.assert_called_once()
        self.assertEqual(photo.pk, enqueue.call_args.args[1])

    @override_settings(
        FEATURE_IMAGE_CAPTIONING=False, FEATURE_SCENE_CLASSIFICATION=False
    )
    def test_both_features_off_completes_without_queuing_inference(self) -> None:
        create_test_photo(owner=self.user)
        job_id = uuid.uuid4()
        with patch("api.directory_watcher.processing_jobs.enqueue_task") as enqueue:
            generate_im2txt_captions(self.user, job_id)
        enqueue.assert_not_called()
        self.assertTrue(LongRunningJob.objects.get(job_id=job_id).finished)
