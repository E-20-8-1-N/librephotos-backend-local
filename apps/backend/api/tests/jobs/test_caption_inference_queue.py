"""Caption inference is serialized in the backend, not in a helper container."""

import multiprocessing
import tempfile
from multiprocessing.connection import Connection
from pathlib import Path
from threading import Event
from unittest import skipUnless
from unittest.mock import Mock, patch

from django.test import SimpleTestCase, override_settings

from api.drf.exceptions import ServiceUnavailable
from api.jobs import queue
from api.models.long_running_job import JobCancelledError


def _hold_caption_slot(ready: Connection) -> None:
    with queue.caption_inference_slot(lambda: None):
        ready.send(True)
        Event().wait(30)


class CaptionInferenceSlotTest(SimpleTestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.media_root = Path(directory.name) / "protected_media"
        settings = override_settings(
            MEDIA_ROOT=str(self.media_root), CAPTION_MODEL_TIMEOUT_SEC=1
        )
        settings.enable()
        self.addCleanup(settings.disable)

    def test_slot_creates_its_directory_and_checks_cancellation(self) -> None:
        check = Mock()
        with queue.caption_inference_slot(check):
            check.assert_called_once_with()
            self.assertTrue(self.media_root.is_dir())

    def test_a_second_caller_cannot_run_until_the_first_releases_the_slot(self) -> None:
        with queue.caption_inference_slot(Mock()):
            with (
                patch.object(queue, "time") as clock,
                self.assertRaises(ServiceUnavailable) as raised,
            ):
                clock.monotonic.side_effect = [0, 2]
                with queue.caption_inference_slot(Mock()):
                    self.fail("Two callers acquired the inference slot")
        self.assertEqual("caption_inference_busy", raised.exception.get_codes())
        # The first caller released its lock, so a later caller can proceed.
        with queue.caption_inference_slot(Mock()):
            pass

    def test_a_waiting_job_can_be_cancelled_without_contacting_inference(self) -> None:
        check = Mock(side_effect=JobCancelledError("cancelled"))
        with queue.caption_inference_slot(Mock()):
            with (
                self.assertRaises(JobCancelledError),
                queue.caption_inference_slot(check),
            ):
                self.fail("A cancelled caller acquired the inference slot")
        check.assert_called_once_with()

    def test_exception_in_work_releases_the_slot(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            with queue.caption_inference_slot(Mock()):
                raise RuntimeError("inference failed")
        with queue.caption_inference_slot(Mock()):
            pass

    def test_cancellation_after_acquiring_the_slot_also_releases_it(self) -> None:
        check = Mock(side_effect=JobCancelledError("cancelled"))
        with self.assertRaises(JobCancelledError), queue.caption_inference_slot(check):
            self.fail("A cancelled caller ran inference")
        with queue.caption_inference_slot(Mock()):
            pass

    @skipUnless("fork" in multiprocessing.get_all_start_methods(), "requires fork")
    def test_another_process_is_excluded_and_a_worker_crash_releases_the_slot(
        self,
    ) -> None:
        context = multiprocessing.get_context("fork")
        ready, sender = context.Pipe(duplex=False)
        worker = context.Process(target=_hold_caption_slot, args=(sender,))
        worker.start()
        try:
            self.assertTrue(ready.poll(5), "Worker did not acquire the inference slot")
            self.assertTrue(ready.recv())
            with (
                patch.object(queue, "time") as clock,
                self.assertRaises(ServiceUnavailable),
            ):
                clock.monotonic.side_effect = [0, 2]
                with queue.caption_inference_slot(Mock()):
                    self.fail("Another process already holds the inference slot")
            worker.terminate()
            worker.join(5)
            self.assertFalse(worker.is_alive())
            with queue.caption_inference_slot(Mock()):
                pass
        finally:
            if worker.is_alive():
                worker.kill()
                worker.join(5)
            ready.close()
            sender.close()
