from datetime import timedelta
from io import StringIO
from multiprocessing.context import SpawnProcess
from unittest.mock import Mock, patch

from django.core.management import call_command
from django.test import TestCase
from django.utils import timezone

from api.jobs import store
from api.jobs.pool import Pool, PoolSettings
from api.jobs.queue import Task, enqueue_pieces, enqueue_task
from api.jobs.worker import EXIT_IDLE, Worker
from api.jobs.worker_settings import WorkerSettings
from api.models import QueuedTask
from api.models.task_queue import DEFAULT_QUEUE, QUEUED, RUNNING, SCAN_QUEUE, WAITING
from api.tests.utils import create_test_job, create_test_user


def scan_task() -> None:
    return None


class Never:
    def is_set(self) -> bool:
        return False


class ScanQueueTest(TestCase):
    def test_startup_routes_checks_saved_before_the_scan_queue_existed(self):
        task = QueuedTask.objects.create(
            func="api.directory_watcher.library_check.check_library"
        )
        pool = Pool(PoolSettings(workers=1, scan_worker=True))

        with (
            patch.object(pool, "tick", side_effect=pool.stopping.set),
            patch.object(pool, "shutdown"),
        ):
            pool.run()

        task.refresh_from_db()
        self.assertEqual(SCAN_QUEUE, task.queue)

    def test_startup_preserves_dependencies_and_does_not_move_running_work(self):
        before = QueuedTask.objects.create(func="api.runtime.ml_models.download_models")
        waiting = QueuedTask.objects.create(
            func="api.directory_watcher.scan_jobs.scan_photos",
            status=WAITING,
            after=before,
        )
        running = QueuedTask.objects.create(
            func="api.directory_watcher.file_handlers.handle_file_group",
            status=RUNNING,
        )

        store.route_waiting_tasks()

        waiting.refresh_from_db()
        running.refresh_from_db()
        self.assertEqual(
            (SCAN_QUEUE, WAITING, before.pk),
            (waiting.queue, waiting.status, waiting.after_id),
        )
        self.assertEqual((DEFAULT_QUEUE, RUNNING), (running.queue, running.status))

    def test_a_lost_scan_from_an_older_process_uses_the_current_route(self):
        task = QueuedTask.objects.create(
            func="api.directory_watcher.file_handlers.handle_file_group"
        )
        store.claim("old-worker", (DEFAULT_QUEUE,))

        store.requeue_worker("old-worker", "the worker went away")

        task.refresh_from_db()
        self.assertEqual((SCAN_QUEUE, QUEUED), (task.queue, task.status))

    def test_startup_keeps_an_explicit_queue(self):
        task = QueuedTask.objects.create(
            func="api.directory_watcher.scan_jobs.scan_photos", queue="custom"
        )

        store.route_waiting_tasks()

        task.refresh_from_db()
        self.assertEqual("custom", task.queue)

    def test_every_stage_of_local_ingestion_uses_the_scan_queue(self):
        for func in (
            "api.directory_watcher.library_check.check_library",
            "api.directory_watcher.scan_jobs.scan_photos",
            "api.directory_watcher.file_handlers.handle_file_group",
            "api.directory_watcher.file_handlers.handle_new_image",
        ):
            with self.subTest(func=func):
                task = store.add(func)
                self.assertEqual(SCAN_QUEUE, task.queue)

    def test_fanned_out_file_groups_and_sidecars_use_the_scan_queue_too(self):
        from api.directory_watcher.file_handlers import (
            handle_file_group,
            handle_new_image,
        )

        job = create_test_job(create_test_user())

        enqueue_pieces(
            job.job_id,
            [Task(handle_file_group), Task(handle_new_image)],
        )

        self.assertEqual(
            [SCAN_QUEUE, SCAN_QUEUE],
            list(QueuedTask.objects.values_list("queue", flat=True)),
        )

    def test_other_jobs_stay_in_the_background_queue(self):
        enqueue_task(scan_task)

        self.assertEqual(DEFAULT_QUEUE, QueuedTask.objects.get().queue)


class ScanWorkerTest(TestCase):
    def setUp(self):
        self.pool = Pool(
            PoolSettings(
                workers=2,
                worker=WorkerSettings(idle_exit_seconds=30),
                on_demand=True,
                scan_worker=True,
            )
        )
        self.process = Mock(spec=SpawnProcess, pid=1234)
        self.pool.process_class = Mock(return_value=self.process)

    def queue_scan(self, **placement):
        return store.add(
            scan_task, placement=store.Placement(queue=SCAN_QUEUE, **placement)
        )

    def test_a_scan_gets_one_worker_even_when_every_background_worker_is_busy(self):
        self.pool.processes = {0: Mock(), 1: Mock()}
        self.queue_scan()

        self.pool.start_missing()
        self.pool.start_missing()

        self.pool.process_class.assert_called_once()
        slot, _, limits, worker = self.pool.process_class.call_args.kwargs["args"]
        self.assertEqual(2, slot)
        self.assertEqual([3, 1], list(limits))
        self.assertEqual((SCAN_QUEUE,), worker.queues)
        self.assertEqual(0, worker.keep_warm)
        self.assertEqual(30, worker.idle_exit_seconds)
        self.assertEqual({0, 1, 2}, set(self.pool.processes))
        self.assertEqual((), self.pool.settings.worker.queues)

    def test_background_work_alone_does_not_start_the_reserved_worker(self):
        enqueue_task(scan_task)

        self.pool.start_scan_worker()

        self.pool.process_class.assert_not_called()

    def test_a_delayed_check_does_not_start_a_worker_before_it_is_due(self):
        self.queue_scan(run_after=timezone.now() + timedelta(seconds=30))

        self.pool.start_scan_worker()

        self.pool.process_class.assert_not_called()

    def test_the_reserved_worker_does_not_use_up_a_background_slot(self):
        self.pool.processes[2] = self.process
        for _ in range(2):
            enqueue_task(scan_task)

        self.pool.start_missing()

        self.assertEqual(
            [0, 1],
            [call.kwargs["args"][0] for call in self.pool.process_class.call_args_list],
        )

    def test_a_running_scan_does_not_keep_background_workers_warm(self):
        self.queue_scan()
        store.claim(f"{self.pool.host}:2:1234", (SCAN_QUEUE,))
        self.pool.processes[2] = self.process

        self.assertEqual(0, self.pool.wanted())

        enqueue_task(scan_task)

        self.assertEqual(1, self.pool.wanted())

    def test_shrinking_the_background_width_does_not_park_the_scan_worker(self):
        self.pool.settings.sizer = lambda: (1, 1)
        self.pool.resize()
        self.queue_scan()
        self.pool.start_scan_worker()
        slot, stop, limits, settings = self.pool.process_class.call_args.kwargs["args"]

        worker = Worker(slot, stop, limits, settings)

        self.assertTrue(worker.run_one())
        self.assertFalse(QueuedTask.objects.exists())

    def test_the_scan_worker_never_takes_a_background_job(self):
        self.queue_scan()
        enqueue_task(scan_task)
        self.pool.start_scan_worker()
        slot, stop, limits, settings = self.pool.process_class.call_args.kwargs["args"]
        worker = Worker(slot, stop, limits, settings)

        self.assertTrue(worker.run_one())
        self.assertFalse(worker.run_one())
        self.assertEqual(DEFAULT_QUEUE, QueuedTask.objects.get().queue)

    def test_an_idle_scan_worker_is_not_restarted_without_work(self):
        self.pool.processes[2] = self.process
        self.process.exitcode = EXIT_IDLE

        self.pool.replace(2, self.process)
        self.pool.start_missing()

        self.pool.process_class.assert_not_called()

    def test_the_scan_worker_observes_the_same_idle_timeout(self):
        settings = WorkerSettings(
            queues=(SCAN_QUEUE,), idle_exit_seconds=30, keep_warm=0
        )
        worker = Worker(2, Never(), [3, 1], settings)
        worker.idle_since -= 31

        self.assertTrue(worker.idle_too_long())

    def test_a_crashed_scan_workers_task_is_requeued_normally(self):
        task = self.queue_scan()
        held = store.claim(f"{self.pool.host}:2:1234", (SCAN_QUEUE,))
        self.pool.processes[2] = self.process
        self.process.exitcode = 1

        self.pool.replace(2, self.process)

        task.refresh_from_db()
        self.assertEqual((QUEUED, SCAN_QUEUE), (task.status, task.queue))
        self.assertEqual(held.attempts, task.attempts)
        self.assertIn(2, self.pool.restart_at)

    def test_run_workers_enables_the_reserved_scan_worker(self):
        with patch("api.management.commands.run_workers.Pool") as pool:
            call_command("run_workers", workers=1, stdout=StringIO())

        self.assertTrue(pool.call_args.args[0].scan_worker)
