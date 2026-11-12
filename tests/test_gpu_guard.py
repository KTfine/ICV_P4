"""Safety behavior tests; no CUDA or nvidia-smi required."""
import contextlib
import importlib.util
import io
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "gpu_guard.py"
spec = importlib.util.spec_from_file_location("gpu_guard", SCRIPT)
guard = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = guard
spec.loader.exec_module(guard)

UUID = "GPU-a2fff608-c42e-56d0-b94c-5bc755107a2e"
ROW = f"0, {UUID}, NVIDIA RTX A6000, 3, 0\n"


class SafetyTests(unittest.TestCase):
    def setUp(self):
        self.log_patch = mock.patch.object(guard, "log_event")
        self.log_patch.start()
        self.addCleanup(self.log_patch.stop)

    def test_idle_requires_low_memory_zero_utilization_no_process(self):
        for memory, utilization, processes, idle in [
            (3, 0, "", True), (64, 0, "", True),
            (65, 0, "", False), (3, 1, "", False),
            (3, 0, f"{UUID}, 120\n", False),
        ]:
            with self.subTest(memory=memory, utilization=utilization, processes=processes):
                result = guard.parse_snapshot(f"0,{UUID},A6000,{memory},{utilization}\n", processes)
                self.assertEqual(result.idle(result.gpus[0]), idle)

    def test_malformed_or_incomplete_queries_fail_closed(self):
        for gpu, process in [
            ("", ""), (ROW.replace("3, 0", "[N/A], 0"), ""),
            (ROW.replace("3, 0", "3, -1"), ""), (ROW + ROW, ""),
            (ROW, "GPU-1111, 123"), (ROW, f"{UUID}, [N/A]"),
            (ROW, "No running processes found"), ("0, bad-uuid, GPU, 0, 0", ""),
        ]:
            with self.subTest(gpu=gpu, process=process):
                with self.assertRaises(guard.GuardError):
                    guard.parse_snapshot(gpu, process)

    def test_query_failure_does_not_launch(self):
        with mock.patch.object(guard, "query_snapshot", side_effect=guard.GuardError("failed")), \
             mock.patch.object(guard, "run_child") as launch, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(guard.main(["--", "python", "experiment.py"]), 2)
            launch.assert_not_called()

    def test_nvidia_smi_failure_and_warnings_raise(self):
        failures = [OSError("missing"), subprocess.TimeoutExpired("nvidia-smi", 15),
                    subprocess.CalledProcessError(1, "nvidia-smi")]
        for error in failures:
            with mock.patch.object(guard.subprocess, "run", side_effect=error):
                with self.assertRaises(guard.GuardError):
                    guard.smi_query("query")
        with mock.patch.object(guard.subprocess, "run", return_value=mock.Mock(stdout=ROW, stderr="warning")):
            with self.assertRaises(guard.GuardError):
                guard.smi_query("query")

    def test_three_samples_have_two_waits(self):
        snapshot = guard.parse_snapshot(ROW, "")
        query = mock.Mock(return_value=snapshot)
        sleep = mock.Mock()
        self.assertTrue(guard.verify_idle(UUID, 3, 2, query=query, sleep=sleep))
        self.assertEqual(query.call_count, 3)
        self.assertEqual(sleep.call_args_list, [mock.call(2), mock.call(2)])

    def test_late_process_blocks_launch(self):
        idle = guard.parse_snapshot(ROW, "")
        busy = guard.parse_snapshot(ROW, f"{UUID}, 125")
        query = mock.Mock(side_effect=[idle, idle, busy])
        self.assertFalse(guard.verify_idle(UUID, 3, 2, query=query, sleep=mock.Mock()))

    def test_sample_query_error_is_not_treated_as_idle(self):
        idle = guard.parse_snapshot(ROW, "")
        with self.assertRaises(guard.GuardError):
            guard.verify_idle(UUID, 3, 2,
                              query=mock.Mock(side_effect=[idle, guard.GuardError("failed")]),
                              sleep=mock.Mock())

    def test_lock_is_held_through_launch_and_released(self):
        held = []

        @contextlib.contextmanager
        def lock(*_):
            held.append(True)
            try:
                yield True
            finally:
                held.pop()

        def launch(command, uuid, log):
            self.assertEqual(held, [True])
            self.assertEqual(uuid, UUID)
            self.assertEqual(command, ["python", "experiment.py"])
            return 17

        with mock.patch.object(guard, "query_snapshot", return_value=guard.parse_snapshot(ROW, "")), \
             mock.patch.object(guard, "gpu_lock", lock), \
             mock.patch.object(guard, "verify_idle", side_effect=lambda *a, **k: bool(held)), \
             mock.patch.object(guard, "run_child", side_effect=launch):
            self.assertEqual(guard.main(["--", "python", "experiment.py"]), 17)
        self.assertEqual(held, [])

    def test_occupied_reservation_does_not_launch(self):
        @contextlib.contextmanager
        def lock(*_):
            yield False
        with mock.patch.object(guard, "query_snapshot", return_value=guard.parse_snapshot(ROW, "")), \
             mock.patch.object(guard, "gpu_lock", lock), \
             mock.patch.object(guard, "run_child") as launch, \
             mock.patch.object(guard, "verify_idle") as verify:
            self.assertEqual(guard.main(["--", "python", "experiment.py"]), 3)
            launch.assert_not_called()
            verify.assert_not_called()

    def test_check_never_launches(self):
        @contextlib.contextmanager
        def lock(*_):
            yield True
        with mock.patch.object(guard, "query_snapshot", return_value=guard.parse_snapshot(ROW, "")), \
             mock.patch.object(guard, "gpu_lock", lock), \
             mock.patch.object(guard, "verify_idle", return_value=True), \
             mock.patch.object(guard, "run_child") as launch:
            self.assertEqual(guard.main(["--check"]), 0)
            launch.assert_not_called()

    def test_child_gets_selected_uuid_instead_of_inherited_selection(self):
        child = mock.Mock(pid=4321)
        child.wait.return_value = 0
        child.poll.return_value = 0
        handlers = {}
        with mock.patch.object(guard.os, "name", "posix"), \
             mock.patch.dict(guard.os.environ, {"CUDA_VISIBLE_DEVICES": "7", "EXAMPLE": "preserved"}), \
             mock.patch.object(guard.subprocess, "Popen", return_value=child) as popen, \
             mock.patch.object(guard.signal, "signal", side_effect=lambda sig, handler: handlers.update({sig: handler})):
            self.assertEqual(guard.run_child(["python", "job.py"], UUID), 0)
        self.assertEqual(popen.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], UUID)
        self.assertEqual(popen.call_args.kwargs["env"]["EXAMPLE"], "preserved")
        self.assertTrue(popen.call_args.kwargs["start_new_session"])

    def test_sigterm_cleans_up_only_child_process_group(self):
        child = mock.Mock(pid=4321)
        child.poll.return_value = 0
        handlers = {}
        waits = []

        def wait(**_):
            waits.append(True)
            if len(waits) == 1:
                handlers[guard.signal.SIGTERM](guard.signal.SIGTERM, None)
                raise subprocess.TimeoutExpired("job", 0.25)
            return -15

        child.wait.side_effect = wait
        with mock.patch.object(guard.os, "name", "posix"), \
             mock.patch.object(guard.os, "killpg", create=True) as killpg, \
             mock.patch.object(guard.subprocess, "Popen", return_value=child), \
             mock.patch.object(guard.time, "monotonic", side_effect=[0, 11]), \
             mock.patch.object(guard.signal, "SIGKILL", 9, create=True), \
             mock.patch.object(guard.signal, "signal", side_effect=lambda sig, handler: handlers.update({sig: handler})):
            self.assertEqual(guard.run_child(["python", "job.py"], UUID), 143)
            self.assertEqual(killpg.call_args_list[0], mock.call(4321, guard.signal.SIGTERM))
            self.assertTrue(all(call.args[0] == 4321 for call in killpg.call_args_list))
            self.assertIn(mock.call(4321, 9), killpg.call_args_list)

    def test_cannot_weaken_check_window(self):
        for argv in [["--check", "--samples", "1"], ["--check", "--interval", "0"],
                     ["--check", "--interval", "nan"], ["--check", "--", "python"]]:
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                guard.main(argv)
            self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
