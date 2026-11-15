"""Wall-time accounting, including queued work and exceptions, without CUDA."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from p1_budget15_clock import RuntimeClock


class FakeTime:
    def __init__(self):
        self.value = 0.0
        self.queued = 0.0
        self.syncs = 0
    def now(self):
        return self.value
    def sync(self):
        self.syncs += 1
        self.value += self.queued
        self.queued = 0.0


class ClockTests(unittest.TestCase):
    def test_accounts_queued_optimizer_and_densification_outside_report(self):
        fake = FakeTime()
        clock = RuntimeClock(fake.sync, fake.now)
        clock.start()
        fake.value += 2
        fake.queued = 3  # Forward/backward still executing when report starts.
        with clock.region("diagnostics"):
            fake.value += 4
            fake.queued = 1  # Validation must be finished before core resumes.
        fake.value += 6  # CPU/GPU optimizer+density work after report returns.
        fake.queued = 2
        with clock.region("intermediate_save"):
            fake.value += 4
        with clock.region("final_save"):
            fake.value += 7
        fake.value += 1
        result = clock.stop()
        self.assertEqual(result["gs_seconds"], 14)
        self.assertEqual(result["excluded_diagnostics_seconds"], 5)
        self.assertEqual(result["final_save_seconds"], 7)
        self.assertEqual(result["intermediate_save_seconds"], 4)
        self.assertEqual(result["loop_wall_seconds"], 30)
        self.assertEqual(result["accounting_error_seconds"], 0)

    def test_nested_diagnostics_does_not_double_count_or_synchronize(self):
        fake = FakeTime()
        clock = RuntimeClock(fake.sync, fake.now)
        clock.start()
        with clock.region("diagnostics"):
            syncs = fake.syncs
            with clock.region("diagnostics"):
                fake.value += 3
            self.assertEqual(syncs, fake.syncs)
            fake.value += 2
        self.assertEqual(clock.stop()["excluded_diagnostics_seconds"], 5)

    def test_exception_restores_core_and_failed_run_still_has_closed_accounting(self):
        fake = FakeTime()
        clock = RuntimeClock(fake.sync, fake.now)
        clock.start()
        with self.assertRaisesRegex(ValueError, "fixture"):
            with clock.region("diagnostics"):
                fake.value += 5
                raise ValueError("fixture")
        self.assertEqual(clock.category, "gs")
        fake.value += 2
        self.assertEqual(clock.stop()["gs_seconds"], 2)

    def test_clock_rejects_invalid_transitions_and_invalid_time(self):
        fake = FakeTime()
        clock = RuntimeClock(fake.sync, fake.now)
        with self.assertRaises(RuntimeError):
            clock.switch("gs")
        clock.start()
        with self.assertRaises(RuntimeError):
            clock.start()
        with self.assertRaises(ValueError):
            clock.switch("unknown")
        fake.value = -1
        with self.assertRaises(RuntimeError):
            clock.stop()
        fake.value = float("nan")
        with self.assertRaises(RuntimeError):
            clock.snapshot()


if __name__ == "__main__":
    unittest.main()
