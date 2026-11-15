"""Partition one synchronized wall-clock interval without dropping any time.

GPU synchronization belongs to the outgoing category: work already submitted
must finish before a diagnostic/save region can begin. No per-step CUDA event
is used as a substitute for complete optimization time.
"""
from contextlib import contextmanager
import math
import time


class RuntimeClock:
    CATEGORIES = ("gs", "diagnostics", "intermediate_save", "final_save")

    def __init__(self, synchronize, now=time.perf_counter):
        self.synchronize, self.now = synchronize, now
        self.totals = dict.fromkeys(self.CATEGORIES, 0.0)
        self.category = None
        self.started = self.last = self.finished = None

    def _time(self):
        value = float(self.now())
        if not math.isfinite(value) or (self.last is not None and value < self.last):
            raise RuntimeError("Nonfinite or backwards monotonic clock")
        return value

    def start(self):
        if self.started is not None:
            raise RuntimeError("Clock already started")
        self.synchronize()
        self.started = self.last = self._time()
        self.category = "gs"

    def switch(self, category):
        if category not in self.CATEGORIES:
            raise ValueError("Unknown timing category")
        if self.category is None or self.finished is not None:
            raise RuntimeError("Clock is not running")
        previous = self.category
        if previous == category:
            return previous
        self.synchronize()
        stamp = self._time()
        self.totals[previous] += stamp - self.last
        self.last, self.category = stamp, category
        return previous

    @contextmanager
    def region(self, category):
        previous = self.switch(category)
        try:
            yield
        finally:
            if self.finished is None:
                self.switch(previous)

    def snapshot(self):
        if self.started is None:
            raise RuntimeError("Clock has not started")
        stamp = self.finished if self.finished is not None else self._time()
        totals = dict(self.totals)
        if self.finished is None:
            totals[self.category] += stamp - self.last
        wall = stamp - self.started
        error = wall - sum(totals.values())
        if abs(error) > max(1e-8, wall * 1e-10):
            raise RuntimeError("Runtime accounting did not close")
        return {"gs_seconds": totals["gs"], "final_save_seconds": totals["final_save"],
                "intermediate_save_seconds": totals["intermediate_save"],
                "excluded_diagnostics_seconds": totals["diagnostics"],
                "loop_wall_seconds": wall, "accounting_error_seconds": error}

    def stop(self):
        if self.category is None or self.finished is not None:
            raise RuntimeError("Clock is not running")
        self.synchronize()
        stamp = self._time()
        self.totals[self.category] += stamp - self.last
        self.last = self.finished = stamp
        self.category = None
        return self.snapshot()
