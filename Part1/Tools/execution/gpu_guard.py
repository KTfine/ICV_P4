#!/usr/bin/env python3
"""Run one foreground job only after a shared-server GPU passes idle checks.

Linux only for launching: flock is cooperative, not a cluster scheduler. Other
users who do not use the same lock can still race this guard. Never use this
wrapper to launch a daemon or a detached job.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import io
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from typing import Callable

try:
    import fcntl
except ImportError:  # Allows parsing/unit testing on the Windows client.
    fcntl = None


DEFAULT_LOCK_DIR = Path(os.environ.get("P4_GPU_LOCK_DIR", "/tmp/p4-gpu-locks"))
UUID_RE = re.compile(r"GPU-[0-9a-fA-F-]+\Z")
MAX_IDLE_MEMORY_MIB = 64
MIN_SAMPLES = 3
MIN_INTERVAL_SECONDS = 2.0


class GuardError(RuntimeError):
    pass


@dataclass(frozen=True)
class GPU:
    index: int
    uuid: str
    name: str
    memory_mib: int
    utilization: int


@dataclass(frozen=True)
class Snapshot:
    gpus: tuple[GPU, ...]
    process_uuids: frozenset[str]

    def get(self, uuid: str) -> GPU:
        for gpu in self.gpus:
            if gpu.uuid == uuid:
                return gpu
        raise GuardError(f"GPU {uuid} disappeared from nvidia-smi output")

    def idle(self, gpu: GPU) -> bool:
        return (
            gpu.memory_mib <= MAX_IDLE_MEMORY_MIB
            and gpu.utilization == 0
            and gpu.uuid not in self.process_uuids
        )


def csv_rows(value: str) -> list[list[str]]:
    try:
        return [
            [field.strip() for field in row]
            for row in csv.reader(io.StringIO(value), strict=True)
            if row and any(field.strip() for field in row)
        ]
    except csv.Error as exc:
        raise GuardError(f"Malformed nvidia-smi CSV: {exc}") from exc


def parse_snapshot(gpu_output: str, process_output: str) -> Snapshot:
    gpus = []
    indexes: set[int] = set()
    uuids: set[str] = set()
    for row in csv_rows(gpu_output):
        if len(row) != 5:
            raise GuardError(f"Expected 5 GPU fields, got {len(row)}")
        try:
            index, memory, utilization = int(row[0]), int(row[3]), int(row[4])
        except ValueError as exc:
            raise GuardError("GPU readings contain invalid/unsupported numeric values") from exc
        uuid, name = row[1], row[2]
        if index < 0 or memory < 0 or not 0 <= utilization <= 100:
            raise GuardError("GPU readings are outside the supported range")
        if not UUID_RE.fullmatch(uuid) or not name:
            raise GuardError("GPU identity is missing or malformed")
        if index in indexes or uuid in uuids:
            raise GuardError("Duplicate GPU index or UUID")
        indexes.add(index)
        uuids.add(uuid)
        gpus.append(GPU(index, uuid, name, memory, utilization))
    if not gpus:
        raise GuardError("nvidia-smi returned no GPUs")
    process_uuids: set[str] = set()
    for row in csv_rows(process_output):
        if len(row) != 2 or row[0] not in uuids:
            raise GuardError("Compute-process output has an unknown GPU or malformed row")
        try:
            if int(row[1]) <= 0:
                raise ValueError("nonpositive PID")
        except ValueError as exc:
            raise GuardError("Compute-process output contains an invalid PID") from exc
        process_uuids.add(row[0])
    return Snapshot(tuple(sorted(gpus, key=lambda gpu: gpu.index)), frozenset(process_uuids))


def smi_query(query: str) -> str:
    try:
        result = subprocess.run(
            ["nvidia-smi", query, "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15, check=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise GuardError(f"nvidia-smi query failed: {exc}") from exc
    # Warnings may mean visibility/permissions are incomplete; do not guess.
    if result.stderr.strip():
        raise GuardError(f"nvidia-smi reported a warning/error: {result.stderr.strip()}")
    return result.stdout


def query_snapshot() -> Snapshot:
    gpu_output = smi_query("--query-gpu=index,uuid,name,memory.used,utilization.gpu")
    process_output = smi_query("--query-compute-apps=gpu_uuid,pid")
    return parse_snapshot(gpu_output, process_output)


def log_event(event: str, log_path: Path | None = None, **details: object) -> None:
    record = {"time_utc": datetime.now(timezone.utc).isoformat(), "event": event, **details}
    text = json.dumps(record, ensure_ascii=False, sort_keys=True)
    print(text, flush=True)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(text + "\n")


@contextmanager
def gpu_lock(lock_dir: Path, uuid: str):
    if fcntl is None:
        raise GuardError("GPU reservations require Linux flock; run this script on the server")
    if not UUID_RE.fullmatch(uuid):
        raise GuardError("Invalid GPU UUID for lock name")
    lock_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(lock_dir / f"{uuid}.lock", flags, 0o600)
    locked = False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except BlockingIOError:
            pass
        yield locked
    finally:
        if locked:
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
    # Do not unlink lock files: removing them can create two independent locks.


def verify_idle(
    uuid: str,
    samples: int,
    interval: float,
    query: Callable[[], Snapshot] = query_snapshot,
    sleep: Callable[[float], None] = time.sleep,
    log_path: Path | None = None,
) -> bool:
    for sample in range(samples):
        snapshot = query()
        gpu = snapshot.get(uuid)
        idle = snapshot.idle(gpu)
        log_event("idle_sample", log_path, sample=sample + 1, idle=idle,
                  compute_process=gpu.uuid in snapshot.process_uuids, gpu=asdict(gpu))
        if not idle:
            return False
        if sample + 1 < samples:
            sleep(interval)
    return True


def run_child(command: list[str], uuid: str, log_path: Path | None = None) -> int:
    if os.name != "posix":
        raise GuardError("GPU jobs must run on the Linux server")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = uuid
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    child: subprocess.Popen | None = None
    received: list[tuple[int, float]] = []

    def forward(signum: int, _frame) -> None:
        if not received:
            received.append((signum, time.monotonic()))
        if child is not None:
            try:
                os.killpg(child.pid, signum)
            except ProcessLookupError:
                pass

    old_handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    for sig in old_handlers:
        signal.signal(sig, forward)
    try:
        log_event("launch", log_path, gpu_uuid=uuid, command=command,
                  inherited_cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
        if received:
            return 128 + received[0][0]
        child = subprocess.Popen(command, env=env, start_new_session=True)
        # Cover a signal received during Popen before `child` was assigned.
        if received:
            forward(received[0][0], None)
        while True:
            try:
                code = child.wait(timeout=0.25)
                break
            except subprocess.TimeoutExpired:
                if received and time.monotonic() - received[0][1] >= 10:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
        if received:
            # The group leader may exit before its descendants. Clean only our
            # own child process group while the reservation is still held.
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            code = 128 + received[0][0]
        elif code < 0:
            code = 128 - code
        log_event("exit", log_path, gpu_uuid=uuid, returncode=code)
        return code
    finally:
        if child is not None and child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
        for sig, old_handler in old_handlers.items():
            signal.signal(sig, old_handler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check availability without running a job")
    parser.add_argument("--gpu", default="auto", help="auto or physical nvidia-smi index")
    parser.add_argument("--wait", action="store_true", help="Wait for an idle device, including utilization readings that lag the previous completed stage")
    parser.add_argument("--samples", type=int, default=MIN_SAMPLES)
    parser.add_argument("--interval", type=float, default=MIN_INTERVAL_SECONDS)
    parser.add_argument("--lock-dir", type=Path, default=DEFAULT_LOCK_DIR)
    parser.add_argument("--log", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.samples < MIN_SAMPLES:
        parser.error(f"--samples must be at least {MIN_SAMPLES}")
    if not math.isfinite(args.interval) or args.interval < MIN_INTERVAL_SECONDS:
        parser.error(f"--interval must be at least {MIN_INTERVAL_SECONDS} seconds")
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if args.check and command:
        parser.error("--check does not accept a command")
    if not args.check and not command:
        parser.error("supply --check or -- COMMAND [ARGS...]")
    if args.gpu != "auto" and (not args.gpu.isdigit()):
        parser.error("--gpu must be auto or a nonnegative physical GPU index")
    try:
        while True:
            initial = query_snapshot()
            log_event("inventory", args.log, gpus=[{**asdict(gpu), "idle": initial.idle(gpu)}
                                                  for gpu in initial.gpus])
            candidates = [gpu for gpu in initial.gpus
                          if args.gpu == "auto" or gpu.index == int(args.gpu)]
            if not candidates:
                raise GuardError(f"Requested GPU index {args.gpu} was not found")
            for gpu in candidates:
                if not initial.idle(gpu):
                    continue
                with gpu_lock(args.lock_dir, gpu.uuid) as acquired:
                    if not acquired:
                        log_event("reserved_elsewhere", args.log, gpu_uuid=gpu.uuid)
                        continue
                    if not verify_idle(gpu.uuid, args.samples, args.interval, log_path=args.log):
                        continue
                    if args.check:
                        log_event("available", args.log, gpu=asdict(gpu),
                                  note="Check only; reservation is released on exit")
                        return 0
                    return run_child(command, gpu.uuid, args.log)
            log_event("no_idle_gpu", args.log)
            if not args.wait:
                return 3
            time.sleep(5)
    except (GuardError, OSError) as exc:
        print(f"GPU guard refused to launch: {exc}", file=sys.stderr, flush=True)
        return 2
    except KeyboardInterrupt:
        print("GPU guard interrupted before launch", file=sys.stderr, flush=True)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
