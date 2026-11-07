"""Host memory admission shared by every guest and canonical system build.

Hold one host-wide lock for the complete lifetime, including lazy QEMU RAM
population. Checking MemAvailable and unlocking before spawn would race.
"""

import fcntl
import json
import math
import os
from pathlib import Path
import threading
import time

LOCK = Path("/workspaces/modelos/host-memory.lock")
BUILD_PROFILE = Path("/workspaces/modelos/build-memory.json")
MIB = 1 << 20
MARGIN_MIB = 4096
QEMU_OVERHEAD_MIB = 2048


def host_memory():
    values = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        name, value = line.split(":", 1)
        if name in ("MemTotal", "MemAvailable"):
            fields = value.split()
            if len(fields) != 2 or fields[1] != "kB":
                raise ValueError("Unsupported host memory units")
            values[name] = int(fields[0]) * 1024
    if len(values) != 2:
        raise ValueError("Host must expose MemAvailable and MemTotal")
    return values["MemTotal"], values["MemAvailable"]


class Admission:
    def __init__(self, need_mib, kind):
        if not callable(need_mib) and (type(need_mib) is not int or need_mib <= 0):
            raise ValueError("Invalid host memory reservation")
        self.need, self.kind = need_mib, kind
        self.need_mib = None
        self.file = None
        self.record = {}

    def acquire(self):
        if self.file is not None:
            raise ValueError("Memory admission already held")
        started = time.monotonic_ns()
        try:
            LOCK.parent.mkdir(parents=True, exist_ok=True)
            self.file = LOCK.open("a")
            # This is distinct from temporary outer guest.lock wrappers:
            # those may hold their lock while waiting on the job queue.
            fcntl.flock(self.file, fcntl.LOCK_EX)
            # A waiting build reads the peak left by its predecessor only
            # after that predecessor has finished and released this lock.
            self.need_mib, basis = self.need() if callable(self.need) else (self.need, "explicit")
            if type(self.need_mib) is not int or self.need_mib <= 0:
                raise ValueError("Invalid host memory reservation")
            required = (self.need_mib + MARGIN_MIB) * MIB
            while True:
                total, available = host_memory()
                if required > total:
                    raise ValueError("Memory reservation plus margin exceeds this host")
                if available >= required:
                    break
                time.sleep(1)
            self.record = dict(
                kind=self.kind,
                budget_basis=basis,
                lock=str(LOCK),
                need_mib=self.need_mib,
                margin_mib=MARGIN_MIB,
                available_bytes=available,
                wait_ns=time.monotonic_ns() - started,
                held_through_lifetime=True,
            )
            return self
        except BaseException:
            self.release()
            raise

    def release(self):
        if self.file is not None:
            self.file.close()
            self.file = None

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *args):
        self.release()


def build_need():
    """First measurement is conservative; later builds use measured tree RSS.

    Sum process RSS conservatively counts shared pages more than once. Retain
    the largest measured peak and reserve50% plus1GiB above it, at least4GiB.
    The separate4GiB host margin also remains unavailable to the admitted job.
    """
    if not BUILD_PROFILE.exists():
        return 12288, "bootstrap measurement budget"
    report = json.loads(BUILD_PROFILE.read_text())
    peak = report["peak_tree_rss_bytes"]
    if type(peak) is not int or peak <= 0 or report.get("parallelism") != 4:
        raise ValueError("Invalid measured canonical build memory profile")
    return max(4096, math.ceil(peak * 1.5 / MIB) + 1024), "measured process-tree RSS peak"


def tree_rss(pid):
    """Sample each process once; VmRSS already includes its thread group."""
    pending, seen, total = [pid], set(), 0
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        try:
            for line in Path(f"/proc/{current}/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    total += int(line.split()[1]) * 1024
                    break
            pending.extend(
                map(int, Path(f"/proc/{current}/task/{current}/children").read_text().split())
            )
        except (FileNotFoundError, ProcessLookupError):
            continue
    return total


class BuildPeak:
    def __init__(self):
        self.peak, self.samples = 0, 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()
        self.report = None

    def sample(self):
        while True:
            self.peak = max(self.peak, tree_rss(os.getpid()))
            self.samples += 1
            if self.stop.wait(0.1):
                break

    def finish(self):
        if self.report is not None:
            return self.report
        self.stop.set()
        self.thread.join()
        old = json.loads(BUILD_PROFILE.read_text()) if BUILD_PROFILE.exists() else {}
        self.report = dict(
            peak_tree_rss_bytes=max(self.peak, old.get("peak_tree_rss_bytes", 0)),
            this_build_peak_bytes=self.peak,
            samples=self.samples,
            interval_ms=100,
            parallelism=4,
            boundary="sampled sum of build process-tree RSS; shared pages counted conservatively",
        )
        BUILD_PROFILE.parent.mkdir(parents=True, exist_ok=True)
        temporary = BUILD_PROFILE.with_suffix(".next")
        temporary.write_text(json.dumps(self.report, indent=2) + "\n")
        temporary.replace(BUILD_PROFILE)
        return self.report
