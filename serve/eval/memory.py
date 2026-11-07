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



def payload_memory_mib(command):
    """QEMU retains generic-loader ROM bytes in addition to guest RAM.

    This is a stat-only bound on the pinned payload, not a read of model data.
    Count each loader independently, including repeated use of one file.
    """
    total = 0
    for option, value in zip(command, command[1:]):
        if option == "-device" and value.startswith("loader,"):
            fields = dict(part.split("=", 1) for part in value.split(",")[1:] if "=" in part)
            if fields.get("file"):
                total += Path(fields["file"]).stat().st_size
    return (total + MIB - 1) // MIB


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


def worker_limit():
    """Bound host-side allocations, including preparation before any guest.

    Keep the hard limit so the shared launcher can explicitly exempt QEMU's
    large virtual PCI aperture. The supervisor still counts all QEMU RSS.
    """
    import resource

    group = os.environ.get("MODELOS_JOB_CGROUP")
    if group:
        (Path(group) / "cgroup.procs").write_text("0")
    maximum = int(os.environ["MODELOS_JOB_HOST_LIMIT"])
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    resource.setrlimit(resource.RLIMIT_AS, (maximum, hard))


def job_cgroup(budget):
    """Use a delegated child; never relocate the agent or other lanes."""
    group = None
    try:
        relative = next(
            line[3:]
            for line in Path("/proc/self/cgroup").read_text().splitlines()
            if line.startswith("0::")
        )
        parent = Path("/sys/fs/cgroup") / relative.lstrip("/")
        if "memory" not in (parent / "cgroup.subtree_control").read_text().split():
            # With resident container processes this correctly fails EBUSY.
            # Enabling it would require moving foreign processes, so fall back.
            (parent / "cgroup.subtree_control").write_text("+memory")
        group = parent / ("modelos-job-" + str(os.getpid()))
        group.mkdir()
        (group / "memory.max").write_text(str(budget))
        (group / "memory.oom.group").write_text("1")
        return group, dict(mode="cgroup-v2", path=str(group), memory_max=budget)
    except (OSError, StopIteration) as error:
        if group is not None and group.exists():
            group.rmdir()
        return None, dict(mode="rss-watchdog", cgroup_error=repr(error), kernel_memory_limit=False)


def process_rows(root):
    """One row per process, not per thread; include reparented job children."""
    rows = {}
    for path in Path("/proc").iterdir():
        if not path.name.isdigit():
            continue
        try:
            stat = (path / "stat").read_text().rsplit(")", 1)[1].split()
            values = {}
            for line in (path / "status").read_text().splitlines():
                name, value = line.split(":", 1)
                if name in ("VmRSS", "RssAnon", "VmSize"):
                    values[name] = int(value.split()[0]) * 1024
            name = (path / "comm").read_text().strip()
            rows[int(path.name)] = dict(
                pid=int(path.name),
                parent=int(stat[1]),
                start=stat[19],
                name=name,
                rss=values.get("VmRSS", 0),
                anonymous=values.get("RssAnon", 0),
                virtual=values.get("VmSize", 0),
                guest=name.startswith("qemu-system-"),
            )
        except (OSError, ValueError, IndexError):
            continue
    owned, pending = [], [root]
    while pending:
        parent = pending.pop()
        for row in rows.values():
            if row["parent"] == parent and row["pid"] != root:
                owned.append(row)
                pending.append(row["pid"])
    return owned


def supervise(job, command, *, budget_mib, host_mib=8192, env=None, cwd=None):
    """Stay outside the job's cgroup, retain RSS evidence and reap its tree.

    Without delegation this is a sampled RSS guard, not a kernel RSS limit.
    A separate inherited RLIMIT_AS rejects large host reads immediately; only
    the canonical QEMU launcher lifts that virtual-address-space limit.
    """
    import signal
    import subprocess
    from serve.eval.process import own_descendants
    from serve.eval.guest import client_affinity
    from serve.eval.result import save

    own_descendants()
    job = Path(job)
    group, report = job_cgroup(budget_mib * MIB)
    report.update(
        host_cpus=sorted(os.sched_getaffinity(0)),
        budget_bytes=budget_mib * MIB,
        host_budget_bytes=host_mib * MIB,
        peak_tree_rss_bytes=0,
        peak_host_rss_bytes=0,
        peak_guest_rss_bytes=0,
        interval_ms=100,
        samples=0,
        boundary="sum of process RSS; shared pages counted conservatively; QEMU RAM included",
    )
    environment = dict(
        os.environ if env is None else env, MODELOS_JOB_HOST_LIMIT=str(host_mib * MIB)
    )
    if group:
        environment["MODELOS_JOB_CGROUP"] = str(group)
    else:
        environment.pop("MODELOS_JOB_CGROUP", None)
    child = None
    previous = {}
    peaks = {}
    code = 1

    def interrupted(number, frame):
        raise SystemExit("job supervisor interrupted by signal " + str(number))

    try:
        for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            previous[number] = signal.signal(number, interrupted)
        save(job / "memory.json", report)
        child = subprocess.Popen(command, env=environment, cwd=cwd, start_new_session=True)
        # Pin only after spawning. Inheriting the monitor's restricted mask
        # would hide the guest vCPU set from the launcher's setup validation.
        with client_affinity(), (job / "process-rss.jsonl").open("w", buffering=1) as trace:
            report["host_cpus"] = sorted(os.sched_getaffinity(0))
            save(job / "memory.json", report)
            while True:
                rows = process_rows(os.getpid())
                total = sum(row["rss"] for row in rows)
                host = sum(row["rss"] for row in rows if not row["guest"])
                report["samples"] += 1
                for name, value in (("tree", total), ("host", host), ("guest", total - host)):
                    key = "peak_" + name + "_rss_bytes"
                    report[key] = max(report[key], value)
                for row in rows:
                    key = row["pid"], row["start"]
                    if row["rss"] >= peaks.get(key, {}).get("rss", 0):
                        peaks[key] = row
                trace.write(
                    json.dumps(
                        dict(
                            monotonic_ns=time.monotonic_ns(),
                            total_rss=total,
                            host_rss=host,
                            processes=rows,
                        )
                    )
                    + "\n"
                )
                if total > report["budget_bytes"] or host > report["host_budget_bytes"]:
                    report["error"] = "Job process-tree RSS exceeded its admitted budget"
                    break
                if child.poll() is not None:
                    code = child.returncode
                    break
                time.sleep(0.1)
    except BaseException as error:
        report["error"] = repr(error)
    finally:
        # The subreaper owns only this job. Include clients that started their
        # own session and children reparented after an OOM-killed worker.
        for number, grace in ((signal.SIGTERM, 2), (signal.SIGKILL, 2)):
            deadline = time.monotonic() + grace
            while rows := process_rows(os.getpid()):
                for row in reversed(rows):
                    try:
                        os.kill(row["pid"], number)
                    except ProcessLookupError:
                        pass
                if child is not None:
                    child.poll()
                while True:
                    try:
                        pid, _ = os.waitpid(-1, os.WNOHANG)
                    except ChildProcessError:
                        break
                    if not pid:
                        break
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.02)
        if remaining := process_rows(os.getpid()):
            report["error"] = "Job descendants survived teardown"
            report["remaining_processes"] = remaining
        if child is not None:
            if child.returncode is None:
                child.wait(timeout=3)
            report["worker_returncode"] = child.returncode
        if group:
            report["cgroup_events"] = (group / "memory.events").read_text()
            events = dict(line.split() for line in report["cgroup_events"].splitlines())
            if int(events.get("oom_kill", 0)):
                report["error"] = "Job child cgroup reached memory.max and was OOM-killed"
            try:
                group.rmdir()
            except OSError as error:
                report["cgroup_cleanup_error"] = repr(error)
        for number, handler in previous.items():
            signal.signal(number, handler)
        report["process_peaks"] = list(peaks.values())
        save(job / "memory.json", report)
    return (1 if report.get("error") else code), report
