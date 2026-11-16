from tools.paths import paths
"""Host memory admission shared by every guest and canonical system build.

Reserve complete lifetime budgets, including lazy QEMU RAM population.
Only ledger updates serialize; independent reservations may run together.
"""

import fcntl
import json
import math
import os
from pathlib import Path
import threading
import time
import uuid
from contextlib import contextmanager

LOCK = paths["host_memory_lock"]
BUILD_PROFILE = paths["build_memory_profile"]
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
    total, available = values["MemTotal"], values["MemAvailable"]
    # Respect every enclosing cgroup limit as well as physical host RAM.
    relative = next(line[3:] for line in Path("/proc/self/cgroup").read_text().splitlines() if line.startswith("0::"))
    root = Path("/sys/fs/cgroup")
    current = root / relative.lstrip("/")
    while current.is_relative_to(root):
        maximum = current / "memory.max"
        if maximum.is_file() and (limit := maximum.read_text().strip()) != "max":
            usage = int((current / "memory.current").read_text())
            stats = dict(line.split() for line in (current / "memory.stat").read_text().splitlines())
            total = min(total, int(limit))
            available = min(available, max(0, int(limit)-usage+int(stats.get("inactive_file", 0))))
        if current == root:break
        current = current.parent
    return total, available


@contextmanager
def transaction(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def live_reservations(ledger):
    active = []
    for row in ledger.get("entries", []):
        lease = Path(row["lease"])
        if not lease.exists():continue
        with lease.open("r") as held:
            try:
                fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                active.append(row)
            else:
                lease.unlink()
    return active


class Admission:
    def __init__(self, need_mib, kind):
        if not callable(need_mib) and (type(need_mib) is not int or need_mib <= 0):
            raise ValueError("Invalid host memory reservation")
        self.need, self.kind = need_mib, kind
        self.need_mib = None
        self.file = self.guard = None
        self.record = {}

    @property
    def fds(self):
        # Descendants retain both their reservation and the shared barrier
        # against older workers that still take the lifetime exclusive lock.
        return self.file.fileno(), self.guard.fileno()

    def acquire(self):
        if self.file is not None:
            raise ValueError("Memory admission already held")
        started = time.monotonic_ns()
        ledger_path = LOCK.with_name(LOCK.name + ".reservations.json")
        lease_dir = LOCK.with_name(LOCK.name + ".reservations")
        LOCK.parent.mkdir(parents=True, exist_ok=True)
        lease_dir.mkdir(exist_ok=True)
        try:
            while True:
                self.guard = LOCK.open("a")
                fcntl.flock(self.guard, fcntl.LOCK_SH)
                with transaction(LOCK.with_name(LOCK.name + ".ledger-lock")):
                    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {}
                    active = live_reservations(ledger)
                    self.need_mib, basis = self.need() if callable(self.need) else (self.need, "explicit")
                    if type(self.need_mib) is not int or self.need_mib <= 0:
                        raise ValueError("Invalid host memory reservation")
                    # Credit anonymous resident pages once, never mapped file
                    # cache already included in MemAvailable. A live inherited
                    # lease whose owner exited keeps its complete budget.
                    resident = {}
                    for row in active:
                        tree = tree_memory(row["pid"])
                        if any(pid == row["pid"] and start == row["start"] for pid, start in tree):
                            resident.update(tree)
                    populated = sum(row["anonymous"] for row in resident.values())
                    total, available = host_memory()
                    need = self.need_mib*MIB
                    if need + MARGIN_MIB*MIB > total:
                        raise ValueError("Memory reservation plus margin exceeds this host")
                    # Capacity cannot grow while any lease survives. This
                    # protects not-yet-populated RAM even when an active job
                    # frees pages between the process and host samples.
                    capacity = min(total, available + populated) - MARGIN_MIB*MIB
                    if active:capacity = min(capacity, ledger["capacity_bytes"])
                    reserved = sum(row["bytes"] for row in active)
                    ledger = dict(capacity_bytes=capacity, entries=active)
                    if reserved + need <= capacity:
                        lease = lease_dir / (uuid.uuid4().hex + ".lease")
                        self.file = lease.open("x+")
                        fcntl.flock(self.file, fcntl.LOCK_EX)
                        own = tree_memory(os.getpid())
                        start = next(start for pid, start in own if pid == os.getpid())
                        active.append(dict(lease=str(lease), pid=os.getpid(), start=start,
                                           bytes=need, kind=self.kind))
                    temporary = ledger_path.with_suffix(".next")
                    temporary.write_text(json.dumps(ledger, indent=2) + "\n")
                    temporary.replace(ledger_path)
                    if self.file is not None:
                        self.record = dict(kind=self.kind, budget_basis=basis, lock=str(LOCK),
                            ledger=str(ledger_path), reservation=str(lease), need_mib=self.need_mib,
                            margin_mib=MARGIN_MIB, available_bytes=available, capacity_bytes=capacity,
                            reserved_bytes=reserved+need, wait_ns=time.monotonic_ns()-started,
                            held_through_lifetime=True)
                        return self
                self.guard.close();self.guard = None
                time.sleep(1)
        except BaseException:
            self.release()
            raise

    def release(self):
        # Closing, rather than LOCK_UN, keeps inherited descriptors effective
        # until QEMU or compiler descendants also finish. The next transaction
        # reaps the lease after the last owner closes or is killed.
        for name in ("file", "guard"):
            held = getattr(self, name)
            if held is not None:
                held.close();setattr(self, name, None)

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


def tree_memory(pid):
    """One sample per process identity, including its thread-group RSS."""
    pending, seen, rows = [pid], set(), {}
    while pending:
        current = pending.pop()
        if current in seen:continue
        seen.add(current)
        try:
            root = Path(f"/proc/{current}")
            start = (root / "stat").read_text().rsplit(")", 1)[1].split()[19]
            values = {}
            for line in (root / "status").read_text().splitlines():
                key, value = line.split(":", 1)
                if key in ("VmRSS", "RssAnon", "RssShmem"):
                    values[key] = int(value.split()[0])*1024
            rows[current, start] = dict(rss=values.get("VmRSS", 0),
                anonymous=values.get("RssAnon", 0)+values.get("RssShmem", 0))
            pending.extend(map(int, (root / f"task/{current}/children").read_text().split()))
        except (FileNotFoundError, ProcessLookupError):
            continue
    return rows


def tree_rss(pid):
    return sum(row["rss"] for row in tree_memory(pid).values())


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
        with transaction(BUILD_PROFILE.with_suffix(".lock")):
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
    # The launcher sets this; when a job is prepared directly (a lane re-running one, or a chain that
    # inherited no supervisor) it must not be fatal -- an unset limit means "the host's own hard limit".
    limit = os.environ.get("MODELOS_JOB_HOST_LIMIT")
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    maximum = int(limit) if limit else hard
    if maximum and maximum != hard:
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
    from eval.process import own_descendants
    from eval.guest import client_affinity
    from eval.result import save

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
    # glibc otherwise reserves a 64 MiB arena per busy client thread. At
    # 128 clients that alone exhausts the worker's 8 GiB address-space bound,
    # even with only tens of MiB resident. Keep the original AS/RSS budgets;
    # share an arena instead of reserving the budget once per connection.
    environment.setdefault("MALLOC_ARENA_MAX", "1")
    report["malloc_arena_max"] = environment["MALLOC_ARENA_MAX"]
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
        gone = 0
        for number, grace in ((signal.SIGTERM, 2), (signal.SIGKILL, 2)):
            deadline = time.monotonic() + grace
            while rows := process_rows(os.getpid()):
                for row in reversed(rows):
                    try:
                        os.kill(row["pid"], number)
                    except ProcessLookupError:
                        # The row exited between the scan and the signal.
                        gone += 1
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
        report["signals_to_vanished_processes"] = gone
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
