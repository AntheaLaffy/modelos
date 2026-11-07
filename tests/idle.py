"""Host-side idle and first-token measurements in the existing VM suites."""

import json
import http.client
import os
from pathlib import Path
import statistics
import time


def process_ticks(pid):
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return int(fields[11]) + int(fields[12])


def measure(vm, root, cases, request, ticks, *, spin, cpu, paths=()):
    result = dict(mode="spin" if spin else "hlt", samples=[], loaded=[], diagnostic=True)
    path = root / "idle.json"

    def save():
        path.write_text(json.dumps(result, indent=2) + "\n")

    expanded = vm.qmp("query-cpu-model-expansion", {"type": "full", "model": {"name": "host"}})
    props = expanded["model"]["props"]
    result["cpu_features"] = {
        key: props.get(key) for key in ("monitor", "mwait", "waitpkg", "tsc-deadline", "kvm")
    }
    result["host_clock_ticks_per_s"] = hz = os.sysconf("SC_CLK_TCK")

    def select(path):
        conn = http.client.HTTPConnection(vm.host, 8000, timeout=10)
        try:
            conn.request("POST", "/modelos_gpu_path/" + path, body=b"")
            reply = conn.getresponse()
            assert reply.status == 200 and json.loads(reply.read()) == {}
        finally:
            conn.close()

    try:
        if not cpu:
            select("auto")
            result["first_token_path"] = "auto"
            with vm.client_affinity():
                request(vm.host, cases[0])
        # The same complete request/independent exact gate follows every idle.
        # All timing and CPU counters are read outside the QEMU guest.
        for repeat in range(3):
            for seconds in (1, 10, 60):
                before = ticks(vm)
                group_before = process_ticks(vm.pid)
                begin = time.monotonic_ns()
                time.sleep(seconds)
                end = time.monotonic_ns()
                group_after = process_ticks(vm.pid)
                after = ticks(vm)
                with vm.client_affinity():
                    response = request(vm.host, cases[0])
                row = dict(
                    repeat=repeat,
                    requested_idle_s=seconds,
                    observed_idle_s=(end - begin) / 1e9,
                    vcpu_ticks={c: after[c] - before[c] for c in before},
                    qemu_group_cpu_s=(group_after - group_before) / hz,
                    response=response,
                )
                row["vcpu_cpu_s"] = sum(row["vcpu_ticks"].values()) / hz
                result["samples"].append(row)
                save()
                if seconds == 60:
                    cores = row["vcpu_cpu_s"] / row["observed_idle_s"]
                    assert cores >= 0.8 if spin else cores <= 0.02, row
                    if not spin:
                        assert all(n <= 2 for c, n in row["vcpu_ticks"].items() if c != "0"), row
        if cpu:
            log = (root / "eval-boot.log").read_text()
            assert "ROLE_IDLE_TEST retained_worker=" in log
            if not spin:
                assert "ROLE_IDLE_RETAINED_WAKE_PASS" in log
        else:
            for selected in paths or ["auto"]:
                select(selected)
                for batch in (1, 64):
                    case = next(
                        c
                        for c in cases
                        if c["batch"] == batch and c["input_length"] == c["outputs"] == 128
                    )
                    with vm.client_affinity():
                        request(vm.host, case)
                        rows = [request(vm.host, case) for _ in range(5)]
                    result["loaded"].append(
                        dict(
                            path=selected,
                            batch=batch,
                            responses=rows,
                            complete_ms_median=statistics.median(r["complete_ms"] for r in rows),
                            tpot_ms_median=statistics.median(r["tpot_ms"] for r in rows),
                        )
                    )
                    save()
        result["pass_"] = True
        return result
    finally:
        save()


def compare(guests):
    """Retain the paired numbers without turning diagnostic timings into a paper gate."""
    modes = {row["idle"]["mode"]: row["idle"] for row in guests if "idle" in row}
    assert set(modes) == {"spin", "hlt"}, modes
    rows = []
    for seconds in (1, 10, 60):
        row = dict(idle_s=seconds)
        for mode, data in modes.items():
            samples = [s for s in data["samples"] if s["requested_idle_s"] == seconds]
            row[mode + "_ttft_ms"] = [s["response"]["ttft_ms"] for s in samples]
            row[mode + "_ttft_ms_median"] = statistics.median(row[mode + "_ttft_ms"])
            if seconds == 60:
                row[mode + "_vcpu_cpu_s"] = [s["vcpu_cpu_s"] for s in samples]
                row[mode + "_qemu_group_cpu_s"] = [s["qemu_group_cpu_s"] for s in samples]
        rows.append(row)
    loaded = []
    for baseline in modes["spin"]["loaded"]:
        candidate = next(
            x
            for x in modes["hlt"]["loaded"]
            if x["batch"] == baseline["batch"] and x["path"] == baseline["path"]
        )
        loaded.append(
            dict(
                batch=baseline["batch"],
                path=baseline["path"],
                spin=baseline,
                hlt=candidate,
                complete_median_ratio=candidate["complete_ms_median"]
                / baseline["complete_ms_median"],
                tpot_median_ratio=candidate["tpot_ms_median"] / baseline["tpot_ms_median"],
            )
        )
    return dict(
        first_token=rows,
        loaded=loaded,
        diagnostic=True,
        boundary="same kernel and disk; only the private idle-spin firmware selector differs",
    )
