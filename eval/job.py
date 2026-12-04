#!/usr/bin/env python3
"""The single VM-suite controller; every guest uses the shared GPU flock."""

import argparse
import fcntl
import http.client
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.guest import (launch, vendor, STOP, client_affinity, require_disk_headroom,
                               requested_role_memory)
from eval.gates import Oracle
from eval.build import needs_modelos
from tools.paths import paths
from eval.cold import evict
from eval.result import record, save
from eval.process import run_client, GUEST_FATAL_MARKERS
from eval.artifacts import freeze_perf, freeze_capabilities, cleanup, verify, snapshot_file

REPO = Path(__file__).resolve().parents[1]

BASE = paths["jobs"]
BUILD = paths["build"]
DISK_BASE = paths["snapshots"]
ORACLE = None


# The host side of a job's RSS budget, beside the guest RAM and QEMU's loader ROMs:
# the worker, the load generator and its corpus. 2 GiB held until 11-25, when the
# AgentX client alone reached 2.16 GB and the watchdog stopped agentx-27b-modelos
# 60 MB over its budget (bench-agentx-27b-modelos-1795649025102710809).
HOST_ALLOWANCE_MIB = 4096

def build_record(build_dir):
    """What a job records about the build it runs, and the paths it needs.

    The boot receipt `build-done.json` named the kernel, disk and clients in
    one place. It was retired with the C: a build now writes
    `runtime-build.json` (the Rust archive, its commit and its boundary) and
    `image.json` (the Image disk). A build from before that change still has
    the old receipt, so read it when present and otherwise name the same
    artifacts at the paths the builder writes them to. Either way the job's
    `inputs.json` carries the commit and the scope, so a job says which build
    it ran without holding a copy of it.
    """
    build_dir = Path(build_dir)
    legacy = build_dir / "build-done.json"
    if legacy.is_file():
        record = json.loads(legacy.read_text())
        if not record.get("pass_"):
            raise ValueError("Run ./modelos build --out DIR first")
        return record
    runtime = build_dir / "runtime-build.json"
    image = build_dir / "image.json"
    for path in (runtime, image):
        if not path.is_file():
            raise ValueError("Run ./modelos build --out DIR first: " + str(path))
    archive = json.loads(runtime.read_text())
    if not archive.get("pass_"):
        raise ValueError("The build did not finish: " + str(runtime))
    record = dict(
        pass_=True,
        scope=archive.get("scope"),
        commit=(archive.get("source_identity") or {}).get("commit"),
        boundary=archive.get("boundary"),
        kernel=str(build_dir / "arch/x86/boot/bzImage"),
        disk=json.loads(image.read_text())["disk"],
    )
    # The client a job runs is the tree's one implementation, installed by
    # the build beside the kernel (`tools/build.py`). Read it from the receipt
    # so a job copies what THAT build installed; the path is the same either
    # way, and an older build that named nothing still has it there.
    loadgen = archive.get("loadgen") or (archive.get("runtime") or {}).get("loadgen")
    record["loadgen"] = loadgen or str(build_dir / "client/loadgen")
    return record


def request(host, case, outputs=None, observed_path=None):
    batch = case["batch"]
    budget = outputs or case["outputs"]
    texts = case["text"] if isinstance(case["text"], list) else [case["text"]]
    ids = case["output_ids"] if isinstance(case["output_ids"][0], list) else [case["output_ids"]]
    ids = [x[:budget] for x in ids]
    expected_text = (
        case["output_text"] if isinstance(case["output_text"], list) else [case["output_text"]]
    )
    conn = http.client.HTTPConnection(host, 8000, timeout=30)
    start = time.monotonic_ns()
    first = None
    done = False
    tokens = [[] for _ in ids]
    text = ["" for _ in ids]
    events = [0 for _ in ids]
    terminal = [False for _ in ids]
    counts = [0 for _ in ids]
    try:
        conn.request(
            "POST",
            "/generate",
            json.dumps(
                dict(
                    text=texts,
                    stream=True,
                    sampling_params=dict(
                        temperature=0, max_new_tokens=budget, ignore_eos=True, stream_interval=1
                    ),
                )
            ),
            {"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        while line := response.readline():
            if not line.startswith(b"data: "):
                continue
            if line[6:].strip() == b"[DONE]":
                done = True
                break
            row = json.loads(line[6:])
            i = row.get("index", 0)
            if not 0 <= i < batch:
                continue
            if first is None:
                first = time.monotonic_ns()
            observed = row.get("output_ids")
            if observed is not None:
                tokens[i] = observed
            counts[i] = row.get("meta_info", {}).get("completion_tokens", len(tokens[i]))
            reason = row.get("meta_info", {}).get("finish_reason")
            if reason is not None:
                reason = reason.get("type") if isinstance(reason, dict) else reason
                terminal[i] = True
            text[i] = row.get("text", "")
            events[i] += 1
        end = time.monotonic_ns()
        if observed_path is not None:
            save(
                observed_path,
                dict(
                    input_length=case["input_length"],
                    batch=batch,
                    output=budget,
                    output_ids=tokens,
                    output_text=text,
                    expected_ids=ids,
                    expected_text=expected_text,
                    events=events,
                    terminal=terminal,
                    done=done,
                    output_counts=counts,
                    boundary="raw response; completion uses output counts, token/text differences are observations",
                ),
            )
        assert counts == [budget]*batch, ("Incomplete output token count",counts,budget)
        comparisons = [ORACLE.check(ids[i], expected_text[i], tokens[i], text[i], outputs is None) for i in range(batch)]
        compared = sum(c["compared_tokens"] for c in comparisons)
        mismatches = sum(c["token_mismatches"] for c in comparisons)
        first = first or end
        return dict(
            batch=batch,
            input=case["input_length"],
            output=budget,
            exact_tokens=all(c["exact_tokens"] for c in comparisons),
            exact_text=all(c["exact_text"] for c in comparisons) if outputs is None else None,
            token_mismatches=mismatches, compared_tokens=compared,
            token_mismatch_rate=mismatches/compared if compared else None,
            text_mismatch_rate=sum(bool(c["text_mismatch"]) for c in comparisons)/batch if outputs is None else None,
            matched_tokens=compared-mismatches, tokens=sum(counts),
            done_marker=done, terminal=terminal,
            events=events,
            first_token_monotonic_ns=first,
            ttft_ms=(first - start) / 1e6,
            complete_ms=(end - start) / 1e6,
            tpot_ms=(end - first) / 1e6 / (budget - 1) if budget > 1 else None,
        )
    finally:
        conn.close()


def ticks(vm):
    out = {}
    for row in vm.record["vcpus"]:
        f = Path(f"/proc/{vm.pid}/task/{row['tid']}/stat").read_text().rsplit(")", 1)[1].split()
        out[str(row["index"])] = int(f[11]) + int(f[12])
    return out


def guest(root, side, cold=False, *, cold_full_text=False, boot_adapter=False):
    global ORACLE
    root.mkdir()
    job = root.parent
    suite = json.loads((job / "inputs.json").read_text())["suite"]
    cpu = suite == "cpu" or side == "cpu"
    role = side in ["modelos", "cpu", "cpu-spin", "modelos-spin"]
    spin = side.endswith("-spin")
    settings = json.loads((job / "inputs.json").read_text())
    idle = settings.get("idle", False) and not boot_adapter and (suite == "cpu" or not cpu)
    idle_control = (
        ["-fw_cfg", "name=opt/modelos/idle-test,string=" + ("2" if spin else "1")] if idle else []
    )
    ORACLE = Oracle(job / "oracle.json")
    r = record(
        suite,
        side=side,
        cold=cold,
        boot_adapter=boot_adapter,
        boundary="complete text HTTP/SSE; CPU absent-device fixture only"
        if cpu
        else "Qwen3-0.6B BF16 text HTTP/SSE; original SGLang programs",
    )
    try:
        kernel = job / "bzImage"
        command = ["qemu-system-x86_64", *idle_control]
        disk = Path(json.loads((job / "inputs.json").read_text())["build"]["disk"])
        files = [kernel, disk, *[Path(row["path"]) for row in settings.get("data_disks",[])]]
        r["kernel"] = str(kernel)
        if cpu:
            import eval.guest as launcher

            def forbidden_vendor():
                raise AssertionError("CPU suite attempted GPU PCI access")

            launcher.vendor = forbidden_vendor
        if cold:
            r["cold_files"] = [evict(p) for p in files]
        boot = json.loads((job / "inputs.json").read_text())
        firmware_disk = disk
        timing_disk, nvme = disk, True
        if boot_adapter:
            timing_disk = root / "timing-pack.raw"
            timing_disk.write_bytes(bytes(4096))
            nvme = False
        with launch(
            command,
            root,
            profile="cpu-only" if cpu else "small",
            timing_disk=timing_disk,
            gpu=not cpu,
            # cpu keeps its own fixed floor; a role guest passes the receipt's size through the one rule
            # that distinguishes an explicit request from a resolved requirement.
            role_memory_mib=26624 if cpu else requested_role_memory(boot['build']),
            firmware_disk=firmware_disk,
            nvme=nvme,
            data_disks=[row["path"] for row in settings.get("data_disks",[])],
            writable_disks=[row["path"] for row in settings.get("writable_disks",[])],
        ) as vm:
            boot_started = time.monotonic()
            deadline = boot_started + 90
            while True:
                log = (root / "eval-boot.log").read_text(errors="replace")
                if "SERVE_READY port=8000" in log:
                    break
                if time.monotonic() > boot_started + 15 and "boot_debug" not in r:
                    r["boot_debug"] = vm.qmp(
                        "human-monitor-command", {"command-line": "info registers"}
                    )
                if vm.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("HTTP readiness failed: " + log[-3000:])
                if any(marker in log for marker in GUEST_FATAL_MARKERS):
                    raise RuntimeError("Boot fault: " + log[-3000:])
                time.sleep(0.01)
            if idle:
                assert f"ROLE_IDLE_MODE spin={int(spin)} vector=0xf1" in log, (
                    "Missing firmware idle selector"
                )
            ready = time.monotonic_ns()
            vm.verify()
            assert vm.record["vhost_verified"]
            r["qemu_start_monotonic_ns"] = vm.record["qemu_start_monotonic_ns"]
            r["resume_monotonic_ns"] = vm.record["guest_resume_monotonic_ns"]
            training = boot["build"].get("training_state")
            if not cpu and training and training.get("forward"):
                # A training export consumes the fenced native tape. HTTP,
                # placement cycling and component regressions are separate jobs.
                import importlib
                native = importlib.import_module("eval.native")
                r["training_forward"] = native.collect_training_forward(vm, training)
                r.update(pass_=True, boundary="Focused native LoRA forward/tape/Gradient collection; stock export runs only when explicitly configured; no HTTP or CPU suite")
                return r
            if role:
                r["image_ram"] = [
                    dict(physical=int(p, 16), bytes=int(n), reserved=bool(int(reserved)))
                    for p, n, reserved in re.findall(
                        r"ROLE_IMAGE_RAM physical=0x([0-9a-f]+) bytes=(\d+) reserved=([01]) e820_ram=1",
                        log,
                    )
                ]
                for physical, size in [(0x40000000, 512 << 20), (0x400000000, 2 << 30)]:
                    assert dict(physical=physical, bytes=size, reserved=True) in r["image_ram"], (
                        "Missing fixed bring-up RAM reservation"
                    )
            r["qemu_to_ready_s"] = (ready - r["qemu_start_monotonic_ns"]) / 1e9
            r["resume_to_ready_s"] = (ready - r["resume_monotonic_ns"]) / 1e9
            # A witness scene answers one question -- does this build still
            # produce the reference tokens -- and must not run the eight
            # standard shapes first, because those are the timed shapes a
            # no-speed-test pass forbids. Its cases come from its own block, and
            # tests/owner.py judges them.
            capabilities = json.loads((job / "inputs.json").read_text()).get("capabilities")
            witness = bool(not cpu and role and capabilities and capabilities.get("witness"))
            cases = (
                [] if witness else
                [ORACLE.cases[0]] * 8
                if cpu
                else [
                    x
                    for x in ORACLE.cases
                    if (x.get("batch"), x.get("input_length"), x.get("outputs"))
                    in [(1, 128, 128), (64, 128, 128), (1, 64, 1), (1, 512, 1)]
                ]
            )
            assert witness or len(cases) == 8
            with client_affinity():
                paths = boot["build"].get("gpu_paths", []) if not cpu and role else []
                r["cases"], r["gpu_paths"] = [], {}
                for path in paths or [None]:
                    if path is not None:
                        connection = http.client.HTTPConnection(vm.host, 8000, timeout=10)
                        try:
                            connection.request("POST", "/modelos_gpu_path/" + path, body=b"")
                            response = connection.getresponse()
                            assert response.status == 200 and json.loads(response.read()) == {}
                        finally:
                            connection.close()
                    checked = (
                        [request(vm.host, cases[0], None if cold_full_text else 1)]
                        if cold
                        else [request(vm.host, c) for c in cases]
                    )
                    r["cases"].extend(checked)
                    if path is not None:
                        r["gpu_paths"][path] = checked
            if r["cases"]:
                first = r["cases"][0]["first_token_monotonic_ns"]
                r["qemu_to_first_token_s"] = (first - r["qemu_start_monotonic_ns"]) / 1e9
                r["resume_to_first_token_s"] = (first - r["resume_monotonic_ns"]) / 1e9
            if not cpu and role and capabilities:
                capability_dir = root / "capabilities"
                capability_dir.mkdir()
                settings = dict(
                    capabilities,
                    text_reference=str(job / "oracle.json"),
                    loadgen=str(job / "loadgen"),
                )
                save(capability_dir / "config.json", settings)
                save(
                    capability_dir / "start.json",
                    dict(
                        base=f"http://{vm.host}:8000",
                        qemu_pids=[vm.pid, *map(int, vm.record["vhost_threads"])],
                        launcher=str(vm.run_dir / "launcher.json"),
                    ),
                )
                run_client(
                    [settings["python"], str(REPO / "tests/owner.py"), str(capability_dir)],
                    timeout=settings.get("timeout_s", 600),
                )
                r["capabilities"] = json.loads((capability_dir / "done.json").read_text())
                if not r["capabilities"]["pass_"]:
                    raise RuntimeError("Owner capability checks failed")
            if not cpu and role and not cold and not spin and not witness:
                from tests.cpu import gpu_management

                r["management"] = gpu_management(vm.host, cases, request, paths)
            if cpu:
                from tests.cpu import traffic, management

                r["loadgen"] = traffic(
                    vm,
                    job,
                    root,
                    ORACLE.cases[0],
                    json.loads((job / "inputs.json").read_text()).get("loss", 0),
                )
                r["management"] = management(vm.host, ORACLE.cases[0])
                cli = subprocess.check_output(
                    [
                        sys.executable,
                        str(REPO / "modelos"),
                        "control",
                        "stats",
                        "--url",
                        f"http://{vm.host}:8000",
                    ],
                    text=True,
                )
                assert json.loads(cli)["admitted"] == r["management"]["final"]["admitted"]
            if idle:
                from tests.idle import measure

                r["idle"] = measure(
                    vm, root, cases, request, ticks, spin=spin, cpu=cpu, paths=paths
                )
            if role:
                log = (root / "eval-boot.log").read_text(errors="replace")
                # A boot line begins `t=<ns> ` and then its role event, so the
                # event is the first word that is not the stamp.
                def event(line):
                    words=line.split()
                    if words and words[0].startswith('t='):words=words[1:]
                    return words[0] if words else ''
                events=[event(line) for line in log.splitlines()
                    if event(line).startswith(('ROLE_','MODEL_GPU_BUCKET','M6_NATIVE_STEP_POST','M3_'))]
                r["startup_event_counts"]={name:events.count(name) for name in sorted(set(events))}
                if boot["build"].get("source_native"):r["source_native"]=True
                before = ticks(vm)
                time.sleep(1)
                after = ticks(vm)
                r["idle_vcpu_ticks"] = {c: after[c] - before[c] for c in before}
                if cpu:
                    # Request observation ends before this intentional halt.
                    vm.stop_fault_watch()
                    vm.qmp("inject-nmi")
                    deadline = time.monotonic() + 3
                    while time.monotonic() < deadline:
                        text = (root / "eval-boot.log").read_text(errors="replace")
                        if (
                            text.count("ROLE_EXCEPTION vector/error/rip/cr2=0x0000000000000002")
                            == vm.vcpus
                        ):
                            break
                        time.sleep(0.01)
                    r["nmi_print_halt_cores"] = text.count("ROLE_EXCEPTION vector/error/rip/cr2=0x0000000000000002")
            if witness:
                receipt = r["capabilities"]
                shapes = receipt.get("shapes") or [
                    shape for segment in receipt.get("segments") or []
                    for shape in segment.get("shapes") or []]
                streams = [stream for row in shapes for stream in row["streams"]]
                r["completed_tokens"] = sum(stream["completion_tokens"] for stream in streams)
                r["matched_tokens"] = sum(sum(a == b for a, b in zip(stream["output_ids"], stream["reference_ids"]))
                                          for stream in streams)
                compared = sum(max(len(stream["output_ids"]), len(stream["reference_ids"])) for stream in streams)
                r["token_mismatches"] = compared - r["matched_tokens"]
            else:
                r["completed_tokens"] = sum(c["tokens"] for c in r["cases"])
                r["matched_tokens"] = sum(c["matched_tokens"] for c in r["cases"])
                compared = sum(c["compared_tokens"] for c in r["cases"])
                r["token_mismatches"] = sum(c["token_mismatches"] for c in r["cases"])
            r["token_mismatch_rate"] = r["token_mismatches"]/compared if compared else None
            if boot_adapter:
                r["boot_adapter_input"] = dict(
                    timing_disk=str(timing_disk),
                    timing_bytes=timing_disk.stat().st_size,
                    timing_input_changed=any(timing_disk.read_bytes()),
                    separate_devices=vm.disk!=vm.firmware_disk,
                    firmware_disk=str(firmware_disk),
                    boundary="same-image CPU fixture; separate readonly virtio timing input and NVMe metadata/EFI adapter; no model arithmetic",
                )
            # A function witness has already run its complete declared workload.
            # Placement/native/training collectors belong to the regular suite.
            if not witness:
                if not cpu and role and boot["build"].get("gpu_relocation"):
                    import importlib

                    native = importlib.import_module("eval.native")
                    if boot["build"].get("gpu_placement_steps") and not cold:
                        r["placement"] = native.placement_cycle(vm, cases[0], root, request, autonomous=bool(boot["build"].get("gpu_placement_progress")))
                    r["relocation"] = native.relocation_summary(
                        (root / "eval-boot.log").read_text(errors="replace"), full=not cold
                    )
                if not cpu and role and boot.get("native_kernel"):
                    import importlib

                    native = importlib.import_module("eval.native")
                    r["native_output"] = native.collect(vm, boot["native_kernel"])
                training = boot["build"].get("training_state")
                if not cpu and role and training and training.get("forward"):
                    import importlib

                    native = importlib.import_module("eval.native")
                    r["training_forward"] = native.collect_training_forward(vm, training)
            r["pass_"] = True
    except BaseException as error:
        r["error"] = repr(error)
    finally:
        if not cpu:
            try:
                r["vendor_after"] = hex(vendor())
                if r["vendor_after"] == "0xffff":
                    STOP.write_text("ModelOS real vendor ffff; last guest " + str(root) + "\n")
                    r["pass_"] = False
            except OSError as error:
                r.update(pass_=False, vendor_error=repr(error))
        save(root / "done.json", r)
    return r


def interrupted(signum, frame):
    raise SystemExit(f"terminated by signal {signum}")


def terminal_marker(job):
    # The supervisor publishes done.json only after accounting and teardown.
    name = (
        "worker-done.json" if os.environ.get("MODELOS_SUPERVISED_JOB") == str(job) else "done.json"
    )
    return job / name


def guest_result(command, marker, *, gpu):
    """Own the GPU lease and completion receipt for either suite worker."""
    if gpu:
        command = ["flock", "--no-fork", str(paths["gpu_lock"]), *command]
    with subprocess.Popen(command) as child:
        try:
            code = child.wait()
        except BaseException:
            child.terminate()
            child.wait(timeout=10)
            raise
    row = json.loads(marker.read_text())
    return code, row


def measurements(job, inputs):
    """Schedule performance, lifecycle and cold samples in the job controller."""
    config = inputs.get("perf") or inputs["lifecycle"]
    verify(config)
    if config.get("cold_start"):
        rows = []
        for index in range(config["cold_start"].get("samples", 5)):
            sample = job / f"cold-{index}"
            sample.mkdir()
            cfg = dict(config)
            cfg["cold_sample"] = cfg.pop("cold_start")
            child = dict(inputs, perf=cfg)
            save(sample / "inputs.json", child)
            measured = measurements(sample, child)
            rows.append(dict(measured["cold_start"], sample=index, directory=str(sample)))
            save(job / "cold-start.json", dict(diagnostic=True, samples=rows))
        result = dict(pass_=True, diagnostic=True, cold_start=rows,
            boundary="Fresh canonical guests; QEMU process start to first observed 128/1 HTTP/SSE token, plus guest-resume-subtracted time. File-page residency and output differences are observations.")
        save(job / "perf-done.json", result)
        return result
    if config["engine"] != "modelos" and not config.get("payload"):
        from eval.stock import prepare, payload

        import shlex
        if config.get("lifecycle"):
            worker=REPO / "eval/lifecycle.py"
            argv=[config["python"],str(worker),str(job)]
            (job/"guest.sh").write_text("set -eu\nexec "+shlex.join(argv)+"\n")
        else:
            script = Path(config["server_script"])
            declared = {item["path"] for item in config["artifacts"]}
            if str(script) not in declared:
                raise ValueError("Missing or changed accepted baseline server_script path")
            shutil.copyfile(script, job / "guest.sh")
        with (job/"guest.sh").open("r+") as script:
            text=script.read();script.seek(0)
            script.write("export MODELOS_REPOSITORY="+shlex.quote(str(REPO))+"\n"+text)
        mode=config.get("lifecycle",{})
        configured_mount=mode.get("disk_mount")
        mount=(Path(configured_mount) if isinstance(configured_mount,str) else job/"lifecycle/model") if configured_mount else None
        if mount:mount.mkdir(parents=True,exist_ok=True)
        data_mounts=config.get("data_disks",[])
        for disk in data_mounts:Path(disk["mount"]).mkdir(parents=True,exist_ok=True)
        read_roots=config.get("read_roots",[])
        if read_roots:
            # Include declared auxiliary inputs (stdio, scripts, corpora), not
            # just large model/runtime roots. Preserve the same guest paths.
            read_roots=[*read_roots,*(item["path"] for item in config.get("artifacts",[]))]
        prepare(job,disk_mount=mount,data_mounts=data_mounts,
            read_roots=read_roots,external_roots=[model['path'] for model in mode.get('models',[])],
            switch_root=any(model.get("checkpoint") for model in mode.get("models",[])))
        save(job / "perf-prepared.json", dict(payload=payload(job,kernel_args=config.get("kernel_args",())),
            local_read_inputs=json.loads((job/"local-read-inputs.json").read_text())["roots"]))
    code, row = guest_result([sys.executable, str(REPO / "eval/perf.py"), str(job)],
                             job / "perf-done.json", gpu=config.get("profile") != "cpu-only")
    if code or not row["pass_"]:
        raise RuntimeError(row.get("error", "performance adapter failed"))
    return row


def run(job):
    inputs = json.loads((job / "inputs.json").read_text())
    if inputs["suite"] == "boot":
        from eval.boot import locks
        with locks():
            # The sole Image/ELF can change while a submitted job is queued.
            # Refuse that stale identity before constructing a guest or caller.
            image = inputs["image"]
            stat = Path(image["path"]).stat()
            if (stat.st_size, stat.st_mtime_ns) != (image["bytes"], image["modified_ns"]):
                raise RuntimeError("Canonical Image changed before the boot reader acquired its leases")
            return _run(job)
    return _run(job)


def _run(job):
    import signal

    for signum in [signal.SIGTERM, signal.SIGINT, signal.SIGHUP]:
        signal.signal(signum, interrupted)
    inputs = json.loads((job / "inputs.json").read_text())
    suite = inputs["suite"]
    r = record(suite, boundary=inputs["boundary"], configuration=inputs, guests=[])
    try:
        with (BASE / "queue.lock").open("a") as queue:
            fcntl.flock(queue, fcntl.LOCK_EX)
            if suite == "producer":
                from eval.producer import execute

                r["native_producer"] = execute(job, inputs["native_producer"])
            elif suite == "boot":
                # The boot entry is this controller's own suite now, so its
                # guest is launched the one way and its verdict comes from
                # `eval.boot.run`, the mode's single wait/claim list.
                from eval.boot import run as boot_run
                from eval.guest import launch

                r.update(mode=inputs["mode"], boundary=inputs["boundary"], real_guest_started=False,
                         http_attempts=0, http_errors={})
                root = job / "guest"
                # Retain addresses and names as raw diagnostic evidence, not a
                # copied kernel. A later build may replace this ELF, so its
                # future symbol table must never be used for this guest's RIP.
                build = inputs["build"]
                elf = Path(build["kernel"]).parents[3] / "vmlinux"
                with (job / "kernel-symbols.txt").open("w") as symbols:
                    subprocess.run(["nm", "-nC", str(elf)], stdout=symbols, check=True)
                r["kernel_symbols"] = dict(path=str(job / "kernel-symbols.txt"),
                                           actual_build_commit=build.get("repo"))
                build = inputs["build"]
                disks = [row["path"] for row in build.get("model_disks", [])]
                root.mkdir(exist_ok=True)
                with launch([], root, profile=inputs.get("profile") or ("small" if inputs["gpu"] else "cpu-only"),
                            timing_disk=build["disk"], firmware_disk=build["disk"], nvme=True,
                            gpu=inputs["gpu"], role_memory_mib=inputs["role_memory_mib"],
                            data_disks=disks,
                            writable_disks=[row["path"] for row in inputs.get("writable_disks",[])]) as vm:
                    try:
                        boot_run(job, inputs, r, vm)
                    except Exception as error:
                        # An opted-in native diagnostic keeps this SAME guest
                        # alive until its original refusal has a debugger stack.
                        # It neither retries the request nor changes its result.
                        if inputs.get("observe_owner"):
                            try:
                                from eval.observe_failure import observe
                                r["boot_failure_observation"] = observe(vm, job, elf, error)
                            except Exception as observation_error:
                                r["boot_failure_observation"] = dict(error=repr(observation_error))
                        raise
            else:
                required = [job/"oracle.json", job/"loadgen"]
                if inputs["build"]:required += [inputs["build"]["disk"], job/"bzImage"]
                for path in required:
                    if not Path(path).is_file():
                        raise RuntimeError("Missing job input: " + str(path))
                if inputs.get("capabilities"):
                    verify(inputs["capabilities"])
                if inputs.get("source_control"):
                    from eval.source_control import execute as source_control
                    r["source_control"] = source_control(job, inputs["source_control"])
                if inputs.get("offload_oracle"):
                    from eval.strata.oracle import execute as source_oracle

                    r["offload_oracle"] = source_oracle(job, inputs["offload_oracle"])
                if inputs.get("training_reference") and not inputs["training_reference"].get("after_modelos"):
                    from eval.training import execute as training_reference

                    r["training_reference"] = training_reference(job, inputs["training_reference"])
                if inputs.get("strata_baseline"):
                    from eval.strata_baseline import execute as strata_baseline
                    r["strata_baseline"] = strata_baseline(job, inputs["strata_baseline"])
                if inputs.get("lifecycle") or suite == "perf":
                    key = "measurements" if suite == "perf" else "lifecycle"
                    r[key] = measurements(job, inputs)
                elif not (inputs.get("source_control") or inputs.get("strata_baseline") or
                          (inputs.get("offload_oracle") and not inputs["build"]) or
                          (inputs.get("training_reference") and not inputs["training_reference"].get("after_modelos"))):
                    # Configured baseline measurements are independent of the
                    # ModelOS functional suites; those run as their own jobs.
                    sides = (
                        (
                            [("cpu-spin", "cpu-spin", False), ("cpu", "cpu", False)]
                            if suite == "cpu"
                            else [
                                ("cpu", "cpu", False),
                                ("modelos-spin", "modelos-spin", False),
                                ("modelos", "modelos", False),
                            ]
                        )
                        if inputs.get("idle")
                        else (
                            [("cpu", "cpu", False)]
                            if suite == "cpu"
                            else [("cpu", "cpu", False), ("modelos", "modelos", False)]
                        )
                    )
                    if suite == "gpu" and (inputs.get("capabilities") or {}).get("witness"):
                        # Its declared workload runs on the serving guest only.
                        # The CPU traffic/management suite has no witness receipt.
                        sides = [("modelos", "modelos", False)]
                    elif suite == "gpu" and (inputs["build"].get("training_state") or {}).get("forward"):
                        samples=inputs.get('training_samples',1)
                        sides = [("modelos", "modelos", False)] if samples==1 else [
                            ("modelos","modelos-"+str(index),False) for index in range(samples)]
                    if suite == "cpu" and inputs.get("uefi"):
                        sides.append(("cpu", "cpu-boot-adapter", True))
                    for side, label, boot_adapter in sides:
                        if side == "modelos" and inputs.get("native_kernel"):
                            import importlib

                            native = importlib.import_module("eval.native")
                            r["native_kernel"] = dict(
                                oracle=native.oracle(job, inputs["native_kernel"]),
                                modelos=dict(status="pending", boundary="native fixture gate")
                                if inputs["build"].get("native_gpu")
                                else dict(
                                    status="not_run",
                                    reason="build does not contain native_gpu fixtures",
                                ),
                            )
                            if inputs["native_kernel"].get("context"):
                                r["native_kernel"]["fresh_context"] = native.replay(
                                    job, inputs["native_kernel"], r["native_kernel"]["oracle"]
                                )
                                if inputs["native_kernel"]["context"].get("paired_control"):
                                    r["native_kernel"]["paired_control"] = native.paired_control(
                                        job,
                                        inputs["native_kernel"],
                                        r["native_kernel"]["oracle"],
                                        r["native_kernel"]["fresh_context"],
                                    )
                        root = job / label
                        command = [
                            sys.executable,
                            str(Path(__file__).resolve()),
                            "guest",
                            str(root),
                            "--side",
                            side,
                        ]
                        if boot_adapter:
                            command.append("--boot-adapter")
                        code, row = guest_result(command, root / "done.json", gpu=side != "cpu")
                        r["guests"].append(row)
                        if code or not row["pass_"]:
                            if not side.startswith("cpu") and row.get("vendor_after") != "0xffff":
                                from eval.health import health, HealthSetupError, HealthFailure

                                try:
                                    r["health"] = health(job)
                                except HealthSetupError as error:
                                    r["health_not_run"] = str(error)
                                except HealthFailure as error:
                                    r["health_error"] = repr(error)
                                    STOP.write_text(
                                        "ModelOS stock CUDA health failed; last guest "
                                        + str(root)
                                        + "\n"
                                    )
                                except Exception as error:
                                    r["health_error"] = repr(error)
                                try:
                                    r["health_vendor_after"] = hex(vendor())
                                    if r["health_vendor_after"] == "0xffff":
                                        STOP.write_text("Stock health real vendor ffff; last guest " + str(root) + "\n")
                                except OSError as error:
                                    r["health_vendor_error"] = repr(error)
                            raise RuntimeError(row.get("error", "guest failed"))
                        if row.get("vendor_after") == "0xffff":
                            raise RuntimeError("Real vendor ffff")
                        if side == "modelos":
                            save(job / "first-pass.json", row)
                            if inputs.get("native_kernel") and inputs["build"].get("native_gpu"):
                                r["native_kernel"]["modelos"] = native.compare(
                                    (root / "eval-boot.log").read_text(errors="replace"),
                                    inputs["native_kernel"],
                                    r["native_kernel"]["oracle"],
                                    output_dir=root,
                                )
                    if inputs.get("idle"):
                        from tests.idle import compare

                        r["idle_comparison"] = compare(r["guests"])
                if inputs.get("training_reference", {}).get("after_modelos"):
                    from eval.training import execute as training_reference
                    r["training_reference"] = training_reference(job, inputs["training_reference"])
                for key in ("perf", "capabilities"):
                    if inputs.get(key):
                        verify(inputs[key])
            r["pass_"] = True
    except BaseException as error:
        r["error"] = f"{type(error).__name__}: {error}"
    finally:
        native_state = r.get("native_kernel", {}).get("modelos", {})
        if native_state.get("status") == "pending" and not r["pass_"]:
            native_state.update(status="failed", pass_=False, error=r.get("error"))
        if inputs.get("owned_storage"):
            try:
                r["cleanup"] = cleanup(inputs["owned_storage"], job)
            except Exception as error:
                r.update(pass_=False, cleanup_error=repr(error))
        save(terminal_marker(job), r)
    return 0 if r["pass_"] else 1


def enqueue(job, inputs, wait, commit):
    inputs["framework_commit"] = commit
    save(job / "inputs.json", inputs)
    source = job / "source"
    names = ["paths.toml", "tools/paths.py"] + [
        "eval/" + name
        for name in [
            "job.py",
            "boot.py",
            "native_request.py",
            "build.py",
            "guest.py",
            "memory.py",
            "gates.py",
            "result.py",
            "cold.py",
            "health.py",
            "perf.py",
            "perf_client.py",
            "boundary.py",
            "counters.py",
            "stock.py",
            "process.py",
            "artifacts.py",
            "arrivals.py",
        ]
    ] + [
        "modelos",
        "tests/__init__.py",
        "tests/cpu.py",
        "tests/owner.py",
        "tests/test_boundary.py",
        "kernels/capture/image/esp.py",
        "kernels/capture/image/disk.py",
        # A witness scores its answers with the one agreement module. It lives
        # under bench/ (it is a reporting concern, not job plumbing), and a job
        # freezes only the names it lists, so it must be named here or the
        # witness would import a module the frozen source does not have.
        "bench/agreement.py",
    ]
    if (inputs.get("perf") or inputs.get("lifecycle",{})).get("lifecycle"):
        names += ["eval/lifecycle.py","eval/baselines.py",
                  "eval/strata/bench.py","eval/strata/observe.py","eval/strata/http_client.py"]
    if inputs.get("idle"):
        names.append("tests/idle.py")
    if inputs.get("training_reference"):
        names += [
            "tools/training/reference.py",
            "tools/training/head_backward.py",
            "tools/training/attention_backward.py",
            "tools/training/projection_backward.py",
            "tools/training/backbone.py",
            "tools/training/optimizer.py",
            "tools/training/loss_backward.py",
            "kernels/capture/recording/abi.py",
            "tools/training/lora_pointwise.py",
            "tools/training/lora_strided.py",
            "eval/training.py",
            "tools/training/recipe.json",
            "tools/training/text.txt",
            "eval/baselines.py",
        ]
    native_inputs = inputs.get("native_kernel", {})
    if native_inputs or any(
        inputs.get("build", {}).get(flag)
        for flag in ("source_native", "gpu_relocation")
    ):
        names += [
            "eval/native.py",
            "tests/gpu_native/fixtures.py",
            "tools/training/backward.py",
            "tools/training/optimizer.py",
            "tools/training/head_backward.py",
            "tools/training/attention_backward.py",
            "tools/training/projection_backward.py",
            "tools/training/backbone.py",
            "tools/training/loss_backward.py",
            "kernels/capture/recording/abi.py",
            "tests/gpu_native/optimizer.py",
            "tests/gpu_native/lora_forward.py",
            "tests/gpu_native/lora_pointwise.py",
            "tests/gpu_native/lora_base.py",
            "tests/gpu_native/lora_strided.py",
            "kernels/capture/oracle.py",
            "kernels/capture/linears.py",
            "kernels/capture/image/native_numerics.py",
            "eval/baselines.py",
        ]
        if native_inputs.get("context", {}).get("http_scene"):
            names += ["tests/model_lifecycle.py"]
        if native_inputs.get("attention_inventory"):
            names += ["kernels/capture/attention.py"]
    if inputs.get("source_control"):
        module = importlib.import_module(inputs["source_control"]["module"])
        names += ["eval/source_control.py", str(Path(module.__file__).resolve().relative_to(REPO))]
    if inputs.get("strata_baseline"):
        names += ["eval/strata_baseline.py", "eval/strata/oracle.py", "eval/strata/bench.py",
                  "eval/strata/observe.py", "eval/strata/http_client.py"]
    if inputs.get("offload_oracle"):
        names += ["eval/strata/oracle.py", "eval/strata/bench.py"]
    if inputs.get("native_producer"):
        names += ["eval/producer.py", "kernels/capture/replay.py"]
    if inputs.get('observe_owner'):
        names += ['eval/observe_failure.py',
                  'tests/observe_native_failure_gdb.py', 'tests/owner_progress.py',
                  'tests/support/gpu_observation.py']
    # One checkout, for every job (AGENTS.md: one worktree). A job runs from
    # the workspace itself and records the commit it submitted plus the exact
    # diff, so what it ran is readable without a second copy of the tree. The
    # 1,707 jobs that already hold a `source` copy are raw records and stay.
    source = REPO
    inputs["source_mode"] = "workspace-checkout"
    try:
        diff = subprocess.check_output(
            ["git", "diff", "--no-ext-diff", "--binary", commit, "--"], cwd=REPO, text=True,
            stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError:
        # A commit this checkout does not have (a caller-supplied name): say
        # so in the receipt instead of failing the job for its bookkeeping.
        diff = ""
        inputs["source_diff_unavailable"] = commit
    (job / "framework-source.patch").write_text(diff)
    inputs["source_files"] = names
    save(job / "inputs.json", inputs)
    env = dict(
        os.environ,
        MODELOS_SOURCE_COMMIT=commit,
    )
    command = [sys.executable, str(source / "eval/job.py"), "run", str(job)]
    if os.environ.get("MODELOS_SUPERVISED_JOB") == str(job):
        os.chdir(source)
        os.execve(sys.executable, command, env)
    if wait:
        code = subprocess.call(command, env=env, cwd=source)
        print(job / "done.json", flush=True)
        return code
    with (job / "job.log").open("wb") as log:
        child = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            env=env,
            cwd=source,
        )
    save(
        job / "queued.json",
        dict(pid=child.pid, marker=str(job / "done.json"), source_commit=commit),
    )
    print(job / "done.json", flush=True)
    return 0


def submit(job, suite, wait=False, *, build_dir=BUILD, config=None, loss=0, idle=False, mode="control", case_id=None, reference=None, observe_owner=False, requests=None, request_file=None, reactivated_case=None, policy_object=None):
    """Supervise preparation as well as execution, before staging declared inputs."""
    BASE.mkdir(parents=True, exist_ok=True)
    job = BASE / (suite + "-" + str(time.time_ns())) if str(job) == "auto" else job.resolve()
    if not job.is_relative_to(BASE.resolve()):
        raise ValueError("VM jobs must be under " + str(BASE))
    job.mkdir(exist_ok=False)
    save(
        job / "submission.json",
        dict(
            suite=suite,
            build_dir=str(build_dir.resolve()),
            config=str(config.resolve()) if config else None,
            loss=loss,
            idle=idle,
            mode=mode,
            case_id=case_id,
            reference=str(Path(reference).resolve()) if reference else None,
            observe_owner=observe_owner,
            requests=requests,
            request_file=str(Path(request_file).resolve()) if request_file else None,
            reactivated_case=reactivated_case,
            policy_object=str(Path(policy_object).resolve()) if policy_object else None,
        ),
    )
    command = [sys.executable, str(Path(__file__).resolve()), "supervise", str(job)]
    if wait:
        code = subprocess.call(command)
    else:
        with (job / "job.log").open("wb") as log:
            child = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        save(
            job / "queued.json",
            dict(
                pid=child.pid,
                marker=str(job / "done.json"),
                source_commit=record(suite)["repo_commit"],
            ),
        )
        code = 0
    print(job / "done.json", flush=True)
    return code


def supervise(job):
    from eval.memory import supervise as bounded

    request = json.loads((job / "submission.json").read_text())
    suite = request["suite"]
    loader_mib = 0
    guest_mib = 26624 if suite == "cpu" else 32768
    budget_error = None
    try:
        from eval.memory import payload_memory_mib

        config = json.loads(Path(request["config"]).read_text()) if request.get("config") else {}
        producer = config.get("format") in ("modelos-native-producer-v1", "modelos-captured-producer-v1")
        if producer:
            from eval.producer import guest_command
            loader_mib = payload_memory_mib(guest_command(config))
        elif suite == "perf":
            guest_mib = config.get("guest_memory_mib", guest_mib)
            loader_mib = payload_memory_mib(config.get("payload", []))
        elif suite == "gpu" and config.get("offload_oracle", {}).get("capture"):
            guest_mib = config["offload_oracle"]["capture"].get("memory_mib", guest_mib)
        if suite != "cpu" and not producer and needs_modelos(suite, config):
            manifest = Path(request.get("build_dir", BUILD)) / "build-done.json"
            if manifest.is_file():
                guest_mib = max(guest_mib, json.loads(manifest.read_text()).get("required_memory_mib", guest_mib))
    except (OSError, ValueError, TypeError, AttributeError) as error:
        # Defaults above bound this job; the worker reports the malformed input itself.
        budget_error = repr(error)
    code, memory = bounded(
        job,
        [sys.executable, str(Path(__file__).resolve()), "prepare", str(job)],
        budget_mib=guest_mib + HOST_ALLOWANCE_MIB + loader_mib,
    )
    memory["budget_inputs_error"] = budget_error
    memory["loader_memory_mib"] = loader_mib
    memory["guest_memory_mib"] = guest_mib
    marker = job / "done.json"
    worker_marker = job / "worker-done.json"
    r = (
        json.loads(worker_marker.read_text())
        if worker_marker.exists()
        else record(
            suite, configuration=request, error="Job worker exited before a terminal receipt"
        )
    )
    if code:
        r.update(
            pass_=False,
            error=memory.get("error")
            or r.get("error")
            or "Job worker exited with status " + str(memory.get("worker_returncode", code)),
        )
    r["memory"] = memory
    if code:
        r["tap_recovery"] = []
        for manifest in [*job.glob("*/launcher.json"), *job.glob("*/*/launcher.json")]:
            launch = json.loads(manifest.read_text())
            tap = launch.get("tap", "")
            if not launch.get("tap_removed") and re.fullmatch(r"mev[0-9a-f]{1,12}", tap):
                deletion = subprocess.run(["ip", "link", "del", tap], capture_output=True)
                r["tap_recovery"].append(dict(tap=tap, returncode=deletion.returncode))
    # A kernel OOM kill cannot execute the worker's finally. Retain the
    # supervisor and remove only storage bearing this exact job's ownership.
    for owner in DISK_BASE.glob("submission-*/owner.json"):
        if json.loads(owner.read_text()).get("job") == str(job):
            try:
                r["cleanup"] = cleanup(owner.parent, job)
            except Exception as error:
                r.update(pass_=False, cleanup_error=repr(error))
    from kernels.capture.image.disk import retire_superseded
    configuration = json.loads(Path(request["config"]).read_text()) if request.get("config") else None
    if request.get("build_dir") and needs_modelos(request["suite"], configuration):
        r["image_cleanup"] = retire_superseded(request["build_dir"],finished_job=job)
    save(marker, r)
    return 0 if r["pass_"] else 1


def prepare(job):
    from eval.memory import worker_limit

    worker_limit()
    request = json.loads((job / "submission.json").read_text())
    request.pop("end", None)  # result.save adds receipt metadata, not a preparation argument.
    request["build_dir"] = Path(request["build_dir"])
    if request["config"]:
        request["config"] = Path(request["config"])
    os.environ["MODELOS_SUPERVISED_JOB"] = str(job)
    return prepare_submission(job, wait=True, **request)


def prepare_submission(job, suite, wait=False, *, build_dir=BUILD, config=None, loss=0, idle=False, mode="control", case_id=None, reference=None, observe_owner=False, requests=None, request_file=None, reactivated_case=None, policy_object=None):
    # A requested measurement uses the existing perf queue directly. Suites
    # report independently and cannot precede a scene or replay as implicit gates.
    if suite == "gpu" and config is not None:
        workload = json.loads(config.read_text())
        if any(workload.get(key) for key in ("scene", "replay", "replays", "closed_shapes", "open_rates", "component_shapes", "component_profiles")):
            suite = "perf"
    # Offline GPU producers use the same gpu entry point and queue, before a
    # serving image exists. Their pinned manifest identifies input production.
    if (
        suite == "gpu"
        and config is not None
        and json.loads(config.read_text()).get("format")
        in ("modelos-native-producer-v1", "modelos-captured-producer-v1")
    ):
        suite = "producer"
    if not 0 <= loss <= 100:
        raise ValueError("loss must be a percentage")
    BASE.mkdir(parents=True, exist_ok=True)
    job = (BASE / (suite + "-" + str(time.time_ns()))) if str(job) == "auto" else job.resolve()
    if not job.is_relative_to(BASE.resolve()):
        raise ValueError("VM jobs must be under " + str(BASE))
    job.mkdir(exist_ok=os.environ.get("MODELOS_SUPERVISED_JOB") == str(job))
    r = record(
        suite,
        boundary="CPU protocol fixture"
        if suite == "cpu"
        else "paired offline native context input producer"
        if suite == "producer"
        else "complete text HTTP/SSE TCP; server tokenizer and detokenizer",
    )
    frozen = None
    owned_storage = None
    image_guard = None
    try:
        if r.get("setup_error"):
            raise ValueError(r["setup_error"])
        if suite != "cpu":
            require_disk_headroom()
            if STOP.exists():
                raise ValueError("existing GPU recovery marker blocks new submission snapshots")
        if suite == "boot":
            # The boot entry's own inputs: the mode's wait/claim table, the
            # Image's byte identity and the build's commit. It needs no
            # snapshot, because the receipt proves which Image ran rather
            # than booting a private copy of it.
            from eval.boot import inputs as boot_inputs

            found = boot_inputs(mode, case_id=case_id, reference=reference, observe_owner=observe_owner, requests=requests, request_file=request_file, reactivated_case=reactivated_case, policy_object=policy_object)
            found.update(suite="boot", framework_commit=r["repo_commit"], owned_storage=None)
            return enqueue(job, found, wait, r["repo_commit"])
        if suite == "producer":
            if config is None:
                raise ValueError("Native producer requires a pinned input manifest")
            from eval.producer import freeze

            DISK_BASE.mkdir(parents=True, exist_ok=True)
            owned_storage = Path(tempfile.mkdtemp(prefix="submission-", dir=DISK_BASE))
            save(owned_storage / "owner.json", {"job": str(job)})
            inputs = dict(
                suite=suite,
                boundary=r['boundary'],
                owned_storage=str(owned_storage),
                native_producer=freeze(json.loads(config.read_text()), owned_storage),
            )
            return enqueue(job, inputs, wait, r["repo_commit"])
        perf_config = None
        if suite == "perf":
            if config is None:
                raise ValueError("perf requires --config MANIFEST; see docs/test-plan.md")
            perf_config = json.loads(config.read_text())
            if perf_config.get("engine") == "modelos" and (
                perf_config.get("payload") or perf_config.get("disk")
            ):
                raise ValueError("ModelOS perf boots the canonical build from its NVMe ESP")
        workload = perf_config if perf_config is not None else json.loads(config.read_text()) if config else None
        system_image = needs_modelos(suite, workload)
        uefi = system_image and (suite in ("cpu", "gpu") or suite == "perf")
        build = {}
        if system_image:
            build_dir = build_dir.resolve()
            # A rebuild replaces this directory's files in place (tools/build.py
            # takes `DIR/.build.lock` exclusively). A job links the built kernel
            # and copies the gate library and loadgen, so without the same lock a
            # rebuild that starts mid-copy leaves a job with a newer receipt and
            # older binaries, or a truncated one. Shared, so any number of jobs
            # read concurrently and only a rebuild waits.
            #
            # The boot receipt (`build-done.json`) was retired with the C: a
            # build now writes `runtime-build.json`, which qualifies the Rust
            # archive and names the commit, and `image.json`, which names the
            # Image disk. A build from before that change still has the old
            # receipt, so read it when present and compose the same record from
            # the two files that replaced it when not.
            from tools.paths import build_locks
            with build_locks(build_dir):
                build = build_record(build_dir)
                from eval.rq5_static import text_section
                elf = build_dir/'vmlinux'
                if elf.is_file():
                    build = dict(build, kernel_text_bytes=text_section(str(elf), 'readelf')[1],
                        kernel_text_source=str(elf), kernel_text_boundary='Linked kernel ELF .text section, read under the build lock before submission')
                from kernels.capture.image.disk import retain_images
                image_guard = retain_images(Path(build["disk"]).parent)
                # A job's own copy of the kernel it ran. A hard link is not
                # enough: the build writes its `bzImage` in place, so the
                # inode a job linked to changes under it and every old job
                # reads whatever the newest build left there (278 jobs on one
                # inode by 11-21, `4ca8f338`'s kernel gone). A reflink keeps
                # the bytes without a second allocation where the filesystem
                # has it; a plain copy otherwise.
                kernel = job / "bzImage"
                kernel.unlink(missing_ok=True)
                try:
                    subprocess.run(["cp", "--reflink=auto", build["kernel"], kernel], check=True)
                except (OSError, subprocess.CalledProcessError):
                    shutil.copyfile(build["kernel"], kernel)
                from tools.host_client import build as build_client
                build_client(job)
        else:
            from tools.host_client import build as build_client
            build_client(job)
        oracle = Path(build.get("oracle", str(paths["references"] / "text-reference.json")))
        shutil.copyfile(oracle, job / "oracle.json")
        DISK_BASE.mkdir(parents=True, exist_ok=True)
        owned_storage = Path(tempfile.mkdtemp(prefix="submission-", dir=DISK_BASE))
        save(owned_storage / "owner.json", {"job": str(job)})
        boot_disk = None
        if system_image:
            disk = Path(build["disk"]).resolve()
            frozen = Path(snapshot_file(disk, owned_storage / "image.raw", immutable=True))
            build = dict(build, disk=str(frozen), source_disk=str(disk), kernel=str(job / "bzImage"))
            if uefi and build.get("boot_format")!="uefi-gpt":
                from kernels.capture.image.esp import prepare
                boot_disk = prepare(job / "bzImage", owned_storage / "uefi.raw", frozen)
                build = dict(build, raw_disk=str(frozen), disk=str(boot_disk))
        save(owned_storage / "owner.json", dict(job=str(job),
            image=str(frozen) if frozen else None, firmware=str(boot_disk) if boot_disk else None))
        inputs = dict(uefi=uefi, nvme=uefi, suite=suite, build=build,
            boundary=r["boundary"], owned_storage=str(owned_storage), loss=loss, idle=idle,
            oracle_provenance=build.get("oracle_provenance"))
        if system_image and suite != "perf":
            # Functional CPU/GPU guests boot the same external model Images
            # as perf. Freeze these immutable disks before enqueue too.
            from kernels.capture.image.model_disk import attach_all
            disks = build.get('model_disks') or ([build['model_disk']] if build.get('model_disk') else [])
            # The scene may also own data disks (for example an Expert pack).
            # Model ordinals come first; attach_all preserves scene disk order.
            declared = workload or {}
            native_inputs = attach_all(dict(data_disks=declared.get("data_disks", []),
                artifacts=declared.get("artifacts", [])), disks, insert_scene_inputs=True)
            immutable = {str(Path(row["path"]).resolve()): row.get("immutable", False)
                         for row in native_inputs.get("artifacts", [])}
            inputs["data_disks"] = [dict(row, path=snapshot_file(row["path"],
                owned_storage/("native-model-%d.raw" % index),
                immutable=immutable.get(str(Path(row["path"]).resolve()), False)))
                for index,row in enumerate(native_inputs.get("data_disks",[]))]
            inputs["native_model_inputs"] = dict(native_inputs,data_disks=inputs["data_disks"])
            cache_bytes=(declared.get("witness") or {}).get("cache_bytes",0)
            if cache_bytes:
                # A per-job state volume, never a model/boot Image or a source
                # snapshot. Its written output remains raw job evidence.
                cache=job/"cache-input.raw"
                with cache.open("xb") as volume:volume.truncate(cache_bytes)
                inputs["writable_disks"]=[dict(path=str(cache),bytes=cache_bytes)]

        if suite == "perf":
            if system_image:
                # A many-model scene names several model Images; a single-model scene names one. `attach_all`
                # applies `attach` per disk in device order, so one Image behaves exactly as before.
                from kernels.capture.image.model_disk import attach, attach_all
                disks = build.get('model_disks') or ([build['model_disk']] if build.get('model_disk') else [])
                if len(disks) == 1:
                    perf_config = attach(perf_config, disks[0], insert_scene_inputs=True)
                elif disks:
                    perf_config = attach_all(perf_config, disks, insert_scene_inputs=True)
            inputs["perf"] = freeze_perf(perf_config, owned_storage, job)
        if suite == "gpu" and config is not None:
            capabilities = json.loads(config.read_text())
            source_config=capabilities.pop('source_control',None)
            if source_config is not None:
                from eval.source_control import freeze as freeze_source_control
                inputs['source_control']=freeze_source_control(source_config,owned_storage)
                inputs['boundary']=inputs['source_control']['inputs']['boundary']
            training_samples=capabilities.pop('training_samples',None)
            if training_samples is not None:inputs['training_samples']=training_samples
            strata_config = capabilities.pop("strata_baseline", None)
            if strata_config is not None:
                from eval.strata_baseline import freeze as freeze_strata
                inputs["strata_baseline"] = freeze_strata(strata_config, owned_storage, job)
            lifecycle_config = capabilities.pop("lifecycle", None)
            if lifecycle_config is not None:
                inputs["lifecycle"] = freeze_perf(lifecycle_config, owned_storage, job)
            training_config = capabilities.pop("training_reference", None)
            if training_config is not None:
                from tools.training.reference import freeze as freeze_training

                inputs["training_reference"] = freeze_training(training_config, owned_storage)
            offload_config = capabilities.pop("offload_oracle", None)
            if offload_config is not None:
                if STOP.exists():
                    raise RuntimeError(
                        "Offload source oracle deferred: existing GPU recovery marker " + str(STOP)
                    )
                from eval.strata.oracle import freeze as freeze_source_oracle

                inputs["offload_oracle"] = freeze_source_oracle(offload_config, owned_storage)
            native_config = capabilities.pop("native_kernel", None)
            if native_config is not None:
                import importlib

                native = importlib.import_module("eval.native")
                inputs["native_kernel"] = native.freeze(native_config, owned_storage)
            if capabilities or (
                native_config is None and offload_config is None and training_config is None and lifecycle_config is None and strata_config is None and source_config is None and training_samples is None
            ):
                inputs["capabilities"] = freeze_capabilities(capabilities, owned_storage, job)
        return enqueue(job, inputs, wait, r["repo_commit"])
    except BaseException as error:
        r["error"] = repr(error)
        if owned_storage is not None:
            try:
                r["cleanup"] = cleanup(owned_storage, job)
            except Exception as cleanup_error:
                r["cleanup_error"] = repr(cleanup_error)
        save(terminal_marker(job), r)
        print(job / "done.json", flush=True)
        return 1
    finally:
        if image_guard is not None:image_guard.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["run", "guest", "supervise", "prepare"])
    p.add_argument("job", type=Path)
    p.add_argument("--side", choices=["modelos", "current", "cpu", "modelos-spin", "cpu-spin"])
    p.add_argument("--cold", action="store_true")
    p.add_argument("--boot-adapter", action="store_true")
    a = p.parse_args()
    if a.action == "supervise":
        raise SystemExit(supervise(a.job))
    if a.action == "prepare":
        raise SystemExit(prepare(a.job))
    if a.action == "run":
        if os.environ.get("MODELOS_JOB_HOST_LIMIT"):
            from eval.memory import worker_limit

            worker_limit()
        raise SystemExit(run(a.job))
    raise SystemExit(0 if guest(a.job, a.side, a.cold, boot_adapter=a.boot_adapter)["pass_"] else 1)
