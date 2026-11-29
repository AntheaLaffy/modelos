"""Existing read-only per-file mincore/DONTNEED cold boundary."""

import ctypes
import os

libc = ctypes.CDLL(None, use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_long,
]
libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]


def resident(fd, size):
    # File-page accounting must not reserve a checkpoint/disk-sized process
    # address range. Each page-aligned window bounds both the VA and vector.
    pages = (size + 4095) // 4096
    present = 0
    window = 64 << 20
    for offset in range(0, size, window):
        length = min(window, size-offset)
        p = libc.mmap(None, length, 0, 2, fd, offset)
        if p == ctypes.c_void_p(-1).value:
            raise OSError(ctypes.get_errno(), "mmap mincore")
        try:
            count = (length + 4095) // 4096
            vector = (ctypes.c_ubyte * count)()
            if libc.mincore(p, length, vector):
                raise OSError(ctypes.get_errno(), "mincore")
            present += sum(value & 1 for value in vector)
        finally:
            libc.munmap(p, length)
    return present, pages


def evict(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        size = os.fstat(fd).st_size
        before, pages = resident(fd, size)
        # Newly prepared initrds may still have dirty pages. Publish those
        # bytes before requesting eviction; otherwise DONTNEED retains them.
        os.fdatasync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        after, _ = resident(fd, size)
        return dict(path=str(path), pages=pages, resident_before=before, resident_after=after,
                    fully_evicted=after == 0)
    finally:
        os.close(fd)


def execute(job, inputs):
    """Repeat the existing perf adapter in fresh guests, with one request each."""
    import json
    from pathlib import Path
    from eval.perf import execute as performance
    from eval.result import save

    config = inputs.get("perf") or inputs["lifecycle"]
    samples = config["cold_start"].get("samples", 5)
    rows = []
    for index in range(samples):
        sample = job / f"cold-{index}"
        sample.mkdir()
        cfg = dict(config)
        cfg["cold_sample"] = cfg.pop("cold_start")
        child = dict(inputs, perf=cfg)
        save(sample / "inputs.json", child)
        measured = performance(sample, child)
        rows.append(dict(measured["cold_start"], sample=index, directory=str(sample)))
        save(job / "cold-start.json", dict(diagnostic=True, samples=rows))
    result = dict(pass_=True, diagnostic=True, cold_start=rows,
        boundary="Fresh canonical guests; QEMU process start to first observed 128/1 HTTP/SSE token, plus guest-resume-subtracted time. File-page residency and output differences are observations.")
    save(job / "perf-done.json", result)
    return result


def sample_files(config, payload, disk, job):
    """Evict the actual boot files and timing disk before QEMU starts."""
    from pathlib import Path
    import json

    from eval.guest import local_timing_copy
    files = [Path(disk)] if disk else []
    files.extend(Path(volume["path"]) for volume in config.get("data_disks",[]))
    for index, argument in enumerate(payload[:-1]):
        if argument in ("-kernel", "-initrd"):
            files.append(Path(payload[index+1]))
    files.extend(Path(path) for path in config["cold_sample"].get("files", []))
    files=[local_timing_copy(path) for path in files]
    files.extend(Path(row["local"]) for row in config.get("local_read_inputs",[]))
    # Keep every file observation on disk rather than retaining hundreds of
    # thousands of dictionaries through each fresh guest and its siblings.
    receipt=job/"cold-files.jsonl"
    result=dict(receipt=str(receipt),files=0,pages=0,resident_before=0,resident_after=0,fully_evicted=True)
    with receipt.open("w") as output:
        for path in dict.fromkeys(files):
            entries=path.rglob("*") if path.is_dir() else [path]
            for entry in entries:
                if entry.is_file() and not entry.is_symlink():
                    row=evict(entry)
                    output.write(json.dumps(row)+"\n")
                    result["files"]+=1
                    for key in ("pages","resident_before","resident_after"):
                        result[key]+=row[key]
                    result["fully_evicted"] &= row["fully_evicted"]
    return result


BOOT_MARKERS = dict(firmware_boot_manager="BdsDxe: loading", role_entry="ROLE_BOOT",
                    role_ram="ROLE_RAM", role_acpi="ROLE_ACPI", role_cores="ROLE_READY fixed",
                    role_mailbox="ROLE_STEP_MAILBOX_PASS", role_high_ram="ROLE_HIGH_RAM_OBJECT_PASS",
                    image_disk="STRATA_NVME GPT", image_metadata="phase=image_metadata",
                    gpu_protocol="M3_BOOT_PROTOCOL_PASS", gpu_boot="phase=gpu_boot_restore",
                    native_image="ROLE_NATIVE_IMAGE_RESTORE_PASS", native_acceptance="phase=native_acceptance",
                    model_loaded="M6_NATIVE_MODEL_LOADED", text_ready="ROLE_TEXT_READY",
                    text_owner="phase=text_owner", nic_ready="ROLE_NIC_READY",
                    owner_connections="OWNER_CONNECTIONS",
                    serve_ready="SERVE_READY")


def watch_markers(log, markers=BOOT_MARKERS, limit_s=600):
    """Host monotonic time at which each boot marker first reaches the serial
    log, polled every 2 ms. Splits the guest part into firmware, kernel and
    role time on the host clock; an observation only."""
    import threading
    import time

    seen = {}
    def run():
        offset, tail, end = 0, "", time.monotonic() + limit_s
        while len(seen) < len(markers) and time.monotonic() < end:
            try:
                with open(log, "rb") as stream:
                    stream.seek(offset)
                    chunk = stream.read()
            except OSError:
                chunk = b""
            now = time.monotonic_ns()
            if chunk:
                offset += len(chunk)
                tail = tail[-64:] + chunk.decode(errors="replace")
                for name, marker in markers.items():
                    if name not in seen and marker in tail:
                        seen[name] = now
            time.sleep(0.002)
    threading.Thread(target=run, daemon=True).start()
    return seen


def phases(log):
    """Retain nested spans as observations; elapsed values must not be summed."""
    import re

    spans = [dict(kind=kind, phase=phase, elapsed_ns=int(elapsed),
                  total_ns=int(total) if total else None)
        for kind, phase, elapsed, total in re.findall(
            r"ROLE_(STARTUP|RESTORE|MODEL_ACTIVATE) phase=(\S+) elapsed_ns=(\d+)(?: total_ns=(\d+))?", log)]
    for zero_bytes, zero_ns, copy_bytes, copy_ns in re.findall(
        r"ROLE_RESTORE_COPY zero_bytes=(\d+) zero_ns=(\d+) copy_bytes=(\d+) copy_ns=(\d+)", log):
        spans.extend([dict(kind="RESTORE_COPY", phase="zero", elapsed_ns=int(zero_ns), bytes=int(zero_bytes), total_ns=None),
                      dict(kind="RESTORE_COPY", phase="copy", elapsed_ns=int(copy_ns), bytes=int(copy_bytes), total_ns=None)])
    for slot, size, elapsed, read_ns, crc_ns in re.findall(
        r"ROLE_NATIVE_IMAGE_RESTORE_PASS slot=(\d+) source_bytes=(\d+) move_ops=1 crc_cpu_ops=1 fenced=1 elapsed_ns=(\d+) read_ns=(\d+) crc_ns=(\d+)", log):
        for phase, duration in (("restore",elapsed),("read",read_ns),("crc",crc_ns)):
            spans.append(dict(kind="NATIVE_IMAGE",phase=phase,elapsed_ns=int(duration),
                              bytes=int(size),slot=int(slot),total_ns=None))
    for contexts, elapsed in re.findall(r"ROLE_TEXT_READY contexts=(\d+) elapsed_ns=(\d+)", log):
        spans.append(dict(kind="TEXT", phase="tokenizer_init", elapsed_ns=int(elapsed), contexts=int(contexts), total_ns=None))
    return spans


def run_client(job, cfg, activation):
    """Send the first request without a reference request or cache-reset warmup."""
    import json
    from pathlib import Path
    import time
    from eval.boundary import measure, original_worker
    from eval.result import save

    with Path(cfg["corpus"]).open() as corpus:
        case = next(case for line in corpus if (case := json.loads(line)) and len(case["input_ids"]) == 128)
    case = dict(case, output_tokens=1)
    engine = cfg["engine"]
    backend = "sglang" if engine.startswith("sglang") or engine in ("modelos", "modelos-control") else "vllm"
    first = []
    measured, tokens = measure(activation["base"], [case], 128, 1,
        job / "cold-harness.jsonl", "cold-start", backend=backend,
        model_name=activation["served_model"], token_ids=engine != "llamacpp",
        cache_policy="preflushed", on_first_token=first.append,
        endpoint_override=cfg.get("http_endpoint"))
    complete = time.monotonic_ns()
    resources=None
    if cfg.get("lifecycle"):
        from eval.lifecycle import control
        from urllib.parse import urlsplit
        host=urlsplit(activation["base"]).hostname
        resources=control(f"http://{host}:{cfg['lifecycle'].get('control_port',8002)}",'/resources')
    # Baseline reference runs after the cold measurement. Its one-token case
    # can be frozen as the independent original-worker input to ModelOS.
    if engine not in ("modelos", "modelos-control"):
        reference = dict(case, **original_worker(activation["base"], case,
            backend=backend, model_name=activation["served_model"], token_ids=engine != "llamacpp"))
        save(job / "cold-reference.json", reference)
    else:
        reference = case
    expected = reference.get("output_ids")
    actual = tokens[0]
    differences = (abs(len(expected)-len(actual))+sum(a!=b for a,b in zip(expected,actual))
                   if expected is not None and actual is not None else None)
    launcher = json.loads(Path(activation["launcher"]).read_text())
    start = launcher["qemu_start_monotonic_ns"]
    resumed = launcher["guest_resume_monotonic_ns"]
    observed = first[0] if first else None
    process_start = activation.get("process_start_observed_monotonic_ns")
    row = dict(process_start_observed_to_first_ns=observed-process_start if observed and process_start else None,
        process_start_observed_monotonic_ns=process_start,
        process_timing_boundary="Host serial-observed pre-exec marker to first visible HTTP/SSE text; 2ms marker polling plus serial/scheduling delay; includes readiness polling and request dispatch.",
        qemu_to_first_ns=observed-start if observed else None,
        guest_resume_to_first_ns=observed-resumed if observed else None,
        qemu_initialization_ns=resumed-start, qemu_to_complete_ns=complete-start,
        qemu_initialization=launcher.get("qemu_initialization"),
        completed=measured["protocol_completed"], first_token_observations=len(first),
        output_ids=actual, output_text=measured["output_texts"][0],
        token_mismatches=differences,
        token_mismatch_rate=differences/max(len(expected),len(actual)) if differences is not None and max(len(expected),len(actual)) else None,
        text_mismatch=measured["output_texts"][0]!=reference["output_text"] if "output_text" in reference else None,
        reference_boundary=reference.get("reference_boundary"),
        post_request_resources=resources,
        resource_boundary="Target process tree immediately after completed cold request, before untimed reference; observer is outside cold token timing. Shared RSS mappings counted conservatively.")
    return dict(pass_=measured["protocol_completed"], diagnostic=True, cold_start=row)
