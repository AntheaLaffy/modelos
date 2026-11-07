"""Offline native-context capture inside the one queued VM framework.

The resulting pair is an input artifact, never a native kernel or serving pass.
No guest is created except through guest.py with the existing small profile.
"""

import fcntl
import json
from pathlib import Path
import re
import shutil
import time

from serve.eval.guest import STOP, launch, vendor
from serve.eval.result import digest, save
from serve.hw.m3.compile_boot import compile, records


def freeze(config, storage):
    if config.get("format") not in ("modelos-native-producer-v1", "modelos-captured-producer-v1"):
        raise ValueError("Unsupported native producer manifest")
    source = Path(config["kernel"]).resolve(strict=True)
    if not source.is_file() or not 0 < source.stat().st_size <= 256 << 20:
        raise ValueError("Native producer requires a regular kernel image up to 256 MiB")
    pin = config["kernel_sha256"]
    if digest(source) != pin:
        raise ValueError("Changed native producer kernel")
    provenance = config["provenance"]
    if any(
        not re.fullmatch(r"[0-9a-f]{40}", provenance.get(name, ""))
        for name in ("modelos", "linux", "nvidia")
    ):
        raise ValueError("Native producer requires all three source revisions")
    target = storage / "producer-bzImage"
    shutil.copyfile(source, target)
    if digest(target) != pin or digest(source) != pin:
        raise ValueError("Native producer kernel changed while freezing")
    target.chmod(0o444)
    frozen = dict(config, kernel=str(target))
    if config["format"] == "modelos-captured-producer-v1":
        from serve.eval.artifacts import snapshot_file

        payload = storage / "captured-payload.bin"
        snapshot_file(config["payload"], payload, config["payload_sha256"], immutable=True)
        frozen["payload"] = str(payload)
    return frozen


READY = re.compile(
    r"M3_CAPTURE_READY tape=([0-9a-f]+) bytes=(\d+) records=(\d+) dropped=(\d+) "
    r"low_used=(\d+) high_used=(\d+) allocations=(\d+) frees=(\d+) exhaustions=(\d+) rm_linked=1"
)


def capture(root, config):
    root.mkdir()
    if digest(config["kernel"]) != config["kernel_sha256"]:
        raise ValueError("Frozen native producer kernel changed")
    command = [
        "qemu-system-x86_64",
        "-kernel",
        config["kernel"],
        "-append",
        "nokaslr console=ttyS0 earlyprintk=serial,ttyS0,115200 panic=-1",
    ]
    if config.get("format") == "modelos-captured-producer-v1":
        payload = Path(config["payload"])
        if digest(payload) != config["payload_sha256"]:
            raise ValueError("Frozen captured input changed")
        reserved = (payload.stat().st_size + 4095) // 4096 * 4
        command[4] += f" memmap={reserved}K$0x100000000"
        command += ["-device", f"loader,file={payload},addr=0x100000000,force-raw=on"]
    with Path("/workspaces/gpu.lock").open("a") as reservation:
        fcntl.flock(reservation, fcntl.LOCK_EX)
        with launch(command, root, profile="small", lock_held=True) as vm:
            deadline = time.monotonic() + 180
            while True:
                log = (root / "eval-boot.log").read_text(errors="replace")
                ready = list(READY.finditer(log))
                marker = (
                    "M3_GENERIC_CAPTURE_PASS "
                    if config.get("format") == "modelos-captured-producer-v1"
                    else "MODELOS_NATIVE_CONTEXT_READY "
                )
                if ready and marker in log:
                    if len(ready) != 1 or marker not in log:
                        raise ValueError("Ambiguous or missing native producer handoff")
                    values = [int(ready[0][1], 16), *map(int, ready[0].groups()[1:])]
                    address, size, records, dropped, low, high, allocated, freed, exhausted = values
                    if (
                        address != 0x600000000
                        or not 0 < size <= 2 << 30
                        or not records
                        or dropped
                        or exhausted
                        or not allocated
                        or low > 512 << 20
                        or high > 2 << 30
                    ):
                        raise ValueError("Incomplete or unsafe native producer recording")
                    tape = root / "tape.bin"
                    reply = vm.qmp(
                        "human-monitor-command",
                        {"command-line": f"pmemsave 0x{address:x} {size} {json.dumps(str(tape))}"},
                    )
                    if reply or not tape.is_file() or tape.stat().st_size != size:
                        raise ValueError("Incomplete native producer RAM recording")
                    return dict(
                        tape=str(tape),
                        sha256=digest(tape),
                        bytes=size,
                        records=records,
                        low_used=low,
                        high_used=high,
                        allocations=allocated,
                        frees=freed,
                        dropped=0,
                        exhaustions=0,
                    )
                if (
                    "MODELOS_NATIVE_CAPTURE_FAIL " in log
                    or "Kernel panic" in log
                    or vm.poll() is not None
                    or time.monotonic() >= deadline
                ):
                    raise RuntimeError("Native input producer failed: " + log[-3000:])
                time.sleep(0.05)


def execute(job, config):
    root = job / "native-producer"
    root.mkdir()
    result = dict(
        pass_=False,
        diagnostic=True,
        consumer_pass=False,
        full_native_step=False,
        boundary="paired idle RM context input production; no native kernel launch",
        provenance=config["provenance"],
        captures=[],
    )
    try:
        result["stage"] = "capture"
        for index in range(2):
            result["captures"].append(capture(root / str(index), config))
            if vendor() != 0x10DE:
                raise RuntimeError("Invalid real vendor after native input producer")
        result["stage"] = "compile"
        left, right = (Path(x["tape"]) for x in result["captures"])
        options = (
            dict(literal_reads=True)
            if config.get("format") == "modelos-captured-producer-v1"
            else {}
        )
        result["plan"] = compile(left, root / "plan.bin", full=True, peer=right, **options)
        if config.get("format") == "modelos-captured-producer-v1":
            owners = [
                [data for _, _, _, kind, data in records(tape) if kind == 41]
                for tape in (left, right)
            ]
            if len(owners[0]) != 1 or owners[0] != owners[1]:
                raise ValueError("Producer pair contains no equal owner reservation")
        elif not result["plan"]["native_context"]:
            raise ValueError("Producer pair contains no admitted native context")
        result["plan_sha256"] = digest(root / "plan.bin")
        result["pass_"] = True
        return result
    except BaseException as error:
        result["error"] = repr(error)
        # launch() has already exited QEMU/VFIO before checking health. A guest
        # error alone never creates a shared stop condition.
        if vendor() == 0xFFFF:
            STOP.write_text("Native producer vendor ffff; last guest " + str(root) + "\n")
        elif result["stage"] == "capture":
            from serve.eval.health import HealthSetupError, health

            try:
                result["health"] = health(job)
            except HealthSetupError as setup:
                result["health_not_run"] = str(setup)
            except Exception as failure:
                result["health_error"] = repr(failure)
                STOP.write_text(
                    "Stock CUDA health failed after native producer; last guest " + str(root) + "\n"
                )
        raise
    finally:
        save(root / "done.json", result)
