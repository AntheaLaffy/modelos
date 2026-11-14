"""Offline native-context capture inside the one queued VM framework.

The resulting pair is an input artifact, never a native kernel or serving pass.
No guest is created except through guest.py with the existing small profile.
"""

import fcntl
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import re
import time

from eval.guest import STOP, launch, vendor
from eval.result import save
from tools.paths import paths
from serve.hw.m3.compile_boot import compile, records


def kernel_identity(path):
    stat=Path(path).stat()
    return dict(device=stat.st_dev,inode=stat.st_ino,bytes=stat.st_size,modified_ns=stat.st_mtime_ns)


@contextmanager
def canonical_lease(config,required=False):
    """Retain the sole kernel, not a private copied version, through both boots."""
    with ExitStack() as held:
        if config.get('canonical_build'):
            canonical=Path(config['canonical_build']).resolve()
            if canonical!=paths['build'].resolve():raise ValueError('Producer must use the canonical kernel build')
            for name in [canonical.parent/(canonical.name+'.lock'),canonical/'.build.lock']:
                stream=held.enter_context(name.open('a'));fcntl.flock(stream,fcntl.LOCK_SH)
            receipt=json.loads((canonical/'build-done.json').read_text())
            if (not receipt.get('pass_') or receipt.get('mode')!='native-producer'
                or receipt.get('generation')!=config['build_generation']
                or Path(receipt['kernel']).resolve()!=Path(config['kernel']).resolve()):
                raise ValueError('Canonical producer kernel was replaced before submission')
        elif required:
            raise ValueError('Producer execution requires a retained canonical build generation')
        if config.get('kernel_identity') and kernel_identity(config['kernel'])!=config['kernel_identity']:
            raise ValueError('Canonical producer kernel was replaced after queue admission')
        yield


def freeze(config, storage):
    if config.get('format') == 'modelos-vllm8b-rotary-producer-v1':
        import importlib
        return importlib.import_module('serve.gpu-native.rotary_producer').freeze(config,storage)
    if config.get("format") not in ("modelos-native-producer-v1", "modelos-captured-producer-v1"):
        raise ValueError("Unsupported native producer manifest")
    source = Path(config["kernel"]).resolve(strict=True)
    with canonical_lease(config):
        # The Workspace has one kernel binary. Queueing retains its published
        # generation and byte identity, never creates another physical copy.
        frozen=dict(config,kernel=str(source),kernel_identity=kernel_identity(source))
    if config.get("payload"):
        from eval.artifacts import snapshot_file

        payload = storage / "captured-payload.bin"
        frozen["payload"] = snapshot_file(config["payload"], payload, immutable=True)
    return frozen


READY = re.compile(
    r"M3_CAPTURE_READY tape=([0-9a-f]+) bytes=(\d+) records=(\d+) dropped=(\d+) "
    r"low_used=(\d+) high_used=(\d+) allocations=(\d+) frees=(\d+) exhaustions=(\d+) rm_linked=1"
)


def guest_command(config):
    """The same loader list drives QEMU and its host-memory reservation."""
    command = [
        "qemu-system-x86_64",
        "-kernel",
        config["kernel"],
        "-append",
        "nokaslr console=ttyS0 earlyprintk=serial,ttyS0,115200 panic=-1",
    ]
    if config.get("payload"):
        payload = Path(config["payload"])
        reserved = (payload.stat().st_size + 4095) // 4096 * 4
        command[4] += f" memmap={reserved}K$0x100000000"
        command += ["-device", f"loader,file={payload},addr=0x100000000,force-raw=on"]
    return command


def capture(root, config):
    root.mkdir()
    command = guest_command(config)
    with paths["gpu_lock"].open("a") as reservation:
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


def execute(job,config):
    if config.get('format')=='modelos-vllm8b-rotary-producer-v1':
        import importlib
        return importlib.import_module('serve.gpu-native.rotary_producer').execute(job,config)
    with canonical_lease(config,required=True):
        return _execute(job,config)


def _execute(job,config):
    root = job / "native-producer"
    root.mkdir()
    result = dict(
        pass_=False,
        diagnostic=True,
        consumer_pass=False,
        full_native_step=False,
        boundary="paired idle RM context input production; no native kernel launch",
        provenance=config.get("provenance", {}),
        captures=[],
    )
    try:
        result["stage"] = "capture"
        for index in range(2):
            result["captures"].append(capture(root / str(index), config))
            if vendor() == 0xFFFF:
                raise RuntimeError("Native input producer device reports vendor ffff")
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
        result["plan"] = dict(result["plan"], path=str(root / "plan.bin"))
        result["pass_"] = True
        return result
    except BaseException as error:
        result["error"] = repr(error)
        # launch() has already exited QEMU/VFIO before checking health. A guest
        # error alone never creates a shared stop condition.
        if vendor() == 0xFFFF:
            STOP.write_text("Native producer vendor ffff; last guest " + str(root) + "\n")
        elif result["stage"] == "capture":
            from eval.health import HealthSetupError, HealthFailure, health

            try:
                result["health"] = health(job)
            except HealthSetupError as setup:
                result["health_not_run"] = str(setup)
            except HealthFailure as failure:
                result["health_error"] = repr(failure)
                STOP.write_text(
                    "Stock CUDA health failed after native producer; last guest " + str(root) + "\n"
                )
            except Exception as failure:
                result["health_error"] = repr(failure)
        raise
    finally:
        save(root / "done.json", result)
