"""Build the offline GPU input producer from the two canonical source lines.

This is an input bootstrap, never a second serving implementation or baseline.
It replaces the sole canonical kernel under its normal build lock. Sources
are read from the shared checkout; firmware stays local and captures use the
existing queued producer adapter.
"""

import fcntl
from contextlib import contextmanager
import json
import os
from pathlib import Path
from tools.paths import paths
import shutil
import time
import subprocess

from eval.result import save
from kernels.capture.image.source import source_tree

ROOT = Path(__file__).resolve().parents[2]


@contextmanager
def owner_capacity_source(source, patch):
    """Overlay only our producer adapter, then restore it under the source lock."""
    subprocess.run(["git", "-C", str(source), "apply", str(patch)], check=True)
    try:
        yield
    finally:
        subprocess.run(["git", "-C", str(source), "apply", "-R", str(patch)], check=True)


def prepare(output, firmware, ptxas, captured=None):
    output = output.resolve()
    if not output.is_relative_to(Path("/workspaces")):
        raise ValueError("Producer artifacts must stay on the local Workspace volume")
    owner = output / ".native-producer-owned"
    if output.exists() and any(output.iterdir()) and not owner.is_file():
        raise ValueError("Choose an empty or producer-owned artifact directory")
    output.mkdir(parents=True, exist_ok=True)
    if not owner.exists():
        owner.write_text("modelos-native-producer-v1\n")
    if owner.read_text() != "modelos-native-producer-v1\n":
        raise ValueError("Invalid producer artifact ownership marker")
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        canonical = paths['build'].resolve()
        canonical.mkdir(parents=True, exist_ok=True)
        with (canonical / '.build.lock').open('a') as kernel_lock:
            fcntl.flock(kernel_lock, fcntl.LOCK_EX)
            return build(output, firmware.resolve(), ptxas.resolve(strict=True), captured)


def build(output, firmware, ptxas, captured=None):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()

    def committed(name):
        return subprocess.check_output(["git", "show", commit + ":" + name], cwd=ROOT)

    pins = dict(
        line.split("=", 1)
        for line in committed("kernels/capture/environment/sources.env").decode().splitlines()
        if line and not line.startswith("#")
    )
    public = json.loads(committed("kernels/capture/environment/pins.json"))
    result = dict(
        pass_=False,
        diagnostic=True,
        boundary="offline producer build; no GPU capture, replay or native Step pass",
    )
    receipt = output / "build-done.json"
    receipt.unlink(missing_ok=True)
    (output / "producer.json").unlink(missing_ok=True)
    working = paths['build'].resolve()
    generated = working / 'modelos-producer'
    generated.mkdir(parents=True, exist_ok=True)
    generation = time.time_ns()
    try:
        tools = paths["toolchain"] / "usr"
        env = dict(os.environ)
        env.update(
            PATH=f"{tools}/lib/llvm-19/bin:{tools}/bin:"
            + env["PATH"],
            HOSTCFLAGS=f"-I{tools}/include",
            HOSTLDFLAGS=f"-L{tools}/lib/x86_64-linux-gnu",
            BISON_PKGDATADIR=str(paths["toolchain"] / "usr/share/bison"),
        )
        fw = {}
        for name in ("gsp_ga10x.bin", "ucodes_ga10x.bin"):
            file = firmware / "nvidia/615.78.08" / name
            if not file.is_file():
                raise ValueError("Missing local extracted firmware: " + str(file))
            fw[name] = str(file)
        result["provenance"] = dict(
            modelos=commit,
            linux=pins["LINUX_COMMIT"],
            nvidia=public["nvidia"]["commit"],
            firmware=fw,
            ptxas=str(ptxas),
        )
        # Source files remain in the one checkout. Only build-generated input
        # metadata is staged alongside the canonical kernel objects.
        adapter = generated / "producer-input.h"
        adapter.write_text('#include "' + str(ROOT/'kernels/capture/replay.h') + '"\n' +
                           ("" if captured is None else
                            '#define MODELOS_CAPTURED_PRODUCER 1\n#include "' + str(ROOT/'kernels/capture/captured.h') + '"\n'))
        if captured is not None:
            captured = Path(captured).resolve(strict=True)
            shutil.copyfile(captured / "state-data.h", generated / "state-data.h")
            result["provenance"]["captured_resources"] = str(captured)
        env['KCFLAGS'] = env.get('KCFLAGS', '') + ' -I' + str(generated)
        result['provenance']['modelos_source_directory'] = str(ROOT)
        linux = paths["sources"] / "linux"
        nvidia = paths["sources"] / "nvidia-capture"
        linux.parent.mkdir(parents=True, exist_ok=True)
        nvidia.parent.mkdir(parents=True, exist_ok=True)
        with (
            (linux.parent / ".linux-build.lock").open("a") as linux_lock,
            (nvidia.parent / ".nvidia-capture-build.lock").open("a") as nv_lock,
            (output / "build.log").open("wb") as log,
        ):
            fcntl.flock(linux_lock, fcntl.LOCK_EX)
            fcntl.flock(nv_lock, fcntl.LOCK_EX)
            source_tree(linux, pins)
            source_tree(
                nvidia,
                dict(LINUX_URL=public["nvidia"]["url"], LINUX_COMMIT=public["nvidia"]["commit"]),
            )

            def run(arguments):
                subprocess.run(
                    list(map(str, arguments)),
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )

            with owner_capacity_source(nvidia, ROOT / "kernel/capture/owner-capacity.patch"):
                # Build only the open OS-independent RM object used by capture.
                run(
                    [
                        "taskset",
                        "-c",
                        "20-23",
                        "make",
                        "-C",
                        nvidia,
                        "-j4",
                        "kernel-open/nvidia/nv-kernel.o_binary",
                    ]
                )
                old_receipt = working/'build-done.json'
                if old_receipt.exists():
                    shutil.copyfile(old_receipt, output/f'previous-build-{generation}.json')
                # The producer is not a serving Image. Invalidate serving reuse
                # before replacing its config or kernel, including on failure.
                save(old_receipt, dict(pass_=False, mode='native-producer',
                     generation=generation, kernel=str(working/'arch/x86/boot/bzImage')))
                shutil.copyfile(ROOT / "kernel/capture/config", working / ".config")
                run(
                    [
                        linux / "scripts/config",
                        "--file",
                        working / ".config",
                        "--set-str",
                        "EXTRA_FIRMWARE_DIR",
                        firmware,
                    ]
                )
                make = [
                    "taskset",
                    "-c",
                    "20-23",
                    "make",
                    "-C",
                    linux,
                    "O=" + str(working),
                    "LLVM=1",
                    "MODELOS_REPOSITORY=" + str(ROOT),
                    "MODELOS_NVIDIA_SOURCE=" + str(nvidia),
                    "PTXAS=" + str(ptxas),
                    "IGNORE_CC_MISMATCH=1",
                ]
                run([*make, "olddefconfig"])
                run([*make, "-j4", "bzImage", "vmlinux"])
                shutil.copyfile(working/'.config', output/'config')
            for repo, pin in [(linux, pins["LINUX_COMMIT"]), (nvidia, public["nvidia"]["commit"])]:
                if (
                    subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], cwd=repo, text=True
                    ).strip()
                    != pin
                    or subprocess.check_output(
                        ["git", "status", "--porcelain"], cwd=repo, text=True
                    ).strip()
                ):
                    raise ValueError("Producer sources changed during build")
        result.update(
            pass_=True,
            kernel=str(working / "arch/x86/boot/bzImage"),
        )
        manifest = dict(
            format="modelos-native-producer-v1" if captured is None else "modelos-captured-producer-v1",
            kernel=result["kernel"],
            provenance=result["provenance"],
            canonical_build=str(working), build_generation=generation,
        )
        save(output / "producer.json", manifest)
        return output / "producer.json"
    except BaseException as error:
        result["error"] = repr(error)
        raise
    finally:
        # The next serving build replaces this same canonical build in place.
        result['canonical_build'] = str(working)
        save(receipt, result)
