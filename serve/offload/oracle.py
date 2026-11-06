# SPDX-License-Identifier: MIT
"""Untimed original-worker offload reference, called by the unified GPU queue.

The input producer packages the existing Linux/Strata runtime. It never boots
a guest. Only job.py calls execute(), under the same queue as every GPU suite.
"""

import argparse
import fcntl
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import time

from serve.eval.artifacts import tree_digest, snapshot_file, snapshot_tree
from serve.eval.guest import launch, vendor, STOP, SetupError
from serve.eval.result import digest, save


PYTHON = Path("state/image/opt/strata/terminal/python/bin/python3")
ENGINE = "0.1.45.3-linux-x86_64-cuda-cuda13"
BOUNDARY = (
    "Original packaged Strata worker; native token-ID pipe, no TCP; "
    "untimed 128/128 C1 source oracle only, not ModelOS acceptance or performance"
)


def prepare(output, disk, *, immutable_disk=False, runtime=None):
    """Package existing inputs without changing the model or baseline setup."""
    # Claim this path atomically before validation/copying; cleanup must never
    # remove another concurrent producer's existing output directory.
    output.mkdir(parents=True, exist_ok=False)
    try:
        return _prepare(output, disk, immutable_disk=immutable_disk, runtime=runtime)
    except BaseException:
        if output.exists():
            shutil.rmtree(output)
        raise


def _prepare(output, disk, *, immutable_disk, runtime):
    state = Path("/workspaces/build/core-strata")
    if runtime is not None:
        previous = Path(runtime["bundle"])
        if tree_digest(previous) != runtime["sha256"]:
            raise ValueError("Changed reusable runtime")
        snapshot_tree(previous, output, immutable=True, existing=True)
    else:
        shutil.copytree(Path("/workspaces/build/perf/root"), output / "root", symlinks=True)
        for path in [
            Path("source"),
            Path("image/opt/strata/terminal/python"),
            Path("image/opt/strata/components/engine") / ENGINE,
        ]:
            shutil.copytree(state / path, output / "state" / path, symlinks=True)
        shutil.copy2(state / "tools/boot/vmlinuz-6.12.113+deb13-amd64", output / "kernel")
    # This root is exported read-only. Mount targets must exist BEFORE boot;
    # guest mkdir cannot create them on the immutable 9p root filesystem.
    (output / "root/out").mkdir(exist_ok=True)
    # Reused files are hardlinks. Replace private metadata/archive names before
    # writing them so the original immutable runtime is never modified.
    (output / "model-config.json").unlink(missing_ok=True)
    shutil.copy2(
        "/workspaces/models/strata-resident/iq3_s/model-config.json",
        output / "model-config.json",
    )
    init = output / "init-root"
    shutil.copytree(state / "init", init, symlinks=True)
    script = (init / "init").read_text()
    old = "mount -t 9p -o trans=virtio,version=9p2000.L,msize=512000,cache=loose workspace /sysroot/workspaces || poweroff -f"
    assert script.count(old) == 1
    script = script.replace(old, old.replace("cache=loose workspace", "cache=loose,ro workspace"))
    old = "chroot /sysroot /bin/bash /workspaces/build/core-strata/job.sh"
    assert script.count(old) == 1
    script = script.replace(
        old,
        "mkdir -p /sysroot/out\n"
        "mount -t 9p -o trans=virtio,version=9p2000.L,msize=512000,cache=loose "
        "offloadout /sysroot/out || poweroff -f\n"
        "chroot /sysroot /bin/bash /out/guest.sh",
    )
    (init / "init").write_text(script)
    (output / "init.cpio.gz").unlink(missing_ok=True)
    subprocess.run(
        [
            "bash",
            "-c",
            'cd "$1";find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -n -1 > "$2"',
            "bash",
            str(init),
            str(output / "init.cpio.gz"),
        ],
        check=True,
    )
    shutil.rmtree(init)
    # The immutable bundle contains only the runtime, not another model pack.
    # The existing submission snapshot is the only temporary disk copy.
    return dict(
        bundle=str(output), sha256=tree_digest(output), disk=str(disk), disk_sha256=digest(disk),
        immutable_disk=immutable_disk,
        immutable_runtime=True,
    )


def freeze(config, storage):
    source, disk = Path(config["bundle"]).resolve(), Path(config["disk"]).resolve()
    if not source.is_dir() or tree_digest(source) != config["sha256"]:
        raise ValueError("Missing or changed offload source runtime bundle")
    if not disk.is_relative_to("/workspaces") or not disk.is_file():
        raise ValueError("Offload source timing disk must stay on the local Workspace volume")
    target, frozen_disk = storage / "offload-runtime", storage / "offload-pack.raw"
    immutable_runtime = config.get("immutable_runtime", False)
    if type(immutable_runtime) is not bool:
        raise ValueError("immutable_runtime must be a producer boolean")
    snapshot_tree(source, target, immutable=immutable_runtime)
    if tree_digest(target) != config["sha256"]:
        raise ValueError("Offload source runtime changed while freezing")
    immutable = config.get("immutable_disk", disk.name == config["disk_sha256"] + ".raw")
    if type(immutable) is not bool:
        raise ValueError("immutable_disk must be a producer boolean")
    snapshot_file(disk, frozen_disk, config["disk_sha256"], immutable=immutable)
    return dict(
        bundle=str(target),
        sha256=config["sha256"],
        disk=str(frozen_disk),
        disk_sha256=config["disk_sha256"],
        source_bundle=str(source),
        source_disk=str(disk),
    )


def validate_reference(row):
    for name in ["input_ids", "output_ids"]:
        ids = row[name]
        if len(ids) != 128 or any(type(token) is not int or token < 0 for token in ids):
            raise ValueError("Original worker did not produce exactly128 valid " + name)
    if (
        not isinstance(row["text"], str)
        or not row["text"]
        or not isinstance(row["output_text"], str)
    ):
        raise ValueError("Original worker source text is missing")


def execute(job, config):
    """Acquire source tokens, releasing the GPU before the next queue item."""
    bundle, disk = Path(config["bundle"]), Path(config["disk"])
    if tree_digest(bundle) != config["sha256"] or digest(disk) != config["disk_sha256"]:
        raise ValueError("Frozen offload source inputs changed")
    root = job / "offload-source"
    root.mkdir()
    shutil.copy2(Path(__file__).parents[1] / "core/strata-bench.py", root / "bench.py")
    command = [
        str(Path("/workspaces") / PYTHON),
        "/out/bench.py",
        "--state",
        "/workspaces/state",
        "--out",
        "/out",
        "--model-config",
        "/workspaces/model-config.json",
        "--mode",
        "matrix",
        "--shape",
        "128:128:1",
        "--resident-required",
        "--headroom-gib",
        "0.5",
        "--prefill",
        "512",
        "--slots",
        "4",
        "--slot-context",
        "8192",
        "--context",
        "8192",
    ]
    (root / "guest.sh").write_text(
        "set -euo pipefail\nulimit -c 0\nulimit -l unlimited\n"
        "export HOME=/tmp/oracle-home TMPDIR=/tmp PYTHONDONTWRITEBYTECODE=1\n"
        'mkdir -p "$HOME"\n' + shlex.join(command) + "\n"
    )
    payload = [
        "qemu-system-x86_64",
        "-kernel",
        str(bundle / "kernel"),
        "-initrd",
        str(bundle / "init.cpio.gz"),
        "-append",
        "console=ttyS0 panic=-1 efi=noruntime",
        "-virtfs",
        f"local,path={bundle / 'root'},mount_tag=perfroot,security_model=none,readonly=on",
        "-virtfs",
        f"local,path={bundle},mount_tag=workspace,security_model=none,readonly=on",
        "-virtfs",
        f"local,path={root},mount_tag=offloadout,security_model=none",
    ]
    result = dict(pass_=False, diagnostic=True, boundary=BOUNDARY)
    try:
        with Path("/workspaces/gpu.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with launch(payload, root, profile="offload", timing_disk=disk, lock_held=True) as vm:
                deadline = time.monotonic() + 420
                while True:
                    log = (root / "eval-boot.log").read_text(errors="replace")
                    if "STRATA_JOB_EXIT=0" in log:
                        break
                    if (
                        "STRATA_JOB_EXIT=" in log
                        or vm.poll() is not None
                        or time.monotonic() > deadline
                    ):
                        raise RuntimeError("Offload source oracle failed: " + log[-3000:])
                    time.sleep(0.05)
        if vendor() != 0x10DE:
            raise RuntimeError("Real GPU vendor changed after offload source oracle")
        row = json.loads((root / "oracle-128.json").read_text())
        validate_reference(row)
        if not (root / "COMPLETE").is_file():
            raise ValueError("Original worker did not drain and close")
        if tree_digest(bundle) != config["sha256"] or digest(disk) != config["disk_sha256"]:
            raise ValueError("Offload source inputs changed during execution")
        result.update(
            pass_=True,
            reference=str(root / "oracle-128.json"),
            reference_sha256=digest(root / "oracle-128.json"),
            input_tokens=128,
            output_tokens=128,
            worker_sha256=digest(
                bundle / "state/image/opt/strata/components/engine" / ENGINE / "strata"
            ),
            runtime_sha256=config["sha256"],
            configuration_sha256=digest(root / "config.json"),
            model_configuration_sha256=digest(bundle / "model-config.json"),
        )
    except Exception as error:
        result["error"] = repr(error)
        if vendor() == 0xFFFF:
            STOP.write_text("Real vendor ffff after offload oracle; last guest " + str(root) + "\n")
        elif STOP.exists():
            # An existing host-recovery boundary forbids another guest. Keep
            # its provenance intact; a prevented launch is no CUDA verdict.
            result["health_not_run"] = "Existing GPU recovery marker: " + str(STOP)
        else:
            from serve.eval.health import health, HealthSetupError

            try:
                result["health"] = health(job)
            except (HealthSetupError, SetupError) as setup:
                result["health_not_run"] = str(setup)
            except Exception as fault:
                result["health_error"] = repr(fault)
                STOP.write_text(
                    "Stock CUDA health failed after offload oracle; last guest " + str(root) + "\n"
                )
        raise
    finally:
        try:
            result["vendor_after"] = hex(vendor())
        except OSError as error:
            result.update(pass_=False, vendor_error=repr(error))
        save(root / "done.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Package existing offload oracle inputs; no VM launch"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--disk", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--immutable-disk", action="store_true", help="Promise no host writes to this pinned model pack")
    parser.add_argument("--runtime-config", type=Path, help="Reuse an immutable runtime from a prior producer configuration")
    args = parser.parse_args(argv)
    previous = json.loads(args.runtime_config.read_text())["offload_oracle"] if args.runtime_config else None
    config = dict(offload_oracle=prepare(args.output.resolve(), args.disk.resolve(), immutable_disk=args.immutable_disk, runtime=previous))
    # Configuration is an input, not a result envelope: save() adds an end
    # timestamp, which the GPU suite would interpret as another capability.
    temporary = args.config.with_suffix(args.config.suffix + ".next")
    temporary.write_text(json.dumps(config, indent=2) + "\n")
    temporary.replace(args.config)


if __name__ == "__main__":
    main()
