"""Stock CUDA health used only by the unified job controller."""

import fcntl
import json
import lzma
import os
import shutil
import subprocess
import time
from pathlib import Path
from tools.paths import paths
from serve.eval.guest import launch
from serve.eval.stock import initial_script


class HealthSetupError(RuntimeError):
    """The health guest could not be prepared; no GPU verdict was observed."""


class HealthFailure(RuntimeError):
    """The stock guest reached CUDA and observed a failure or stopped responding."""


BASE = paths["jobs"]
ROOT = paths["stock_root"]
INIT = paths["stock_init"]
KERNEL = str(paths["stock_kernel"])
DISK = str(paths["default_disk"])


def initrd(run, script, modules, driver=False, network=None):
    root = run / "init-root"
    omit = [] if driver else ["nvidia.ko", "nvidia-uvm.ko", "drm.ko", "smoke.cubin", "reference"]
    shutil.copytree(
        INIT, root, symlinks=True, copy_function=os.link, ignore=shutil.ignore_patterns(*omit)
    )
    for name in modules:
        src = next((ROOT / "usr/lib/modules").rglob(name + ".ko.xz"))
        (root / (name + ".ko")).unlink(missing_ok=True)
        (root / (name + ".ko")).write_bytes(lzma.decompress(src.read_bytes()))
    init = initial_script((root / "init").read_text())
    init = init[: init.index("insmod /drm.ko")]
    init += "\n".join("insmod /" + m + ".ko" for m in modules) + "\n"
    if network:
        init += f"ip addr add {network} dev eth0\nip link set eth0 up\n"
    if driver:
        original = initial_script((INIT / "init").read_text())
        init += 'for arg in $(cat /proc/cmdline); do case "$arg" in hw_relaxed=*) hw_relaxed=${arg#*=};; esac; done\n'
        setup = original[
            original.index("insmod /drm.ko") : original.index("echo PERF_DRIVER_READY")
        ]
        init += setup.replace(
            "NVreg_DynamicPowerManagement=0x00",
            "NVreg_DynamicPowerManagement=0x00 NVreg_EnablePCIERelaxedOrderingMode=${hw_relaxed:-0}",
        )
    init += f"chroot /sysroot /bin/bash {run}/job.sh\necho HW_EXIT=$?\npoweroff -f\n"
    (root / "init").unlink()
    (root / "init").write_text(init)
    (root / "init").chmod(0o755)
    (run / "job.sh").write_text(script)
    with (run / "init.cpio.gz").open("wb") as out:
        subprocess.run(
            [
                "bash",
                "-c",
                'cd "$1"; find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -n -1',
                "bash",
                str(root),
            ],
            stdout=out,
            check=True,
        )


def qemu(run, memory=2048):
    return [
        "qemu-system-x86_64",
        "-machine",
        "q35,accel=kvm",
        "-cpu",
        "host",
        "-smp",
        "4",
        "-m",
        str(memory),
        "-nodefaults",
        "-display",
        "none",
        "-serial",
        "stdio",
        "-no-reboot",
        "-monitor",
        "none",
        "-kernel",
        KERNEL,
        "-initrd",
        str(run / "init.cpio.gz"),
        "-append",
        "console=ttyS0 panic=-1",
        "-virtfs",
        f"local,path={ROOT},mount_tag=perfroot,security_model=none,readonly=on",
        "-virtfs",
        f"local,path={paths['workspace']},mount_tag=workspace,security_model=none",
        "-virtfs",
        f"local,path={run},mount_tag=perflocal,security_model=none",
    ]


def health(job, *, recovery=False):
    # Another short stock guest after VFIO reset; no existing guest is resumed.
    root = job / "health"
    root.mkdir()
    libs = str(paths["venvs"] / "perf-sglang/lib/python3.12/site-packages")
    script = f"""set -eu
export LD_LIBRARY_PATH={libs}/nvidia/cu13/lib:{libs}/torch/lib:/usr/lib
{paths['venvs']}/perf-sglang/bin/python - <<'PY'
import json
from pathlib import Path
witness=Path('{root}/health.json')
def report(**value):
    partial=witness.with_name(witness.name+'.next')
    partial.write_text(json.dumps(value))
    partial.replace(witness)
try:
    import torch
except Exception as error:
    report(pass_=False,stage='setup',error=repr(error))
    raise
Path('{root}/cuda-started').write_text('stock CUDA operation entered\n')
try:
    a=torch.full((32,32),2.,device='cuda');b=torch.full((32,32),3.,device='cuda');c=a@b
    torch.cuda.synchronize();assert torch.equal(c.cpu(),torch.full((32,32),192.))
except Exception as error:
    report(pass_=False,stage='cuda',error=repr(error))
    raise
report(pass_=True,stage='cuda')
PY
"""
    try:
        initrd(
            root,
            script,
            ["failover", "net_failover", "virtio_net"],
            driver=True,
            network="10.0.2.15/24",
        )
    except (OSError, StopIteration, ValueError, subprocess.CalledProcessError) as error:
        raise HealthSetupError("Missing pinned stock health inputs: " + repr(error)) from error
    with paths["gpu_lock"].open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with launch(
            qemu(root), root, profile="small", lock_held=True, recovery_health=recovery
        ) as vm:
            deadline = time.monotonic() + 90
            while not (root / "health.json").exists():
                if vm.poll() is not None or time.monotonic() > deadline:
                    detail = "Stock health guest exited or timed out; see " + str(root / "eval-boot.log")
                    if (root / "cuda-started").exists():
                        raise HealthFailure(detail)
                    raise HealthSetupError("No CUDA operation was reached. " + detail)
                time.sleep(0.1)
    result = json.loads((root / "health.json").read_text())
    if result.get("stage") == "setup":
        raise HealthSetupError("Stock health Python setup failed: " + str(result.get("error")))
    if not result.get("pass_"):
        raise HealthFailure("Stock CUDA operation failed: " + str(result.get("error")))
    # QEMU has exited. These per-job initrds contain the same large driver files;
    # keep the small health witness and regenerate the initrd if needed again.
    if result.get("pass_") and root.resolve().is_relative_to(BASE):
        (root / "init.cpio.gz").unlink(missing_ok=True)
        shutil.rmtree(root / "init-root")
    return result
