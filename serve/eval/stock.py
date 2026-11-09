"""Accepted stock guest preparation, shared by oracle/capture adapters.

This preserves the frozen baseline setup; it never launches or queues a guest.
"""

import lzma
import os
import re
from pathlib import Path
from tools.paths import paths
import shutil
import subprocess


INIT = paths["stock_init"]
MODULES = paths["stock_root"] / "usr/lib/modules"


def initial_script(text):
    # perflocal belonged to the retired lane-local init. Every current worker
    # uses its own absolute job path through the existing workspace mount.
    return "\n".join(line for line in text.splitlines()
        if "perflocal" not in line and not line.startswith("mkdir -p /sysroot/workspaces/")) + "\n"


def prepare(job, *, disk_mount=None, switch_root=False, data_mounts=()):
    root = job / "init-root"
    shutil.copytree(INIT, root, symlinks=True, copy_function=os.link)
    for name in ["failover", "net_failover", "virtio_net"]:
        (root / (name + ".ko")).unlink(missing_ok=True)
        (root / (name + ".ko")).write_bytes(
            lzma.decompress(next(MODULES.rglob(name + ".ko.xz")).read_bytes())
        )
    script = initial_script((root / "init").read_text())
    mounts=([("vda",disk_mount)] if disk_mount else [])+[(disk["device"],disk["mount"]) for disk in data_mounts]
    if mounts:
        modules=("virtio_blk","mbcache","jbd2","crc16","crc32c_generic","ext4")
        for name in modules:
            (root/(name+".ko")).unlink(missing_ok=True)
            (root/(name+".ko")).write_bytes(lzma.decompress(next(MODULES.rglob(name+".ko.xz")).read_bytes()))
        loads="\n".join("insmod /"+name+".ko || poweroff -f" for name in modules)
        commands="\n".join("mount -t ext4 -o ro,noload /dev/"+device+" /sysroot"+str(mount)+" || poweroff -f" for device,mount in mounts)
        script=script.replace("echo PERF_DRIVER_READY",loads+"\n"+commands+"\necho PERF_DRIVER_READY")
    script = script.replace(
        "ip link set lo up",
        "ip link set lo up\ninsmod /failover.ko\ninsmod /net_failover.ko\ninsmod /virtio_net.ko\nip addr add 10.0.2.15/24 dev eth0\nip link set eth0 up\nip route add default via 10.0.2.2",
    )
    script = script.replace(
        " NVreg_DynamicPowerManagement=0x00 NVreg_RestrictProfilingToAdminUsers=0", ""
    )
    # A baseline's open-loop queue must not inherit init's small descriptor
    # allowance. Use the guest kernel's actual capacity for every Linux worker,
    # and retain both limits in its boot log for before/after attribution.
    script = re.sub(
        r"(?m)^chroot /sysroot /bin/bash .+$",
        lambda _: (
            'printf "BASELINE_NOFILE before soft=%s hard=%s\\n" "$(ulimit -Sn)" "$(ulimit -Hn)"\n'
            'ulimit -n "$(cat /proc/sys/fs/nr_open)"\n'
            'printf "BASELINE_NOFILE after soft=%s hard=%s\\n" "$(ulimit -Sn)" "$(ulimit -Hn)"\n'
            "chroot /sysroot /bin/bash " + str(job / "guest.sh")
        ),
        script,
    )
    if switch_root:
        script=script.replace('chroot /sysroot /bin/bash '+str(job/'guest.sh'),
            'cp /bin/busybox /sysroot/run/busybox\nexec /bin/busybox switch_root /sysroot /bin/bash '+str(job/'guest.sh'))
    (root / "init").unlink()
    (root / "init").write_text(script)
    (root / "init").chmod(0o755)
    subprocess.run(
        [
            "bash",
            "-c",
            'cd "$1";find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -n -1 > "$2"',
            "bash",
            str(root),
            str(job / "init.cpio.gz"),
        ],
        check=True,
    )


def payload(job):
    """The existing accepted stock boot payload; guest.py supplies all setup."""
    return [
        "qemu-system-x86_64",
        "-kernel",
        str(paths["stock_kernel"]),
        "-initrd",
        str(job / "init.cpio.gz"),
        "-append",
        "console=ttyS0 panic=-1 efi=noruntime",
        "-virtfs",
        f"local,path={paths['stock_root']},mount_tag=perfroot,security_model=none,readonly=on",
        "-virtfs",
        "local,path=/workspaces,mount_tag=workspace,security_model=none",
    ]
