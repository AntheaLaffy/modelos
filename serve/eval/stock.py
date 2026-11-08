"""Accepted stock guest preparation, shared by oracle/capture adapters.

This preserves the frozen baseline setup; it never launches or queues a guest.
"""

import lzma
import os
import re
from pathlib import Path
import shutil
import subprocess


INIT = Path("/workspaces/modelos/baselines/stock-init")
MODULES = Path("/workspaces/modelos/baselines/stock-root/usr/lib/modules")


def initial_script(text):
    # perflocal belonged to the retired lane-local init. Every current worker
    # uses its own absolute job path through the existing workspace mount.
    return "\n".join(line for line in text.splitlines()
        if "perflocal" not in line and not line.startswith("mkdir -p /sysroot/workspaces/")) + "\n"


def prepare(job):
    root = job / "init-root"
    shutil.copytree(INIT, root, symlinks=True, copy_function=os.link)
    for name in ["failover", "net_failover", "virtio_net"]:
        (root / (name + ".ko")).unlink(missing_ok=True)
        (root / (name + ".ko")).write_bytes(
            lzma.decompress(next(MODULES.rglob(name + ".ko.xz")).read_bytes())
        )
    script = initial_script((root / "init").read_text())
    script = script.replace(
        "ip link set lo up",
        "ip link set lo up\ninsmod /failover.ko\ninsmod /net_failover.ko\ninsmod /virtio_net.ko\nip addr add 10.0.2.15/24 dev eth0\nip link set eth0 up\nip route add default via 10.0.2.2",
    )
    script = script.replace(
        " NVreg_DynamicPowerManagement=0x00 NVreg_RestrictProfilingToAdminUsers=0", ""
    )
    script = re.sub(r"(?m)^chroot /sysroot /bin/bash .+$", "chroot /sysroot /bin/bash " + str(job / "guest.sh"), script)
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
        "/workspaces/modelos/toolchain/boot/vmlinuz-6.12.113+deb13-amd64",
        "-initrd",
        str(job / "init.cpio.gz"),
        "-append",
        "console=ttyS0 panic=-1 efi=noruntime",
        "-virtfs",
        "local,path=/workspaces/modelos/baselines/stock-root,mount_tag=perfroot,security_model=none,readonly=on",
        "-virtfs",
        "local,path=/workspaces,mount_tag=workspace,security_model=none",
    ]
