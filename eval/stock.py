"""Accepted stock guest preparation, shared by oracle/capture adapters.

This preserves the frozen baseline setup; it never launches or queues a guest.
"""

import lzma
import os
import re
from pathlib import Path
from tools.paths import paths
import shutil
import shlex
import subprocess


INIT = paths["stock_init"]
MODULES = paths["stock_root"] / "usr/lib/modules"


def initial_script(text):
    # perflocal belonged to the retired lane-local init. Every current worker
    # uses its own absolute job path through the existing workspace mount.
    return "\n".join(line for line in text.splitlines()
        if "perflocal" not in line and not line.startswith("mkdir -p /sysroot/workspaces/")) + "\n"


def prepare(job, *, disk_mount=None, switch_root=False, data_mounts=(), read_roots=(), external_roots=()):
    root = job / "init-root"
    shutil.copytree(INIT, root, symlinks=True, copy_function=os.link)
    for name in ["failover", "net_failover", "virtio_net"]:
        (root / (name + ".ko")).unlink(missing_ok=True)
        (root / (name + ".ko")).write_bytes(
            lzma.decompress(next(MODULES.rglob(name + ".ko.xz")).read_bytes())
        )
    script = initial_script((root / "init").read_text())
    from eval.guest import local_timing_copy
    import json
    source=Path(__file__).resolve().parents[1]
    originals=[paths["stock_root"],*([source,*map(Path,read_roots)] if read_roots else [])]
    originals=list(dict.fromkeys(p.resolve() for p in originals))
    originals=[p for p in originals if not any(p!=other and p.is_relative_to(other) for other in originals)]
    # The root remains the first entry consumed by the init construction.
    originals.remove(paths["stock_root"].resolve())
    originals.insert(0,paths["stock_root"].resolve())
    copies=[dict(source=str(p.resolve()),local=str(local_timing_copy(p))) for p in dict.fromkeys(originals)]
    workspace=(paths["local_timing"]/"inputs"/paths["workspace"].relative_to("/")
               if read_roots else paths["workspace"])
    workspace.mkdir(parents=True,exist_ok=True)
    root_copy=Path(copies[0]["local"])
    for name in ["workspaces","run","var/tmp"]:
        (root_copy/name).mkdir(parents=True,exist_ok=True)
    (root_copy/paths["local_timing"].relative_to("/")).mkdir(parents=True,exist_ok=True)
    (root_copy/paths["models"].relative_to("/")).mkdir(parents=True,exist_ok=True)
    # A writable job share carries control/results. Keep frozen source on
    # NVMe even when that job mount shadows its subtree in the input mirror.
    commands=[]
    if read_roots and source.is_relative_to(job):
        commands+=["mkdir -p /sysroot/run/modelos-source",
                   "mount --bind /sysroot"+str(source)+" /sysroot/run/modelos-source || poweroff -f"]
    if read_roots:
        commands+=["mount -t 9p -o trans=virtio,version=9p2000.L,msize=512000,cache=loose job /sysroot"+str(job)+" || poweroff -f"]
    if read_roots and source.is_relative_to(job):
        commands+=["mount --bind /sysroot/run/modelos-source /sysroot"+str(source)+" || poweroff -f"]
    commands+=["mkdir -p /sysroot"+str(paths["local_timing"]),
               "mount -t 9p -o trans=virtio,version=9p2000.L,msize=512000,cache=loose,ro localtiming /sysroot"+str(paths["local_timing"])+" || poweroff -f",
               # Model checkpoints live on the local NVMe (quote 325), read-only and once.
               "mkdir -p /sysroot"+str(paths["models"]),
               "mount -t 9p -o trans=virtio,version=9p2000.L,msize=512000,cache=loose,ro models /sysroot"+str(paths["models"])+" || poweroff -f"]
    # Declared bundles outside the workspace/models shares (for example an
    # upstream server under /local-nvme/assets) need their own read-only mount.
    shared=[paths['workspace'],paths['models'],paths['local_timing'],paths['stock_root']]
    external=[]
    for entry in map(Path,[*read_roots,*external_roots]):
        entry=entry.resolve()
        if any(entry.is_relative_to(Path(base).resolve()) for base in shared):continue
        external.append(entry if entry.is_dir() else entry.parent)
    external=list(dict.fromkeys(external))
    external=[p for p in external if not any(p!=other and p.is_relative_to(other) for other in external)]
    exports=[dict(source=str(p),tag='read'+str(i)) for i,p in enumerate(external)]
    for export in exports:
        target=export['source'];(root_copy/target.lstrip('/')).mkdir(parents=True,exist_ok=True)
        destination=shlex.quote('/sysroot'+target)
        commands+=["mkdir -p "+destination,
                   "mount -t 9p -o trans=virtio,version=9p2000.L,msize=512000,cache=loose,ro "+export['tag']+" "+destination+" || poweroff -f"]
    script=script.replace("echo PERF_DRIVER_READY","\n".join(commands)+"\necho PERF_DRIVER_READY")
    # The mount point is an empty directory in the local namespace; the
    # actual writable job files are exported independently below it.
    (workspace/job.relative_to(paths["workspace"])).mkdir(parents=True,exist_ok=True)
    (job/"local-read-inputs.json").write_text(json.dumps(dict(roots=copies,workspace=str(workspace),exports=exports),indent=2)+"\n")
    mounts=([("vda",disk_mount)] if disk_mount else [])+[(disk["device"],disk["mount"]) for disk in data_mounts]
    if mounts:
        modules=("virtio_blk","mbcache","jbd2","crc16","crc32c_generic","ext4")
        for name in modules:
            (root/(name+".ko")).unlink(missing_ok=True)
            (root/(name+".ko")).write_bytes(lzma.decompress(next(MODULES.rglob(name+".ko.xz")).read_bytes()))
        loads="\n".join("insmod /"+name+".ko || poweroff -f" for name in modules)
        # Mount destinations belong to the exported local workspace, which
        # contains declared read roots rather than the entire remote tree.
        for _,mount in mounts:
            target=Path(mount)
            if target.is_relative_to(paths["workspace"]):
                (workspace/target.relative_to(paths["workspace"])).mkdir(parents=True,exist_ok=True)
            else:
                (root_copy/target.relative_to("/")).mkdir(parents=True,exist_ok=True)
        commands="\n".join("mkdir -p /sysroot"+str(mount)+"\nmount -t ext4 -o ro,noload /dev/"+device+" /sysroot"+str(mount)+" || poweroff -f" for device,mount in mounts)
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


def payload(job, *, kernel_args=()):
    """The existing accepted stock boot payload; guest.py supplies all setup."""
    import json
    mirror=json.loads((job/"local-read-inputs.json").read_text())
    root_copy=next(row["local"] for row in mirror["roots"] if row["source"]==str(paths["stock_root"].resolve()))
    return [
        "qemu-system-x86_64",
        "-kernel",
        str(paths["stock_kernel"]),
        "-initrd",
        str(job / "init.cpio.gz"),
        "-append",
        " ".join(("console=ttyS0 panic=-1 efi=noruntime", *kernel_args)),
        "-virtfs",
        f"local,path={root_copy},mount_tag=perfroot,security_model=none,readonly=on",
        "-virtfs",
        f"local,path={mirror['workspace']},mount_tag=workspace,security_model=none",
        "-virtfs",
        f"local,path={job},mount_tag=job,security_model=none",
        "-virtfs",
        f"local,path={paths['local_timing']},mount_tag=localtiming,security_model=none,readonly=on",
        "-virtfs",
        f"local,path={paths['models']},mount_tag=models,security_model=none,readonly=on",
        *[item for export in mirror.get('exports',[]) for item in ('-virtfs',
            f"local,path={export['source']},mount_tag={export['tag']},security_model=none,readonly=on")],
    ]
