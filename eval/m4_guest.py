#!/usr/bin/env python3
"""Run Motivation M4 (eval/m4_uvm.py) in a short stock Linux guest with the GPU.

The guest is the stock baseline guest that eval.health starts (the same initrd,
driver setup and QEMU command), with more memory for the 4 GiB unified-memory
case. /workspaces is mounted in the guest, so the runner compiles
eval/m4_uvm.cu there with the vendor toolkit and writes its receipt directory
under the job directory. A new job directory is required, so a retry never
repeats or overwrites a run.
"""
import argparse
import fcntl
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.paths import paths  # noqa: E402
from eval.guest import launch  # noqa: E402
from eval.health import initrd, qemu  # noqa: E402

NVCC = paths["venvs"] / "perf-vllm/lib/python3.12/site-packages/nvidia/cu13/bin/nvcc"


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--run", type=Path, required=True, help="a new job directory")
    a.add_argument("--sizes", default="256,1024,4096", help="MiB, comma-separated")
    a.add_argument("--repeats", type=int, default=5)
    a.add_argument("--memory", type=int, default=16384, help="guest memory, MiB")
    a.add_argument("--deadline", type=int, default=1800, help="seconds")
    a.add_argument("--dry-run", action="store_true", help="print the guest command without building or booting")
    args = a.parse_args()
    run = args.run.resolve()
    script = f"""set -u
export PATH=/usr/bin:/bin:{NVCC.parent}
rc=0
python3 {paths['repository']}/eval/m4_uvm.py --out {run}/receipt --nvcc {NVCC} --sizes {args.sizes} --repeats {args.repeats} > {run}/m4.log 2>&1 || rc=$?
echo $rc > {run}/m4.exit
"""
    if args.dry_run:
        print(script, end='')
        return 0
    run.mkdir(parents=True, exist_ok=False)
    initrd(run, script, ["failover", "net_failover", "virtio_net"],
           driver=True, network="10.0.2.15/24")
    with paths["gpu_lock"].open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with launch(qemu(run, memory=args.memory), run, profile="small", lock_held=True) as vm:
            deadline = time.monotonic() + args.deadline
            while not (run / "m4.exit").exists():
                if vm.poll() is not None or time.monotonic() > deadline:
                    break
                time.sleep(1)
    # The initrd holds copies of the driver files; the receipt and logs stay.
    (run / "init.cpio.gz").unlink(missing_ok=True)
    shutil.rmtree(run / "init-root", ignore_errors=True)
    status = (run / "m4.exit").read_text().strip() if (run / "m4.exit").exists() else "none"
    print("m4 exit", status)
    return 0 if status == "0" else 1


if __name__ == "__main__":
    raise SystemExit(main())
