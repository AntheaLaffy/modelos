# Frozen evaluation launcher (plan v2)

All new measured guests use `guest.py`. It accepts an existing QEMU argv as a
boot-payload adapter, removes its CPU/RAM/network/disk/firmware/VFIO policy, and
supplies one setup for Linux and ModelOS:

- `small`: 8 vCPUs, each pinned to its matching host CPU0–7.
- `offload`: 20 vCPUs, each pinned to its matching host CPU0–19.
- Both: 32768 MiB, default clocks/power, q35/KVM, current GPU/Thunderbolt VFIO
  devices, tap/vhost-net and direct guest TCP at `10.0.2.15` (host `10.0.2.2`).
- QEMU main/I/O workers and visible vhost workers: CPUs20–23. The client must
  use `client_affinity()` or an external `taskset -c 20-23`.
- One local-NVMe raw timing disk, read-only, cache=none, aio=io_uring,
  one iothread, four queues of1024. This identical disk policy is used for both
  profiles/OSes. Default: the existing IQ3_S image in `/var/tmp/modelos-disk-tier`.

```python
import sys
sys.path.insert(0, '/workspaces/repository')
from serve.eval.guest import launch

# old_argv supplies only kernel/initrd/append, virtfs and loader devices.
# If an outer flock already owns gpu.lock, explicitly pass lock_held=True.
with launch(old_argv, run_dir, profile='small', lock_held=True) as vm:
    wait_for_service(vm.host, 7373)   # direct TCP; no localhost forwarded port
    vm.verify()                     # includes actual vhost-worker affinity
    with vm.client_affinity():
        measure(vm.host, 7373)
```

Use `vm.run_dir/'eval-boot.log'` for readiness/console output, `vm.pid` for host
accounting and `vm.close()` for teardown. `poll/wait/terminate/kill` are available
for existing runners. `launcher.json` records the full command, load, actual
vCPU/I/O/vhost TIDs and affinities, real PCI vendor and cleanup. The launcher
pins vCPUs before releasing their initial preboot state; it never suspends an
active workload. A cpuset, missing capability/device or invisible vhost worker
is an error, not a silently degraded configuration. Call `verify()` after the
NIC is ready. Context exit, SIGINT and SIGTERM remove the temporary tap and
restore modified affinities. The caller still writes its own success/failure
end marker and ensures one queued GPU job per lane.

CLI: `guest.py --profile small --run-dir /workspaces/LANE/RUN
--command-json boot-argv.json [--lock-held] [--client COMMAND ...]`.
Existing QEMU argv remains input compatibility only; the command actually
executed and reported always comes from this module. Guest kernel builds must
support at least8/20 CPUs: current 4-CPU ModelOS kernels need rebuilding.

For final runs the coordinator runs `quiet-host.sh --log DIR -- COMMAND ...`
**on g485 outside the Workspace**. It refuses other lanes/builds/VMs, stops the
specified apt/fwupd/motd timers, records and waits for load1<0.5, and restores
timer activity after the command, including failures/signals. Cordon/uncordon
is a separate coordinator step. This script has not changed host settings from
inside the Workspace. The coordinator must stop other lanes and prevent new
ones from starting for the whole final-run interval.

The initial post-udev B64 pair is a setup check, not a quiet-host final table.
Its change from historical results combines vCPU count, pinning, RAM, network
and removal of the host loop; it cannot causally isolate the loop's tok/s cost.
