# g485 DiskPressure from ModelOS data in a container's /tmp, 2026-11-03

- Owner: the coordinator, ModelOS the coordinator.
- Status: recovered at 21:50 UTC; lanes restarted; the lost `/tmp` data was not recovered.

## Impact

At 19:53 UTC g485 entered DiskPressure and the `modelos-vfio` Workspace pod died. Its replacement was
evicted thirteen times, and every ModelOS lane in the Workspace stopped for about two hours. Failed jobs
in `agent-duties` on g485 from that window were not assessed. The node's other Running pods were the two
seaweedfs pods. Everything in the container's own layer was lost, including `/tmp/modelos-perf` (1.2 TiB of
Flash-Next checkpoints, GGUF files and the perf lane's local raw results). `/workspaces` and committed
results are intact.

## Cause and contributing process failure

`/tmp/modelos-perf` held 1.2 TiB in the container's writable layer on g485's root disk, not on the PVC.
The core lane then wrote a 142 GB pack image to `/tmp/modelos-core-strata`, taking the root disk to 93%,
below the kubelet's eviction threshold. the coordinator's checks only watched `df /workspaces` and never the node's
root disk, and three PVC expansions treated the symptom. The Workspace has no `ephemeral-storage` limit,
and the lanes had no rule against large data outside `/workspaces`. Moving lanes into the Workspace at
19:34 UTC meant the pod's death also stopped them, which had not happened while they ran on Windows.

After eviction, a detached kernel loop device kept the file and its overlay pinned: `du` and `lsof` showed
385 GB against `df`'s 1.6 TB, and `losetup -d` could not release it because the ext4 on that loop device was
still alive with no visible holder. During diagnosis the coordinator first told the operator that its own Longhorn
expansion snapshots had filled g485; that was wrong, since this volume's replica is on um760.

## Configuration audit

No declared configuration changed in this recovery. A stale `generic-device-plugin` pod in
`ContainerStatusUnknown` left `devic.es/vfio=0` after the reboot; deleting it let the DaemonSet recreate it.

## Validation and rollback

Before rebooting, the coordinator listed everything on g485: only the seaweedfs pods and this Workspace's Pending pod.
`systemctl reboot` at 21:32 UTC completed without hanging. After it: root disk 385 GB used and 1.4 TB free,
DiskPressure False, GPU on `vfio-pci`, `devic.es/vfio=1`, vendor `0x10de`. The pod's first attach attempts
failed for about ten minutes before succeeding; the agent answered at about 21:50. Lanes now have a hard rule
against large data outside `/workspaces`, and supervision reports the g485 root disk. Still open: an
`ephemeral-storage` limit on this Workspace, and the template size noted in
[the volume record](../docs/configuration-decisions/2026-11-02-modelos-vfio-volume-256gi.md).
