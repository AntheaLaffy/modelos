# g485 DiskPressure evicted the modelos-vfio Workspace after its volume moved local, 2026-11-06

- Owner: the coordinator, ModelOS the coordinator.
- Status: Workspace recovered at about 09:12 UTC; replica still carries two removed snapshots; follow-ups below.

## Impact

At 09:03:32 UTC kubelet on g485 set `DiskPressure`. It evicted the `modelos-vfio` Workspace pod (`coder-43928b23-...`), and replacement pods were rejected on the same condition. A second Workspace pod on g485 (`coder-8c4ea06d-...`) was also evicted; its deployment started it again elsewhere.

Losses in the ModelOS Workspace:
- Every process stopped: the continuous `trim` lane, `lane-waker.sh`, and any queued or running GPU job.
- The pod's writable layer was deleted, about 250 GB in all. That includes `/var/tmp/modelos-*`: the timing-disk copies (`pack-iq3_s-*.raw`), builds and job snapshots.
- The `/workspaces` volume itself is intact and detached until the pod returns.

## Cause

This came from the change in [the volume move record](../docs/configuration-decisions/2026-11-06-modelos-vfio-volume-local-g485.md), approved by the operator ("去换到本地. 去做").

- **The replica was bigger than planned.** I sized it from the volume's actual size, 807 GB. During the rebuild Longhorn took a system snapshot, so the finished g485 replica holds three 824,633,720,832-byte sparse files: the head, the rebuild snapshot `48b04d64` and the 11-03 expansion snapshot. Together they use 988 GB on disk.
- **The pod's scratch shared the same filesystem.** g485's root also held the Workspace pod's writable layer, about 250 GB of `/var/tmp` scratch even after the 110 GB cleanup.
- **The threshold was crossed.** With 269 GB of `/home` and 88 GB of host `/var/tmp`, free space fell under kubelet's image-fs threshold of 15%.
- **My test may have added to it.** A 2 GB `dd` speed test I started at about the same moment may have pushed it over the edge.

The 270 GB `storageReserved` on the Longhorn disk does not protect against this: it limits Longhorn's scheduling, not the replica's growth or the pod's scratch.

## Timeline (UTC)

- 06:3x The `g485-nvme` disk was added and the rebuild started.
- 08:42 Rebuild at 88%; root 79% used. The `trim` lane had stopped all GPU work after a CUDA health guest timed out during the heavy rebuild I/O.
- 08:58 Rebuild complete; Longhorn removed the um760 replica (`/srv/k3s` 87% to 11% used).
- 09:03 `DiskPressure`; Workspace pods evicted.
- 09:05 Root back to 376 GB free (20.5%) after the pod's layer was deleted; the condition still set; replacement pod Pending.

## Recovery and follow-ups

1. Let the pressure clear and the pod return; check that the volume attaches with its local replica.
2. Before restarting any lane: remove Longhorn snapshots on g485 so the replica comes down from 988 GB to at most the 824 GB volume size. Delete the rebuild snapshot first, then the expansion snapshot. Confirm the free space after each purge.
3. Restart `lane-waker.sh` and the continuous lane only with at least 25% of g485's root free. Lanes put large outputs under `/workspaces` (local now) instead of `/var/tmp`, and the ModelOS job runner gets its snapshot retention fix.
4. The hourly ModelOS check reads g485 root free space and stops new GPU jobs below 25%.

## Recovery so far

- 09:10 The pressure cleared, and the Workspace pod was scheduled again on g485. The volume attached with its local replica, healthy.
- The replica's layers were head 4.5 GB, rebuild snapshot 461 GB and expansion snapshot 523 GB. Both snapshots were already marked removed.
- 09:23 `fstrim -v /workspaces` trimmed 46.5 GiB. The volume has `unmapMarkSnapChainRemoved` enabled, so the trim also punched holes in the removed snapshots: layers now 3.5, 430 and 502 GB, and g485's root went to 418 GB free (23%).
- Purging the snapshots now would be unsafe. Coalescing the 502 GB expansion snapshot into its child could temporarily add up to that much, which is more than the room above the eviction threshold. The purge waits until data has been deleted inside the volume and trimmed again.
- `g485-nvme` scheduling was turned off again after another Workspace's 32 GiB volume moved its replica onto it. Existing replicas stay; no new ones land there.
- 09:30 The lane waker and the single ModelOS lane were restarted with these rules: free at least 150 GB of obsolete data in `/workspaces`, then trim; keep large files out of the pod's `/var/tmp`; stop new GPU jobs below 20% free on g485; re-run CUDA health before clearing the GPU stop marker.
