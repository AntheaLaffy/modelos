# modelos-vfio Workspace container OOM-killed on g485, 2026-11-07

- Owner: the coordinator, ModelOS the coordinator.
- Status: the container was OOM-killed again at 03:55 and 04:11 UTC (restart count 3), despite the memory admission landed at 03:32. The per-job cgroup limit that confines an over-budget job is assigned to the `core` lane; see "Recurrence" below.

## Impact

At 00:31:52 UTC the container of the `modelos-vfio` Workspace pod (`coder-43928b23-...-9d2l5`) was killed: exit 137, reason `OOMKilled`. The pod restarted it in place on g485. The `/workspaces` volume and the pod's other state were not lost.

- **`trim`** died mid-turn after a passing diagnostic. Its GPU gate in flight was lost.
- **`lane-waker.sh`** died too. Nothing resumed `trim` until the next hourly check.
- **Monitoring gap.** The check at 02:57 UTC was the first to run since about 20:45 UTC, so the lane sat idle for about 2 h 45 min.
- **The five local development lanes** run on the operator's Windows machine and kept running. Any Workspace command of theirs in flight at that moment was killed.

## Cause

- g485 has 60 GB of RAM.
- Every QEMU guest the shared ModelOS launcher starts reserves `-m 32768` (`serve/eval/guest.py`).
- From about 20:40 UTC on 2026-11-06, five local development lanes (`idle`, `uefi`, `train`, `bringup`, `mgmt`; quote 133) were building and testing in the same Workspace alongside `trim`.
- At 00:31 `trim`'s stock CUDA guest was running, and the parallel guests and kernel builds pushed the host past its memory.
- The container has no memory limit, so it was the one killed.
- I started those lanes without a memory budget. The GPU queue serializes GPU guests, but CPU-suite guests and builds had no admission.

## Recovery

1. About 03:05 UTC: a note at the top of the lanes' `wake.md`.
   - `trim` adds memory admission to the one test framework before anything else. Guests and builds wait on one host-wide lock until `MemAvailable` covers them.
   - Until then, the other lanes run one guest at a time under `flock /workspaces/guest.lock` and build with at most `-j8`.
2. `lane-waker.sh` and `trim` were restarted.
3. The hourly check now also reads the pod's restart count, and restarts the waker and `trim` after a restart.

## Recurrence at 03:55 and 04:11 UTC

**Setup at the time.** By the operator's quote 139, three local lanes were running (`core`, `perfaudit`, `uefi`). No lane ran in the Workspace. `trim` had landed memory admission at 03:32 (`270eb230`): guests and builds take one host lock with a measured budget, the CPU guest at 26 GiB and the GPU guest at 32 GiB.

**The kills.**
- The container was killed with exit 137 `OOMKilled` at 03:55:44 and 04:11:11. It had run 16 minutes after its previous start.
- g485's journal holds no kernel OOM lines, because AppArmor audit messages from `node_exporter` flood and rate-limit it.
- The pod's cgroup counters do show the kills: `memory.events` reports `oom_kill 36` and `oom_group_kill 3`, and `kubepods.slice` `memory.max` is the whole 61 GiB. These were host-wide OOMs, each killing the whole container.

**Cause.**
- Both came while `core` ran its first real-pack M5 gate, which uses about 46.84 GiB of expert data. Something in that job held host memory outside the admission budget.
- A VFIO guest pins all of its RAM, so 32 GiB plus host-side copies is too much.
- `perfaudit`'s and `uefi`'s jobs died with the container. Their wait markers would never have appeared.

**Response (about 04:45 UTC).**
- I ended `core`'s turn and resumed it with `b-core-oom.md`:
  - find the process that grew;
  - run each job in a child cgroup with `memory.max` set to its admitted budget, so an over-budget job fails alone;
  - sample per-process RSS into the job directory;
  - keep experts out of host RAM;
  - start no job holding more than about 8 GiB outside its guest until this lands.
- `perfaudit` and `uefi` were resumed by hand to record their killed jobs and requeue them.
- `local-waker.sh` now treats a wait marker older than the container's start as orphaned and wakes its lane with `restart-wake.md`.
