# Preflight self-review

No independent agent is used (user prohibition). This is supporting C2 retained
memory evidence, not a C1 best-system or isolation claim. The decisive uncertainty
is whether source allocator free state can be transferred while the qualified
DPS/TMA instance stays live, without reconstructing its RM control plane. Existing
all-RAM quarantine results cannot answer it. Exact GPU-only allocation tracking
would have to cover multiple allocation/pinning paths and is not assumed complete.

Use actual buddy free lists, not page refcount == 0: allocated compound-page tails
can have zero refcounts and must never be inferred free. Capture only after other
CPUs stop; trylocks and metadata validation make incomplete snapshots fail closed.
The receiver must preserve its own prior reservations as well as all KHO scratch,
queue and handoff ranges. Review found and corrected the new-boot reservation
exclusion before any GPU guest acquired the lock; the queued draft was canceled
with no child/guest. Preparatory build errors are retained separately.

The policy-off comparison is an all-RAM-retention component ablation, not a tuned
Linux baseline. A successful 8GiB filled/verified/released arena demonstrates real
capacity reuse rather than an accounting delta. It does not overwrite every
returned byte or prove all possible future DMA safe; correctness relies on the
trusted source driver's page/DMA lifetime discipline. GPU outputs, full arena
integrity and intact completion are required in the tested bounded workload.

All source/target images, FP16 weights, TMA cubin and six reference cases stay
identical across cells. Three independent reclaim guests, one disabled policy and
one corrupted-checksum fail-closed cell form one matrix. All 24 requests /1792
IDs are checked on both OS phases. No arithmetic/precision/engine optimization is
introduced. Pause includes return and allocation/fill cost, throughput excludes
arena initialization/logging, and the later full-byte scan/free cost is recorded
separately. No external TCP/gateway or interrupted-request resume is claimed.

For auditability, the controller reads the named 2MiB snapshot with QMP pmemsave
only after MODELOS_READY and all arena checks. This observes immutable metadata
and cannot affect request/pause timing. Its original bytes permit independent
checksum, population-count and protected-queue-bit checks. A readout failure is
recorded as missing ancillary evidence rather than relabeled as a GPU failure.
