# PLE input overlaps the first GPU route

The current standard result remains c1 median435.903418ms and
c4 throughput101.363826tok/s. Both targets remain unmet. The affected QMD
boundary scene completed5/5/640, median429.227465ms with valid timestamps,
but TPOT worsened and dispatch was unqualified; it is not a serving gain.

That scene's PLE input averaged16.366231ms before any GPU launch. Embedding,
layer0 attention and layer0 routing do not read PLE input. The first consumer
is the layer1 PLE block. This change posts the existing hash/row Move/decode
job alongside the first GPU route, progresses it on the owner while polling
that real GPU ticket, and joins it before the first Expert walk can reuse
the shared disk/coordinator. It retains the same single128-row window,
eight-token batches, decode ABI, source offsets, output rows and order.
There is no nested blocking coordinator callback or new GPU program.

The job owns snapshots of the entire admitted token chunk and each sequence's
history. Both single and grouped prefill use it. Caller histories commit only
after all input batches retire and the first GPU submission succeeds. A failed
GPU post still drains posted CPU/disk work. A timeout or unknown ownership
leaves the job in the owner; existing prefill_drain runs before Instance,
source, row window and host buffer teardown and refuses premature retirement.
GPU tickets remain independently fenced. GPU consumers still begin after the
host join, so no memory barrier, R/D/SYS release or cache rule is relaxed.

ROLE_FLASH_PREFILL_TIME.ple_ns now describes the observed whole PLE job span,
including concurrent GPU time. New ROLE_FLASH_PREFILL_PLE.wait_ns measures
only the remaining host join after the first route, while gpu_polls counts
actual owner progress opportunities on a pending/submitted GPU ticket. These
are boundaries, not proof of equal time saved. Failed timing samples and
independent-oracle limits must be reported on the affected scene.

The retained original raw QMD audit found different release/task-chasing
fields in window/draft graphs, not matched batched prompt timing. None of
those uncertain flags or barriers changes in this batch. Native44GiB mixed
functional receipts also remain separate from this32GiB Flash input.

Actual PLE state-machine/wait/join/drain tests and whole-image syntax follow
the implementation push. One existing affected PF0 automatic-share scene
will validate execution. The unchanged full c1/c4 scenes are not repeated
until the next batch-end confirmation.

After79dc9833 implementation andba15ee5b fixture correction, actual PLE
state-machine plus actual prefill wait/join/drain passes with ASan/UBSan.
It exercises early/late GPU completion, whole-chunk token snapshots,
independent histories across a9+3-token grouped batch, failed GPU post,
fenced row failure and unknown CPU/disk receipt quarantine. The initial
fixture incorrectly expected progress after PLE had already finished; its
assertion now requires actual progress only during the active job. Actual
transport PF0/PF2/PF6 and observer/reset tests pass. Whole image TU syntax
passes PF0/PF2/PF6 (about1.89s total). No GPU speedup is inferred.

The first affected GPU attempt did not reach Flash: canonical build passed
03:22:06–03:25:00, guest reached HTTP Ready, then perf control failed with
StopIteration at03:25:10. No measured Requests/profile/PLE result exists.
The new neutral native bootstrap loses its public default model name when
the source context unloads: mos_engine_instance_unload clears service_engine,
and mos_engine_native_model_name then returns neutral source_default_image.name
(NULL). The existing unload control poll still seeks Qwen3-0.6B. Native lane
has the exact lifetime repair request; no harness skip or fabricated name
is introduced. Failed job bench-flash-ple-overlap-r1 and all evidence stay.

Actual standard fullr2 now completes after native identity repair. C1 is
360.220513ms median; c4 is100.834300tok/s. All first-route PLE overlap flags
are1, with actual GPU polling while active. C1 mean whole-job/join spans are
12.867638/4.720267ms; c4 two-prefill means19.671671/8.901211ms. These are
overlapping boundaries, not a pure attribution of the full c1 improvement.
See [full-r2.md](full-r2.md) for raw jobs, output and qualification limits.
