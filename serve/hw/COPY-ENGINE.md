# GB202 copy-engine overlap

The sole `native-capacity-boot-r3` already provides an independent COPY(4)
channel. Its recorded token `0x400d0003` selects runlist 13, while the compute
channels' tokens `0x40000002` and `0x40000003` select runlist 0. These fields
follow NVIDIA's GB202 `dev_vm.h` and
`kfifoGenerateWorkSubmitTokenHal_GB202`. Subchannel 4 selects CE methods; the
TSG/channel allocation's `engineType` selects the runlist.

`bootstrap/replay.h` allocates this copy TSG and channel in the shared VAS,
its 64 KiB queue arena (1024 GPFIFO entries at offset 0, USERD at 8192), 4 KiB
error page, CAB5 object and work-submit token. RM/GSP supplies instance memory,
RAMFC, CE context and scheduled runlist entries. The runtime inherits these;
no extra producer, base or direct runlist writes are needed.

The existing streaming interface is `m3_native_copy_channel`,
`m3_native_channel_acquire_on`, `mos_native_channel_init`,
`mos_native_dma_batch_pushbuffer`, `mos_native_post` and `mos_native_poll`.
Return the channel lease with `m3_native_channel_release` only after all exact
completion tickets retire. Flash already uses this route when its policy's
`copy_channel` is enabled. The same virtual-copy methods can serve weights and
activation once their owners borrow the existing CE.

The local NVIDIA `kernel_ce_gb202.c` defaults map PCE0/1 to LCE4 (enhanced
system-memory read) and PCE2/3 to LCE5 (enhanced system-memory write), with
GRCE0 sharing LCE5. Those are source defaults, not a new measurement of this
card's enabled/fuse mask. The producer's COPY(4)/CAB5 allocation and its
separate runlist are recorded evidence. CAB5 alone does not identify the
runlist: both compute-attached and dedicated copies use that class here.

The historical g89 experiment used one channel, so its 4.0 ms compute plus
1.3 ms copy taking 5.3 ms cannot establish whether the current two-runlist
path overlaps. Later g154 enabled the copy channel successfully; its prompt
timing is not a controlled independent-pair measurement either.

`copy-engine-probe.h` supplies a host-only measurement helper, without another
channel implementation. It posts owner-prepared pushes and fairly polls the
existing exact tickets once per call. It reports submission offsets and first
observed completion offsets on a common host clock. A failed second post or
poll retains every surviving pending ticket. The owner supplies timeout and
resource lifetime handling; a timeout never makes buffers reusable.

Omp integration, inside the existing prompt diagnostic after warm-up:

1. Prepare the same eight production layer-0 QKV products as g89. Use fresh
   descriptors with only the final QMD writing the expected compute release.
2. Prepare ordered `32 x 2 MiB` copies with one final SYS release. Use dedicated
   scratch storage disjoint from every compute operand, workspace and command.
3. Include `../hw/copy-engine-probe.h` after the existing native ABI/errno
   declarations. Initialize `struct mos_ce_probe_sample sample = {0}` and two
   `struct mos_ce_probe_push` descriptors for `o->channel` and
   `o->copy_channel`. Each descriptor is `{channel, push_va, words,
   release_cpu, release_value}`. Retain both channel leases.
4. In one GPU job, call `mos_ce_probe_start(&sample, &compute, &copy, arms,
   copy_first, role_now_ns)`, then `mos_ce_probe_poll(&sample, role_now_ns)`
   until it returns 1 or a real error/timeout. Arms are
   `MOS_CE_PROBE_COMPUTE`, `MOS_CE_PROBE_COPY`, then `MOS_CE_PROBE_PAIR` with
   each posting order. Drain before preparing/reusing the next cell. If a
   start call fails after one successful post, `sample.pending` still names
   the surviving ticket; poll it before releasing its resources.
5. Log the two tokens/runlists, `sample.post_ns[0/1]`,
   `sample.done_ns[0/1]` and `sample.post_error` per cell. Compare pair maximum
   completion with current solo maximum and sum, allowing for post skew and
   resource contention. Historical milliseconds are context, not a threshold.

Do not use unsigned `release >= value`: `mos_native_post` writes `~value`
while pending. Actual streaming uses circular GEQ dependencies because strict
GEQ mistakes that marker for completion. The isolated probe has no data or
semaphore dependency between its two arms. It writes no new GPU kernel.

The CPU contract test executes the actual header against asynchronous channel
API doubles; it checks pending-marker behavior, posting order, separate solo
arms, first-observation timing and retained tickets after partial failures.
It is not hardware/performance evidence. Run it after publishing a change:

```sh
cc -std=c11 -Wall -Wextra -Werror serve/hw/copy-engine-probe-test.c -o /tmp/modelos-ce-probe-test
/tmp/modelos-ce-probe-test
```

After the independent-pair result, the standard serving comparison remains
`flash-sharegpt-1client`, three runs per copy-channel on/off arm,
`PF_MEASURE=0`, with the same CPU-share policy and current machine period.

A prepared Flash adapter is also available in `copy-engine-flash-probe.h`.
It uses existing scratch only: 8 MiB RAM stage as a read-only copy source and
64 MiB of the named Expert ring as destination. The QKV products use
`mixed_h`, `qkv` and dequant `scratch`, separately carved from that ring;
compute reads QMDs/constants from the uploaded VRAM list. It allocates no
additional VRAM or RAM. Each cell builds fresh chained QMDs through the real
production helpers, uploads them outside the measured interval, then times
ordered copies and/or compute through exact tickets. It emits one warm-up and four measured
`ROLE_CE_OVERLAP` rows and one buffer-address row. Runlists are observations;
they do not gate the probe or production serving.

The omp call-site change is just an include immediately before
`prefill_prompt`, and this call after that function increments `p->prompts`:

```c
#include "../hw/copy-engine-flash-probe.h"
/* Inside prefill_prompt, after p->prompts is incremented: */
if (p->prompts == 1) {
    rc = mos_ce_flash_overlap_probe(o);
    if (rc) return rc;
}
```

Use this hook in the one diagnostic job, then remove/disable the hook before
serving comparisons; keep `PF_MEASURE=0`. On any error propagate it with
objects/channels retained: continuing prefill could overwrite a surviving
probe's commands. The helper logs the pending mask for that case. This
adapter is intended for the lane integration job; it has not yet run on GPU.

## Weight and activation transfers

`copy-engine-linear.h` provides a nonblocking contiguous transfer for images
larger than the DMA descriptor's `u32` length. It borrows an initialized channel
chosen by the caller, and posts at most one 1 GiB chunk per polling pass through
`mos_native_dma_pushbuffer` and the existing exact-ticket API. It allocates no
objects/channels and performs no runlist discovery or selection.

The owner supplies 17 mapped command words, a private mapped completion word,
and source/destination extents retained for the whole transfer:

```c
struct mos_ce_linear load = {0}; /* persistent Instance/load state */
int rc = mos_ce_linear_start(&load, &copy_channel, source_va, destination_va,
    bytes, push_va, push_cpu, release_va, release_cpu, 1);
/* Return to the owner loop after start. Later loop iterations: */
rc = mos_ce_linear_poll(&load); /* 0 pending, 1 complete, negative error */
```

On return 1, the owner can publish residency or queue compute that consumes
the destination, then unmap the source through its normal MMU fence. The
completion word fences individual chunks: another GPU channel must not treat
its first write as a whole-image fence. `load.completed` reports only fenced
bytes. Cancelling prevents further chunks but drains the current ticket;
an error with `load.ticket != 0` retains the borrowed channel and all mappings.
A partial or cancelled destination is never published as resident.

This is the mechanism the native activation caller can use instead of its
blocking `source_copy_sync` loop. Policy decides whether to borrow the existing
dedicated CE, keep a compute-attached copy, or defer until the CE lease is
available. Merely changing the channel while retaining the blocking loop does
not overlap another model's service. No lifecycle speedup is claimed before
that owner integration and measurement.

CPU lifecycle test (no GPU work):

```sh
cc -std=c11 -Wall -Wextra -Werror serve/hw/copy-engine-linear-test.c -o /tmp/modelos-ce-linear-test
/tmp/modelos-ce-linear-test
```

The first standard attempt built successfully but stalled on its first serving
prompt before reaching the third-prompt hook (job
`bench-flash-ce-overlap-r1`, zero probe rows). It supplies no overlap result.
Run the independent probe on the first prompt instead, with one untimed pair
(`warmup=1`) before the four measured cells (`warmup=0`). That avoids requiring
the unrelated normal prompt path to finish before the mechanism can be tested.
The warm-up row is retained and excluded from the solo/pair comparison.

## CPU/CE handoff regression found while running the probe

The r1 serving failure occurred before its probe hook. The current prompt
pipeline can put `walk(layer-1)` and `route(layer)` in one submitted GPU run.
The previous walk's pending CPU tasks must release X before its H2D and
combine can finish; the new route's H readback is appended after that work.
Waiting for this new H before running the previous CPU tasks introduces a
cycle. The wait eventually hits its 20-second timeout, then the following
compute-ticket wait overwrites that status, so this can stall without an
explicit hang message.

The acyclic order is: post run, execute pending CPU tasks on the previously
fenced hmix, wait compute tail, wait/retire the new route readback, retire CE
ticket. The previous route had already fenced the CPU input before these
tasks were built. This ordering fix does not by itself resolve earlier output
nondeterminism; those observations remain separate.

`python3 serve/hw/prefill-handoff-test.py` compiles the actual `prefill_submit`
body from the current source with host API doubles. It models the next H
being held behind the CPU's X and checks both CPU/no-CPU runs make progress
without waiting out a timeout. It creates no guest, GPU work or source tree.
Flash owns the production ordering change; this test is its affected subset.

## Measured independent-engine overlap (2026-11-13)

`bench-flash-ce-overlap-r2/guest/eval-boot.log` records compute token
`40000002` (runlist 0) and COPY(4) token `400d0003` (runlist 13). Every
isolated arm completed with status 0 and no pending ticket. One untimed pair
warmed both paths; each measured cell ran once in the same guest:

| Arm | Compute tail, ms | Copy tail, ms | Pair maximum, ms |
|---|---:|---:|---:|
| Compute alone | 12.206767 | — | — |
| Copy alone | — | 19.765305 | — |
| Compute posted first | 14.743055 | 20.000208 | 20.000208 |
| Copy posted first | 14.807337 | 19.942580 | 19.942580 |

The solo sum is 31.972072 ms. Both pairs finish near the slower solo arm,
with submission skew below 0.3 microseconds: the independent engines overlap.
Compute slows during the pair, so shared-resource contention remains visible.
The historical 4.0/1.3 ms solo values are not this run's timings.

Boundary: host observation of exact native tail tickets for eight production
QKV products (including their existing dequantization) and ordered
`32 x 2 MiB` copies. The copy source repeats four pieces of the RAM stage;
the destination is a disjoint 64 MiB Expert-ring region. Copy alone is about
3.395 GB/s on this mapping, substantially below the historical Expert-source
and compute-channel startup benches. Do not transfer that bandwidth to those
other sources/channels or infer a Flash TTFT/activation speedup. These are
single-cell mechanism samples; full serving status remains in the job's
`done.json`, separate from these completed isolated Ops.

The `ROLE_FLASH_PROMPT` line is an input log, not a completion log:
`serve/core/engine.c` prints the first four token IDs and
`flash_prompt[flash_prompt_count-1]` as `last`, then starts reset before
calling the prompt path later. Thus `last=271` is a token ID, not 271 ms.
The separate Codex spin job's retained prefill timing has 47 consecutive
runs near 20,007,000 microseconds (about 20 seconds), consistent with the
wait-cycle/timeout path; it does not establish successful short-prompt service.
The handoff regression also checks that a genuine new-H timeout is returned
as `-ETIMEDOUT`, rather than being overwritten by a later successful wait.

The production handoff ordering was fixed by Flash commit `ead8e880`.
Executing the actual committed function through the published CPU regression
now passes both CPU/no-CPU liveness and readback-timeout preservation. This
closes that host ordering defect; it does not claim resolution of earlier
output differences or a new serving benchmark result.

For a CE-only on/off serving comparison, keep effective CPU placement equal.
The current prompt CPU-share code requires `use_cc`, so disabling the copy
channel also disables CPU sharing even when the configured auto knob is
unchanged. Using `cpu_share=0` in both arms isolates the CE change. Best-policy
serving with auto sharing is a separate whole-system comparison; report its
actual placement and byte counts rather than attributing all of it to overlap.

## Mapping boundary of the slow probe source

The measured RAM-stage VA is `0x23a26000`, which is not 2 MiB aligned.
`PageTables::map` in `serve/hw/runtime/src/lib.rs` starts with 4 KiB leaves
and selects 2 MiB leaves only when both VA and backing are aligned. Thus this
probe source uses the small-page path. `prefill_workspace` requested the stage
with 4 KiB alignment; Expert RAM banks instead request 2 MiB alignment and
are eligible for the large-leaf path. The live granule API remains the way to
report a particular bank's actual mapping.

This establishes a mapping difference, not the cause of the 3.395 GB/s rate.
It is a useful first candidate for future staging/activation work: use the
existing aligned object allocation and mapping mechanism when placement makes
it appropriate. No new engine, physical-mode transfer, privilege change or
benchmark sweep has been introduced. Do not infer weight-loading bandwidth
from the stage sample without matching the source mapping and transfer shape.

## Persistent CE lease for activation

`copy-engine-transfer.h` wraps the linear helper with a separate persistent
`struct mos_ce_transfer`. It acquires only `m3_native_copy_channel()` and keeps
its lease apart from the Instance's compute channel. `acquire` returning
`-ENODEV` or `-EBUSY` with `lease == 0` lets policy retain its compute-copy
fallback. An error with a retained lease requires draining/recovery; it must
not be mistaken for CE unavailability. No channels or mappings are allocated.

The native relocation integration points are:

1. Store a zeroed transfer in the Instance. Acquire it before posting an
   ObjectMemory move, using fallback policy when the CE is unavailable.
2. After the existing `mos_role_gpu_move_copy` returns its mapped extents,
   call `mos_ce_transfer_start` with those extents and private mapped command
   and completion storage. Return to the owner loop.
3. Poll with `mos_ce_transfer_poll`. Only return 1 means the whole image is
   copied. Keep the existing `mos_role_gpu_move_commit` and subsequent MMU
   fence, then publish residency through `mos_move_finish`.
4. Return the CE lease with `mos_ce_transfer_release` once its exact ticket
   has retired. Keep every object/mapping until its own remaining MMU/Move
   lifetime ends; lease return alone does not retire those lifetimes.

The native relocation caller now integrates these points (5d04e9c3):
`source_instance.ce_move` retains the CE state; `source_move_next` acquires it
before mapping, and `source_move_poll` starts/polls the copy before the existing
MMU commit and residency publication. The existing signal page supplies
bytes64..131 for 17 command words and byte256 for the private chunk release,
disjoint from compute signals/timestamps and the following stamp page. A
retained CE lease blocks compute-channel teardown. The actual-function CPU
regression covers both independent CE and compute fallback, with real
`mos_move_begin`/`mos_move_finish` metadata code and fixture device completions.
This does not establish GPU activation performance. Synchronous cold
`source_load` still needs owner-loop state before it can overlap another
model's service; that cold-load integration remains with the native lane. Initializing an invalid inherited channel retains
its lease for explicit recovery rather than guessing a safe producer cursor.

Affected CPU lease/lifecycle test:

```sh
cc -std=c11 -Wall -Wextra -Werror serve/hw/copy-engine-transfer-test.c -o /tmp/modelos-ce-transfer-test
/tmp/modelos-ce-transfer-test
```

Native relocation affected check (the functions are extracted from the actual
current source; GPU transport completions are explicit CPU fixtures):

```sh
python3 serve/hw/native-ce-relocation-test.py
```

`MODEL_MOVE_COPY_POST` records which path was actually posted, the CE token
when used, the whole transfer length and its first chunk length. It is a post
receipt, not whole-image completion. `MODEL_MOVE_COPY_FENCE` follows successful
whole-copy polling; the existing final `MODEL_MOVE copy_fenced=1 mmu_fenced=1`
then records residency publication. These receipts distinguish actual CE use
from a busy/absent-CE fallback in future standard scene results.

## Real Expert-source bandwidth probe

The advisor's next task is implemented by `copy-engine-expert-probe.h`:
include it before `prefill_prompt`, and call
`if(p->prompts==1){rc=mos_ce_flash_expert_probe(o);if(rc)return rc;}` after
normal prompt-count setup, before chunk mutation, with `PF_MEASURE=0`.
The Flash lane owns this temporary callsite.

It selects the first 32 actual RAM-only Expert residency rows from layer10
onwards, following the existing Expert-copy diagnostic's selection. Each
whole format-sized blob goes to its own named ring slot. It uses one ordered
batch on the inherited independent CE, one untimed warm-up followed by one
measured sample, and exact native post/poll tickets. Source rows remain pinned
through both samples. A poll error/timeout retains pins and the pending ticket;
propagating the error prevents normal prefill from reusing the pushes/ring.
No scratch allocation, compute operation or workload variant is added.

`ROLE_CE_EXPERT_PIECE` retains every selected extent;
`ROLE_CE_EXPERT_BANK` reports actual containing RAM-bank mapping granules;
`ROLE_CE_EXPERT_COPY` records bytes, host-observed elapsed nanoseconds, exact
completion status and the actual token/runlist. The measured row has
`warmup=0`. Decimal bytes/second is not the older diagnostic's truncated
MiB/s. A single sample establishes neither a bandwidth distribution nor a
serving TTFT improvement. It must not be replaced with the earlier stage-source
3.395 GB/s figure or a historical compute-channel copy rate.

CPU selection/lifetime check (four separate fixture processes):

```sh
cc -std=c11 -Wall -Wextra -Werror serve/hw/copy-engine-expert-test.c -o /tmp/modelos-ce-expert-test
/tmp/modelos-ce-expert-test
/tmp/modelos-ce-expert-test 1
/tmp/modelos-ce-expert-test 2
/tmp/modelos-ce-expert-test 3
```

The fixture covers success, rejected post, timeout and uncertain poll error.
It verifies actual residency selection, ring destinations and source-reader
retention. It executes no GPU work and measures no hardware bandwidth.

### Real Expert-source result, 2026-11-13

`bench-flash-ce-expert-r1` completed (build05:13:07–05:15:59, standard job
05:15:59–05:17:25, return0). Exact-ticket rows on token400d0003/runlist13:

| sample | Expert pieces | bytes | host elapsed ns | decimal GB/s | status/pending |
|---|---:|---:|---:|---:|---|
| warm-up | 32 | 48,332,800 | 14,273,289 | 3.386241 | 0/0 |
| measured | 32 | 48,332,800 | 14,241,456 | 3.393810 | 0/0 |

All32 source extents are in actual Expert RAM bank0, VA0x3a0400000,
10,731,126,784bytes, mapping granule2,097,152. The isolated slow result is
therefore reproduced with **2MiB mappings**. Changing the earlier stage
mapping is not supported as a remedy by this result. The same job's bind-time
stage benchmark uses non-pipelined batches on the compute channel:16x2MiB
in756,412ns (44.360GB/s), or32x2MiB in1,348,760ns (49.756GB/s). Its raw
`single_mb_s=42304/batch_mb_s=47450` are truncated MiB/s, not decimal GB/s.
These are different sources, channels and execution times, so this comparison
alone does not isolate any one cause.

The standard serving job passed5/5 requests,640 output tokens, TTFT p50
664.029709ms and TPOT p50 9.375318ms. Those are observations with the temporary
probe present and the then-current CPU policy, not a speedup attributed to CE
or a new final serving result. Raw extents, mapping rows and samples are in
`/workspaces/modelos/jobs/bench-flash-ce-expert-r1/guest/eval-boot.log`;
the lane's `expert-r1-measurements.json` preserves an extracted snapshot.

### Prompt-rate investigation starts with existing evidence

The advisor's05:10 order prioritizes prompt copy rate before further overlap
integration. Historical evidence already separates some confounders:

- `core-flash-mtp-g44/guest/eval-boot.log` records identical32x2MiB batches
  ramping from raw3243/3241/3240 to46711/47834`mb_s`, then staying around47700.
  The timing code's units are MiB/s. This is a measured state change; assigning
  it specifically to PCIe versus GPU memory/core clocks needs telemetry.
- `core-flash-mtp-g90/guest/eval-boot.log` reports64 real spread Expert pieces,
  129,561,600bytes in2,653,822ns:48.82076 decimal GB/s. Its legacy46348`mb_s`
  field truncates bytes to whole MiB. Real Expert RAM is capable of a high
  standalone warm rate; the new first-prompt result is not a source ceiling.
- Omp Turns198/203/204 report an earlier all-pipelined comparison and equally
  slow first-prompt stage/same-Expert controls. Those controls prevent treating
  the isolated3.4GB/s sample as proof of a source layout problem. Their old
  prompt A/B is not a same-build controlled copy-engine-active-time result.

The current `prefill_time_copies` still calls the ordered encoder only, and
posts on `o->channel`; merely enabling PF_MEASURE3/5 does **not** produce an
ordered-versus-pipelined comparison on the dedicated CE. The production
Expert path uses `o->copy_channel` with ordered batches and D/C/X dependencies.
Its `gpu_wait` interval also includes compute and host work. Direct attribution
must preserve those boundaries; bytes divided by that entire interval is an
effective prompt rate, not measured CE transfer-active bandwidth.

### Matched ordered-method diagnostic

`copy-engine-batch.h` supplies an opt-in candidate using the existing native
encoder. It retains a first NON_PIPELINED drain, pipelines later independent
transfers, and retains drains for RAW/WAR/WAW dependencies. The final SYS
release and buffer length are unchanged. Owners still exclude physical aliases.
This follows UVM's first-non-pipelined/later-pipelined split-copy structure in
local `uvm_turing_ce.c`; no device kernel, allocator or channel API is added.
The ordinary ordered encoder and production choice are unchanged.

`mos_ce_flash_expert_method_probe(o)` is called once **after** a successful
first prompt's chunk loop, with its original pre-prompt call removed. It pins
one selection of32 real Expert extents for both methods, warming each once
then measuring each once on the same CE/destination. Logs identify
`phase=post_prompt` and `batch=ordered/fenced_pipeline`. Encoding is outside
the timing window; tail completion uses the same native post/poll contract.
This is a fixed mechanism comparison, not a model/workload parameter sweep.
It measures standalone post-prompt bandwidth rather than concurrent CE-active
time during compute. No method has a GPU performance result yet.

Affected CPU checks:

```sh
cc -std=c11 -Wall -Wextra -Werror serve/hw/copy-engine-batch-test.c -o /tmp/modelos-ce-batch-test
/tmp/modelos-ce-batch-test
cc -std=c11 -Wall -Wextra -Werror serve/hw/copy-engine-expert-test.c -o /tmp/modelos-ce-expert-test
/tmp/modelos-ce-expert-test 4
```
