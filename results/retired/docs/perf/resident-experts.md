# Resident experts and cold N-gram rows (operator quote 53)

Quote 53 corrects the target: the routed-expert bank must stay in RAM/VRAM;
disk serves cold N-gram/vocabulary rows. The earlier
[NVFP4 disk-expert measurements](flash-offload.md) remain a useful control,
but **do not satisfy this corrected target**. The new experiment uses an
unchanged existing llama.cpp engine, not new inference/offload plumbing.

The [prefill matrix](prefill-matrix.md) and [small-model NVFP4 account](prefill-nvfp4.md)
are still valid; this experiment changes the Flash-Next capacity/placement scene.

## Final resume results (2026-11-03 UTC)

The connection boundary below is historical and resolved. Publication of the
previous checkpoint completed in `cd80a5a`. BF16 comparison, best-mode normal
and qualified profiler runs, actual mixed quantization and all-resident trials
are now complete. The generated [resident matrix](resident-matrix.md) contains
all twelve cold/warm cells, request counters, GPU/CPU attribution and quality.
Raw results were fetched locally with archive SHA256
`7c4c565cc5a04c25b664dd42486a5ffc17c5ae68d1eaaaf04b6d3639b15a1fb7`.

**g485 / modelos-vfio / RTX 5090; 2026-11-02 UTC; llama.cpp b12032;
GSQ-RCO IQ2_XS mixed main / IQ4_NL PLE; 32768-MiB guest; fresh loopback TCP,
token-ID input, no KV reuse; output 16 tokens.** Selected normal observations
from `20261102T234140Z-resident-flash-iq2-mlock`:

| Prompt | Concurrency | Guest cache | Output tok/s | TTFT P50 / P99 ms | RSS peak GB | VRAM peak GB |
|---|---:|---|---:|---:|---:|---:|
| 64 | 1 | warm | 61.237 | 137.332 / 137.332 | 10.504 | 33.765 |
| 2048 | 1 | cold | 6.854 | 2184.078 / 2184.078 | 13.693 | 33.790 |
| 2048 | 1 | warm | 7.681 | 1949.757 / 1949.757 | 13.696 | 33.790 |
| 2048 | 4 | cold | 7.470 | 6242.444 / 8323.524 | 14.256 | 33.790 |
| 2048 | 4 | warm | 7.663 | 6057.359 / 8116.273 | 15.111 | 33.797 |

These are one cohort per cell, not a tail-SLO certification. The C4 warm
cohort records 2166.561 board joules (NVML first-to-last sample), or about
0.0295 output tokens/J including its prefill; this is not wall-plug energy. The best rule is
`-lm mlock --lazy-mode on --n-cpu-moe 12 --moe-cache-mib 1024`, default
repacking, `-t 12 -tb 12 -b 512 -ub 128 -c 16384 -np 4 -fa on`.
Routed experts in `blk.0` through `blk.11` stay in allocated CPU buffers;
remaining expert layers and ordinary GPU weights stay on CUDA; the input
embedding uses CPU; `per_layer_token_embd.weight` alone is lazy disk-backed.
The 1-GiB expert cache duplicates selected CPU weights on GPU. Main expert
capacity is counted once, not once per cache copy. Memlock is unlimited in
the isolated guest; this does not prove every Linux mlock buffer is CUDA-pinned.

The matched **233746 profiler run**, same engine/precision, 2048/16 C4 warm,
lasts **8.604741 s**, versus **8.351757 s** normal (3.03% perturbation).
CUPTI intervals clipped to the actual request cohort yield this exclusive
wall partition: before GPU 0.069946 s; GPU kernels 3.817523 s; GPU copies
without kernels 2.995553 s; gaps inside GPU span 1.720659 s; after GPU
0.001061 s. GPU activity is **79.178%**. This run has no incomplete-CUDA
warning. Layers 1/2 are therefore observed directly; layer 3 has 1.479550 s
launch-API union and 1.746605 s copy-API union, overlapping device work.
Copies include 128.709 GB H2D (about 2.011 GB/output token over this mixed
prefill/decode cohort), 1.668 GB D2H and 51.583 GB D2D; this is payload,
not physical PCIe bus transaction volume and not a decode-only weight budget.

For layers 4/5/6, native perf CPU-clock samples identify 0.111111 core-s in
server protocol/scheduler, 0.151515 in kernel scheduling, 0.050505 in user
allocation and 0.020202 in allocation/fault symbols. CPU-expert operator
stacks account for 0.191919 core-s, unresolved dot arithmetic 0.070707 and
OpenMP 0.181818; 3.797980 core-s remain other/unresolved. CPU attribution
is not a wall partition. The normal C4 warm client spends 58.587 us JSON
encode and 353.875 us SSE parse per request. Its maximum TTFT-minus-native-
prompt residual is 5519.766 ms, including queueing and sampling as well as
transport; it cannot be assigned to TCP alone. Tokenization is outside the
performance request boundary. CUDA allocation API union is zero in this
cohort, while normal server threads record 10583 minor / 0 major faults.
Unknown server allocator/protocol time remains unknown, not zero.

Cold C1 2048/16 reads **137.359 MB**, with 0.132 s block-device busy time;
warm reads zero. Cold C4 reads 136.344 MB with 0.192 s busy time. Cold means
targeted PLE pageout plus guest cache drop and fresh IDs, not an empty host
or SSD-controller cache; residual table residency is recorded. No global host
cache drop was used. Workspace image `/tmp/modelos-perf/disks/resident-iq2.raw`
is on the root NVMe-backed filesystem, not the PVC; inside the guest the file
is `/tmp/offload/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00002-of-00002.gguf`.
Readonly fio 3.39, 4-KiB direct random reads over a 4-GiB region for 15 s,
measures **14612.626 IOPS QD1** and **393401.240 IOPS QD32**. These are the
observed virtual-disk path, not a claim of uncached physical NAND speed.
The retained physical inventory identifies PCIe 5.0 x16 capability (32 GT/s);
VFIO guest emulation can report a lower link and does not prove a continuously
negotiated physical speed. See the [link-boundary account](flash-offload.md).

The [native loading-policy comparison](results/resident-memory-policy-comparison.json)
confirms the earlier mmap mode's 128.335 GB pageable H2D becomes 128.704 GB
pinned H2D in the best mode. Summed `cudaMemcpyAsync` API envelopes fall from
12.496357 to 1.734349 s, while kernel time barely changes. The observed
roughly 1.9x improvement is available in Linux today, not an OS contribution.
The summed API time is not an exclusive wall fraction.

### BF16 quality and full-residency outcome

BF16 reference `20261102T192953Z-resident-flash-bf16` completed with twelve
QA and twelve general prompts. All input-token sequences match each candidate.
IQ2_XS and BF16 each score **12/12** on this easy integer QA set; only **2/12**
general sequences and **109/192 positions** agree. The newly quantized mixed
candidate scores **11/12**, a **-8.33 percentage-point** QA delta, and matches
**1/12 sequences, 57/192 positions**. This was reproduced in
`20261103T000719Z-resident-flash-mixed-quality-only`. BF16 streams weights
from disk only to provide a correctness reference. The mixed quality control
also keeps its PLE disk-backed; neither is an all-resident performance result.
The mixed control's sampled lifetime VRAM peak is **29.556343 GB**, including
loading and quality, and loaded RSS is **9.028448 GB**; this is not peak request
RSS. Equality is a sensitivity measurement, not a broad quality certification.

The mixed quantizer actually completed, rather than merely predicting size:
**64293640608 file bytes**, comprising 32.086426 GB experts, 3.396052 GB
other main tensors and 28.800138 GB PLE, plus headers. It uses BF16-derived
IQ2_XXS gate/up experts, Q2_0 down experts, IQ4_NL PLE and native Q4_K_M
elsewhere, using the pinned publisher imatrix. Full-residency attempts used
lazy mode off and locked CPU weights. All failed to admit a throughput cell.

**Same g485/RTX 5090, llama.cpp b12032, 32-GiB RAM; 2026-11-02 UTC;
Q2_0 or mixed precision as labelled; cold load, no completed request.**

| Run suffix | Precision / placement | Result |
|---|---|---|
| 084149 | published Q2_0; 6 CPU expert layers | Guest OOM while loading |
| 085811 | published Q2_0; 17 CPU expert matrices, input embedding CUDA | 33.602-GB CUDA weight allocation failed |
| 234021 / 234357 | new mixed; 5 CPU expert layers; input embedding CPU / CUDA | Guest OOM while loading |
| 234742 | new mixed; 4 full CPU expert layers plus 2 expert matrices | Guest OOM while loading |
| 235220 | new mixed; 4 CPU expert layers, C4 context | Weights loaded; 472154112-byte recurrent-state CUDA allocation failed |
| 235908 | new mixed; 4 CPU expert layers, C1 context | Model/context loaded; guest OOM on first 64-token warmup |

Thus **only the rare-table-on-disk, resident-expert scene succeeded**. The
64.294-GB low-bit file set did not complete an all-resident inference in these
configurations. No zero-throughput row or claim of impossibility for every
engine is inferred. Two preboot exit -9 attempts (`194122`, `194150`) had
empty guest consoles and remain invalid launch attempts, not model OOMs.
Every completed check retained a healthy PCI vendor; no `0xffff` was observed.
Temporary servers/guests terminated and released the GPU lock. Cited weights,
private disks and raw traces remain under the coordinator's preserve-cited-assets
rule; see [artifact availability](artifact-availability.md).

The strongest matched Linux baseline is still the acceptance reference.
No 1.3x ModelOS advantage is established. Remaining technical work belongs to
a matched Linux/ModelOS kernel-and-engine comparison and broader quality/
capacity qualification, not another unverified claim of fit.

### Review and verification

The 2026-11-03 validation checked 41 successful guests and retained 17 failed
attempts, 1141 frozen source hashes, 168 prefill cells / 2688 requests,
120 resident-bank cohorts, throughput arithmetic, request timing and readonly
model-disk counters. See [validation receipt](results/extended-validation.json).
Python syntax and `bash -n serve/perf/run.sh` passed. Quality rendering asserts
all twelve BF16/candidate input sequences and sixteen general output positions
per prompt before calculating equality. The self-review kept profiler versus
normal observations separate, clipped intervals at both cohort boundaries,
retained unresolved attribution, and checked ceiling arithmetic. No source
hashes or original trace records were rewritten to match new code.

## Capacity before execution

Metadata observations, **g485 / modelos-vfio / RTX 5090, 2026-11-02 UTC**;
no request shape or batch applies to these header/file counts. Precision is
specified per row. GB below means decimal bytes / 1e9. Counts include scales
and tensor alignment, rather than nominal bits times parameter count.

| Checkpoint / precision | Expert bank GB | Other main weights GB | N-gram table GB | Evidence |
|---|---:|---:|---:|---|
| RadixArk repack, NVFP4 experts / BF16 dense / FP8 table | 73.081553 | 10.077323 | 51.200393 | Previously hash-verified native engine files in [flash inputs](results/flash-inputs/engine.json) |
| ISTA GSQ-RCO IQ2_XS, mixed 2.50-bpw main / IQ4_NL table | 35.454976 | 3.759954 | 28.800138 | Actual split GGUF headers: [main tensors](results/resident-inputs/iq2-shard1-tensors.json), [table](results/resident-inputs/iq2-shard2-tensors.json) |
| ISTA GSQ-RCO Q2_0, mixed 2.40-bpw main / IQ4_NL table | 33.973862 | 3.638853 | 28.800138 | [Main tensor inventory](results/resident-inputs/q2-shard1-tensors.json); same published table SHA256 |

The NVFP4 expert bank alone exceeds even an optimistic 32 GiB + 32 GiB
combined capacity: 73.081553 > 68.719477 GB, before attention, KV, allocation,
staging or driver memory. Moving only its table to disk cannot solve this.
Per-token traffic is the routed experts plus attention/table rows, not all
73 GB; that observation does not make the *resident bank* smaller.

The new guests expose **32768 MiB (32 GiB)** RAM. This differs explicitly from
the earlier 30000-MiB streaming control. The card previously reported 32607 MiB
usable framebuffer, about 34.190 GB. The nominal guest configuration gives
68.550 GB combined; measured guest MemTotal reduces this to **67.839 GB**
before runtime memory. The following nominal margins are optimistic. A 68.026-GB IQ2_XS file set leaves only about
0.524 GB for everything else if every table row must also stay resident.
Q2_0's 66.424-GB set leaves about 2.126 GB, so an all-resident trial is worth
executing but is not an established fit.

## Native engine, rules and experiment

Engine: llama.cpp **b12032 / dde879bc4f954b809892fd0d660515f42536394a**,
published CUDA 12.8 x64 binary. [Binary/library hashes](results/resident-inputs/engine.json)
identify the executable. CUDA execution on this GPU must succeed before the
binary is counted as an sm_120 baseline.

IQ2_XS checkpoint:
`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`, revision
`ed59f92082b1e93c0e96d60a8b11aab089b52f09`. Both LFS hashes were checked,
including the 28.800-GB second shard. [Preparation receipt](results/resident-inputs/iq2.json).

The initial resident-expert configuration uses `-ngl 99 --n-cpu-moe 16
--moe-cache-mib 0` (the last value is the engine default): `blk.0` through
`blk.15` routed gate/up/down expert tensors stay on CPU, all remaining routed
experts on CUDA. The standard token embedding remains at the engine's CPU
input boundary; remaining main weights follow normal GPU-layer placement.
The first 16 CPU expert layers are **11.403264 GB**; the GPU expert bank is
**24.051712 GB**. The complete per-tensor inventory supplies the exact rules'
inputs; allocation logs and smaps verify what actually happened.

`-lm mmap+mlock --lazy-mode on --no-repack` uses the engine's own lazy table
reader and locked main mapping. The pinned loader explicitly skips mlock for
lazy tensors. Its `grow_to` locking uses prefixes of each file, so the lock
can also retain intervening GPU-source pages; reported RSS/locked memory must
include that cost. Raising RLIMIT_MEMLOCK happens only inside the guest.

The all-resident Q2_0 trial instead uses `-lm mlock --lazy-mode off`, six CPU
expert layers, a 4096-token total context and smaller microbatches. Its
success requires actual locked CPU allocation, successful CUDA allocation,
and zero model-disk reads during inference after load. An allocation failure
is retained as a failure, not as zero tokens/s or proof about every 2-bit model.

Hypothesis: with the main bank resident, clearing the guest page cache changes
only cold table-row reads, rather than repeatedly streaming routed experts.
The experiment measures 64/16, 512/16 and 2048/16 at B1/B4 for IQ2_XS;
the tightly sized all-resident trial uses 64/16 and 512/16 at B1/B4.
Each shape gets a real same-shape warmup before cold/warm measurement.
`cache_prompt=false` avoids intentionally reusing prior request KV; native
timings/cache counters remain in each response.

## Earlier measured progress (historical checkpoint)

All observations in this section are **g485 / modelos-vfio / RTX 5090,
2026-11-02 UTC, llama.cpp b12032, GSQ-RCO IQ2_XS mixed main / IQ4_NL PLE,
32768-MiB guest RAM**. Each performance cell is one real synchronized cohort,
not a production tail estimate. Output throughput includes prefill and drain.

| Input/output | Concurrency | Weight loading / expert cache / batch CPU threads | Cache state | Output tok/s | TTFT P50 ms | Run |
|---|---:|---|---|---:|---:|---|
| 2048/16 | 4 | mmap+mlock / 0 / 24 | warm table, KV reuse disabled | 2.230458 | 14305.442 | `20261102T071433Z-resident-flash-iq2` |
| 2048/16 | 4 | mmap+mlock / 0 / 12 | warm table, KV reuse disabled | 3.264068 | 11929.170 | `20261102T073058Z-resident-flash-iq2-cache0` |
| 2048/16 | 4 | mmap+mlock / 1024 MiB / 12 | warm table, KV reuse disabled | 4.032970 | 9769.269 | `20261102T072049Z-resident-flash-iq2` |
| 2048/16 | 4 | mlock, lazy PLE / 1024 MiB / 12 | warm table, KV reuse disabled | **7.617887** | **5073.908** | `20261102T090714Z-resident-flash-iq2-mlock` |
| 2048/16 | 1 | mlock, lazy PLE / 1024 MiB / 12 | warm table, KV reuse disabled | 7.659598 | 1953.820 | same run |
| 64/16 | 1 | mlock, lazy PLE / 1024 MiB / 12 | warm table, KV reuse disabled | 61.028589 | 137.766 | same run |

The long B4 tuning sequence is **1.46x**, then **1.24x**, then **1.89x**;
the last configuration is about **3.42x** the first. These are native Linux
engine/memory-policy improvements, not an OS win. The first configuration's
early short cells overlapped CPU postprocessing; its long B4 cell occurred
after that work. No cross-configuration result establishes a global optimum.
Disabling repacking changed the geometric mean across twelve cells by about
1.1%; that does not establish a meaningful repacking advantage.

The best checked B4 normal run's cohort lasted **8.401279 s**, with sampled
VRAM peak **33.796784 GB** and server RSS peak **15.111418 GB**. The three
selected points above are not pure decode rates. Its twelve integer QA items
were correct; BF16-relative QA/sequence deltas remain **pending**.

The measured initial `mmap+mlock` bank was file-backed: all checked CPU expert
pages remained resident. With `-lm mlock --lazy-mode on`, normal weights use
allocated CPU buffers while PLE stays lazy. Consequently source-file mincore
is no longer tensor-buffer residency; the newer harness names it explicitly
and retains smaps/locked-memory evidence. The standard input embedding is a
CPU tensor unless explicitly overridden. CPU and GPU cache capacities are
not counted as disjoint unique expert bytes when the GPU cache duplicates RAM.

### Cold-row control and path decomposition

Same machine/date/engine/precision as above; **2048/16, B1** in
`20261102T070222Z-resident-flash-iq2` (12 CPU expert layers, no repacking,
24 batch threads, no GPU expert cache): cold fresh IDs read **137.388 MB**
with **0.176 s** guest disk busy time; warm repetition read **0 bytes**.
The cold cohort took about **5.43 s** and the warm cohort about **5.11 s**.
Removing that entire disk-busy envelope would have an optimistic ceiling
of only about **1.034x**, not 1.3x. Disk service time overlaps other work.
These are block-device reads, not inferred logical row payload sizes.

Cold here means targeted `process_madvise(MADV_PAGEOUT)` of the guest engine's
PLE mappings, guest cache dropping, and a fresh seeded token sequence.
Residual table residency is retained in each row; this is not a claim of
empty controller caches. Warmups use different IDs. The first trial
`20261102T065347Z-resident-flash-iq2` used cache dropping alone after the same
prompt warmup and retained hot mapped rows; it is **not** admitted as a cold
table result. Its performance cells remain, and its quality phase failed on
a closed persistent HTTP connection. Later runs use fresh TCP connections.

Qualified Nsight/CPU measurements exist for the **earlier mmap configuration**
in `20261102T075013Z-resident-flash-nsys-iq2`, not yet for the fastest `mlock`
configuration. With **2048/16, B4, warm table**, the instrumented window is
**16.846612 s**: GPU kernel union **3.825191 s**, GPU copy union **3.597411 s**,
launch API union **1.547329 s**. `cudaMemcpyAsync` host API durations sum to
**12.496357 s** over **387926 calls**, overlapping GPU work and other calls.
Native perf samples attribute about **13.686869 CPU core-seconds** to the CUDA
host driver/submission class. Neither value is exclusive request wall time.

For that precisely labeled control, deleting **all** GPU kernel time gives
an optimistic ceiling of **1.293761x**; deleting the named elementwise kernels
gives **1.006780x**. Fusion of those kernels cannot plausibly supply 1.3x alone.
Those fractions must **not** be transplanted onto the faster `mlock` run.
The remaining decomposition uses observed API/OSRT envelopes, per-request
client JSON/SSE CPU timers, native prompt/decode timers, and guest fault/block
counters. CPU samples are clipped to each cohort and reported as core-seconds.
Unknown stacks and excluded tokenizer work are not presented as zero.

### Full-residency trials and new quantization

Capacity trials, **g485 / modelos-vfio / RTX 5090, 2026-11-02 UTC,
llama.cpp b12032, GSQ-RCO Q2_0 main / IQ4_NL PLE**:

| Trial | Shape/capacity requested | Actual result |
|---|---|---|
| `20261102T084149Z-resident-flash-q2` | 4096 total context, 4 slots; six CPU expert layers, lazy off, CPU weights locked | Guest OOM killed llama-server during load. No request throughput admitted. |
| `20261102T085811Z-resident-flash-q2` | 1024 context, 1 slot, microbatch 16; 17 expert matrices on CPU, input embedding on CUDA, lazy off, graphs disabled | CUDA allocation of **33601933952 bytes** failed during load. No request throughput admitted. |

The guest reports **32860396 KiB MemTotal**, about **33.649 GB**, after kernel
reservations. Combined with the earlier 32607-MiB usable framebuffer this is
about **67.839 GB** before engine allocations. File sizes alone therefore
overstate usable headroom. Both failed guests returned a healthy vendor value;
no `0xffff` condition was observed in these checks.

The pinned BF16 source (nine shards, about 354 GB) was downloaded. A new
CPU-only preparation job was started using the unchanged native
`llama-quantize`, the publisher's **580038752-byte imatrix** (926 entries,
582 calibration chunks), and these rules: IQ2_XXS routed gate/up, Q2_0 routed
down, IQ4_NL PLE, native Q4_K_M for the remaining eligible tensors. The tool's
**dry-run**, not completed inference, reports **61304.68 MiB / 2.91 BPW**.
The actual output inventory, hardware fit and quality must be checked before
calling it an all-resident result. The calibration corpus was supplied by
the publisher; its contents were not independently audited here.

### Historical external blocker and recovery point

**Resume, 2026-11-02 19:30 UTC coordinator handoff:** the unchanged `ws.sh`
now supplies its Cloudflare/lab fallback. Access is restored; no local network
setting is changed in this resume. New raw results have been fetched and their
transfer SHA256 checked. Both CPU preparations completed: the BF16 input's
nine LFS hashes passed, and the mixed output is **64293640608 bytes** across
nine shards. Its tensor ledger contains **32086425600 expert bytes,
3396052480 other-main bytes and 28800138240 PLE bytes**, excluding headers.
These are actual output counts; GPU fit and BF16-relative quality remain to
be tested. The historical interruption below remains for provenance.

At **2026-11-02 17:05 UTC**, the local Tailscale client reported no coordination
map for over seven hours and TLS registration resets. Both helper SSH hops
timed out. A service restart was denied by Windows service permissions;
rebind/netmap-refresh attempts did not restore connectivity. This is an
access failure, not evidence of a GPU fault. The best-mode profile launch did
not reach the Workspace. No design/operator-instruction document was edited.

At that interruption, remote raw results were not yet copied into this local mirror. The BF16 image
builder and mixed quantizer were started; their completion and cleanup are
**unverified** after access loss. The last verified best run is the normal
`090714` run above. The then-required remaining work was: sync the latest local harness,
inspect both preparation receipts, profile the best native configuration,
run BF16 quality controls and the mixed all-resident candidate, render the
complete matrix, review it, and clean temporary runtime resources. Publication was
also pending; no force-push or foreign-path staging was performed.

## Measurement boundaries and reproduction

Run each guest through the existing lock wrapper; it releases the GPU on exit:

```bash
cd /workspaces/repository
/workspaces/venvs/perf-vllm/bin/python serve/perf/prepare-resident.py iq2
PERF_SUITE=flash PERF_RESIDENT_VARIANT=iq2 serve/perf/run.sh resident
PERF_SUITE=flash PERF_RESIDENT_VARIANT=iq2 PERF_TOOL=nsys serve/perf/run.sh resident
# Better measured Linux loading policy:
PERF_SUITE=flash PERF_RESIDENT_VARIANT=iq2 PERF_RESIDENT_LOAD_MODE=mlock serve/perf/run.sh resident
PERF_SUITE=flash PERF_RESIDENT_VARIANT=iq2 PERF_RESIDENT_LOAD_MODE=mlock PERF_TOOL=nsys serve/perf/run.sh resident
# CPU-only preparation; avoid competing preparation I/O during measurements:
/workspaces/venvs/perf-vllm/bin/python serve/perf/prepare-lowbit.py
PERF_SUITE=flash PERF_RESIDENT_VARIANT=bf16 serve/perf/run.sh resident
PERF_SUITE=flash PERF_RESIDENT_VARIANT=mixed serve/perf/run.sh resident
```

Preparation is CPU/disk-only on `/tmp/modelos-perf`, never the scarce PVC.
The stock guest mounts its private ext4 image through virtio-blk with QEMU
`cache=none,aio=threads`. Cold means targeted lazy-table pageout, fresh IDs and **guest** `drop_caches=3`; no host cache
drop occurs. CPU expert pages locked by the engine should remain resident;
`mincore` checks their file ranges without faulting them in. smaps records
locked ranges and RSS. Q2_0 uses locked heap allocations instead of file-page
residency, and is checked accordingly. Disk service time, CPU core-seconds and
GPU intervals overlap and are never added into a fictitious serial total.

The normal run records native server prompt/decode timings, submission-start
TTFT, complete-cohort token rates, block reads/busy time, faults, QEMU CPU,
RSS samples and NVML VRAM/PCIe samples. Its readonly fio runs issue 4-KiB random
reads at QD1/QD32 against the guest model disk. A separate Nsight run records
CUDA kernels/copies/submission and native perf samples CPU work. Profiler
intervals must be clipped to the actual request cohort; compilation/load and
warmups are outside that cohort. Completeness warnings remain disqualifying
for an exact GPU busy/idle partition.

Quality uses a fixed twelve-item public integer QA set, native chat rendering
with thinking disabled, eight greedy output tokens, and first-integer exact
match. BF16 and quantized variants use the same engine and tokenized prompts.
We retain complete outputs and report both narrow task-score delta and token
agreement; this is not a general reasoning benchmark. The BF16 disk-streamed
reference is a correctness control, not a resident-expert performance result.

Primary capability sources: [published split-GGUF usage and allocation](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF),
[pinned llama.cpp argument definitions](https://github.com/ggml-org/llama.cpp/blob/dde879bc4f954b809892fd0d660515f42536394a/common/arg.cpp),
and [pinned lazy-tensor/locking implementation](https://github.com/ggml-org/llama.cpp/blob/dde879bc4f954b809892fd0d660515f42536394a/src/llama-model-loader.cpp).
Published model-card quality scores are not substituted for this experiment's
BF16 comparison.
