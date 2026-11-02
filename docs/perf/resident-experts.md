# Resident experts and cold N-gram rows (operator quote 53)

Quote 53 corrects the target: the routed-expert bank must stay in RAM/VRAM;
disk serves cold N-gram/vocabulary rows. The earlier
[NVFP4 disk-expert measurements](flash-offload.md) remain a useful control,
but **do not satisfy this corrected target**. The new experiment uses an
unchanged existing llama.cpp engine, not new inference/offload plumbing.

The [prefill matrix](prefill-matrix.md) and [small-model NVFP4 account](prefill-nvfp4.md)
are still valid; this experiment changes the Flash-Next capacity/placement scene.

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
usable framebuffer, about 34.190 GB; guest RAM plus that framebuffer is about
68.550 GB before runtime memory. A 68.026-GB IQ2_XS file set leaves only about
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

## Measured progress and incomplete work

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

### Current external blocker and recovery point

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

Remote raw results were not yet copied into this local mirror. The BF16 image
builder and mixed quantizer were started; their completion and cleanup are
**unverified** after access loss. The last verified best run is the normal
`090714` run above. Required remaining work is: sync the latest local harness,
inspect both preparation receipts, profile the best native configuration,
run BF16 quality controls and the mixed all-resident candidate, render the
complete matrix, review it, and clean the owned large assets. Publication is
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
# Once CPU preparations complete and there is no competing preparation I/O:
/workspaces/venvs/perf-vllm/bin/python serve/perf/prepare-lowbit.py
PERF_SUITE=flash PERF_RESIDENT_VARIANT=bf16 serve/perf/run.sh resident
PERF_SUITE=flash PERF_RESIDENT_VARIANT=mixed serve/perf/run.sh resident
```

Preparation is CPU/disk-only on `/tmp/modelos-perf`, never the scarce PVC.
The stock guest mounts its private ext4 image through virtio-blk with QEMU
`cache=none,aio=threads`. Cold means **guest** `drop_caches=3`; no host cache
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
