# Megakernel qualification on RTX 5090

This lane tests Qwen3-0.6B checkpoint
`c1899de289a04d12100db370d81485cdf75e47ca` on g485, in the existing
`yunwei356/modelos-vfio` Workspace. Results below distinguish source/build,
stock-driver execution, exact token qualification, and kernel-only replay.
An unqualified engine's diagnostic throughput is never an eligible speedup.
Work in progress: Linux token tests are queued behind the shared GPU lock;
no new ModelOS result or OS speedup is established yet.

## Step 1: live source eligibility, 2026-11-02 UTC

`python3 serve/megakernel/source-audit.py` inspected all **90 current remote
Mirage branch tips**. At 45 tips the MPK source path exists; missing paths are
recorded as HTTP status, not assumed to be unsupported. The script executes
the actual extracted linear and residual-linear Python methods with inert
graph/tensor objects at capabilities 120 and 100, with both values of the
CUTLASS configuration. This is a frontend dispatch test, not GPU execution.
Full revisions, hashes, exact errors and immutable source URLs are in
[the source audit](mirage-source-audit.json).

The established exclusion still holds for `mpk` at
`2edbcf4035d61b66fc16a1d36ffab41c4c401549` and `main` at
`ffe38dff251017cdddeb1891cc808b43e7f51f25`: capability 120 raises
`Unsupported compute capability: 120`, with or without CUTLASS.
However, **the `mocha` branch is a genuine new candidate**:
[`5b3acb6c11d986cedfa099c47f5f6e77b8183865`](https://github.com/mirage-project/mirage/blob/5b3acb6c11d986cedfa099c47f5f6e77b8183865/python/mirage/mpk/persistent_kernel.py)
contains SM120a compiler flags and dispatches 120 to `linear` /
`linear_with_residual` (the Ampere-style path). The dispatch tests return
these task names. This does not establish that every Qwen operation compiles
or runs; the branch is being built and must pass the actual model tests.
No capability is spoofed to 100, and no SM100 cubin is submitted on SM120.

## AlpinDale numerical investigation

Upstream remains at
[`5030e154d39ecd054df03eb4dd9c8aa8185414d1`](https://github.com/AlpinDale/qwen_megakernel/tree/5030e154d39ecd054df03eb4dd9c8aa8185414d1).
The prior run failed all five BF16 streams. A newly identified independent
correctness defect is the LM head's default **384-thread argmax reduction**.
Its `s = blockDim.x / 2; s > 0; s >>= 1` algorithm assumes a power-of-two
thread count. At active size 3 it drops the third remaining subgroup.
Exhaustively putting a unique peak at each input thread shows that **128
of 384 possible peak positions disappear**. Both 256 and 512 preserve all
peaks; padding 384 to 512 also preserves all peaks.
[Exhaustive CPU witness](qwen-reduction-check.json). This demonstrates a real
selection defect, not that it explains every model mismatch.

Both the unchanged default and an otherwise identical `LDG_LM_BLOCK_SIZE=256`
configuration build with Torch 2.13 / CUDA 13.0 and C++20 in this Workspace.
The checkpoint RoPE theta is 1,000,000, and is explicitly supplied in both
runs (upstream hardcodes 10,000). Each configuration gets a separate locked
stock-driver guest, complete five-by-64 comparison against the original
CPU/FP32 tokens and an independent HF/BF16 comparison, followed by three
128/128 B1 timing repeats after warmup. Upstream has a single-sequence ABI:
**B16 is unsupported**, rather than an extrapolation from B1.

## Additional candidates

- [Qwen3-0.6B-megakernel-RTX-5090](https://github.com/emmanuelalo52/Qwen3-0.6B-megakernel-RTX-5090/tree/5bb05f54c1339a8d1ccc8968ca2278772f38b120),
  revision `5bb05f54c1339a8d1ccc8968ca2278772f38b120`, has a newer dynamic
  persistent scheduler, a documented `DPS_ARCH=120a` build, and fp16 rounding
  intended to match HF. Its CUDA extension built successfully without source
  edits. It fuses prefill, decode, head and token feedback into one request
  launch. Exact tokens, actual SM120 execution and timings remain unverified.
- [AutoMegaKernel](https://github.com/RightNow-AI/AutoMegaKernel/tree/884534c4d2dbed4381576f81a79ae97feca53c34),
  revision `884534c4d2dbed4381576f81a79ae97feca53c34`, advertises consumer
  Blackwell and Llama-family import. Its Qwen3 Q/K normalization semantics
  require checking; Llama or toy correctness cannot qualify this checkpoint.

## Acceptance and attribution

Every GPU guest is protected by `/workspaces/gpu.lock`, limited to 24 GiB,
and checks PCI identity before and after. Vendor `0xffff` or the existing
shared stop marker prevents further GPU work. Stock guest artifacts stay
under `/workspaces/megakernel/`; the runner uses its own initramfs, job,
logs and caches without overwriting another lane's guest job.

Only an engine with verified tokens can be selected for ModelOS. The next
gate is its ordinary compiler cubin through recorded L1 bring-up into a
CPL-0, `mm=none`, libcuda-free guest. Linux and ModelOS must run the same
engine, weights, kernels, shape and token-selection semantics before an OS
contribution is reported. If no megakernel qualifies, the alternative is a
standard optimized kernel graph, and will be identified as such.

The existing 7.980 token/s ModelOS prototype versus SGLang's 757.306 token/s
is a cross-kernel/engine comparison, not an OS ablation. Perfect removal of
SGLang's measured decode gaps has only a 1.056x ceiling. This lane reports
new source/build evidence separately and currently claims no OS speedup.

## Step 2: reproducible builds and model-semantic gates

[Build evidence](builds/manifest.json) retains hashes of the actual extensions
and complete build logs. The `mocha` native runtime and Cython extension build
without a source patch, and `import mirage` succeeds after installing the
missing build/visualization Python dependencies in this lane's own target.
AlpinDale's original, 256-thread control and padded-384 patch all build.
The DPS extension builds unmodified for `compute_120a` / `sm_120a`.
These are build results; locked GPU token checks remain queued.

The actual AutoMegaKernel `from_hf` importer accepts the Qwen3 config/meta
model but references **zero of its 56 trained Q/K norm weights**, both in
the graph's weight registry and every node's inputs. The
[import check](automegakernel-import.json) records the actual graph summary
and missing keys. Thus a returned import is insufficient: this graph omits
required Qwen3 operations and cannot qualify this checkpoint. No toy/Llama
speed is substituted, and B1/B16 target-model rates are unavailable.

Other maintained source checks (2026-11-02 UTC) are explicit exclusions:

| Source | Revision | Target-model eligibility |
|---|---|---|
| [Luce](https://github.com/Luce-Org/lucebox/blob/89fddc3d0ccb0154908434618d08cab5c10b58e9/optimizations/megakernel/README.md) | `89fddc3d0ccb0154908434618d08cab5c10b58e9` | SM120/NVFP4 is advertised, but the single-model implementation is Qwen3.5-0.8B with 18 DeltaNet + 6 attention layers, B1 only. It cannot execute this Qwen3-0.6B checkpoint without a new model implementation. |
| [Hazy Megakernels](https://github.com/HazyResearch/Megakernels/blob/7309cec801537b61fea3b50d7dfe454a6cde578e/README.md) | `7309cec801537b61fea3b50d7dfe454a6cde578e` | The shipped low-latency Llama build targets H100 or B200. No Qwen3-0.6B / SM120 qualification is advertised or measured here. |
| [SGLang-NVIDIA-Mega](https://github.com/sgl-project/sgl-nvidia-mega/blob/b61745efcd99cbe9f5d350a2e07a926dfff0a33b/README.md) | `b61745efcd99cbe9f5d350a2e07a926dfff0a33b` | Published model table covers DeepSeek-V4.1-Flash, Qwen3.5-397B and Kimi K3 on SM103/TP4 or TP8. This is not the Qwen3-0.6B / single-SM120 configuration. |

No builds, token passes or target-model speeds are invented for these
out-of-model implementations. Their exclusions are source gates, with the
separate build/run gates retained for the three plausible Qwen candidates.

## Step 3: first real GPU qualification

Fresh stock Linux guests ran on the actual RTX 5090 (capability 12.0),
NVIDIA 615.78.08, four vCPUs and 24 GiB. Every completed/aborted guest below
left PCI vendor `0x10de` and VFIO ownership intact. Each had its own lock
interval; no host recovery or rebinding was performed.

| Candidate/configuration | CPU/FP32 full streams | Same-precision HF full streams | 128/128 B1 output token/s | B16 |
|---|---:|---:|---:|---|
| AlpinDale original, RoPE corrected, head 384 | 0/5 (11/320 positions) | BF16 0/5 (16/320 positions) | 490.758 diagnostic; 930.960 decode-only | Unsupported |
| Same source, head 256 | 3/5 | BF16 1/5 | 488.256 diagnostic | Unsupported |
| Padded argmax patch, head 384 | 3/5 | BF16 1/5 | unknown: guest wedged in timing after numerical checks | Unsupported |
| Qwen DPS, upstream unmodified, FP16, auto/CLC | **5/5 (320/320)** | **FP16 5/5** | **511.241** | Unsupported |

Rates are medians of three repeats after warmup, direct generated-ID delivery,
including prefill, with fixed 128 input / 128 output and no EOS stop. The DPS
128/128 output also matches all 128 CPU/FP32 tokens in each repeat. Its full
request is one launch. Its measured configuration uses CLC, 170 SMs, 320
threads/block, real mbarrier, 81,664 shared bytes, two weight stages and one
scheduler stage. No shape/batch extrapolation is reported.
[Complete DPS outputs](results/qwen-dps/correctness.json),
[timing repeats](results/qwen-dps/metrics.json),
[guest manifest](results/20261102T011008Z/manifest.json),
[console](results/20261102T011008Z/console.log).
This is a bounded model-specific research implementation, not a claim of a
production generic megakernel compiler. It is the first numerically qualified
candidate in this lane.

The argmax defect has a direct GPU witness: for a forced identical first
input, the original engine selected token 40864 while a full FP32 projection
of the **same final normalized hidden vector** selected 14582. The 256-thread
configuration selects 14582. The hidden vector is unchanged across that
configuration change, so the selection error is separate from body drift.
Its BF16 hidden-state relative L2 differences from HF are about 0.45%, 0.59%,
and 2.91% after 1, 2 and 28 layers. The body keeps many intermediates FP32 but
rounds hidden/KV to BF16; it does not reproduce all HF/BF16 rounding points.
Fixing the lost maximum alone therefore does not qualify the full model.

The padded-384 guest completed its numerical checks, then stopped advancing
in the timing phase and was terminated by this lane. Its
[failed manifest](results/20261102T010153Z/manifest.json) is retained; no timing
is invented. An additional source defect was found: block 0 resets the global
barrier counter/generation inside the kernel while peer CTAs can already use
those locations. A peer arriving before that reset can lose its arrival or
observe the previous generation. The observed wedge is consistent with this
race, but a single abort does not establish causal isolation. An explicit
FP32-activation/KV mode with a generation-preserving initial barrier is being
tested separately; no success is claimed yet.

Mirage mocha's first actual guest hit its custom model's incompatibility with
Transformers 5 (`pad_token_id` absent), before graph compilation. The declared
Transformers 4.57.1 dependency is now isolated in this lane's own package
target for a retry. This environment failure is not called SM120 rejection.
Native DPS replay and the matched Linux/ModelOS timing are the next gates.

## Step 4: AlpinDale numerical failure resolved in an explicit FP32 mode

The [FP32 activation/KV patch](../../serve/megakernel/qwen-fp32-activations.patch),
applied after the padded argmax patch, preserves the upstream model-operation
implementation while eliminating hidden/KV BF16 truncation and the initial
barrier-reset race. The adapter provides FP32 RoPE tables, hidden and K/V
buffers and disables TF32 for the independent HF/FP32 comparison. This is a
new, stated precision mode; it does not qualify the old BF16 mode.

All **320/320 short-reference tokens** match CPU/FP32 and HF/FP32. All three
128/128 timed outputs also match **128/128**. The median direct B1 rate is
**470.491 output token/s**, including token-by-token prefill, after warmup.
B16 remains unsupported. On a forced common input, relative hidden L2 error
versus HF/FP32 is 2.55e-7, 3.71e-7 and 7.71e-7 after 1, 2 and 28 layers,
respectively. The five-stream plus warmup/timing run completes without the
previous stall; this is bounded liveness evidence, not a universal race proof.
[Tokens/hidden checks](results/qwen-fp32/correctness.json),
[timings](results/qwen-fp32/metrics.json),
[guest](results/20261102T013149Z/manifest.json),
[console](results/20261102T013149Z/console.log).

DPS remains faster at the matching B1 128/128 boundary (511.241 versus
470.491). Therefore **DPS remains the selected framework** for the native
port. The patch and its exact precision/memory implications are retained in
`serve/megakernel/`; no upstream fork is necessary to reproduce it.
