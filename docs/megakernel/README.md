# Megakernel qualification and native replay on RTX 5090

Operator 55 batching is complete: **B4 1160.213, B16 1299.979 tok/s** at
128/128 on the paged Linux DPS engine; all **40,356 IDs** match CPU/FP32,
including 64/1, 512/128, 1024/128 and live cancellation/page reuse. The
specialized 740.884 B1 control is retained; general batching regresses B1.
The identical native-compatible cubin passes **40,356 IDs on each OS**:
128/128 B4 Linux/ModelOS **656.673/662.105**, B16 **703.103/705.394**.
Observed differences are below 1% and do not establish an OS speedup.
[Full batching, long-context, controls and OS evidence](batching/README.md).

Operator 49 optimization: **DPS now qualifies at 740.884 tok/s** with static
scheduling and layer-major parallel prefill, **1.4493x** over 511.2. All
320 short tokens and warm/three timed 128-token outputs match CPU/FP32.
That pass stopped at the requested 1.3x threshold. Operator 55 then added
the separately qualified B4/B16 path described above.
[Accepted patches, full configuration and phase attribution](optimization/README.md).
The optimized same-cubin native pair passes all 1792 tokens on each OS:
**Linux 546.170, ModelOS 550.292 tok/s** at 4 vCPU / 24 GiB. The observed
+0.755% is not a proven OS gain. The 26.3% gap from the 740.884 TMA engine
appears on Linux too and is a compatibility-path cost.
[Matched optimized OS evidence](optimization/native-paired-results.json).
The following section retains the original qualification and historical OS pair.

**Before operator 49, DPS was the fastest qualified candidate on stock Linux: 511.241 output
token/s at 128 input / 128 output, B1.** Its whole-request cubin now runs
through recorded L1 bring-up in the kernel-only ModelOS guest. The
port-compatible engine measures **357.607 on Linux and 360.061 on ModelOS**.
The observed +0.686% difference does not establish a causal OS speedup.
The original Linux engine's faster copy/scheduler path cannot yet be replayed
by the native loader; the approximately 30% compatibility cost appears on
Linux too. [Port, reproduction and attribution](native.md),
[machine-checked paired results](paired-results.json).

AlpinDale also qualifies after an explicit FP32-activation/KV and argmax fix,
at **470.491 tok/s** on Linux. Its original BF16 mode remains unqualified.
Mirage's newer `mocha` branch **does build and run on SM120**, but fails four
of five full token streams. No tested general-purpose megakernel compiler
qualifies this checkpoint. DPS and the patched AlpinDale engine are bounded,
model-specific research implementations; this is not a claim of production
framework maturity. A conventional-kernel fallback was not selected because
two megakernels qualified.

## Contract and measured boundary

- Hardware: g485 RTX 5090, capability 12.0, 170 SMs, passed through to QEMU in
  `yunwei356/modelos-vfio`.
- Model: Qwen3-0.6B checkpoint
  `c1899de289a04d12100db370d81485cdf75e47ca`, checkpoint RoPE theta 1,000,000.
- Numerical gate: all five complete 64-output streams from
  [minimal-serve](../minimal-serve/reference.json), plus the
  [128/128 reference](../gpu-serve/l1-parallel-128-reference.json).
  Passing only the repetitive 128/128 stream is insufficient.
- Eligible rates: complete warm request, including prefill and generated-ID
  delivery, with no EOS stop, B1, 128 input and 128 output. Medians of three
  repeats after warmup. No networking, tokenization, boot or model-loading
  speed is included. Decode-only rates are labeled separately.
- Stock Linux: Debian 6.12.113, NVIDIA 615.78.08, CUDA 13.0, Torch
  2.13.0+cu130. Qualification guests: 4 vCPU / 24 GiB; matched OS pair:
  4 vCPU / 8 GiB.
- Every GPU guest held `flock /workspaces/gpu.lock`, with the lock released
  between guests. PCI vendor remained `0x10de` and VFIO ownership was
  preserved. A vendor `0xffff` or the shared stop marker prevents new work.
  No power cycle, reset or other lane's guest was used.

## Candidate results

| Engine and precision/configuration | Build / actual SM120 run | Five CPU/FP32 streams | 128/128 B1 output tok/s | B16 |
|---|---|---:|---:|---|
| Mirage MPK `main` / `mpk` checked dispatch | Source rejects capability 120 | unavailable | unavailable | unavailable |
| Mirage `mocha`, Ampere backend, BF16, tokens-per-batch 8 | Both pass | **1/5**, 64/320 positions | 565.710 single-run GPU diagnostic; **unqualified** | compile-time shared-memory assertion with 16 tokens |
| AlpinDale original, corrected RoPE, head 384 | Both pass | **0/5**, 11/320 positions | 490.758 diagnostic; unqualified | unsupported |
| AlpinDale head 256 control | Both pass | **3/5** | 488.256 diagnostic; unqualified | unsupported |
| AlpinDale padded-384 argmax fix | Both pass, then timing guest wedged | **3/5** | unknown | unsupported |
| AlpinDale padded argmax + explicit FP32 hidden/KV | Both pass | **5/5** | **470.491**, all timed tokens equal | unsupported |
| Qwen DPS, unmodified upstream FP16, auto/CLC | Both pass | **5/5** | **511.241**, all timed tokens equal | unsupported |
| Qwen DPS native-compatible FP16 cubin, Linux | Both pass | **5/5**, plus 128/128, four rounds | **357.607** | unsupported |
| Same DPS cubin, kernel-only ModelOS | Build and native replay pass | **1792/1792 comparisons** | **360.061** | unsupported |
| AutoMegaKernel Qwen importer | Actual meta import succeeds but omits trained Q/K norms | semantic rejection | unavailable | unavailable |

Unsupported batch/model paths are not extrapolated from B1. A diagnostic
rate is not eligible for a speedup claim. Mirage's single 565.710 measurement
is a GPU event, not a repeated end-to-end throughput result.

### Mirage: a newer branch really supports compilation for SM120

[The source audit](mirage-source-audit.json) inspected all **90 remote branch
tips** on 2026-11-02 UTC; 45 contain the persistent-kernel source path. It
executes the actual extracted linear/residual-linear dispatch methods with
inert tensors/graphs, at capabilities 120 and 100 and both CUTLASS settings.
It is a frontend test, separate from actual GPU execution.

The established exclusion is reproduced for `mpk`
`2edbcf4035d61b66fc16a1d36ffab41c4c401549` and `main`
`ffe38dff251017cdddeb1891cc808b43e7f51f25`:
`Unsupported compute capability: 120`, with or without CUTLASS.

However, [mocha at 5b3acb6](https://github.com/mirage-project/mirage/blob/5b3acb6c11d986cedfa099c47f5f6e77b8183865/python/mirage/mpk/persistent_kernel.py)
has SM120a compiler flags and dispatches to Ampere linear tasks. Its native
runtime/Cython extension builds unpatched. Actual Qwen kernels compile and
run on the 5090 with `--no-use-cutlass-kernel`; capability is never spoofed.

Actual configuration checks uncovered several separate gates:

1. Transformers 5 fails on the demo custom model's missing `pad_token_id`.
   Use the upstream-declared isolated Transformers 4.57.1 dependency.
2. A smaller page layout fails the source's fixed cache-shape assertion.
   Use the original 16 pages of 4096 entries.
3. Auto-configuration selects 144 workers, exceeding the runtime's hard
   `MAX_NUM_WORKERS=128`. The retained adapter clamps to that source limit
   and assigns 168 logical schedulers across the remaining 42 SMs.
4. One token per batch compiles/runs but produces wrong 128/128 tokens.
   The upstream default of **8 tokens per batch** passes that 128-token case,
   but passes only case 2 of the five full original streams. The other four
   match **0/64** CPU/FP32 positions each. An independent comparison with
   retained HF/BF16 outputs also passes only **1/5** streams: this is not
   merely a BF16-versus-FP32 gate difference.
5. Sixteen requests / sixteen tokens fails nvcc's static assertion in
   `multitoken_paged_attention_32_64.cuh:203` that its shared-memory
   requirement fits the runtime limit. There is no B16 run or rate.

[GPU qualification summary](mirage-gpu-qualification.json) links the
configuration to complete retained
[short-stream guest](results/20261102T024300Z/manifest.json),
[128/128 guest](results/20261102T023738Z/manifest.json), and
[B16 compiler log](results/20261102T022345Z/console.log).
Each `results/mirage-*/` directory retains the exact adapter and all IDs.

Mirage fuses a model task graph with worker/scheduler CTAs and supports
request queues and chunked prefill. Its compiled graph fixes tensor shapes,
model dimensions, token-batch budget and page configuration. This is a real
SM120 execution result, but not numerically qualified Qwen execution.
Resetting only public tensors does not reinitialize its internal scheduler:
the older tokens1 result's approximately 90k tok/s repeats return zero
outputs and are **invalid, excluded no-op measurements**. The harness now
avoids these repetitions and returns failure when the numerical gate fails.

### AlpinDale: explain and repair the numerical failure

[Upstream revision 5030e1](https://github.com/AlpinDale/qwen_megakernel/tree/5030e154d39ecd054df03eb4dd9c8aa8185414d1)
builds for SM120 but fails every original BF16 stream (16/320 matching
positions against HF/BF16; 11/320 against CPU/FP32). C++20 is selected for
current Torch headers and the adapter supplies the checkpoint's actual
RoPE theta instead of upstream's hardcoded 10,000.

The default 384-thread LM-head reduction assumes a power-of-two block.
At width 3 its halving loop drops one subgroup. The
[exhaustive witness](qwen-reduction-check.json) loses 128 of 384 possible
unique maxima. A forced-input GPU witness selects 40864, although a complete
FP32 projection of the **same final hidden vector** has argmax 14582.
The 256-thread control selects 14582. The
[padded reduction patch](../../experiments/megakernel/qwen-padded-argmax.patch)
repairs both affected final reductions, preserving the 384-thread setting.

This selection defect does not explain all body drift: the 256-thread
control and padded fix still pass only 3/5 CPU/FP32 and 1/5 HF/BF16 streams.
Forced-input BF16 hidden relative L2 errors versus HF are approximately
0.45%, 0.59%, and 2.91% after 1, 2, and 28 layers. The engine rounds
hidden/KV to BF16 while keeping many intermediate operations FP32, so its
rounding points do not reproduce HF/BF16.

The padded-only guest passed numerical checks for three streams, then
wedged during timing. It was terminated by this lane; no rate is invented.
A source race also resets the global barrier generation in block 0 while
peers can already enter it. The wedge is consistent with that race but is
not causal isolation. [Retained failed guest](results/20261102T010153Z/manifest.json).

The [FP32 hidden/KV patch](../../experiments/megakernel/qwen-fp32-activations.patch),
applied after the padded reduction, retains the original GEMV, attention,
MLP, sampling and scheduler code. It makes hidden/KV/RoPE buffers FP32,
keeps weights BF16, and preserves the completed initial barrier generation.
The adapter supplies the matching buffer types and disables TF32 for the
independent HF/FP32 comparator. This doubles hidden/KV element width.
**The old BF16 ABI is not silently qualified.**

This explicit mode passes every CPU/FP32 and HF/FP32 short stream and every
128-token timed output. Hidden relative error is below 8e-7 through 28 layers;
median B1 rate is 470.491 tok/s. [Complete checks](results/qwen-fp32/correctness.json),
[timings](results/qwen-fp32/metrics.json),
[guest](results/20261102T013149Z/manifest.json).
The published patch and [exact usage](../../experiments/megakernel/README.md) are
kept in this repo as the authorized alternative to creating an upstream fork.

This model-specific engine performs each forward with a cooperative
persistent grid, followed by head selection; the Python adapter coordinates
prefill/decode calls. Its dimensions and scheduling are specialized and its
ABI is single-sequence. B16 is unsupported.

### DPS: selected qualified whole-request engine

[Revision 5bb05f5](https://github.com/emmanuelalo52/Qwen3-0.6B-megakernel-RTX-5090/tree/5bb05f54c1339a8d1ccc8968ca2278772f38b120)
builds unchanged with `DPS_ARCH=120a`. It fuses prefill, decode, head and
token feedback into a whole-request launch, with dynamic persistent task
scheduling, fixed Qwen3-0.6B dimensions, FP16 storage/activation and a
single-sequence ABI. Its original auto mode uses CLC, real mbarrier, 170 SMs,
320 threads/CTA, 81,664 shared bytes, two weight stages and one scheduler stage.
The original Python loader allocates a 2048-token maximum context.

All 320 short-reference tokens match CPU/FP32 and HF/FP16; all three timed
128-token outputs match. Median full request rate is 511.241 tok/s.
[Complete outputs](results/qwen-dps/correctness.json),
[timings](results/qwen-dps/metrics.json),
[guest manifest](results/20261102T011008Z/manifest.json),
[console](results/20261102T011008Z/console.log).
FP16 checkpoint conversion is not exactly lossless; the raw result's wording
is corrected with exact error counts in [the native report](native.md).

The ordinary-compiler native port retains whole-request fusion and the same
FP16 operations, using the upstream copy/scheduler compatibility paths.
Both OSes pass 24 requests / 1792 token comparisons with the identical cubin.
[The native report](native.md) explains constant-bank relocation, recorded
QMD normalization, the private Linux source patch, CPL0/`mm=none` evidence,
the final ELF audit, all paths/hashes, and reproduction commands.

## Other maintained candidates: explicit source/semantic exclusions

[Build logs and artifact hashes](builds/manifest.json) distinguish builds from
token acceptance. No target-model speed is substituted from a different GPU,
model, precision or toy example.

| Source | Pinned revision | Reason target-model execution is unavailable |
|---|---|---|
| [AutoMegaKernel](https://github.com/RightNow-AI/AutoMegaKernel/tree/884534c4d2dbed4381576f81a79ae97feca53c34) | `884534c4d2dbed4381576f81a79ae97feca53c34` | Actual Qwen3 meta import succeeds but references zero of its 56 trained Q/K norm weights, in both graph registry and node inputs. [Import witness](automegakernel-import.json). Semantically incomplete graph; no target-model CUDA build/run/rate is claimed. |
| [Luce](https://github.com/Luce-Org/lucebox/blob/89fddc3d0ccb0154908434618d08cab5c10b58e9/optimizations/megakernel/README.md) | `89fddc3d0ccb0154908434618d08cab5c10b58e9` | Consumer SM120/NVFP4, but the single-model implementation is Qwen3.5-0.8B with 18 DeltaNet + 6 attention layers, B1. Needs a new model implementation for this checkpoint. |
| [Hazy Megakernels](https://github.com/HazyResearch/Megakernels/blob/7309cec801537b61fea3b50d7dfe454a6cde578e/README.md) | `7309cec801537b61fea3b50d7dfe454a6cde578e` | Shipped low-latency Llama targets H100 or B200; no Qwen3-0.6B/SM120 build/run is established. |
| [SGLang-NVIDIA-Mega](https://github.com/sgl-project/sgl-nvidia-mega/blob/b61745efcd99cbe9f5d350a2e07a926dfff0a33b/README.md) | `b61745efcd99cbe9f5d350a2e07a926dfff0a33b` | Published DeepSeek-V4.1-Flash, Qwen3.5-397B and Kimi K3 configurations target SM103 with TP4/8; wrong model and single-GPU hardware contract. |

## Kernel versus OS, and completion boundary

| Engine | Stock Linux B1 | Same-engine ModelOS B1 | OS attribution |
|---|---:|---:|---|
| Original DPS auto/CLC | 511.241 | unavailable on original TMA path | unknown; native loader lacks device-builtin resolution |
| Port-compatible DPS, identical cubin | 357.607 | 360.061 | observed +0.686%; not a proven OS gain |
| AlpinDale explicit FP32 | 470.491 | not ported; slower qualified Linux candidate | unknown |
| Mirage / AMK / excluded-model engines | no eligible target-model rate | not ported | unknown |

GPU globaltimer covers nearly all of the paired DPS request time. Clocks
were not locked and boots were sequential. The approximately 30% loss from
original DPS is a framework compatibility/ABI/configuration cost also seen
on Linux; its subcomponents are not individually isolated. The roughly 45x
change from the established 7.98 tok/s ModelOS prototype to 360.06 is an
engine/kernel/precision change, **not a 45x OS gain**. The established SGLang
757 tok/s remains faster; eliminating all its decode gaps has only the given
1.056x ceiling. No new SGLang measurement is claimed here.

B16 remains unsupported by both qualified frameworks, native context is 256,
and these are warm GPU requests rather than TCP serving. All required
qualification, selected-framework native replay and matched OS evidence are
published within this bounded contract; production maturity, generic model
support and B16 throughput remain unavailable rather than inferred.
