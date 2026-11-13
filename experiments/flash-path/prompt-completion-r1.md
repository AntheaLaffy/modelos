# Complete Flash launch observations

One instrumented existing standard five-request scene,
`/workspaces/modelos/jobs/bench-flash-prompt-completion-r1`, 2026-11-13.
The profile build, scene and ordinary production rebuild all returned0.
The same canonical image/build was restored to profile0 at09:11:37UTC;
the earlier long lock hold ended normally. A queue timeout preceded the
first build, not a stuck GPU job; its bookkeeping flag was archived/retired.

All5requests/640tokens completed. All **28,564 launches** have timestamps,
with **zero missing** and a valid initial GPU marker in all five prompts.
All230Expert spans and230paired wall spans are valid. The diagnostic chain
tail timestamp/acquire/original-D publication therefore executes correctly
on this workload; this is not GPU fault-recovery coverage.

| Explicit callsite phase | Mean completion deltas, ms |
|---|---:|
| setup | 1.288 |
| PLE kernels | 3.516 |
| attention and its hyper-connections | 86.023 |
| routing and its hyper-connections | 19.530 |
| shared Expert preparation | 27.055 |
| routed Experts, including first two resident layers | 258.891 |
| combine | 14.420 |
| total GPU-marker-to-last-completion envelope | 410.722 |

These partition the completion timeline. Each delta includes intervening
host gaps, copies, dependencies and diagnostic release/fence overhead; it is
**not an isolated kernel duration**. In particular, shared's first launch
can carry host routing/planning time, gather can carry its preceding CE wait,
and combine can carry a CPU join. No150us cutoff reclassifies this time.

The largest exact entries (identities are rows of the generated prompt module
table; full mangled names and all rows remain in the raw log):

| Kernel ID | Entry | Mean delta, ms | Mean launches |
|---|---|---:|---:|
| 48 | `copy16_group_kernel` | 90.696 | 499.4 |
| 61 | `dequant_kernel<14,H16,false>` | 36.806 | 128 |
| 46 | captured CUTLASS BF16 `64x64_64x6` | 20.792 | 336 |
| 100 | `mul_mat_q<20,24,false>` | 14.066 | 81.4 |
| 22 | `moe_combine_write_norm_rs_kernel` | 13.592 | 46 |
| 45 | captured CUTLASS F16 `128x64_64x3` | 12.695 | 300 |

Attention/routing matter, but the largest entry still lies at the Expert
gather/copy boundary. The exact Q6 dequant entry is the largest dense entry.
Source inspection alone does not justify changing it: Strata CUDA also uses
the plain form on this card (`src/kernels/cuda/dequant_bf16.cu:376`); its vector
default is sm75-only and the padded native GEMM path at `gemm.cu:1374` is HIP
only. These are not measured missing CUDA optimizations. Its native dense
weights also dequantize per call (`gemm.cu:1422`), so caching them would be a
deliberate residency change with a capacity cost. MMQ's selected tile rule,
group size and hardware shared-memory bound need actual matched activity,
rather than assuming that a larger scratch/tile is automatically equivalent.

The instrumented HTTP TTFT p50 is719.959731ms and mean host prompt total
639.270128ms. They include the large completion report before returning to
the client and must **not** replace the profile0 affected result488.900202ms.
Mean run-wait is407.074152ms; profile0's prior378.975835ms differs, with
diagnostic tail bridges, per-launch releases and route/output changes all
present. No speedup or isolated instrumentation overhead is claimed here.
The independent exact-stream oracle remains unavailable; output comparison
is an observation, never an identical-token gate. Against profile0 stages-r2,
3/5observed streams match; the other two differ at10/128 and90/128positions,
100/640overall. Different speculative/output work also limits TPOT attribution.

Raw done/profile/requests/guest logs remain in the job. Derived exact rows
are `/workspaces/.agent-state/lanes/ws/dma/completion-r1-analysis.json` and
`completion-r1-output-comparison.json`. Next use the prepared clock-enabled
Strata capture on the same five distinct prompts, then change the largest
measured dispatch/transfer difference. The final standard c1/c4 confirmation
remains after the implementation batch.
