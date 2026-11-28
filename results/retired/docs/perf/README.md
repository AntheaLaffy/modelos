# ModelOS performance lane

The primary target is **at least 2x SGLang at each matched shape** (quote 56);
the [quote-56 ledger](2x-ledger.md) records native tuning, exact-token gates and
measured DRAM ceilings. The independent strongest-alternative line still applies.

Acceptance compares **at least 1.3x the strongest baseline on the same hardware
and matched boundary**, not 1.3x 511.2 tok/s. The 664.56 tok/s stop condition
was coordinator-authored and was not an operator target; 740.88 tok/s has not
met the design acceptance line. Every comparison must identify engine versus
TCP boundary, model/shape, batch, precision and token-correctness gate.

Evidence dates: **2026-11-01–02 UTC**, g485 / `yunwei356/modelos-vfio`, one RTX
5090 passed through to QEMU. The original measurements concern Qwen3-0.6B checkpoint
`c1899de289a04d12100db370d81485cdf75e47ca`; the whole-path extension also
measures controlled Qwen3-8B partial CPU offload. the coordinator decides the technical
direction; this lane does not change the design or operator-instruction files.

Operator quote 53 corrects the Flash-Next scene: **experts stay resident in
RAM/VRAM; only cold N-gram rows use disk**. The
[resident-expert account](resident-experts.md) records the capacity arithmetic,
native llama.cpp trials, tuning and BF16 quality controls. The earlier NVFP4
disk-expert runs below are retained controls; they do not meet that placement.
The [completed resident matrix](resident-matrix.md) records a native Linux
resident-expert / cold-table baseline: 7.663 output tok/s at 2048/16,
concurrency 4, warm guest cache, IQ2_XS, fresh TCP and no KV reuse. Its best-mode
profile and BF16 quality controls completed. IQ2_XS matches 12/12 narrow QA
answers but only 2/12 general token streams. A new 64.294-GB mixed quantization
scored 11/12 QA; tested all-resident configurations failed before a completed
request. These failures are retained, not called a fit. Cited assets are kept;
[artifact availability](artifact-availability.md) records coordinator deletions.
Final evidence extends through **2026-11-03 UTC**.

Operator quotes 50-52 add the [prefill/NVFP4 account](prefill-nvfp4.md),
[512-4096 prompt matrix](prefill-matrix.md), and the actually executed
[Flash-Next disk-expert streaming control](flash-offload.md) with its
[cold/warm, memory and I/O matrix](flash-matrix.md). Flash-Next uses an
independent stock-Linux guest capped at 30000 MiB RAM, one RTX 5090 and a
private direct-I/O model disk. This establishes a Linux baseline to beat;
it does not establish an OS performance win. CUDA completeness warnings
and unsupported current-service shapes remain explicit.

The deliverable consists of the [baseline matrix](baselines.md),
[measured breakdown](breakdown.md), [ranked proposals](mechanisms.md), and
[reproduction and metric definitions](reproduce.md). The
[whole-path account](path-decomposition.md) extends this to layers 1–6,
short outputs/prefill and CPU offload; its [versioned tables](results/path-matrix.md)
keep profiled versus normal measurements and failed/unsupported rows separate. The
[graph/persistent comparison](graph-controls.md) identifies the outstanding
matched ModelOS controls required by operator quote 45. Bounded run evidence is
under [results/](results/); weights, guest roots, caches and raw profiles stay
outside Git. The quote 50-52 large assets use `/tmp/modelos-perf` on the
container-root disk to protect the nearly full Workspace PVC. `unknown`, failed startup and unsupported
shapes are not zero throughput and are not successful comparisons.
The [metric correction report](metric-corrections.md) resolves audit A07--A09:
submission TTFT, scheduled-arrival latency and dispatch delay are separate;
open-loop goodput uses the arrival window, and CPU/API trace intervals are
clipped at both boundaries. Original records remain available. Corrections
change reported latency/goodput values, not fixed-batch output throughput or
the measured GPU busy/gap ceilings.

The L1 arithmetic control has now been timed with device phase timestamps:
32/32 output IDs match the CPU golden prefix. Its mean decode step is 1.07449 s,
of which 0.856927 s is transformer layers, 0.215395 s is final normalization
and output head, and 0.002157 s is sampling. This is a one-warp functional
implementation. A resident kernel is not evidence of high SM utilization.
It is a historical functional control. The later accepted graph TCP image is
independently frozen and measured in the [whole-path account](path-decomposition.md#frozen-current-modelos-graph-tcp-service),
including all five shapes at offered B1/B16, native GPU/CPU counters and
targeted connection timing. Its 128/128 B1 cohort is 722.331 ms with 700.969 ms
GPU body; unsupported 2048/32 and variable admission remain explicit.

The corrected eager reference matrix has 36 measured cells (three repeats
of 12 shapes). At 128 input / 128 output, B1 delivers 96.74 token/s and B64
5605.03 token/s, using medians of three runs. It is a direct Python control,
not the serving baseline to beat. The service matrix and final winner are
reported only from successful server runs in the baseline report.

In the original 128/128 fixed-batch sweep, the strongest points are SGLang 0.5.23 /
Triton attention at B1/B4/B16 (**757.31 / 2339.17 / 6965.25 output token/s**),
and vLLM V1 0.32.0 / 8192-token budget at B64 (**20974.29 output token/s**).
Both retain CUDA graphs and their native prefix caches. See the
[complete versioned matrix](results/matrix.md) for all shapes, latency tails,
goodput observability bounds, CPU and board energy. These are best observed
configurations in this sweep, not a long-running capacity certification.
The later host-CPU follow-up repeats the selected configurations and adds
per-cell physical QEMU CPU counters, separately from guest server CPU and
boot-to-exit totals. Its [baseline report](baselines.md#physical-host-cpu-follow-up)
retains measured bracketing overhead and the updated throughput observations.

SGLang's GPU annotations separate its **31 decode steps**: **1.27184 ms GPU
activity + 0.07072 ms gaps per decode step**, or 94.732% GPU activity. Perfect
gap removal has a decode-window ceiling of **1.056x**. The whole request's
GPU span, mixing one prefill with those decode steps, is 84.462% active and
has a **1.184x** ceiling. Fusion/parallel kernels,
then persistence with device sampling, then batching/scheduling rank ahead
of KV/prefix placement, mixed LoRA and copy removal for this measured case.
Even with every decode gap removed, 1.3x still requires about 18.80% less GPU work.
Profiler overhead and mixed prefill/decode mean this is a diagnostic ceiling,
not a direct prediction of uninstrumented speedup.

Mirage MPK's checked dispatch excludes SM120. The SM120-specialized Linux
Qwen megakernel ran but failed all five independent BF16 token streams;
its speed is excluded from eligible wins. No mature, numerically qualified
generic Qwen3 SM120 megakernel baseline was established.
L1 later published [functional kernel-only Qwen CUDA Graph execution](../gpu-serve/l1.md#captured-cuda-graph-kernel-only-execution-passed)
with 320/320 golden tokens (`11ca7c2`); its three-kernel typed replay subset is
a functionality result. The later [native launch controls](graph-controls.md#native-functional-core-launch-evidence)
(`3f13fe7`) show about 1.0603x finite/persistent on the one-warp core and no
established benefit from adding software graph interpretation to persistence.
Ordinary BF16 tensor cores, tiled online attention, paged KV and concurrent
channels subsequently passed bounded native fixtures (`9f997bc`); the
[coverage and limits](graph-controls.md#common-kernel-functional-coverage)
separate this functional progress from throughput. The optimized paired
Linux/ModelOS serving comparison remains pending.
TRT-LLM 1.2.1's BF16 PyTorch configuration **did** complete the 5090 matrix
with native autotuning and CUDA graphs; its earlier startup failures do not
establish hardware incompatibility.

Run the suite from the VFIO Workspace:

```sh
serve/perf/run.sh                         # ordinary Linux server/eager guests
serve/perf/run.sh megakernel profile l1 ncu
```

Each backend gets its own `flock /workspaces/gpu.lock` interval through guest
teardown and PCI checks. No host driver binding/reset/recovery is performed.
Vendor `0xffff` or the shared stop marker prevents further GPU work. See the
reproduction guide for preparation; installing a package is not a benchmark.

The ordinary-Linux controls do not establish the OS contribution. That needs
Linux and ModelOS running the same parallel kernels, precision, queue protocol,
shapes and sampling, followed by a same-SLO serving comparison against the
strongest tuned server. No 1.3x ModelOS advantage is established by this report.
