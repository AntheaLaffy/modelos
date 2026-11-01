# ModelOS performance lane

Evidence date: **2026-11-01 UTC**, g485 / `yunwei356/modelos-vfio`, one RTX
5090 passed through to QEMU. These measurements concern Qwen3-0.6B checkpoint
`c1899de289a04d12100db370d81485cdf75e47ca`. Claude decides the technical
direction; this lane does not change the design or operator-instruction files.

The deliverable consists of the [baseline matrix](baselines.md),
[measured breakdown](breakdown.md), [ranked proposals](mechanisms.md), and
[reproduction and metric definitions](reproduce.md). The
[graph/persistent comparison](graph-controls.md) identifies the outstanding
matched ModelOS controls required by operator quote 45. Bounded run evidence is
under [results/](results/); weights, guest roots, caches and raw profiles stay
on the Workspace PVC outside Git. `unknown`, failed startup and unsupported
shapes are not zero throughput and are not successful comparisons.

The L1 arithmetic control has now been timed with device phase timestamps:
32/32 output IDs match the CPU golden prefix. Its mean decode step is 1.07449 s,
of which 0.856927 s is transformer layers, 0.215395 s is final normalization
and output head, and 0.002157 s is sampling. This is a one-warp functional
implementation. A resident kernel is not evidence of high SM utilization.

The corrected eager reference matrix has 36 measured cells (three repeats
of 12 shapes). At 128 input / 128 output, B1 delivers 96.74 token/s and B64
5605.03 token/s, using medians of three runs. It is a direct Python control,
not the serving baseline to beat. The service matrix and final winner are
reported only from successful server runs in the baseline report.

The strongest observed 128/128 fixed-batch serving points are SGLang 0.5.23 /
Triton attention at B1/B4/B16 (**757.31 / 2339.17 / 6965.25 output token/s**),
and vLLM V1 0.32.0 / 8192-token budget at B64 (**20974.29 output token/s**).
Both retain CUDA graphs and their native prefix caches. See the
[complete versioned matrix](results/matrix.md) for all shapes, latency tails,
goodput observability bounds, CPU and board energy. These are best observed
configurations in this sweep, not a long-running capacity certification.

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
