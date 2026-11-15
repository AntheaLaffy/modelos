# Cold start and restart over text TCP

**Historical diagnostics.** These measurements predate the frozen plan-v2 setup and quiet-host protocol. They guide work and must all be rerun through `serve/eval/guest.py`; they are not final evaluation tables.

Qwen3-0.6B BF16; B1, 128 input tokens and one generated token. The same
text HTTP/SSE client includes server tokenization and detokenization. Every
first token matches the independently recorded stock-worker ID, and its text
matches the reference prefix: **30/30 first-token gates**. This does not gate
a complete 128-token generation. Artifacts are on the explicitly authorized
local disk tier; CPU service components are compiled before timing.

Seconds below are medians [min–max], three fresh guests per cell. A warm
process cell has six samples, one fresh process/context restart within each
cold/hot-file guest; native has no user-space service process to restart.

| Boundary or cold-guest component, seconds | ModelOS | Same-kernel Rust/Linux | Stock SGLang |
|---|---:|---:|---:|
| Cold artifact pages, fresh guest | 10.133 [9.986–10.827] | 37.751 [37.676–42.902] | 64.057 [63.226–64.911] |
| Hot artifact pages, fresh guest | 9.635 [9.581–9.732] | 37.750 [37.704–38.769] | 63.375 [62.474–63.396] |
| Guest retained, fresh process and CUDA context | N/A | 25.013 [25.008–25.039] | 50.638 [50.068–50.977] |
| Driver / RM interval (approximate) | 2.724 | 2.778 | 2.765 |
| Weight load / image-state restore | 1.951 | 1.021 | 4.432 |
| Decode graph factory | restore only | 4.144 | 22.277 |
| First HTTP request → first token | 0.008 | 0.005 | 0.448 |
| Boot, host staging and remaining service setup | 5.453 | 29.758 | 33.929 |

Guest timing starts immediately before QEMU Popen and ends at the first SSE
token: VFIO reset, QEMU staging and firmware are included. Cold advises only
this lane’s local image/weight pages DONTNEED; executable, firmware and kernel
caches are retained. This is not a whole-host power-cycle result. Warm guest
retains file pages but recreates driver/context. Warm process starts at the
parent’s restart acknowledgement and includes teardown, imports and a new
CUDA context, while retaining the guest driver and caches.

The Linux Rust control uses the same production SGLang kernels, retained
graphs, input/KV adapter and Rust Image/Instance/Request core as the native
image. It rebuilds live production graphs through the existing SGLang factory;
native restores an ahead-of-time capture. This is an artifact/startup comparison,
not an isolated OS speedup. The historical 0.405 s process restart used the
Alpin hybrid control and is not this configuration.

Native driver/restore phases use existing NVRM and IMAGE printk intervals.
Linux uses the stock module-load interval and cheap ModelRunner method wall
timers. Decode-graph durations are read from the completed worker log after
the forwarding pipe drains; readiness can precede that drain. Residuals include
QEMU/firmware, Python imports, tokenizer, prefill graph factory and adapter setup.
The phases are approximate, and separately computed medians need not sum.

The largest native residual is 5.453 s, ahead of RM (2.724 s) and state restore
(1.951 s). One paired trial mapped the same immutable snapshot file read-only
at its original guest physical address, removing the explicit QEMU loader copy.
All 24 first-token gates passed. Three-run cold/hot-file medians were
10.056 / 9.599 s for the original loader, 10.095 / 9.758 s for the mapping,
and 38.703 / 37.691 s for the fresh Rust/Linux control (warm process: 25.010 s,
six samples). Mapping did not reduce startup latency and remains opt-in.
The mapping trial is closed. The public checkpoint control in [CHECKPOINT.md](CHECKPOINT.md) restores the same running Linux control in 22.026 s [21.661–22.457], with three exact first-token gates; startup representation still differs. The remaining ModelOS boot interval is being split before another change.

A three-guest native accounting run (same BF16 B1 128/1 text TCP boundary,
3/3 exact first-token gates) measured 9.996 s [9.918–10.856] to first token.
QMP starts vCPUs only after device/image initialization. Median components:
QEMU initialization 3.944 s; cont to the first Linux-version serial line
0.903 s; kernel entry to public readiness 5.122 s. The second interval includes
kernel decompression and early serial printing, so it is an upper bound on
firmware, not a pure firmware timer. Inside the guest, existing printk markers
measure RM 2.724 s and image restore 1.907 s; remaining kernel/service boot is
0.487 s. Separately computed medians need not sum. The QMP pause is included
in the total; these are accounting samples, not an uninstrumented improvement.

RM contains a 250 ms TSC-frequency calibration fallback when CPU_FREQ is absent.
An opt-in private source overlay instead uses the kernel's already-calibrated
`tsc_khz`, retaining the original fallback when that value is zero. The trial
changes no GPU firmware or commands. Three interleaved cold guests per variant,
same BF16 B1 128/1 text HTTP/SSE TCP boundary, pass all 6/6 first-token gates:

| RM frequency source | Total seconds, median [min–max] | RM seconds, median |
|---|---:|---:|
| Original 250 ms TSC probe | 10.137 [10.076–10.360] | 2.728 |
| Existing kernel calibration | 9.875 [9.713–10.650] | 2.486 |

The calibration change is retained in the qualified cold-start image. The
recent public CUDA/CRIU Linux control is 22.026 s [21.661–22.457], reused here;
it was not repeated in this RM-only trial. This before/after reduction does
not isolate an OS advantage over a Linux kernel using the same calibration.
