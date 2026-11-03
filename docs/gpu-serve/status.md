# Production launch path

Qwen3-0.6B BF16, RTX 5090 VFIO, 4 vCPU / 24 GiB. Upstream SGLang HTTP/SSE
client ? token gateway ? guest TCP ? Rust Image/Instance/Request. Warm engine,
full 128/64 prefill; tokenization/cold bind excluded. Rates: five-run medians.

| Shape | TCP decode / full tok/s | SGLang | Ledger target | Native decode ms/step |
|---|---:|---:|---:|---:|
| 128/128 B1 | **784.74 / 771.53** | 754.9 decode | 1514.6 | **1.2767** |
| 128/128 B4 | **2344.06 / 2271.53** | 2393.6 decode | 4787.1 | **1.7098** |
| 64/1 B1 | ? / **388.53** | 145.0 full | 359.0 | ? |

Decode = `128*B/(latency-TTFT)`; full = output tokens/latency, including copies,
scheduling and TCP. Native step is mean CPU submit-to-final-completion time.

Accepted: immutable VRAM QMD/CB0 plans, one root PCAS, full-grid dependent
execution, **no WFI**, final system completion. Existing SGLang copy cubins stage
metadata (B4 ?8328 useful decode bytes); Rust owns Request lifetime. B1 prefers
32-KiB shared memory; B4 retains 100 KiB (32 KiB reduced it to 1653 tok/s).
Encoding follows [tinygrad's NV runtime](https://github.com/tinygrad/tinygrad/blob/master/tinygrad/runtime/ops_nv.py).

Matched B1 ablation, ms: system cached plans **2.849** ? VRAM plans **1.501** ?
VRAM operand metadata **1.363** ? dependent prefetch **1.280**. Old intrusive
profile: GPU span 3.090 ms, CPU submit 64.5 ?s, non-overlap wait 4.9 ?s,
between-node gaps 86.4 ?s. Final diagnostic medians: GPU **1.2707 ms**, submit
**0.051 ?s**, residual **3.48 ?s**. Polling overlaps GPU execution; FE brackets
include dispatch/sync/SM stalls and perturb timing, not an exact SM decomposition.

Stock CUDA Graph, **no TCP**, same cubins: device-event medians 1.2565 / 1.5692 ms
at B1/B4; CUPTI kernel-activity samples total 1.2536 / 1.5936 ms. B4's sampled
non-attention kernels alone take **1.4066 ms**. Native SM-only time is unmeasured.
**1.270 ms and both decode-rate targets remain open; no OS-only gain is established.**
64/1 passes its line: 2.574 ms full, 1.641 ms native prefill, ?0.933 ms surrounding path.

449/449 B1 and 512/512 B4 SGLang-token gates; cancel/isolation pass. 17/17 and
28/28 Requests retire with zero arenas/user tasks. CPL 0, mm=none, no init/
initramfs/libcuda; four forbidden user-entry symbols absent. B4 is fixed full cohorts.

[Tools](../../serve/gpu-l1/production): `build.sh ROOT BUNDLE_OR_CAPTURE`, then
`run.py --root ROOT --launch cached --command-memory vram --metadata copy`
(B1: add `--shape both`). Use perf-sglang's Python and GPU flock. Stock controls:
`stock-guest.py --compare-resources`; 64-frame capture: `--capture-prefill`.
[Producer prerequisites](../kernels/RESULTS.md); raw files/CUBINs stay in `/workspaces/`.
Arithmetic is unchanged. The remaining exact opaque-graph provider awaits native replay.
