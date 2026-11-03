# Production TCP service

Qwen3-0.6B BF16, RTX 5090, 4 vCPU / 24 GiB; five-run medians.
SGLang HTTP/SSE harness -> token gateway -> guest TCP -> Rust objects.
Warm engine; tokenization/cold binding excluded. Each row uses its qualified Image.

| Shape / admission | TCP matched / full tok/s | Prior SGLang HTTP reference | 2x target |
|---|---:|---:|---:|
| 128/128 B1 | 784.74 / 771.53 | 754.9 decode | 1514.6 |
| 128/128 B4 cohort | 2344.06 / 2271.53 | 2393.6 decode | 4787.1 |
| 128/128 B16 cohort | 7334.50 / 6974.87 | 7159.6 decode | 14319.1 |
| **128/128 B16 continuous, adaptive decode** | **7349.83 / 6196.37** | 7159.6 decode | 14319.1 |
| 64/1 B1 ModelOS / Linux C | ? / 423.61 / 409.19 | 145.0 full | 359.0 |
| 512/1 B1 (prompt) | 94306 / 91651 | 57924.8 prompt | 115849.6 |
| 1024/1 B1 (prompt) | 111264 / 110446 | 79252.8 prompt | 158505.6 |
| 4096/1 B1 (prompt) | 101113 / 100592 | 92833.9 prompt | 185667.8 |

Matched = decode `128*B/(latency-TTFT)`, or prompt `N/TTFT`.
Full = tokens / complete latency, including copies, scheduling and TCP.
The [ledger](../perf/2x-ledger.md) governs strongest-tuned comparisons; no 2x decode claim.

Accepted: resident KV persists through newcomer prefill; 28 layers stay byte-identical.
Only newcomer IDs enter prefill. Cropping existing CUTLASS launch grids preserves the
accepted BF16 reduction; no new GPU kernel. Fixed-bucket full rate: **6100.72 -> 6219.56**.
Accepted: decode buckets **1/2/4/8/16** share the same per-Request KV and change without
draining. Stock 2048-token alternating-bucket gate and live **1 -> 2 -> 1** pass.
Native TCP exercises every bucket; all five timed outputs, 2048-token gate, 208 late
HTTP tokens and cancellation pass; **118/118** retire, zero arenas/user tasks.
GEMMs retain B16 arithmetic in smaller buckets; KV-store/attention grids shrink.
Adaptive full rate **6196.37** is no throughput improvement over fixed **6219.56**.
Prefill stays at buckets **1/16**: intermediate B4 native prefill hits **Xid 31**;
B2/B8 are unqualified. Padding remains; full rate is 11.2% below the cohort image.

One root PCAS, VRAM plans, no WFI; CPL 0, `mm=none`, no init/initramfs/libcuda.
Production long prefill passes 452/452; 25/25 retire, prefix lifetime 4 hits / 12 skips.
64/1 identical-cubin Linux C control passes 449/449: 2.361 vs 2.444 ms, overlapping
run ranges. Kernel selection is identical; no OS-only advantage is established.
Blocked next: [kernels](../kernels/RESULTS.md) has qualified stock SGLang images,
but no qualified native provider for mega's faster GEMMs yet.

[Reproduce](../../serve/gpu-l1/production): `stock-guest.py --shared-buckets 1,2,4,8,16`
under `flock /workspaces/gpu.lock`; `build.sh ROOT CAPTURE continuous`; then
`flock /workspaces/gpu.lock python run.py --root ROOT --launch cached --command-memory vram --metadata copy`.
Long prefill: `stock-guest.py --prefill-lengths`, bind, then `run.py --shape prefill ...`.
Linux C: `stock-c-guest.py --image /workspaces/serve/production64` under the same lock.

## Capture-restore image TCP milestone

Stock SGLang 0.5.23 kernels, Qwen3-0.6B BF16, RTX 5090, 4 vCPU / 24 GiB.
The same SGLang HTTP/SSE client uses the token gateway, guest TCP and Rust
Image/Instance/Request objects. Warm request timing excludes image restore and
tokenization; three-run medians. This stock image is a control; the selected
mega-tuned image has not yet passed the coupled TCP gate.

| Image / shape | TCP decode tok/s | TCP full-request tok/s | Shape token gate |
|---|---:|---:|---:|
| Stock capture-restore, 128/128 B1 | 779.28 | 766.66 | 256/256; 384/384 timed tokens |

CPL 0, `mm=none`, no libcuda or guest user tasks; all five requests retire.
The gate covers this shape only: the legacy short-stream corpus does not qualify
this image. No same-kernel Linux TCP control was measured, so no OS gain is claimed.
`modelos image build --serve` now captures coupled production programs; see
[the adapter](../../serve/gpu-l1/generic/README.md). The composed provider remains
a control while the tuned B1/B4 gate is pending.
