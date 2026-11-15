# Hardware audit — complete (2026-11-04)

Decimal GB/s. B64 means Qwen3-0.6B BF16, the retained production graphs and
Rust service on **Linux 6.12.113 / NVIDIA 615.78.08**, pinned CUDA I/O,
128 input / 128 output, HTTP/SSE including tokenization and detokenization,
warm engine. Rates are three-request medians; **every timed request checks
8192 output tokens**. GPU controls include 10 Hz telemetry overhead. These
shared guest settings help either OS; none establishes a ModelOS advantage.

| Item | What the hardware can do | What we get | Change when fixed |
|---|---|---|---|
| GPU clocks/power | Reported maxima: SM 3090 MHz, memory 14001 MHz, 600 W ceiling | B64 default: P1, SM 2895–2902, memory 13801 MHz; 214–456 W, 38–45°C; 21955.55 tok/s | Locked 3090/14001 commands succeed but observed clocks remain below requests; 21911.31 tok/s (-0.20%). In the earlier same-boundary pair, default 21984.76 → 600 W 21954.89 / persistence 22010.85. No clear gain. |
| PCIe link | Gen5 x16, 63.015 GB/s/direction before packet overhead | Guest Gen5 x16; host 32.0 GT/s throughout loaded 10 Hz samples | No sampled drop. Sampling cannot resolve transitions between every millisecond step. |
| CUDA DMA | Same PCIe ceiling | Pinned async copies plus stream synchronization, 256 MiB ×16, no overlap/model/TCP: H2D 53.471 / D2H 39.081 GB/s at MRRS256 | MRRS512–4096: H2D 53.35–53.51 / D2H 38.45–38.87; no gain. Separate RO=0→1 pair: H2D 53.504→53.167 / D2H 38.688→38.929; no gain. |
| Raw BAR | Same PCIe ceiling | Stock-driver CPU alias of scratch allocation only, libc memmove 16 MiB ×4, write sfence/readback: read 0.04695 / write 16.461 GB/s | RO=1: 0.04683 / 15.996. Prefer existing pinned DMA for bulk transfers; no service tok/s claim from this microbenchmark. These are memcpy rates, not a BAR hardware ceiling. |
| Host RAM huge pages | 2 MiB / 1 GiB supported | QEMU and independent Python memfd mmap fail ENOMEM despite a reserved 2 MiB pool; 1 GiB reservation yields zero pages | Container blocker; no performance pair. Pools restored to zero. This is separate from GPU allocation page attributes below. |
| Driver/libcuda | Configurable placement, kind and scheduling | All 226 weight tensors (1.192 GB) and 60 KV tensors/metadata (9.395 GB capacity) resolve to observed allocations: default page request, 2 MiB alignment, VIDMEM, noncontiguous fallback allowed; RM returns **2 MiB, contiguous per backing, kind 6 GENERIC_MEMORY** | No page/placement/kernel change. The 24 allocated channels belong to 3 TSGs (GR, COPY4, COPY5), GPFIFO 1024 entries each. GR requests CILP instruction preemption and 2048 µs timeslice: candidates for serve, not a measured penalty. |
| CPU | Host P-cores0–7, E-cores8–23 | Default B64's four vCPU threads sampled on `{3}`, `{1,21,22,23}`, `{5,9,21,23}`, `{1,2,4}`; governor powersave | Pin four vCPU TIDs individually to0/1/2/3: 21984.76→21876.22 tok/s (-0.49%). No gain; governor unchanged. |
| TCP | tap/vhost-net available | No-GPU/model echo: SLIRP 0.328 GB/s, 64 B RTT p50/p99 22.06/27.90 µs | tap: 2.339 GB/s, 21.76/56.39 µs; 128 MiB concurrent echo counts one direction. At B64: 21984.76→21926.62 tok/s, no gain. |
| Disk | Coordinator's host direct-read ceiling 9.77 GB/s | Linux guest, existing raw file read-only, O_DIRECT, 1 MiB, libaio QD32, 8 s + 1 s ramp: threads/no iothread/queue256 gives 8.910 single-task / 9.744 four-task GB/s | native/iothread/queue1024: 9.518/9.766; io_uring/iothread/queue1024: **9.767/9.797**, single-task +0.857 GB/s (+9.6%). No offload tok/s pair; this alone does not explain Strata's 2.7–2.8 GB/s. |

During the final default clock phase all 13 samples show no SW power-cap reason;
the power-cap counter stays at 218818 µs, with zero thermal/brake/sync counters.
Locked mode has intermittent power-cap flags but the same unchanged counter.
Reliability is active in default mode. This does not establish a power-cap
bottleneck, and raising the limit did not help. Settings reset successfully to
575 W, unlocked clocks and persistence off before releasing the GPU.

**For serve:** the allocation return is an RM descriptor, not hardware PTE
readback. GPU page requests are DEFAULT (not explicit 4 KiB); UVM mapping,
caching, format and compression policies are defaults. Returned attributes are
`attr=0x11800000, attr2=0x100005, format=6`; original requests are
`attr=0x18000000, attr2=0, format=0`. Weight tensors occupy 59 backing handles,
KV/metadata 29; all returned offsets are 2 MiB aligned, with no requested fixed
physical range. Contiguity is per backing, not across the model or memory
partitions. Do not assume Linux uses 4 KiB pages or compression. Test CILP versus
CTA/WFI, TSG serialization, and kind6 versus pitch0 only as matched candidates;
this audit makes no native-kernel change and measures no benefit for them.

Actual `/proc/driver/nvidia/params` was dumped outside Git. Relevant defaults:
DynamicPowerManagement=0, EnablePCIERelaxedOrderingMode=0,
EnableResizableBar=0. RO=1 was verified in its comparison guest; DevCtl's device
relaxed-ordering bit is independently enabled. These parameter names alone do
not prove an error.

core can use the measured disk configuration on either Linux or ModelOS:

```text
-drive file=/var/tmp/modelos-disk-tier/pack-ud-q3_k_xl-38bb39ee.raw,if=none,id=tier,format=raw,readonly=on,cache=none,aio=io_uring
-object iothread,id=diskio
-device virtio-blk-pci,drive=tier,num-queues=4,queue-size=1024,iothread=diskio
```

Reproduction: `prepare-fio.sh`; `disk.py --output /workspaces/hw/NEW`;
`network.py --output /workspaces/hw/NEW`; `gpu.py submit /workspaces/hw/NEW`;
`dma-matrix.py submit /workspaces/hw/NEW`; `load.py submit /workspaces/hw/NEW`;
`driver-report.py /workspaces/hw/COMPLETED_LOAD_JOB`. Each GPU reservation is
short and uses gpu.lock; the DMA matrix releases it between guests. Load jobs
use metadata-only observation and existing production code, without a GPU
memory snapshot. Raw data stays outside Git; superseded boot/build products
were removed. No reboot, host module reload or persistent host change.
