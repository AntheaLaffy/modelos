# Hardware audit (in progress, 2026-11-04)

All rates are decimal GB/s. These are hardware/transport controls, not ModelOS
speedups. Guest changes apply to both Linux and ModelOS. GPU runs own
`/workspaces/gpu.lock`; scripts and raw output stay under `/workspaces/hw`.

| Item | What the hardware can do | What we get | Change when fixed |
|---|---|---|---|
| Disk | Coordinator's host direct-read ceiling: 9.77 GB/s | Linux 6.12.113, existing local raw image read-only, O_DIRECT, 1 MiB, libaio QD32, 8 s after 1 s ramp: threads/no iothread/queue256: 8.910 single task, 9.744 four tasks | native/iothread/queue1024: 9.518 / 9.766; io_uring/iothread/queue1024: 9.767 / 9.797. Single-task +0.857 GB/s (+9.6%) for the combined io_uring configuration; four-task +0.053. No offload tok/s measurement. This does not explain Strata's 2.7–2.8 GB/s by itself. |
| PCIe DMA | Gen5 x16: 63.015 GB/s per direction after line coding, before packet overhead | Linux 6.12.113 / NVIDIA 615.78.08, pinned CUDA async transfer plus stream synchronization, 256 MiB ×16, no overlap: H2D 53.471, D2H 39.081 at MRRS256 | MRRS512/1024/2048/4096: H2D 53.35–53.51, D2H 38.45–38.87; no gain. Host endpoint readbacks verified; original DevCtl restored. No model/TCP in this control. |
| TCP | tap with vhost-net is available | Linux 6.12.113, 4 unpinned vCPUs; host↔guest echo, no GPU/model: SLIRP 0.328 GB/s, 64 B RTT p50/p99 22.06/27.90 µs | tap/vhost-net: 2.339 GB/s (+2.011); RTT 21.76/56.39 µs. Bulk counts 128 MiB in one direction of concurrent echo, not the sum of both directions. One trial; B64 impact pending. |
| Driver | Guest-only module options can be varied without host reload | Actual params: DynamicPowerManagement=0, EnablePCIERelaxedOrderingMode=0, EnableResizableBar=0; device relaxed ordering is independently enabled in DevCtl | RO option, requested GPU page size/PTE kind/placement and channel/TSG scheduling still pending. The original SGLang B64 builder worker asks RM SET_TIMESLICE for 2048 µs. This is a request, not measured preemption cost. These parameter names alone do not prove a bottleneck. |
| GPU compute / CPU | Device reports max SM 3090 MHz; P-cores are host CPUs0–7; governor powersave | No real-B64 under-load result yet | Same production graphs/Rust Linux control: 600 W, locked clocks, persistence, P-core pinning and tap comparison queued. |
| Huge pages / raw BAR | 2 MiB and 1 GiB page sizes exist; both pools initially have zero free pages | Not measured | No throughput or tok/s claim yet. |

The disk file is `/var/tmp/modelos-disk-tier/pack-ud-q3_k_xl-38bb39ee.raw`.
The highest measured configuration is:

```text
-drive file=/var/tmp/modelos-disk-tier/pack-ud-q3_k_xl-38bb39ee.raw,if=none,id=tier,format=raw,readonly=on,cache=none,aio=io_uring
-object iothread,id=diskio
-device virtio-blk-pci,drive=tier,num-queues=4,queue-size=1024,iothread=diskio
```

`prepare-fio.sh` extracts tools without changing installed host packages.
`disk.py` runs read-only disk controls; its next run also measures QD1.
`network.py` runs a transport-only comparison and removes its temporary tap.
`gpu.py submit JOB` queues the short pinned-DMA/MRRS control.
`load.py submit JOB` queues B64 using the existing production capture hook,
metadata-only RM observation and the existing Rust/Linux adapter. It takes no
GPU memory snapshot and deliberately uses pinned CUDA copies, without BAR
aliases. All benchmark tokens are checked against the original worker. The
load job resets clocks/power/persistence, restores vCPU affinity, removes its
temporary tap and writes `JOB/done.json` on both success and failure. Clock
telemetry is sampled every 100 ms; it cannot resolve transitions between every
~millisecond GPU step. No native kernel is changed.
