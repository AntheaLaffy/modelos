# Hardware audit (in progress, 2026-11-04)

All rates are decimal GB/s. These are hardware/transport controls, not ModelOS
speedups. Guest changes apply to both Linux and ModelOS. GPU runs own
`/workspaces/gpu.lock`; scripts and raw output stay under `/workspaces/hw`.

| Item | What the hardware can do | What we get | Change when fixed |
|---|---|---|---|
| Disk | Coordinator's host direct-read ceiling: 9.77 GB/s | Linux 6.12.113, existing local raw image read-only, O_DIRECT, 1 MiB, libaio QD32, 8 s after 1 s ramp: threads/no iothread/queue256: 8.910 single task, 9.744 four tasks | native/iothread/queue1024: 9.518 / 9.766; io_uring/iothread/queue1024: 9.767 / 9.797. Single-task +0.857 GB/s (+9.6%) for the combined io_uring configuration; four-task +0.053. No offload tok/s measurement. This does not explain Strata's 2.7–2.8 GB/s by itself. |
| PCIe DMA | Gen5 x16: 63.015 GB/s per direction after line coding, before packet overhead | Linux 6.12.113 / NVIDIA 615.78.08, pinned CUDA async transfer plus stream synchronization, 256 MiB ×16, no overlap: H2D 53.471, D2H 39.081 at MRRS256 | MRRS512/1024/2048/4096: H2D 53.35–53.51, D2H 38.45–38.87; no gain. Host endpoint readbacks verified; original DevCtl restored. No model/TCP in this control. |
| TCP | tap with vhost-net is available | Linux 6.12.113, 4 unpinned vCPUs; host↔guest echo, no GPU/model: SLIRP 0.328 GB/s, 64 B RTT p50/p99 22.06/27.90 µs | tap/vhost-net: 2.339 GB/s (+2.011); RTT 21.76/56.39 µs. Bulk counts 128 MiB in one direction of concurrent echo, not the sum of both directions. One transport trial. At the separate matched B64 HTTP/SSE boundary below, SLIRP 21984.76 → tap 21926.62 tok/s (no gain). |
| Driver | Guest-only module options can be varied without host reload | Actual params: DynamicPowerManagement=0, EnablePCIERelaxedOrderingMode=0, EnableResizableBar=0; device relaxed ordering is independently enabled in DevCtl | RO=1 is read back in the guest: same 256 MiB ×16 pinned-DMA control, H2D 53.504→53.167 and D2H 38.688→38.929 GB/s; no gain. Original SGLang B64 worker asks RM for a 2048 µs TSG timeslice and compute CILP (instruction-level preemption, flags=1, mode=2). Requested GPU page size/PTE kind/placement and full channel allocation metadata still pending. This is a request, not measured preemption cost. These parameter names alone do not prove a bottleneck. |
| GPU compute | Device reports max SM 3090 MHz, memory 14001 MHz, power ceiling 600 W | Same production graphs + Rust on Linux 6.12.113/615.78.08, BF16, 128/128 B64, pinned CUDA I/O, HTTP/SSE including tokenization/detokenization: default 21984.76 tok/s; final default 21953.36 | 600 W 21954.89; locked SM3090/memory14001 21841.07; persistence 22010.85. Commands accepted; no clear gain. Three-request medians per setting; every timed request checks 8192 output tokens. Guest wall-clock telemetry slices were misaligned, so per-setting clock/power attribution is withheld pending guest-local phase labels. |
| CPU | P-cores: host CPUs0–7; governor powersave | In that B64 default control, sampled vCPU host CPUs include P and E cores (0–7 and 8–23); the Rust server itself already pins to guest CPU0 | Pin each of four vCPU TIDs to host CPUs0/1/2/3: 21876.22 vs 21984.76 tok/s (-0.49%); no gain. QMP thread IDs and sampled processor IDs confirm pinning. Governor unchanged. |
| PCIe load link | Gen5 x16 | Host 10 Hz samples throughout the B64 control read 32.0 GT/s | No sampled speed drop; 100 ms sampling cannot resolve between every millisecond GPU step. |
| Raw BAR | Gen5 x16 theoretical 63.015 GB/s per direction | Linux stock driver aliases only the scratch CUDA allocation; CPU libc memmove, 16 MiB ×4, write sfence/readback: read 0.04695, write 16.461 GB/s | The same guest pinned-DMA path gives D2H 38.688 / H2D 53.504 GB/s. RO=1 BAR read 0.04683 / write 15.996; no gain. This is the CPU memcpy implementation, not a theoretical BAR ceiling. Existing pinned-copy service should stay the control. |
| Huge-page RAM | Host supports 2 MiB / 1 GiB pages | 2 MiB pool temporarily reserved 1024 pages, but QEMU memfd RAM mmap fails ENOMEM; independent non-GPU Python mmap also fails with 2048 pages reserved. 1 GiB pool allocation returns zero pages | Blocked in this container; no GB/s/tok/s result. Every temporary pool count restored to zero. No reboot, host module reload or persistent host policy change. |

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
`dma-matrix.py submit JOB` queues baseline/relaxed-ordering/2 MiB/1 GiB
RAM variants, releasing gpu.lock between guests. Each huge-page reservation is
temporary and restored; BAR tests alias only the test's own CUDA allocation.
`load.py submit JOB` queues B64 using the existing production capture hook,
metadata-only RM observation and the existing Rust/Linux adapter. It takes no
GPU memory snapshot and deliberately uses pinned CUDA copies, without BAR
aliases. All benchmark tokens are checked against the original worker. The
load job resets clocks/power/persistence, restores vCPU affinity, removes its
temporary tap and writes `JOB/done.json` on both success and failure. Clock
telemetry is sampled every 100 ms; it cannot resolve transitions between every
~millisecond GPU step. No native kernel is changed.
