# Frozen-launcher setup check

Post-udev-loop diagnostic, 2026-11-05; **not a final paper result**. Shared
`serve/eval/guest.py`: eight vCPUs pinned 1:1 to host CPUs0–7, 32768 MiB,
QEMU I/O/vhost/client CPUs20–23, tap/vhost-net, identical read-only local-NVMe
virtio-blk cache=none/aio=io_uring/iothread/four queues. Native image was rebuilt
privately with NR_CPUS=20; all eight CPUs came online. Both guests verified
vCPU/vhost affinity, removed their temporary tap and exited with real PCI
vendor 0x10de. The offload profile supplies twenty vCPUs pinned0–19.

| Complete-request diagnostic, output tok/s | Median | Min | Max | Repeats / exact-token gate |
|---|---:|---:|---:|---|
| ModelOS, Qwen3-0.6B BF16, 128/128 B64 | 22981.26 | 22779.97 | 23011.20 | 5 / 16384 tokens |
| Attribution: same captured CUDA kernels and Rust engine on Linux | 22905.36 | 22836.14 | 22918.85 | 5 / 16384 tokens |

Boundary: SGLang one_batch_server client → TCP HTTP/SSE, text in/out,
server-side tokenization/detokenization, warm engine, cold restore excluded;
ModelOS HTTP/tokenizer execute in ring0. Linux is the attribution control,
not stock/best-flag SGLang. The systems were not interleaved and the host was
not quiet: recorded load1 was above0.5. This validates launcher integration,
not an OS speedup or final production-baseline comparison. CPU count, pinning,
RAM and networking changed alongside removal of the host udev loop, so this
pair cannot isolate its causal tok/s cost. Earlier rates retain that noise.

`serve/eval/check-pair.py` freezes its scripts with git archive and releases
its GPU flock between guests. Startup failures always write its end marker;
`--resume-linux-job` retains a successful Linux half after native startup
failure without another attribution run. Raw data stays under /workspaces/hw.

The shared launcher and `quiet-host.sh` are published. The coordinator runs the
latter **outside the Workspace**, after stopping other lanes; cordon remains
separate. It restores prior timer activity on exit. Only shell syntax/help and
read-only checks were exercised here: no host timers/settings were changed.
