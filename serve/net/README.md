# Polled Request streams (M2)

`net.h` is the owner interface: one serialized owner calls `mos_nic_init`,
`mos_net_init`, then `mos_net_poll(now_ns)` on every iteration, drains accepts
and reads, advances Steps, and writes HTTP/SSE with partial-write handling.
After all Requests in a Step have queued their SSE, call `mos_net_flush(now_ns)`
once. Do not poll/flush after each HTTP chunk size/body/trailer write.
Connection indices name fixed buffers; they carry no heap allocation or Linux
socket. Never spin on a full write without polling and advancing other slots.
The owner releases its Request/text slot only after copying terminal SSE into
TCP or cancelling on disconnect. TCP retains its own copy through retransmits.

The same image also contains a polled [RTL8126A port](RTL8126.md) for
`10ec:8126`, selected at boot behind the same NIC interface. It is compiled
and ring-unit-tested, **not hardware-tested**. QEMU retains virtio.

The implementation uses upstream smoltcp, with default features, `std` and
`alloc` disabled. ARP, IPv4 and TCP are supplied by that library. NIC bring-up
and DMA rings live in the Linux fork, independently of `CONFIG_NET`, virtio-net,
NAPI, skb and IRQ registration. The driver uses the existing virtio split-ring
layout and PCI discovery rather than implementing a second device framework.

M2 acceptance requires a CPU-only guest, the existing text component and a
fixture engine, a matched Linux TCP run, tap/vhost-net plus a netem loss run,
and an ELF symbol audit. An interface commit alone is not M2 completion.

Build the freestanding archive with `bash serve/net/build.sh OUTPUT` (Rust
source component and LLVM lld required). Link `OUTPUT/net-stack.o` into the
kernel service, alongside `CONFIG_MODELOS_POLL_NET=y` from the pinned Linux
fork. The hardware calls are `mos_nic_poll/receive/tx_ready/tx_acquire/tx_commit/flush`;
smoltcp emits directly into a reserved fixed DMA frame, then commits it. flush
publishes a descriptor batch and obeys virtio notification suppression. A panic
aborts the image. No Rust allocator or Linux socket calls are referenced.
`mos_nic_init` returns the MAC; supply IPv4, gateway, prefix, listening port and
an entropy-derived seed in `mos_net_config`. Buffers are BSS: 128 * (16 KiB RX
+ 32 KiB TX). poll takes monotonic ns and services at most 32 ingress frames
per iteration, plus egress/retransmit work. Unused socket entries stay empty; a new listener is supplied immediately after
each SYN. A released connection remains in TCP teardown before reuse. Production HTTP/Request state stays with
the serving owner; this library owns only streams.

The CPU test helper `install-fixture.py` links the existing `text-aot.o` from
`serve/cpu-text` and the stack archive into private source/output trees. Its
synchronous fixture owner exists only for the M2 transport comparison; it
returns token 421, and uses the existing production HTTP/SSE/text component.
`serve/eval/guest.py --no-gpu` starts a CPU guest without touching `gpu.lock`,
GPU PCI config or recovery markers. Optional `--guest-host`/`--tap-host`
select a distinct test subnet; defaults preserve the frozen GPU setup.

Upstream: [smoltcp 0.12.0](https://docs.rs/smoltcp/0.12.0/smoltcp/),
MIT OR Apache-2.0. The locked Cargo dependencies are fetched unchanged. The
NIC uses the [virtio specification](https://docs.oasis-open.org/virtio/virtio/v1.2/virtio-v1.2.html)
and the Linux tree's BSD-licensed split-ring layout definitions.

CPU reproduction (requires the existing production text runtime/tokenizer,
LLVM tools, Rust source, flex/bison, libelf development files):

```sh
bash serve/net/build-fixture.sh PRIVATE_LINUX /workspaces/net/kernel polled
bash serve/net/build-fixture.sh PRIVATE_LINUX /workspaces/net/linux-tcp linux
python3 serve/net/run-fixture.py --kernel /workspaces/net/kernel/arch/x86/boot/bzImage --output /workspaces/net/NEW-polled
python3 serve/net/run-fixture.py --kernel /workspaces/net/linux-tcp/arch/x86/boot/bzImage --output /workspaces/net/NEW-linux
python3 serve/net/run-fixture.py --kernel /workspaces/net/kernel/arch/x86/boot/bzImage --output /workspaces/net/NEW-loss --loss 5
python3 serve/net/audit.py /workspaces/net/kernel --stack /workspaces/net/kernel/stack/net-stack.o
```

Build sequentially in the private Linux tree; never change source while a
build is running. Run the guests sequentially after builds finish. The fixture
installer adds only a test Kconfig/entry hook and the external prebuilt objects;
production owners link `net-stack.o` directly and do not use this fixture hook.
The measured [M2 report](REPORT.md) records limitations and the integration ABI.

For the saturation diagnostic, freeze more unique input-only fixtures first:

```sh
/workspaces/venvs/perf-sglang/bin/python serve/net/prepare-corpus.py --source /workspaces/serve/eval-sglang-best-r1/reference-corpus.jsonl --tokenizer /workspaces/models/qwen3-0.6b/hf/tokenizer.json --output /workspaces/net/saturation-corpus.jsonl
python3 serve/net/run-fixture.py --kernel /workspaces/net/kernel/arch/x86/boot/bzImage --output /workspaces/net/NEW-rate --corpus /workspaces/net/saturation-corpus.jsonl --loadgen /workspaces/net/loadgen --rate 1152 --duration 10 --probe
```

Use the same corpus, client and rate sweep for both kernels. `--probe` preserves
overload failures rather than calling them a pass. The runner computes real
completions during the arrival window from loadgen's `done_offset_ns`; drained
requests divided by the offered duration do not measure saturated throughput.
The HTTP fixture uses passive close on both paths when the client closes after
its `Connection: close` response, with a one-second fallback. Otherwise the
server's 10-second TCP TIME_WAIT would cap 128 slots at about 12.8 new streams/s.
No TCP state or timer is discarded to make a slot reusable.

Each `run-fixture.py` invocation leases a fresh `10.253.N.0/24` network and
passes `modelos_net_subnet=N` to the CPU fixture. Rebooting many guests on one
fixed destination had exhausted the host's ephemeral ports/TIME_WAIT tuples
and produced false saturation (`EADDRNOTAVAIL`). No host TCP sysctl is changed.
`--subnet N` is an explicit override; avoid reusing it across concurrent or
recent high-rate runs. The benchmark still uses the shared launcher's frozen
8P/32GiB/tap/vhost setup, with the synchronous fixture owner on CPU 0.
