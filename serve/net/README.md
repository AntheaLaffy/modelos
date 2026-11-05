# Polled Request streams (M2)

`net.h` is the owner interface: one serialized owner calls `mos_nic_init`,
`mos_net_init`, then `mos_net_poll(now_ns)` on every iteration, drains accepts
and reads, advances Steps, and writes HTTP/SSE with partial-write handling.
Connection indices name fixed buffers; they carry no heap allocation or Linux
socket. Never spin on a full write without polling and advancing other slots.
The owner releases its Request/text slot only after copying terminal SSE into
TCP or cancelling on disconnect. TCP retains its own copy through retransmits.

The implementation uses upstream smoltcp, with default features, `std` and
`alloc` disabled. ARP, IPv4 and TCP are supplied by that library. NIC bring-up
and DMA rings live in the Linux fork, independently of `CONFIG_NET`, virtio-net,
NAPI, skb and IRQ registration. The driver uses the existing virtio split-ring
layout and PCI discovery rather than implementing a second device framework.

M2 acceptance requires a CPU-only guest, the existing text component and a
fixture engine, a matched Linux TCP run, tap/vhost-net plus a netem loss run,
and an ELF symbol audit. An interface commit alone is not M2 completion.
