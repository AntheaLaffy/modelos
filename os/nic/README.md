# NIC

The polled virtio-net device. Everything here is polled: the rings are split
virtqueues in model objects, the doorbell is a write to the notify BAR, and
completion is a used-ring index. No interrupt handler, no netdev, no skb, and
no second copy of the packet.

MSI-X stays disabled on purpose. The design has one wake path and it is the
owner's poll; a vector would only announce what the next poll finds anyway.

DMA memory is an object from the one pool (`platform::objects::ram_alloc`),
and the device's own address is that object's physical address, which the
direct map reaches at `DIRECT + address`.

Public surface: `init` (claim the function, map its BARs, bring the queues
up), `poll`, `flush`, `tx_ready`, `tx_acquire`, `tx_commit` and `receive` —
one call each, for `os/net` to drive. Nothing here decides a packet's fate.

Depends on `os/pci` and `os/platform::objects`. Kernel build only.
