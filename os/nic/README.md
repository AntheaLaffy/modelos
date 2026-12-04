# NIC

The polled virtio-net device. Everything here is polled: the rings are split
virtqueues in model objects, the doorbell is a write to the notify BAR, and
completion is a used-ring index. No interrupt handler, no netdev, no skb, and
no second copy of the packet.

## What it is

MSI-X stays disabled on purpose. The design has one wake path and it is the
owner's poll; a vector would only announce what the next poll finds anyway.

DMA memory is an object from the one pool (`platform::objects::ram_alloc`),
and the device's own address is that object's physical address, which the
direct map reaches at `DIRECT + address`.

## Public interface

`init` (claim the function, map its BARs, bring the queues
up), `poll`, `tx_ready`, `tx_acquire`, `tx_commit`, `receive` and `rx_release`
for `os/net` to drive. `receive` lends a completed descriptor's DMA frame
until the stack drops its Receive token and calls `rx_release` to rearm the
same descriptor. Length and virtio header checks precede that borrow.

## Depends on

`os/pci` and `os/platform::objects`. Kernel build only.

## Test

Nothing here has a host test: every path touches a BAR or a ring the device
writes. The device is exercised where a guest runs it, through `os/net`'s
`stack_tests`, which supplies a client NIC with no device; a real NIC is
checked by the boot reaching the serving stage.
