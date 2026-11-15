# Device mechanisms

This directory contains GPU, disk, NIC and PCI mechanisms. The sole OS crate
exposes all of them as `os::gpu`, `os::disk`, `os::nic`, `os::net` and
`os::pci`. `platform` keeps boot glue and cores; a device's own transport sits
here. Shared Object identity, ranges and table
values live in `os/resources`, outside device and allocator ownership.

The public execution boundary is Engine's `Device`: an admitted Op is posted
once, and only its exact completion retires it. GPU channels, NVMe queues and
NIC descriptors retain their actual mappings and charged metadata through
completion or recovery. Timers and queue cursors do not establish DMA drainage.
Devices do not choose model shapes, placement policies or Request lifetimes.

See [GPU](gpu/README.md) and [disk](disk/README.md) for
interfaces and boundaries. Scoped CPU tests are Cargo targets of `os/Cargo.toml`
with CARGO_TARGET_DIR=/workspaces/core/mtp-build/cargo; physical device handoff,
boot and serving require their own actual receipts and remain incomplete.
