// SPDX-License-Identifier: MIT
//! Boot glue: the ordered stages of one role boot and the cores it owns.
pub mod boot;
/// The boot envelope in Rust: serial, clock, zero page and the RAM pool.
pub mod envelope;
/// The allocator ports the registry calls, over `os/mem`'s one object table.
pub mod objects;
/// GDT, IDT, local APIC and the AP startup sequence.
pub mod processor;
pub mod entry;
/// The NIC ABI is only linked in the kernel build; the lib tests supply
/// their own transport.
#[cfg(feature = "kernel")]
pub mod net;
/// The boot's own NVMe disk, as the `ImageSource` the image stage reads.
#[cfg(feature = "kernel")]
pub mod disk;
/// PCI configuration space and BARs, shared by both boot devices.
#[cfg(feature = "kernel")]
pub mod pci;
/// The `mos_nic_*` device the net crate polls, over the one object pool.
#[cfg(feature = "kernel")]
pub mod nic;
/// The `mos_text_*` component the serving stage tokenizes and frames with.
/// Only the kernel build links it; the lib build's text lives in the host
/// process and is reached through `os/server/text`.
#[cfg(feature = "kernel")]
pub mod text;
/// The C library surface a `std` staticlib names, at plain `extern "C"` names.
#[cfg(feature = "kernel")]
pub mod support;
pub mod wait;

/// One actual CPU MMIO mapper shared by NIC, NVMe and GPU resource factories.
pub mod mmio;
