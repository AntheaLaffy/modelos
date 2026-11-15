// SPDX-License-Identifier: MIT
//! Boot glue: the ordered stages of one role boot and the cores it owns.
pub mod boot;
/// The boot's own NVMe disk, as the `ImageSource` the image stage reads.
#[cfg(feature = "kernel")]
pub mod disk;
pub mod entry;
/// The boot envelope in Rust: serial, clock, zero page and the RAM pool.
pub mod envelope;
/// The NIC ABI is only linked in the kernel build; the lib tests supply
/// their own transport.
#[cfg(feature = "kernel")]
pub mod net;
/// The `mos_nic_*` device the net crate polls, over the one object pool.
#[cfg(feature = "kernel")]
pub mod nic;
/// The allocator ports the registry calls, over `os/mem`'s one object table.
pub mod objects;
/// PCI configuration space and BARs shared by boot devices. Pure cycle
/// admission is available in CPU tests; actual I/O remains unsafe.
pub mod pci;
/// GDT, IDT, local APIC and the AP startup sequence.
pub mod processor;
/// The C library surface a `std` staticlib names, at plain `extern "C"` names.
/// A host test build links the real library, so these are the kernel's alone:
/// defining them there would collide with it (`rust_eh_personality` first).
#[cfg(all(feature = "kernel", not(test)))]
pub mod support;
/// The `mos_text_*` component the serving stage tokenizes and frames with.
/// Only the kernel build links it; the lib build's text lives in the host
/// process and is reached through `os/server/text`.
#[cfg(feature = "kernel")]
pub mod text;
/// One polled virtio split-ring transport, shared by the NIC and the model
/// disks: the capability walk, the common-configuration fields and the
/// descriptor/available/used rings, with nothing about one device class.
pub mod virtio;
/// The model disks' one reader: virtio-blk over that transport.
pub mod virtio_blk;
pub mod wait;

/// One actual CPU MMIO mapper shared by NIC, NVMe and GPU resource factories.
pub mod mmio;

/// Actual exclusive GPU PCI claim and UC resource mappings.
#[cfg(feature = "kernel")]
pub mod gpu;

/// One checked firmware-table walk used by processor topology and RTC.
pub mod acpi;
/// Actual firmware-described wall clock; no captured/uptime epoch.
pub mod clock;

/// Original firmware System Image resources and existing disk Step handoff.
#[cfg(feature = "kernel")]
pub mod system;

/// Retained selected Native Image metadata over the existing disk/Step owners.
#[cfg(feature = "kernel")]
pub mod native_image;
