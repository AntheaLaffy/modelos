// SPDX-License-Identifier: MIT
//! Boot glue: the ordered stages of one role boot and the cores it owns.
pub mod boot;
pub mod entry;
/// The boot envelope in Rust: serial, clock, zero page and the RAM pool.
pub mod envelope;

/// The boot, as stages the owner loop polls: one ordered list, each stage
/// owning one owner for its whole life.
#[cfg(feature = "kernel")]
pub mod boot_stages;


/// The allocator ports the registry calls, over `os/memory`'s one object table.
pub mod objects;

/// GDT, IDT, local APIC and the AP startup sequence.
pub mod processor;
/// The serving owner's charged ELF TLS block and x86-64 thread pointer.
pub(crate) mod tls;
/// A host test build's definitions of the image's assembly and text symbols,
/// so `cargo test --features kernel` links. Never compiled into the image.
#[cfg(all(feature = "kernel", test))]
pub mod host_stubs;
/// The C library surface a `std` staticlib names, at plain `extern "C"` names.
/// A host test build links the real library, so these are the kernel's alone:
/// defining them there would collide with it (`rust_eh_personality` first).
#[cfg(all(feature = "kernel", not(test)))]
pub mod support;
pub mod wait;

/// One actual CPU MMIO mapper shared by NIC, NVMe and GPU resource factories.
pub mod mmio;


/// One checked firmware-table walk used by processor topology and RTC.
pub mod acpi;
/// Actual firmware-described wall clock; no captured/uptime epoch.
pub mod clock;

/// Original firmware System Image resources and existing disk Step handoff.
#[cfg(feature = "kernel")]
pub mod system;
