// SPDX-License-Identifier: MIT
//! GPU command encoding and exclusive post/poll transport.
//! No model, request, placement policy or device program is defined here.
pub use entry::DriverWindows;
pub mod channel;
pub mod copy;
pub mod dma;
pub mod execution;
pub mod launch;
pub mod rm;
pub mod runlist;
pub mod waits;

pub mod access;
pub mod fault;
pub mod fault_buffer;
pub mod notification;

pub mod mapping;

pub mod page_tables;
/// The host tests' simulated GPU: one MMU over page-table words, and its walk.
#[cfg(test)]
pub(crate) mod simulated;

mod error;
pub use error::{Error, Result};

pub mod cubin;
pub mod entry;
pub mod program;

pub use cubin::{Cubin, Kernel, Parameter, Section};

/// Paired-producer native queue metadata and exact retained RAM/BAR handoff.
pub mod bootstrap;

/// The retained GSP MCTP ring used by bootstrap and live firmware RPCs.
pub mod gsp;

// Shared physical VRAM window; neither a second page walker nor allocator.
mod aperture;

/// The physical GPU's sole PCI claim, bootstrap, private space and channel owner.
#[cfg(feature = "kernel")]
pub mod device;

/// The host-to-GPU link's rate in bytes a second, measured once by the copy
/// probe's timed copy at attach (Strata probes its link at start); 0 until
/// then.
static LINK_RATE: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
/// The link's measured rate, bytes a second (0: not measured).
pub fn link_rate() -> u64 {
    LINK_RATE.load(core::sync::atomic::Ordering::Relaxed)
}
/// Record the link's measured rate, bytes a second.
pub fn set_link_rate(bytes_per_second: u64) {
    LINK_RATE.store(bytes_per_second, core::sync::atomic::Ordering::Relaxed);
}

/// Fenced retirement through the same Step and MMU device.
pub mod retirement;
