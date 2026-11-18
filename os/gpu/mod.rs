// SPDX-License-Identifier: MIT
//! GPU command encoding and exclusive post/poll transport.
//! No model, request, placement policy or device program is defined here.
pub use entry::DriverWindows;
pub mod channel;
pub mod checkpoint;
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

mod error;
pub use error::{Error, Result};

pub mod cubin;
pub mod entry;
pub mod program;

pub use cubin::{Cubin, Kernel, Parameter, Section};

pub use checkpoint::frame_layout;

/// Paired-producer native queue metadata and exact retained RAM/BAR handoff.
pub mod bootstrap;

/// The retained GSP MCTP ring used by bootstrap and live firmware RPCs.
pub mod gsp;

// Shared physical VRAM window; neither a second page walker nor allocator.
mod aperture;

/// The physical GPU's sole PCI claim, bootstrap, private space and channel owner.
#[cfg(feature = "kernel")]
pub mod device;

/// Fenced retirement through the same Step and MMU device.
pub mod retirement;
