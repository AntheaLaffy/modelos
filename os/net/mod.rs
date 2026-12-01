// SPDX-License-Identifier: MIT
//! The owner uses the same serving transport for the NIC and host fixtures.

#[cfg(feature = "kernel")]
pub mod stack;
pub mod transport;

#[cfg(feature = "kernel")]
pub use stack::{abort, bring_up, close, grow, reclaim_idle, take_deferred_syns, Net};
pub use transport::{Flush, Transport};
