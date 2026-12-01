// SPDX-License-Identifier: MIT
//! The owner uses the same serving transport for the NIC and host fixtures.

#[cfg(feature = "kernel")]
pub mod stack;
#[cfg(any(test, not(feature = "kernel")))]
pub mod transport;

#[cfg(feature = "kernel")]
pub use stack::{abort, bring_up, close, grow, reclaim_idle, take_deferred_syns, Net};
#[cfg(any(test, not(feature = "kernel")))]
pub use transport::{Flush, Transport};
