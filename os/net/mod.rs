// SPDX-License-Identifier: MIT
//! The owner's one serving transport: sockets over the NIC.

pub mod stack;

pub use stack::bring_up;
pub use stack::{abort, close, grow, reclaim_idle, take_deferred_syns, Net};
