// SPDX-License-Identifier: MIT
//! The net stack, as the serving stage's transport.
//!
//! `transport` is the trait a serving pass takes, compiled into every build.
//! `stack` owns smoltcp and the sockets; `device` binds both to the NIC and
//! maps their result codes onto the `Result` the serving stage already
//! handles, so `server::serve` stays testable without a device.
//!
//! Nothing here decides anything. Each method is one call.

#[cfg(feature = "kernel")]
mod device;
#[cfg(feature = "kernel")]
pub mod stack;
pub mod transport;

#[cfg(feature = "kernel")]
pub use device::*;
pub use transport::{Flush, Transport};
