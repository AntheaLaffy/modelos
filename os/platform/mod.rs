// SPDX-License-Identifier: MIT
//! Boot glue: the ordered stages of one role boot and the cores it owns.
pub mod boot;
pub mod entry;
/// The NIC ABI is only linked in the kernel build; the lib tests supply
/// their own transport.
#[cfg(feature = "kernel")]
pub mod net;
pub mod wait;
