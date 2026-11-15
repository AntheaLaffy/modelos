// SPDX-License-Identifier: MIT
//! Boot glue: the ordered stages of one role boot and the cores it owns.
pub mod boot;
/// The allocator ports the registry calls, over `os/mem`'s one object table.
pub mod objects;
pub mod entry;
/// The NIC ABI is only linked in the kernel build; the lib tests supply
/// their own transport.
#[cfg(feature = "kernel")]
pub mod net;
pub mod wait;
