// SPDX-License-Identifier: MIT
//! One runtime crate owns Image, memory, execution, model adapters and GPU state.
#![no_std]
mod objects;
pub use objects::*;
pub mod image;
#[path = "mem/mod.rs"]
pub mod memory;
pub mod engine;
pub use engine::{policy,step,window,worker};
#[path = "dev/disk/mod.rs"]
pub mod disk;
#[path = "engine/mailbox.rs"]
pub mod mailbox;
pub mod training;
pub mod server;
pub mod platform;
#[path = "../models/mod.rs"]
pub mod models;
#[path = "dev/gpu/mod.rs"]
pub mod gpu;
#[cfg(feature = "kernel")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    extern "C" { fn mos_panic() -> !; }
    unsafe { mos_panic() }
}

#[cfg(test)]
mod ownership_tests {
    #[test]
    fn gpu_and_memory_use_the_same_version_type_and_commit_function() {
        let value=crate::memory::state::Version::default();
        let shared:crate::gpu::state::Version=value;
        let _:crate::memory::state::Version=shared;
        assert_eq!(crate::memory::state::mos_commit_initialize as usize,
                   crate::gpu::state::mos_commit_initialize as usize);
    }
}
