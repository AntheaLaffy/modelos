// SPDX-License-Identifier: MIT
//! One runtime crate owns Image, memory, execution, model adapters and GPU state.
#![no_std]
mod objects;
pub use objects::*;
pub mod image;
pub mod resources;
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

#[cfg(test)]mod ownership_tests {
    #[test]fn resources_have_one_definition(){
        let value=crate::resources::ObjectId{namespace:1,slot:2,generation:3};
        let same:crate::memory::ObjectId=value;assert_eq!(same,value);
        assert_eq!(crate::resources::Error::Stale,crate::memory::Error::Stale);
    }
}
