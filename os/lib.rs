// SPDX-License-Identifier: MIT
//! One runtime crate owns Image, memory, execution, model adapters and GPU state.
#![no_std]
#[path = "../serve/core/src/objects.rs"]
mod objects;
pub use objects::*;
pub mod image;
#[path = "mem/mod.rs"]
pub mod memory;
pub mod engine;
pub use engine::{policy,step,window,worker};
#[path = "dev/disk/mod.rs"]
pub mod disk;
#[path = "../serve/offload/mailbox.rs"]
pub mod mailbox;
#[path = "../serve/core/src/training.rs"]
pub mod training;
#[path = "../models/mod.rs"]
pub mod models;
#[path = "../serve/gpu-native/src/native.rs"]
pub mod gpu;
#[cfg(feature = "kernel")]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    extern "C" { fn mos_panic() -> !; }
    unsafe { mos_panic() }
}
