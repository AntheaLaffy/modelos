// SPDX-License-Identifier: MIT
//! Request execution, post/poll Steps and fixed-core CPU work.
//! This root exports the engine contract; mechanisms live in memory/devices.
pub mod owner_loop;
pub mod objects;
pub mod step;
pub mod training;
pub mod prompt;
pub mod worker;
pub mod cpu;

pub mod policy;

pub use step::{Completion, Device, Frame, Node, Op, Posted, Rows, Status, Step, Ticket};
pub use worker::{CpuDevice, CpuPool, CpuQueue, CpuKernels, Worker};
#[cfg(target_arch = "x86_64")]
pub use worker::enable_role_fpu;

/// The Step engine a registered Instance drives.
pub mod owner;

pub use owner::ModelGpu;

/// Image lifecycle ownership and exact resource-binding publication.
#[cfg(feature = "kernel")]
mod images;
#[cfg(feature = "kernel")]
pub use images::{Completed, Retained, bind_image};
