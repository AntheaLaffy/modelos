// SPDX-License-Identifier: MIT
//! Request execution, post/poll Steps and fixed-core CPU work.
//! This root exports the engine contract; mechanisms live in memory/devices.
pub(crate) mod execution;
pub(crate) mod inputs;
pub(crate) mod graph;
#[path = "rows.rs"]
pub(crate) mod request_rows;
pub mod drive;
pub mod turn;
pub mod owner_loop;
pub mod sched;
pub mod step;
pub mod window;
pub mod prompt;
pub mod worker;

#[path = "policy/policy.rs"]
pub mod policy;

pub use step::{Completion, Device, Frame, Node, Op, Posted, Rows, Status, Step, Ticket};
pub use worker::{CpuDevice, CpuPool, CpuQueue, CpuKernels, Worker};
#[cfg(target_arch = "x86_64")]
pub use worker::enable_role_fpu;

pub mod owner;
