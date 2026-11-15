// SPDX-License-Identifier: MIT
//! GPU command encoding and exclusive post/poll transport.
//! No model, request, placement policy or device program is defined here.
pub mod channel;
pub mod execution;
pub mod checkpoint;
pub mod dma;
pub mod launch;
pub mod waits;

pub mod fault;
pub mod notification;
pub mod fault_buffer;
pub mod access;

pub mod mapping;

pub mod page_tables;

mod error;
pub use error::{Error, Result};

pub mod cubin;
pub mod entry;
pub mod program;

pub use cubin::{Cubin, Kernel, Parameter, Section};
pub use crate::memory::state;
pub use checkpoint as checkpoint_copy;
pub use waits as wait_chain;
pub mod state_owner;

pub use checkpoint::frame_layout;
