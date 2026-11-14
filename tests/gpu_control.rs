// SPDX-License-Identifier: MIT
//! Host checks of the actual Rust launch/channel encoders and charged table.
#[path = "../os/mem/table.rs"] pub mod table;
mod memory { pub use crate::table; }
#[path = "../os/dev/gpu/error.rs"] mod error;
#[path = "../os/dev/gpu/channel.rs"] pub mod channel;
#[path = "../os/dev/gpu/launch.rs"] pub mod launch;
mod gpu { pub use crate::error::{Error,Result}; }
