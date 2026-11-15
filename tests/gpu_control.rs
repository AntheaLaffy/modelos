// SPDX-License-Identifier: MIT
//! Host checks of the actual Rust launch/channel encoders and charged table.
#[path = "../os/mem/table.rs"] pub mod table;
mod memory { pub use crate::table; }
#[path = "../os/dev/gpu/error.rs"] mod error;
pub use error::{Error,Result};
#[path = "../os/dev/gpu/channel.rs"] pub mod channel;
#[path = "../os/dev/gpu/launch.rs"] pub mod launch;
#[path = "../os/dev/gpu/cubin.rs"] pub mod cubin;
#[path = "../os/dev/gpu/entry.rs"] pub mod entry;
#[path = "../os/dev/gpu/program.rs"] pub mod program;
#[path = "../os/dev/gpu/dma.rs"] pub mod dma;
mod gpu { pub use crate::error::{Error,Result}; pub use crate::{launch,dma}; }
