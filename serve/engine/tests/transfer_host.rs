// SPDX-License-Identifier: MIT
//! Compile the actual CE transfer implementation against its production types.
//! Emit an object only: the C owner fixture deliberately supplies channel/DMA
//! hardware ports; linking the complete GPU archive would replace those ports.
extern crate native;
pub use native::{channel, dma};
#[path = "../../gpu-native/src/transfer.rs"]
mod transfer;
