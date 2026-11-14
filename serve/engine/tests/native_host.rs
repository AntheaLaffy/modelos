// SPDX-License-Identifier: MIT
//! Link actual native-owner Rust components against production types.
//! Emit an object only: the C owner fixture deliberately supplies channel/DMA
//! hardware ports; linking the complete GPU archive would replace those ports.
extern crate native;
pub use native::{channel, dma};
#[path = "../../gpu-native/src/transfer.rs"]
mod transfer;

#[path = "../../../os/engine/rows.rs"]
mod request_rows;
