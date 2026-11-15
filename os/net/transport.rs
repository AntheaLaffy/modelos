// SPDX-License-Identifier: MIT
//! What a serving pass reads and writes, independent of the device.
//!
//! This is the edge between the two: `server::serve` takes a `Transport`,
//! `net` implements one over the NIC. It lives here, not in `server`,
//! because the direction runs that way - a test supplies its own bytes.

use crate::Result;

/// The transport a serving pass reads and writes.
pub trait Transport {
    /// Next connection whose socket is accepted, if any.
    fn accept(&mut self) -> Option<u32>;
    /// Bytes readable on a connection, into `out`. `Ok(0)` is the peer's EOF,
    /// `Err(Again)` is nothing yet.
    fn read(&mut self, index: u32, out: &mut [u8]) -> Result<usize>;
    /// Write `bytes` to a connection.
    fn write(&mut self, index: u32, bytes: &[u8]) -> Result<usize>;
    /// Whether nothing more will arrive on this connection.
    fn eof(&mut self, index: u32) -> bool;
}
