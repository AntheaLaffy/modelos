// SPDX-License-Identifier: MIT
//! What a serving pass reads and writes, independent of the device.
//!
//! This is the edge between the two: `server::serve` takes a `Transport`,
//! `net` implements one over the NIC. It lives here, not in `server`,
//! because the direction runs that way - a test supplies its own bytes.

use crate::Result;

/// A transport that can send what it buffered.
///
/// Beside `Transport` for the same reason: `serve::drain` needs it to end a
/// pass, and the only implementations are the NIC and a test's own bytes.
pub trait Flush {
    /// Send everything buffered; a short write is an Error, not a retry.
    fn flush(&mut self) -> Result<()>;
}

/// The transport a serving pass reads and writes.
pub trait Transport {
    /// Next accepted socket index, also used by read/write/eof. It may be
    /// reissued after the old socket closes, but never while that socket lives.
    fn accept(&mut self) -> Option<u32>;
    /// Bytes readable on a connection, into `out`. `Ok(0)` is the peer's EOF,
    /// `Err(Again)` is nothing yet.
    fn read(&mut self, index: u32, out: &mut [u8]) -> Result<usize>;
    /// Write `bytes` to a connection.
    fn write(&mut self, index: u32, bytes: &[u8]) -> Result<usize>;
    /// Whether nothing more will arrive on this connection.
    fn eof(&mut self, index: u32) -> bool;
}
