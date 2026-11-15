// SPDX-License-Identifier: MIT
//! The net stack, as the serving stage's transport.
//!
//! `stack` owns smoltcp and the sockets; `nic` owns the device under them.
//! This module brings both up over the one object pool and maps their result
//! codes onto the `Result` the serving stage already handles, so `server::serve`
//! stays testable without a device.
//!
//! Nothing here decides anything. Each method is one call.

pub mod stack;

use crate::platform::nic;
use crate::server::serve::Transport;
use crate::{Error, Result};

/// The stack's configuration, in the crate's own `#[repr(C)]` order.
#[repr(C)]
struct NetConfig {
    mac: [u8; 6],
    ipv4: [u8; 4],
    gateway: [u8; 4],
    prefix_len: u8,
    reserved: u8,
    port: u16,
    slots: u32,
    random_seed: u64,
}

/// The address the guest is given, its gateway and its port: the same three
/// the harness configures, so a Request reaches the server it dials.
const ADDRESS: [u8; 4] = [10, 0, 2, 15];
const GATEWAY: [u8; 4] = [10, 0, 2, 2];
const PREFIX: u8 = 24;
const PORT: u16 = 8000;

// Same original Object and pin stay owned while the stack retains its bytes.
static mut STORAGE: Option<crate::platform::objects::RamBuffer> = None;

/// Bring the device and the stack up, once, over storage from the one pool.
///
/// Returns the status the boot log reports; a NIC that is absent or a stack
/// that cannot allocate leaves the loop serving nothing rather than faulting,
/// because the CPU-only fixture test has no device.
pub unsafe fn bring_up(slots: u32, now: u64) -> i32 {
    let mut mac = [0u8; 6];
    let status = nic::init(&mut mac);
    if status != 0 {
        return status;
    }
    let bytes = mos_net_storage_bytes(slots);
    if bytes == 0 {
        return -22;
    }
    if (*core::ptr::addr_of!(STORAGE)).is_some() {
        return -16;
    }
    let Ok(held) = crate::platform::objects::RamBuffer::allocate(4, bytes, 4096) else {
        return -12;
    };
    let storage = held.pointer();
    // Retain before handing bytes to the stack, including a partial init error.
    *core::ptr::addr_of_mut!(STORAGE) = Some(held);
    let config = NetConfig {
        mac,
        ipv4: ADDRESS,
        gateway: GATEWAY,
        prefix_len: PREFIX,
        reserved: 0,
        port: PORT,
        slots,
        // A seed only has to differ from another boot's; the clock is one.
        random_seed: now,
    };
    mos_net_init(&config, storage, bytes, now)
}

/// The NIC crate's "nothing yet" code.
const AGAIN: i32 = -11;
/// The peer reset the connection.
const RESET: i32 = -104;

extern "C" {
    /// The stack's init over caller storage; returns 0 once it listens.
    fn mos_net_init(config: *const NetConfig, storage: *mut u8, bytes: u64, now: u64) -> i32;
    /// Bytes of storage the stack needs for `slots` connections.
    fn mos_net_storage_bytes(slots: u32) -> u64;
    fn mos_net_poll(now: u64) -> i32;
    fn mos_net_accept() -> i32;
    fn mos_net_read(index: u32, out: *mut u8, len: usize) -> i32;
    fn mos_net_write(index: u32, data: *const u8, len: usize) -> i32;
    fn mos_net_close(index: u32) -> i32;
    fn mos_net_flush(now: u64) -> i32;
}

/// The production transport: the NIC's own ring and sockets.
pub struct Net<'a> {
    /// The poll instant this pass uses, so every call sees one clock.
    pub now: u64,
    /// A zero-length read is the peer's EOF only after the socket says so.
    pub _marker: core::marker::PhantomData<&'a ()>,
}

impl Net<'_> {
    /// Advance the device and stack once. The stack returns a status, not an
    /// activity count: zero means success and must still permit first accept.
    pub fn poll(&mut self) -> Result<()> {
        // Safety: original stack storage stays retained through all callbacks.
        let code = unsafe { mos_net_poll(self.now) };
        if code < 0 {
            return Err(status(code));
        }
        Ok(())
    }
    /// Write what the stage buffered and let the device send it.
    pub fn flush(&mut self) -> Result<()> {
        // Safety: as `poll`.
        let sent = unsafe { mos_net_flush(self.now) };
        if sent < 0 {
            return Err(status(sent));
        }
        Ok(())
    }
}

/// The NIC's code for a failed call, as an error the serving stage knows.
fn status(code: i32) -> Error {
    match code {
        AGAIN => Error::State,
        RESET => Error::Stale,
        _ => Error::Engine,
    }
}

impl crate::server::serve::Flush for Net<'_> {
    fn flush(&mut self) -> Result<()> {
        Net::flush(self)
    }
}

impl Transport for Net<'_> {
    fn accept(&mut self) -> Option<u32> {
        // Safety: an index is a slot in the NIC's own table.
        match unsafe { mos_net_accept() } {
            index if index >= 0 => Some(index as u32),
            _ => None,
        }
    }
    fn read(&mut self, index: u32, out: &mut [u8]) -> Result<usize> {
        // Safety: `out` is a live slice and the NIC writes at most its length.
        let read = unsafe { mos_net_read(index, out.as_mut_ptr(), out.len()) };
        if read == AGAIN {
            return Err(Error::State);
        }
        if read < 0 {
            return Err(status(read));
        }
        Ok(read as usize)
    }
    fn write(&mut self, index: u32, bytes: &[u8]) -> Result<usize> {
        // Safety: `bytes` is a live slice the NIC only reads.
        let written = unsafe { mos_net_write(index, bytes.as_ptr(), bytes.len()) };
        if written == AGAIN {
            return Ok(0);
        }
        if written < 0 {
            return Err(status(written));
        }
        Ok(written as usize)
    }
    fn eof(&mut self, index: u32) -> bool {
        let mut probe = [0u8; 1];
        // Safety: a one-byte probe into a live local buffer.
        let read = unsafe { mos_net_read(index, probe.as_mut_ptr(), 0) };
        let _ = read;
        // The NIC reports EOF as a zero-length read with no bytes pending,
        // which `read` already distinguishes; a closed index reads as reset.
        matches!(read, 0)
    }
}

/// Close a served connection. Kept separate from the transport trait because
/// the stage decides when a connection is done, not how it is closed.
pub fn close(index: u32) -> Result<()> {
    // Safety: an index is a slot in the NIC's own table.
    let closed = unsafe { mos_net_close(index) };
    if closed < 0 {
        return Err(status(closed));
    }
    Ok(())
}
