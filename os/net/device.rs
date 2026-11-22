// SPDX-License-Identifier: MIT
//! The NIC-backed `Transport`: the kernel build's implementation.
//!
//! It maps device BARs and polls real rings through `net::stack`, so
//! it is compiled only with `kernel`. A lib test implements the trait itself.

use super::{Flush, Transport};
use crate::nic;
use crate::{Error, Result};

/// The address the guest is given, its gateway and its port: the same three
/// the harness configures, so a Request reaches the server it dials.
const ADDRESS: [u8; 4] = [10, 0, 2, 15];
const GATEWAY: [u8; 4] = [10, 0, 2, 2];
const PREFIX: u8 = 24;
const PORT: u16 = 8000;

/// Bring the device and the stack up, once, over storage from the one pool.
///
/// Returns the status the boot log reports; a NIC that is absent or a stack
/// that cannot allocate leaves the loop serving nothing rather than faulting,
/// because the CPU-only fixture test has no device.
pub unsafe fn bring_up(slots: u32, now: u64) -> i32 {
    let mut mac = [0u8; 6];
    if let Err(error) = nic::init(&mut mac) {
        // The boot log's reader is a console, so the class becomes the errno
        // it always printed; the NIC itself reports classes now.
        return -(match error {
            Error::State => 16,
            Error::Invalid => 19,
            Error::Capacity => 12,
            Error::Stale => 5,
            Error::Engine => 95,
            // The device never cleared its reset, which is the boot log's 110.
            Error::Quarantined => 110,
        });
    }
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
    stack::init(&config, now)
}

/// Grow the same stack from the server's Image-derived connection demand.
/// Before bring-up, its eventual initial count is supplied by that server.
pub unsafe fn grow(slots: usize) -> Result<()> {
    let slots = u32::try_from(slots).map_err(|_| Error::Capacity)?;
    let code = stack::grow(slots);
    if code == -12 {
        Err(Error::Capacity)
    } else if code < 0 {
        Err(status(code))
    } else {
        Ok(())
    }
}

/// The NIC crate's "nothing yet" code.
const AGAIN: i32 = -11;
/// The peer reset the connection.
const RESET: i32 = -104;

use super::stack::{self, NetConfig};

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
        let code = unsafe { stack::poll(self.now) };
        if code < 0 {
            return Err(status(code));
        }
        Ok(())
    }
    /// Write what the stage buffered and let the device send it.
    pub fn flush(&mut self) -> Result<()> {
        // Safety: as `poll`.
        let sent = unsafe { stack::flush(self.now) };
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

impl Flush for Net<'_> {
    fn flush(&mut self) -> Result<()> {
        Net::flush(self)
    }
}

impl Transport for Net<'_> {
    fn accept(&mut self) -> Option<u32> {
        // Safety: an index is a slot in the NIC's own table.
        match unsafe { stack::accept() } {
            index if index >= 0 => Some(index as u32),
            _ => None,
        }
    }
    fn read(&mut self, index: u32, out: &mut [u8]) -> Result<usize> {
        // Safety: `out` is a live slice and the NIC writes at most its length.
        let read = unsafe { stack::read(index, out.as_mut_ptr(), out.len()) };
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
        let written = unsafe { stack::write(index, bytes.as_ptr(), bytes.len()) };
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
        let read = unsafe { stack::read(index, probe.as_mut_ptr(), 0) };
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
    let closed = unsafe { stack::close(index) };
    if closed < 0 {
        return Err(status(closed));
    }
    Ok(())
}

/// Release a failed, unowned HTTP transport; no model lifetime is decided here.
pub fn abort(index: u32) -> Result<()> {
    let code = unsafe { stack::abort(index) };
    if code < 0 {
        Err(status(code))
    } else {
        Ok(())
    }
}

/// The HTTP stage established an empty between-Request slot. The original
/// stack decides whether pressure and acknowledged buffers allow yielding it.
pub fn reclaim_idle(index: u32) -> Result<bool> {
    let code = unsafe { stack::reclaim_idle(index) };
    if code < 0 {
        Err(status(code))
    } else {
        Ok(code != 0)
    }
}

/// Passive opens the stack deferred because its table was full, since the
/// last call. The SYNs are retransmitted rather than refused, so this count
/// is the only evidence that an arrival waits on storage, not on the served
/// rate: no request error names it.
pub fn take_deferred_syns() -> u64 {
    unsafe { stack::take_deferred_syns() }
}
