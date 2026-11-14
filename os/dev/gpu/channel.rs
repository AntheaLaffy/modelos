// SPDX-License-Identifier: MIT
//! Exclusive handoff of an initialized compute channel; post/poll never sleeps.
use crate::{Error, Result};
use core::{
    ptr::{read_volatile, write_volatile},
    sync::atomic::{fence, Ordering},
};

/// CPU aliases of owner-held FIFO, USERD and doorbell objects, inherited from
/// bring-up. These are mappings, not physical addresses or allocator hints.
#[repr(C)]
pub struct Aliases {
    pub fifo: *mut u64,
    pub entries: u32,
    pub userd: *mut u32,
    pub userd_bytes: usize,
    pub doorbell: *mut u32,
    pub doorbell_bytes: usize,
    pub token: u32,
}
#[repr(C)]
pub struct Channel {
    aliases: Aliases,
    put: u32,
    next: u64,
    pending_ticket: u64,
    release: *mut u32,
    value: u32,
}
impl Channel {
    /// # Safety
    /// Bring-up and every previously submitted Op have completed through actual
    /// GPU completion/release fences. The caller holds an exclusive owner lease
    /// and these correctly attributed mappings for this Channel's lifetime.
    /// Reading a producer/consumer cursor is not proof of this precondition.
    /// Blackwell does not publish GPGet at USERD+0x88. The owner must not submit
    /// elsewhere until this channel's last release completes and it is returned.
    pub unsafe fn inherit_fenced(a: Aliases) -> Result<Self> {
        if a.fifo.is_null()
            || a.userd.is_null()
            || a.doorbell.is_null()
            || a.entries < 2
            || a.token == 0
            || a.userd_bytes < 0x90
            || a.doorbell_bytes < 0x94
            || a.fifo as usize & 7 != 0
            || a.userd as usize & 3 != 0
            || a.doorbell as usize & 3 != 0
        {
            return Err(Error::Invalid);
        }
        let put = unsafe { read_volatile(a.userd.add(0x8c / 4)) };
        if put >= a.entries {
            return Err(Error::Invalid);
        }
        fence(Ordering::Acquire);
        Ok(Self {
            aliases: a,
            put,
            next: 1,
            pending_ticket: 0,
            release: core::ptr::null_mut(),
            value: 0,
        })
    }
    /// The producer must adopt this index if the channel is handed back after
    /// its last release. Its old pre-handoff cached producer index is stale.
    pub fn put(&self) -> u32 {
        self.put
    }
    pub fn in_flight(&self) -> bool {
        self.pending_ticket != 0
    }
    /// # Safety
    /// Program, QMD, constant, pushbuffer and output objects are mapped and
    /// initialized. The pushbuffer's final GPU release writes `value` to the
    /// GPU alias of `release`, which is CPU-readable coherent/uncached memory.
    /// Retain every object/mapping until poll succeeds or device-reset recovery.
    /// A timeout alone does not release these leases. One Op is posted at a time.
    pub unsafe fn post(
        &mut self,
        push: u64,
        words: u32,
        release: *mut u32,
        value: u32,
    ) -> Result<u64> {
        if self.pending_ticket != 0 {
            return Err(Error::Busy);
        }
        if push & 3 != 0
            || push >= 1 << 40
            || words == 0
            || words >= 1 << 21
            || release.is_null()
            || release as usize & 3 != 0
        {
            return Err(Error::Invalid);
        }
        let put = if self.put + 1 == self.aliases.entries {
            0
        } else {
            self.put + 1
        };
        // Inheritance proves all earlier entries consumed. Thereafter the
        // single in-flight Op's real GPU release returns all FIFO credit; no
        // entry can be overwritten while pending_ticket is nonzero. This also
        // works across wrap with stale/absent USERD GPGet writeback.
        let ticket = self.next;
        self.next = self.next.checked_add(1).ok_or(Error::Bounds)?;
        // Reused release words must not already look complete. This channel
        // has no preceding in-flight Op; an unrelated writer is not permitted.
        unsafe {
            write_volatile(release, !value);
        }
        let entry = push | ((words as u64) << 42) | (1 << 41);
        unsafe {
            write_volatile(self.aliases.fifo.add(self.put as usize), entry);
        }
        // SeqCst is an x86 hardware fence, also ordering prior WC Program/QMD
        // stores before GPPut, then GPPut before the doorbell write.
        fence(Ordering::SeqCst);
        unsafe {
            write_volatile(self.aliases.userd.add(0x8c / 4), put);
        }
        fence(Ordering::SeqCst);
        self.put = put;
        self.pending_ticket = ticket;
        self.release = release;
        self.value = value;
        unsafe {
            write_volatile(self.aliases.doorbell.add(0x90 / 4), self.aliases.token);
        }
        Ok(ticket)
    }
    /// The word the GPU writes when this channel's release completes, and the
    /// value it writes. An owner waiting for completion can then wait ON THE
    /// ADDRESS (UMWAIT) instead of polling this Channel, which is the mechanism
    /// `story.md` 3.4 lists in place of busy waits. Null before a release is
    /// pending, because there is nothing to wait on yet.
    pub fn release_word(&self) -> (*mut u32, u32) {
        if self.pending_ticket == 0 {
            return (core::ptr::null_mut(), 0);
        }
        (self.release, self.value)
    }
    pub fn poll(&mut self, ticket: u64) -> Result<bool> {
        if self.pending_ticket == 0 || self.pending_ticket != ticket {
            return Err(Error::Invalid);
        }
        if unsafe { read_volatile(self.release) } != self.value {
            return Ok(false);
        }
        // A GPU release with SYS membar, rather than GPGet, makes results
        // visible. Acquire orders subsequent CPU reads of the completed output.
        fence(Ordering::Acquire);
        self.pending_ticket = 0;
        Ok(true)
    }
}
