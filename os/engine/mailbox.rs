// SPDX-License-Identifier: MIT
//! Step CPU port over the booted cores' role mailboxes. Descriptors stay in
//! caller-owned storage through the mailbox fence, including failed kernels.
use crate::step::{Completion, Device, Op, Posted, Rows, Ticket};
use crate::{Error, Result, Work};
use core::{cell::UnsafeCell, ffi::c_void};

/// A posted role kernel: (program, args, first row, row count) -> status.
pub type Kernel = unsafe extern "C" fn(u64, u64, u32, u32) -> i32;

/// One role core's mailbox descriptor; cache-line aligned and C layout.
#[repr(C, align(64))]
pub struct Slot {
    kernel: Kernel,
    program: u64,
    args: u64,
    rows: Rows,
    result: i32,
}
impl Slot {
    /// A slot for `kernel` with no program or rows posted yet.
    pub const fn new(kernel: Kernel) -> Self {
        Self {
            kernel,
            program: 0,
            args: 0,
            rows: Rows { first: 0, count: 0 },
            result: 0,
        }
    }
}

/// # Safety
/// A successful post gives exactly one core access to the descriptor until
/// done returns true with acquire ordering. An error may leave it owned, so
/// the caller quarantines all storage. Reconfigure must fence its command.
pub unsafe trait Roles {
    fn reconfigure(&mut self, cpu: u32, active: bool, boundary: u64) -> Result<()>;
    /// # Safety
    /// Keep descriptor and its operands pinned until done(cpu) is true.
    unsafe fn post(
        &mut self,
        cpu: u32,
        run: unsafe extern "C" fn(*mut c_void),
        descriptor: *mut c_void,
        boundary: u64,
    ) -> Result<()>;
    fn done(&mut self, cpu: u32) -> Result<bool>;
}

unsafe extern "C" fn run(pointer: *mut c_void) {
    let slot = &mut *pointer.cast::<Slot>();
    slot.result = (slot.kernel)(slot.program, slot.args, slot.rows.first, slot.rows.count);
}

/// A Step device over `N` role cores, one mailbox slot per core.
pub struct MailboxDevice<'a, P, const N: usize> {
    platform: P,
    slots: &'a [UnsafeCell<Slot>; N],
    cpus: [u32; N],
    tickets: [Option<Ticket>; N],
    active: usize,
    boundary: u64,
    poisoned: bool,
    next: usize,
}
impl<'a, P: Roles, const N: usize> MailboxDevice<'a, P, N> {
    /// # Safety
    /// These distinct cores and slots belong exclusively to this port. Keep
    /// slots, kernel code and operands pinned while work or uncertain ownership
    /// remains, even if the port is dropped. Cores start idle with FPU enabled
    /// once by boot; the owner is never one of these cores.
    pub unsafe fn new(
        platform: P,
        slots: &'a [UnsafeCell<Slot>; N],
        cpus: [u32; N],
    ) -> Result<Self> {
        if N == 0
            || cpus
                .iter()
                .enumerate()
                .any(|(i, c)| *c == 0 || cpus[..i].contains(c))
        {
            return Err(Error::Invalid);
        }
        Ok(Self {
            platform,
            slots,
            cpus,
            tickets: [None; N],
            active: 0,
            boundary: 0,
            poisoned: false,
            next: 0,
        })
    }
    /// Cores currently accepting work.
    pub fn workers(&self) -> usize {
        self.active
    }
    /// True when no posted call is outstanding and the port is not quarantined.
    pub fn is_drained(&self) -> bool {
        !self.poisoned && self.tickets.iter().all(Option::is_none)
    }
    /// Only change roles after every accepted CPU Op has fenced. A failed
    /// role command can have been delivered: quarantine rather than guessing
    /// how many cores changed or releasing their descriptors.
    pub fn resize(&mut self, count: usize, boundary: u64) -> Result<()> {
        if self.poisoned {
            return Err(Error::Quarantined);
        }
        if count > N || boundary < self.boundary {
            return Err(Error::Invalid);
        }
        if !self.is_drained() {
            return Err(Error::State);
        }
        for i in self.active.min(count)..self.active.max(count) {
            if self
                .platform
                .reconfigure(self.cpus[i], i < count, boundary)
                .is_err()
            {
                self.poisoned = true;
                return Err(Error::Quarantined);
            }
        }
        self.active = count;
        self.boundary = boundary;
        self.next = 0;
        Ok(())
    }
}
impl<P: Roles, const N: usize> Device for MailboxDevice<'_, P, N> {
    fn post(&mut self, ticket: Ticket, op: &Op<'_>, _: &[Work]) -> Result<Posted> {
        if self.poisoned {
            return Err(Error::Quarantined);
        }
        let Op::Cpu { kernel, args, rows, .. } = *op else {
            return Err(Error::Invalid);
        };
        if kernel == 0 || rows.count == 0 || rows.first.checked_add(rows.count).is_none() {
            return Err(Error::Invalid);
        }
        for offset in 0..self.active {
            let i = (self.next + offset) % self.active;
            if self.tickets[i].is_some() {
                continue;
            }
            // The previous callback fenced before its ticket was cleared.
            unsafe {
                let slot = &mut *self.slots[i].get();
                slot.program = kernel;
                slot.args = args;
                slot.rows = rows;
                slot.result = -5;
                self.tickets[i] = Some(ticket);
                if self
                    .platform
                    .post(self.cpus[i], run, self.slots[i].get().cast(), self.boundary)
                    .is_err()
                {
                    self.poisoned = true;
                    return Err(Error::Quarantined);
                }
            }
            self.next = (i + 1) % self.active;
            return Ok(Posted::Accepted);
        }
        Ok(Posted::Busy)
    }
    fn poll(&mut self) -> Result<Option<Completion>> {
        if self.poisoned {
            return Err(Error::Quarantined);
        }
        for i in 0..self.active {
            let Some(ticket) = self.tickets[i] else {
                continue;
            };
            let done = match self.platform.done(self.cpus[i]) {
                Ok(done) => done,
                Err(_) => {
                    self.poisoned = true;
                    return Err(Error::Quarantined);
                }
            };
            if !done {
                continue;
            }
            // done's acquire fence publishes all kernel writes, not only result.
            let result = unsafe { (*self.slots[i].get()).result };
            // The parent callback can finish while one of its child Ops has
            // uncertain ownership. Keep its ticket/role and all descriptors.
            if result == -117 {
                self.poisoned = true;
                return Err(Error::Quarantined);
            }
            self.tickets[i] = None;
            return Ok(Some(Completion {
                ticket,
                result: if result == 0 {
                    Ok(())
                } else {
                    Err(Error::Engine)
                },
            }));
        }
        Ok(None)
    }
}

#[cfg(test)]
#[path = "mailbox_tests.rs"]
mod tests;
