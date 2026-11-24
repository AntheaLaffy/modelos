// SPDX-License-Identifier: MIT
//! Original copy contexts lent to the same Step Device. This owns queues,
//! not model Programs, transfer buffers, a poll loop or completion flags.
use super::{
    bootstrap::topology::Compute,
    channel::{Channel, Engine},
    execution::GpuDevice,
};
use crate::resources::{Completion, Device as Port, Op, Posted, Ticket, Work};
use crate::{Error, Result};
use alloc::vec::Vec;
use core::cell::{Cell, UnsafeCell};

/// One channel taken from the original bootstrap's retained registry.
#[must_use = "Keep this exclusive channel through accepted work drainage"]
pub struct Taken<'a> {
    pub id: u32,
    pub rm_handle: u32,
    pub compute: Option<Compute>,
    pub channel: Channel<'a>,
}

/// Written between owner passes. Disabling independent transfers keeps the
/// original compute-context copy path. An accepted loan is never revoked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Table {
    pub independent: bool,
    /// The owner pass's free-copy hint, in the original channel namespace.
    /// Actual retained queue ownership, rather than this hint, grants a loan.
    pub preferred: Option<usize>,
}
impl Table {
    pub const DEFAULT: Self = Self {
        independent: true,
        preferred: None,
    };
    /// Initial data-copy policy; accepted loans and control work keep ownership.
    pub const fn configured() -> Self {
        Self {
            independent: !cfg!(feature = "no-copy-engines"),
            preferred: None,
        }
    }
}
struct Slot<'a> {
    id: u32,
    taken: Option<Taken<'a>>,
}

/// Stable storage borrowed by the one serialized owner and its Instances.
/// Entries follow the actual inherited channels; no model-sized queue bound.
pub struct Pool<'a> {
    slots: UnsafeCell<Vec<Slot<'a>>>,
    table: Cell<Table>,
    /// At most one posted/collected overlap receipt per original pool.
    observed: Cell<u8>,
}
impl<'a> Pool<'a> {
    pub const fn new() -> Self {
        Self {
            slots: UnsafeCell::new(Vec::new()),
            table: Cell::new(Table::DEFAULT),
            observed: Cell::new(0),
        }
    }
    /// # Safety
    /// The serialized owner retains this pool and every original mapping.
    /// All installed contexts address the SAME private GPU space. Only an
    /// actual drained context can enter; failures return its ownership intact.
    pub unsafe fn install(&self, taken: Taken<'a>) -> core::result::Result<(), (Error, Taken<'a>)> {
        let slots = &mut *self.slots.get();
        if taken.channel.engine() != Engine::Copy
            || taken.channel.in_flight()
            || slots.iter().any(|slot| slot.id == taken.id)
        {
            return Err((Error::Invalid, taken));
        }
        slots.push(Slot {
            id: taken.id,
            taken: Some(taken),
        });
        Ok(())
    }
    /// The same serialized owner's scheduling table, not a readiness receipt.
    pub fn table(&self) -> Table {
        self.table.get()
    }
    pub fn set_table(&self, table: Table) {
        self.table.set(table);
    }

    /// Borrow one idle original context for a transfer or host control.
    /// `control` ignores only the data-copy ablation; ownership still applies.
    /// # Safety
    /// Serialized with every other pool user; retain this lease through the
    /// actual final fence or recovery. No other owner aliases the taken view.
    pub unsafe fn take(&'a self, control: bool) -> Option<Lease<'a>> {
        self.take_matching(control, |_| true)
    }
    /// The same checkout for a control's actual hardware requirements, such
    /// as privileged HOST methods and its retained ticket-storage capacity.
    /// # Safety
    /// As `take`; the predicate observes original retained metadata only.
    pub unsafe fn take_matching(
        &'a self,
        control: bool,
        mut eligible: impl FnMut(&Taken<'a>) -> bool,
    ) -> Option<Lease<'a>> {
        let table = self.table.get();
        if !control && !table.independent {
            return None;
        }
        let slots = &mut *self.slots.get();
        let at = table
            .preferred
            .and_then(|id| {
                slots.iter().position(|s| {
                    s.id as usize == id && s.taken.as_ref().is_some_and(&mut eligible)
                })
            })
            .or_else(|| {
                slots.iter().position(|s| {
                    Some(s.id as usize) != table.preferred
                        && s.taken.as_ref().is_some_and(&mut eligible)
                })
            })?;
        let taken = slots[at].taken.take()?;
        Some(Lease {
            pool: self,
            at,
            id: taken.id,
            rm_handle: taken.rm_handle,
            compute: taken.compute,
            taken: Some(taken),
        })
    }
}
impl Default for Pool<'_> {
    fn default() -> Self {
        Self::new()
    }
}

/// The pool slot stays occupied even while a consumer holds its channel.
/// Dropping this value returns no channel and proves no DMA completion.
pub struct Lease<'a> {
    pool: &'a Pool<'a>,
    at: usize,
    id: u32,
    rm_handle: u32,
    compute: Option<Compute>,
    taken: Option<Taken<'a>>,
}
impl<'a> Lease<'a> {
    pub fn id(&self) -> u32 {
        self.id
    }
    pub fn take(&mut self) -> Option<Taken<'a>> {
        self.taken.take()
    }
    /// Return the original context, preserving the refused owner's value.
    /// # Safety
    /// This is the SAME context taken from this lease, with its original
    /// backing and private space; nominal matching handles alone do not prove it.
    pub unsafe fn restore(&mut self, taken: Taken<'a>) -> core::result::Result<(), Taken<'a>> {
        if self.taken.is_some()
            || taken.id != self.id
            || taken.rm_handle != self.rm_handle
            || taken.compute != self.compute
            || taken.channel.engine() != Engine::Copy
        {
            return Err(taken);
        }
        self.taken = Some(taken);
        Ok(())
    }
    /// # Safety
    /// The same serialized pool owner; every accepted user has returned its
    /// original context. A release flag without collected tickets is not enough.
    pub unsafe fn release(mut self) -> core::result::Result<(), Self> {
        let slots = &mut *self.pool.slots.get();
        if self.taken.as_ref().is_none_or(|t| t.channel.in_flight())
            || slots[self.at].taken.is_some()
        {
            return Err(self);
        }
        slots[self.at].taken = self.taken.take();
        Ok(())
    }
    fn returned(&self, channel: Channel<'a>) -> Taken<'a> {
        Taken {
            id: self.id,
            rm_handle: self.rm_handle,
            compute: self.compute,
            channel,
        }
    }
}

/// A copy context beside compute, or the drained Device's original compute
/// view retained while a single transfer borrows its place.
pub struct Loan<'a> {
    lease: Lease<'a>,
    compute: Option<Channel<'a>>,
    parallel: bool,
}
impl Loan<'_> {
    pub fn id(&self) -> u32 {
        self.lease.id()
    }
}

/// A borrowed adapter for the SAME Device and Step tickets. Only the actual
/// prepared copy Op triggers a loan; CPU-only prefixes and static compute
/// entries do not acquire an idle channel speculatively.
pub struct Device<'b, 'op, 'channel> {
    gpu: &'b mut GpuDevice<'op, 'channel>,
    pool: Option<&'channel Pool<'channel>>,
    loan: &'b mut Option<Loan<'channel>>,
}
impl<'b, 'op, 'channel> Device<'b, 'op, 'channel> {
    /// Observe the actual original compute release without collecting it.
    /// This is diagnostic data, never a readiness or ownership decision.
    fn observe_overlap(&self, collected: bool, ticket: Ticket) {
        let Some(pool) = self.pool else { return };
        let Some(loan) = self.loan.as_ref().filter(|loan| loan.parallel) else {
            return;
        };
        let Some(compute) = self.gpu.prepared().filter(|p| p.requires_compute()) else {
            return;
        };
        let bit = if collected { 2 } else { 1 };
        if pool.observed.get() & bit != 0 {
            return;
        }
        let (word, expected) = self.gpu.channel().release_word();
        if word.is_null() || unsafe { word.read_volatile() } == expected {
            return;
        }
        pool.observed.set(pool.observed.get() | bit);
        #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
        {
            use crate::log::{put, put_hex};
            let mut line = [0u8; 256];
            let mut at = put(
                &mut line,
                0,
                if collected {
                    b"ROLE_COPY_OVERLAP collected"
                } else {
                    b"ROLE_COPY_OVERLAP posted"
                },
            );
            for (name, value) in [
                (&b" step="[..], ticket.step),
                (&b" op="[..], u64::from(ticket.op)),
                (&b" bindings="[..], compute.key().bindings),
                (&b" copy_id="[..], u64::from(loan.id())),
                (&b" copy_rm="[..], u64::from(loan.lease.rm_handle)),
            ] {
                at = put(&mut line, at, name);
                at = put_hex(&mut line, at, value);
            }
            at = put(&mut line, at, b" compute_release_pending=1\n");
            crate::log::ring::record(&line[..at]);
            unsafe { crate::log::ring::flush() };
        }
        #[cfg(not(all(feature = "kernel", target_os = "none", not(test))))]
        let _ = (loan, compute, ticket);
    }
    /// # Safety
    /// Pool and Device use the same retained private space. One owner core
    /// serializes all access and retains `loan` across every accepted post,
    /// cancellation, error and quarantine, until the original final fence.
    pub unsafe fn new(
        gpu: &'b mut GpuDevice<'op, 'channel>,
        pool: Option<&'channel Pool<'channel>>,
        loan: &'b mut Option<Loan<'channel>>,
    ) -> Self {
        Self { gpu, pool, loan }
    }
    fn borrow(&mut self, op: &Op<'_>) -> Result<()> {
        if self.loan.is_some() || self.gpu.channel().engine() != Engine::Compute {
            return Ok(());
        }
        let Op::Gpu {
            program,
            segment,
            bindings,
        } = *op
        else {
            return Ok(());
        };
        let key = super::execution::Key {
            program,
            segment,
            bindings,
        };
        let parallel = self.gpu.copy_prepared().is_some_and(|s| s.key() == key);
        let Some(s) = (if parallel {
            self.gpu.copy_prepared()
        } else {
            self.gpu.prepared()
        }) else {
            return Ok(());
        };
        if s.requires_compute()
            || s.key() != key
            || if parallel {
                self.gpu.copy_in_flight() != 0
            } else {
                self.gpu.in_flight() != 0
            }
        {
            return Ok(());
        }
        let Some(mut lease) = (unsafe { self.pool.and_then(|p| p.take(false)) }) else {
            return Ok(());
        };
        let taken = lease.take().ok_or(Error::State)?;
        if parallel {
            return match unsafe { self.gpu.attach_copy_channel(taken.channel) } {
                Ok(()) => {
                    *self.loan = Some(Loan {
                        lease,
                        compute: None,
                        parallel: true,
                    });
                    Ok(())
                }
                Err((error, channel)) => {
                    lease.taken = Some(lease.returned(channel));
                    if let Err(lease) = unsafe { lease.release() } {
                        *self.loan = Some(Loan {
                            lease,
                            compute: None,
                            parallel: false,
                        });
                    }
                    Err(error)
                }
            };
        }
        match unsafe { self.gpu.replace_channel(taken.channel) } {
            Ok(compute) => {
                *self.loan = Some(Loan {
                    lease,
                    compute: Some(compute),
                    parallel: false,
                })
            }
            Err((error, channel)) => {
                lease.taken = Some(lease.returned(channel));
                // The incoming context was drained at checkout. Even an
                // uncertain model Device cannot manufacture a copy flight.
                if let Err(lease) = unsafe { lease.release() } {
                    *self.loan = Some(Loan {
                        lease,
                        compute: None,
                        parallel: false,
                    });
                }
                return Err(error);
            }
        }
        Ok(())
    }
    fn hand_back(&mut self) -> Result<()> {
        let Some(mut loan) = self.loan.take() else {
            return Ok(());
        };
        if loan.parallel {
            match self.gpu.take_copy_channel() {
                Ok(channel) => {
                    loan.lease.taken = Some(loan.lease.returned(channel));
                    loan.parallel = false;
                }
                Err(error) => {
                    *self.loan = Some(loan);
                    return Err(error);
                }
            }
        }
        if let Some(compute) = loan.compute.take() {
            match unsafe { self.gpu.replace_channel(compute) } {
                Ok(channel) => loan.lease.taken = Some(loan.lease.returned(channel)),
                Err((error, compute)) => {
                    loan.compute = Some(compute);
                    *self.loan = Some(loan);
                    return Err(error);
                }
            }
        }
        if let Err(lease) = unsafe { loan.lease.release() } {
            *self.loan = Some(Loan {
                lease,
                compute: None,
                parallel: false,
            });
            return Err(Error::State);
        }
        Ok(())
    }
}
impl Port for Device<'_, '_, '_> {
    fn post(&mut self, ticket: Ticket, op: &Op<'_>, batch: &[Work]) -> Result<Posted> {
        self.borrow(op)?;
        let copy = self
            .gpu
            .copy_prepared()
            .is_some_and(|submission| match *op {
                Op::Gpu {
                    program,
                    segment,
                    bindings,
                } => {
                    submission.key()
                        == (super::execution::Key {
                            program,
                            segment,
                            bindings,
                        })
                }
                _ => false,
            });
        let result = self.gpu.post(ticket, op, batch)?;
        if copy && result == Posted::Accepted {
            self.observe_overlap(false, ticket);
        }
        Ok(result)
    }
    fn poll(&mut self) -> Result<Option<Completion>> {
        // An error retains the entire loan. A timestamp or cancelled Step
        // never reaches hand_back without the actual Channel release receipt.
        let before = self.gpu.copy_in_flight();
        let done = self.gpu.poll()?;
        if self.gpu.copy_in_flight() < before {
            if let Some(completion) = done.as_ref() {
                self.observe_overlap(true, completion.ticket);
            }
        }
        if self.loan.as_ref().is_some_and(|l| l.parallel) && self.gpu.copy_in_flight() == 0
            || self.gpu.in_flight() == 0
        {
            self.hand_back()?;
        }
        Ok(done)
    }
}

#[cfg(test)]
#[path = "copy_tests.rs"]
mod tests;
