// SPDX-License-Identifier: MIT
//! Drained Mapping retirement through the shared Op/Device contract. The owner keeps
//! the original mapping/pin until its MMU fence, never a timeout or CPU flag.
use super::page_tables::{Hardware, Mapping, PageTables, PendingUnmap, Quiescent};
use crate::{
    memory::{self, ObjectMemory},
    resources::{Completion, Device, Op, Posted, Ticket},
    Error, Result, Work,
};
use core::mem;
enum State<F> {
    Mapped(Mapping),
    Pending(PendingUnmap<F>),
    Done,
    Moving,
}
/// One linear unmap transaction; failure retains its mapping or pending fence.
#[must_use = "Retain the original mapping and every uncertain MMU operation"]
pub struct Unmap<F> {
    state: State<F>,
    ticket: Option<Ticket>,
    /// The clock when this Step's unmap was accepted: the completion's
    /// `busy_ns` is how long the mapping took to retire.
    posted_ns: u64,
    op: Op<'static>,
    quiet: Quiescent,
    error: Option<memory::Error>,
}
impl<F> Unmap<F> {
    /// # Safety
    /// All work/CPU views using this exact Mapping have drained. The serialized
    /// owner excludes new users through retirement and retains backing on error.
    pub unsafe fn after_work_fence(mapping: Mapping) -> Self {
        let op = Op::Unmap {
            object: mapping.object(),
            virtual_address: mapping.virtual_address(),
            bytes: mapping.bytes(),
        };
        Self {
            state: State::Mapped(mapping),
            ticket: None,
            posted_ns: 0,
            op,
            quiet: Quiescent::after_work_fence(),
            error: None,
        }
    }
    /// Exact immutable operation; the caller chooses its Step, dependencies
    /// and device index. Returning this value neither posts nor retires it.
    pub fn op(&self) -> Op<'static> {
        self.op
    }
    /// Whether the actual MMU fence completed, not merely whether PTEs cleared.
    pub fn finished(&self) -> bool {
        matches!(self.state, State::Done)
    }
    /// Original memory/MMU refusal retained for the owner.
    pub fn error(&self) -> Option<memory::Error> {
        self.error
    }
    /// Borrow the existing Memory/PageTables/MMU only for this owner pass.
    pub fn device<'d, const O: usize, const R: usize, const T: usize, H: Hardware<Fence = F>>(
        &'d mut self,
        memory: &'d mut ObjectMemory<O, R>,
        tables: &'d mut PageTables<T>,
        hardware: &'d mut H,
    ) -> UnmapDevice<'d, F, H, O, R, T> {
        UnmapDevice {
            owner: self,
            memory,
            tables,
            hardware,
        }
    }
}
/// Ephemeral adapter over the same original owners, without another polling loop.
pub struct UnmapDevice<'d, F, H, const O: usize, const R: usize, const T: usize> {
    owner: &'d mut Unmap<F>,
    memory: &'d mut ObjectMemory<O, R>,
    tables: &'d mut PageTables<T>,
    hardware: &'d mut H,
}
impl<F, H: Hardware<Fence = F>, const O: usize, const R: usize, const T: usize> Device
    for UnmapDevice<'_, F, H, O, R, T>
{
    fn post(&mut self, ticket: Ticket, op: &Op<'_>, work: &[Work]) -> Result<Posted> {
        let (
            Op::Unmap {
                object,
                virtual_address,
                bytes,
            },
            Op::Unmap {
                object: expected,
                virtual_address: va,
                bytes: n,
            },
        ) = (op, self.owner.op)
        else {
            return Err(Error::Invalid);
        };
        if !work.is_empty()
            || ticket.step == 0
            || self.owner.ticket.is_some()
            || *object != expected
            || *virtual_address != va
            || *bytes != n
        {
            return Err(Error::Invalid);
        }
        let mapping = match mem::replace(&mut self.owner.state, State::Moving) {
            State::Mapped(m) => m,
            other => {
                self.owner.state = other;
                return Err(Error::State);
            }
        };
        match self
            .tables
            .unmap(self.memory, self.hardware, mapping, &self.owner.quiet)
        {
            Ok(pending) => {
                self.owner.state = State::Pending(pending);
                self.owner.ticket = Some(ticket);
                self.owner.posted_ns = unsafe { crate::platform::envelope::role_now_ns() };
                Ok(Posted::Accepted)
            }
            Err((error, mapping)) => {
                self.owner.error = Some(error);
                self.owner.state = State::Mapped(mapping);
                Err(Error::Engine)
            }
        }
    }
    fn poll(&mut self) -> Result<Option<Completion>> {
        if self.owner.error.is_some() {
            return Err(Error::Quarantined);
        }
        let state = mem::replace(&mut self.owner.state, State::Moving);
        match state {
            State::Pending(pending) => {
                match pending.finish(self.memory, self.tables, self.hardware) {
                    Ok(()) => {
                        self.owner.state = State::Done;
                        Ok(Some(Completion {
                            ticket: self.owner.ticket.take().ok_or(Error::State)?,
                            result: Ok(()),
                            busy_ns: unsafe { crate::platform::envelope::role_now_ns() }
                                .saturating_sub(self.owner.posted_ns),
                        }))
                    }
                    Err((memory::Error::Busy, pending)) => {
                        self.owner.state = State::Pending(pending);
                        Ok(None)
                    }
                    Err((error, pending)) => {
                        self.owner.error = Some(error);
                        self.owner.state = State::Pending(pending);
                        Err(Error::Quarantined)
                    }
                }
            }
            other => {
                self.owner.state = other;
                Ok(None)
            }
        }
    }
}
