// SPDX-License-Identifier: MIT
//! Original COPY contexts leased to transfer and control owners. This owns queues,
//! not model Programs, transfer buffers, a poll loop or completion flags.
use super::{
    bootstrap::topology::Compute,
    channel::Channel,
};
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
}
impl<'a> Pool<'a> {
    pub const fn new() -> Self {
        Self {
            slots: UnsafeCell::new(Vec::new()),
            table: Cell::new(Table::DEFAULT),
        }
    }
    /// # Safety
    /// The serialized owner retains this pool and every original mapping.
    /// All installed contexts address the SAME private GPU space. Only an
    /// actual drained context can enter.
    pub unsafe fn install(&self, taken: Taken<'a>) {
        (*self.slots.get()).push(Slot {
            id: taken.id,
            taken: Some(taken),
        });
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
    /// Return the original context.
    /// # Safety
    /// This is the SAME context taken from this lease, with its original
    /// backing and private space.
    pub unsafe fn restore(&mut self, channel: Channel<'a>) {
        self.taken = Some(self.returned(channel));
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

#[cfg(test)]
#[path = "copy_tests.rs"]
mod tests;
