// SPDX-License-Identifier: MIT
//! Original copy contexts shared by model transfers, prefix migration,
//! the control probe and counter epochs on the same owner pass.
use crate::{
    gpu::{
        copy::{Lease, Pool, Table, Taken},
        device::{channels::Channels, counter_clear::Clear, space::Space},
    },
    memory::tier::CopyEngine,
    Error, Result,
};
use alloc::{boxed::Box, vec::Vec};

pub(super) struct Copies {
    pool: Box<Pool<'static>>,
    pending: Vec<Taken<'static>>,
    prefix: CopyEngine,
    prefix_lease: Option<Lease<'static>>,
    probe: Option<Lease<'static>>,
    clear: Option<Box<Clear>>,
    clear_lease: Option<Lease<'static>>,
    refused: Option<Taken<'static>>,
}
impl Copies {
    pub(super) fn new() -> Self {
        Self {
            pool: Box::new(Pool::new()),
            pending: Vec::new(),
            prefix: CopyEngine::Absent,
            prefix_lease: None,
            probe: None,
            clear: None,
            clear_lease: None,
            refused: None,
        }
    }
    /// # Safety
    /// The startup owner retains this immovable Box for every registered
    /// Instance, including failed and quarantined users, through recovery.
    unsafe fn pool(&self) -> &'static Pool<'static> {
        &*(&*self.pool as *const Pool<'static>)
    }
    pub(super) fn set_table(&self, table: Table) {
        self.pool.set_table(table);
    }

    /// # Safety
    /// Serialized with the actual retained registry and private Space. No
    /// nominal role or replay flag supplies the private address-space proof.
    pub(super) unsafe fn collect(
        &mut self,
        channels: &mut Channels<'static>,
        space: &mut Space<'_>,
    ) {
        for _ in 0..channels.len() {
            let Ok(taken) = channels.take_copy() else {
                break;
            };
            self.pending.push(taken);
        }
        let pool = self.pool();
        let mut at = 0;
        while at < self.pending.len() {
            if !space
                .channel_shares_root(self.pending[at].rm_handle)
                .unwrap_or(false)
            {
                at += 1;
                continue;
            }
            let taken = self.pending.remove(at);
            let id = taken.id;
            match pool.install(taken) {
                Ok(()) => {
                    crate::log::puts(c"ROLE_COPY_POOL channel=");
                    crate::platform::envelope::role_hex(id as u64);
                    crate::log::puts(c" private=1\n");
                }
                Err((_, taken)) => {
                    self.pending.insert(at, taken);
                    at += 1;
                }
            }
        }
    }
    /// Install before this pass can dispatch an Instance's first Step.
    /// Repeating the SAME binding leaves accepted work intact.
    pub(super) unsafe fn bind_instances(&self) -> Result<()> {
        let pool = self.pool();
        let mut after = 0;
        while let Some(info) = crate::engine::owner::registry::next(after)? {
            crate::engine::owner::registry::get(info.id)?
                .engine
                .bind_copy_pool(pool)?;
            after = info.id;
        }
        Ok(())
    }
    unsafe fn give_back(
        lease: &mut Option<Lease<'static>>,
        refused: &mut Option<Taken<'static>>,
        taken: Taken<'static>,
    ) -> Result<()> {
        let Some(mut held) = lease.take() else {
            *refused = Some(taken);
            return Err(Error::State);
        };
        if let Err(taken) = held.restore(taken) {
            *refused = Some(taken);
            *lease = Some(held);
            return Err(Error::State);
        }
        if let Err(held) = held.release() {
            *lease = Some(held);
            return Err(Error::State);
        }
        Ok(())
    }
    pub(super) unsafe fn take_probe(&mut self) -> Option<Taken<'static>> {
        if self.probe.is_some() || self.refused.is_some() {
            return None;
        }
        let mut lease = self.pool().take(true)?;
        let taken = lease.take()?;
        self.probe = Some(lease);
        Some(taken)
    }
    pub(super) unsafe fn return_probe(&mut self, taken: Taken<'static>) -> Result<()> {
        Self::give_back(&mut self.probe, &mut self.refused, taken)
    }
    /// Lend the existing prefix interface only during its owner turn. A
    /// Store's accepted Move retains the slot while its interface says Lent.
    pub(super) unsafe fn prefix(
        &mut self,
        images: &mut super::super::Retained,
        space: &mut Space<'_>,
    ) -> Result<bool> {
        if self.refused.is_some() {
            return Err(Error::State);
        }
        if self.prefix_lease.is_none() && matches!(self.prefix, CopyEngine::Absent) {
            if let Some(mut lease) = self.pool().take(false) {
                let taken = lease.take().ok_or(Error::State)?;
                self.prefix = CopyEngine::Free(taken);
                self.prefix_lease = Some(lease);
            }
        }
        let progress = images.poll(space, &mut self.prefix);
        if matches!(self.prefix, CopyEngine::Free(_)) {
            let CopyEngine::Free(taken) = core::mem::replace(&mut self.prefix, CopyEngine::Absent)
            else {
                unreachable!()
            };
            Self::give_back(&mut self.prefix_lease, &mut self.refused, taken)?;
        }
        Ok(progress)
    }
    pub(super) unsafe fn counter(&mut self, space: &mut Space<'_>) -> Result<bool> {
        if self.refused.is_some() {
            return Err(Error::State);
        }
        if self
            .clear
            .as_ref()
            .is_some_and(|clear| clear.failed().is_some())
        {
            return Ok(false);
        }
        if self.clear_lease.is_none() {
            let (version, active) = space.counter_epoch().map_err(|_| Error::Engine)?;
            if active || version.is_none() {
                return Ok(false);
            }
            let clear = &self.clear;
            let Some(mut lease) = self.pool().take_matching(true, |taken| {
                clear.as_ref().is_none_or(|clear| clear.can_bind(taken))
                    && space
                        .channel_allocation(taken.rm_handle)
                        .ok()
                        .flatten()
                        .is_some_and(|a| a.privileged_methods())
            }) else {
                return Ok(false);
            };
            let taken = lease.take().ok_or(Error::State)?;
            self.clear_lease = Some(lease);
            if let Some(clear) = self.clear.as_mut() {
                if let Err((error, taken)) = clear.bind(taken) {
                    Self::give_back(&mut self.clear_lease, &mut self.refused, taken)?;
                    return Err(error);
                }
            } else {
                self.clear = Some(Box::new(Clear::new(taken)));
            }
        }
        let clear = self.clear.as_mut().ok_or(Error::State)?;
        let progress = clear.poll(space)?;
        if let Some(taken) = clear.take_idle() {
            Self::give_back(&mut self.clear_lease, &mut self.refused, taken)?;
        }
        Ok(progress)
    }
}
