// SPDX-License-Identifier: MIT
//! Original copy contexts shared by model transfers, prefix migration,
//! and counter epochs on the same owner pass.
use crate::{
    gpu::{
        copy::{Lease, Pool, Taken},
        device::{channels::Channels, counter_clear::Clear, space::Space},
    },
    Error, Result,
};
use alloc::{boxed::Box, vec::Vec};

pub(super) struct Copies {
    pub(super) pool: Box<Pool<'static>>,
    pending: Vec<Taken<'static>>,
    clear: Option<Box<Clear>>,
    clear_lease: Option<Lease<'static>>,
    refused: Option<Taken<'static>>,
    pub(super) block: Option<Box<crate::gpu::device::kv_move::BlockMove>>,
    pub(super) block_request: Option<u64>,
    block_at: u64,
}
impl Copies {
    pub(super) fn new() -> Self {
        Self {
            pool: Box::new(Pool::new()),
            pending: Vec::new(),
            clear: None,
            clear_lease: None,
            refused: None,
            block: None,
            block_request: None,
            block_at: 0,
        }
    }
    /// # Safety
    /// The startup owner retains this immovable Box for every registered
    /// Instance, including failed users, through reset.
    pub(super) unsafe fn pool(&self) -> &'static Pool<'static> {
        &*(&*self.pool as *const Pool<'static>)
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
            pool.install(taken);
            crate::log::note(b"ROLE_COPY_POOL channel=", &[(b"", id as u64)]);
        }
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
        held.restore(taken.channel);
        if let Err(held) = held.release() {
            *lease = Some(held);
            return Err(Error::State);
        }
        Ok(())
    }
    pub(super) unsafe fn counter(&mut self, space: &mut Space<'_>) -> Result<bool> {
        if self.block.is_some() || self.block_request.is_some() { return Ok(false) }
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
            if space.counter_armed() {
                return Ok(false);
            }
            let clear = &self.clear;
            let Some(mut lease) = self.pool().take_matching(true, |taken| {
                clear.as_ref().is_none_or(|clear| clear.can_bind())
                    && space
                        .channel_allocation(taken.rm_handle)
                        .is_some_and(|a| a.privileged_methods())
            }) else {
                return Ok(false);
            };
            let taken = lease.take().ok_or(Error::State)?;
            self.clear_lease = Some(lease);
            if let Some(clear) = self.clear.as_mut() {
                clear.bind(taken);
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
    pub(super) unsafe fn place_blocks(
        &mut self, space: &mut Space<'_>, images: &mut super::super::Retained,
    ) -> Result<bool> {
        if let Some(block) = self.block.as_mut() {
            let previous = crate::platform::objects::act_for(block.instance);
            let native = crate::engine::owner::registry::get(block.instance)?
                .engine.native.as_mut().ok_or(Error::State)?;
            let result = block.poll(space, native.device_mut());
            crate::platform::objects::act_for(previous);
            if result? {
                let instance = crate::engine::owner::registry::get(block.instance)?;
                instance.kv_placement = false;
                self.block = None;
                return Ok(true);
            }
            return Ok(false);
        }
        let now = crate::platform::envelope::now_ns();
        if self.block_request.is_none() && now >= self.block_at && !cfg!(feature = "no-counter-placement") {
            self.block_request = images.block_placement(None).map(|row| row.0);
            self.block_at = now.saturating_add(crate::memory::access::HALF_LIFE_NS);
        }
        let Some(id) = self.block_request else { return Ok(false) };
        let instance = crate::engine::owner::registry::get(id)?;
        instance.kv_placement = true;
        instance.engine.planned_slot = None;
        if instance.step_in_flight() || instance.needs_poll() || !instance.engine.prefix.is_idle()
            || instance.engine.native.as_ref().is_some_and(|native| !native.is_idle()) { return Ok(false) }
        // Only this fenced publication consumes the table. Samples observed
        // while the predecessor drained can change both heat and the choice.
        let Some((_, mapping, tier)) = images.block_placement(Some(id)) else {
            instance.kv_placement = false;
            self.block_request = None;
            return Ok(false);
        };
        let previous = crate::platform::objects::act_for(id);
        let result = crate::gpu::device::kv_move::BlockMove::begin(id, mapping, tier, self.pool());
        crate::platform::objects::act_for(previous);
        self.block_request = None;
        match result {
            Ok(Some(block)) => { self.block = Some(block); self.block_at = now; Ok(true) }
            Ok(None) => { instance.kv_placement = false; Ok(false) }
            Err(error) => { instance.kv_placement = false; Err(error) }
        }
    }
}
