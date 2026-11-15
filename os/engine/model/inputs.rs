// SPDX-License-Identifier: MIT
//! The Engine reserve port owns prompt bytes in its existing charged RAM.
//! No prompt cache, KV allocator, model policy or device submission loop.
use crate::{
    gpu::{checkpoint::MappedRange, page_tables::Mapping},
    Error, Result, Work,
};
#[derive(Clone, Copy)]
#[repr(C)]
/// Retained Request identity and bounds beside its owned prompt words.
pub struct InputSlot {
    generation: u32,
    request: u32,
    prompt: u32,
    budget: u32,
    active: bool,
}
impl InputSlot {
    /// Initialized unused metadata; generation never wraps on reuse.
    pub const EMPTY: Self = Self {
        generation: 0,
        request: 0,
        prompt: 0,
        budget: 0,
        active: false,
    };
}
/// Exclusive caller-charged prompt storage, shared with no cache allocator.
pub struct Inputs<'a> {
    range: MappedRange<'a>,
    words: &'a mut [u32],
    slots: &'a mut [InputSlot],
    sequence: usize,
}
impl<'a> Inputs<'a> {
    /// # Safety
    /// words and initialized slots are exclusive actual CPU aliases of this
    /// owner-charged RAM Object (words followed by slot metadata). They remain
    /// backed through Request retirement and all accepted readers' fences.
    /// A parked Instance retains this same Object and generation; reactivation
    /// must not clear its active records or replace it with admission's slice.
    pub unsafe fn after_mapping(
        range: MappedRange<'a>,
        words: &'a mut [u32],
        slots: &'a mut [InputSlot],
        sequence: u32,
    ) -> Result<Self> {
        let sequence = sequence as usize;
        let count = slots.len().checked_mul(sequence).ok_or(Error::Capacity)?;
        let bytes = words
            .len()
            .checked_mul(4)
            .and_then(|n| {
                n.checked_add(slots.len().checked_mul(core::mem::size_of::<InputSlot>())?)
            })
            .ok_or(Error::Capacity)?;
        if sequence == 0 || slots.is_empty() || words.len() != count || bytes as u64 > range.bytes()
        {
            return Err(Error::Invalid);
        }
        for slot in slots.iter() {
            if slot.active
                && (slot.generation == 0
                    || slot.request == 0
                    || slot.prompt == 0
                    || slot
                        .prompt
                        .checked_add(slot.budget)
                        .is_none_or(|n| n as usize > sequence))
            {
                return Err(Error::Invalid);
            }
        }
        Ok(Self {
            range,
            words,
            slots,
            sequence,
        })
    }
    pub(super) fn words(&self) -> &[u32] {
        self.words
    }
    pub(super) fn mapping(&self) -> &'a Mapping {
        self.range.mapping()
    }
    pub(super) fn range(&self) -> MappedRange<'a> {
        self.range
    }
    pub(super) fn capacity(&self) -> usize {
        self.slots.len()
    }
    pub(super) fn sequence(&self) -> usize {
        self.sequence
    }
    pub(super) fn reserve(
        &mut self,
        w: Work,
        prompt: &[u32],
        budget: u32,
        vocab: u32,
    ) -> Result<()> {
        let i = w.handle.slot as usize;
        let slot = self.slots.get(i).ok_or(Error::Capacity)?;
        if slot.active {
            return Err(Error::State);
        }
        if w.handle.generation == 0 || w.handle.generation <= slot.generation {
            return Err(Error::Stale);
        }
        if w.position != 0
            || w.request == 0
            || prompt.is_empty()
            || budget == 0
            || prompt.len() != w.count as usize
            || prompt
                .len()
                .checked_add(budget as usize)
                .is_none_or(|n| n > self.sequence)
            || prompt.iter().any(|&t| t >= vocab)
        {
            return Err(Error::Invalid);
        }
        // All failures precede writes. This is the owned known-input copy the
        // same radix/prefix provider may later key, never generated output.
        let first = i * self.sequence;
        self.words[first..first + prompt.len()].copy_from_slice(prompt);
        self.slots[i] = InputSlot {
            generation: w.handle.generation,
            request: w.request,
            prompt: w.count,
            budget,
            active: true,
        };
        Ok(())
    }
    pub(super) fn prompt(&self, w: Work) -> Result<&[u32]> {
        let i = w.handle.slot as usize;
        let slot = self.slots.get(i).ok_or(Error::Stale)?;
        if !slot.active || slot.generation != w.handle.generation || slot.request != w.request {
            return Err(Error::Stale);
        }
        Ok(&self.words[i * self.sequence..i * self.sequence + slot.prompt as usize])
    }
    /// Scheduler count is the FULL owned prompt, not this Program's row count.
    /// Conversion happens only in the existing immutable Task Work arena.
    pub(super) fn round_rows(&self, w: Work, quantum: u32) -> Result<u32> {
        let prompt = self.prompt(w)?;
        let slot = &self.slots[w.handle.slot as usize];
        if w.count as usize != prompt.len()
            || quantum == 0
            || w.position
                >= slot
                    .prompt
                    .checked_add(slot.budget)
                    .ok_or(Error::Capacity)?
        {
            return Err(Error::Invalid);
        }
        Ok(if w.position < slot.prompt {
            quantum.min(slot.prompt - w.position)
        } else {
            1
        })
    }
    pub(super) fn needs_sample(&self, w: Work) -> Result<bool> {
        let prompt = self.prompt(w)?;
        let end = w.position.checked_add(w.count).ok_or(Error::Capacity)?;
        Ok(end as usize >= prompt.len())
    }
    pub(super) fn validate_work(&self, w: Work) -> Result<()> {
        let prompt = self.prompt(w)?;
        let slot = &self.slots[w.handle.slot as usize];
        let end = w.position.checked_add(w.count).ok_or(Error::Capacity)?;
        if w.count == 0
            || end
                > slot
                    .prompt
                    .checked_add(slot.budget)
                    .ok_or(Error::Capacity)?
            || ((w.position as usize) < prompt.len() && (end as usize) > prompt.len())
            || (w.position >= slot.prompt && w.count != 1)
        {
            return Err(Error::Invalid);
        }
        Ok(())
    }
    pub(super) fn release(&mut self, w: Work) -> Result<()> {
        self.prompt(w)?;
        self.slots[w.handle.slot as usize].active = false;
        Ok(())
    }
}
