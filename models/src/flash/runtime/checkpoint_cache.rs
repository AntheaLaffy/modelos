// SPDX-License-Identifier: MIT
//! Six retained running-state records, one spare and per-bank live keys.
//! The existing Step owns transfers, fences, pending saves and bank recovery.
use super::{
    save::{consumed, ConversationCheckpoint, ConversationSave},
    CachedCheckpoint, CheckpointPolicy, CheckpointResume, ConversationFrame,
};
use crate::flash::runtime::MAX_REQUESTS;
use modelos_core::{memory::Version, Error, Result};

pub(in crate::flash::runtime) struct ConsumedInputs<'a> {
    append: super::frame::LiveAppend<'a>,
    bank: u32,
    version: Version,
}

pub struct ConversationCache<'a> {
    frame: ConversationFrame<'a>,
    policy: CheckpointPolicy<'a, ConversationCheckpoint>,
    bank: Option<u32>,
    slots: [Option<CachedCheckpoint<'a, ConversationCheckpoint>>; MAX_REQUESTS],
    pending: [Option<ConversationCheckpoint>; MAX_REQUESTS],
    live: [Option<Version>; MAX_REQUESTS],
}
impl<'a> ConversationFrame<'a> {
    /// Retention metadata only; no allocation, state initialization or copy.
    pub fn cache(self) -> ConversationCache<'a> {
        ConversationCache {
            frame: self,
            policy: CheckpointPolicy::new(),
            bank: None,
            slots: [None; MAX_REQUESTS],
            pending: [None; MAX_REQUESTS],
            live: [None; MAX_REQUESTS],
        }
    }
}
impl<'a> ConversationCache<'a> {
    pub fn bank(&self) -> Option<u32> {
        self.bank
    }
    /// The recorded live Version, for comparison with the actual bank owner;
    /// this metadata alone supplies no state or recovery fence.
    pub fn live_version(&self, bank: u32) -> Option<Version> {
        self.live.get(bank as usize).copied().flatten()
    }
    pub fn discard_live(&mut self, bank: u32) {
        if let Some(live) = self.live.get_mut(bank as usize) {
            *live = None;
        }
    }
    /// Freeze only the already committed prefix before the bank is written.
    /// It stays ineligible until the whole actual Step publishes its Version.
    /// # Safety
    /// As for record_live; all prior key readers/writers drained. The caller
    /// validated this Request's frontier against the actual bank owner.
    pub unsafe fn begin_inputs(&mut self, bank: u32, prefix: &[u32]) -> Result<()> {
        self.frame.stage_live(bank, prefix)?;
        self.discard_live(bank);
        Ok(())
    }
    /// Check key bounds/history and project the same Memory Commit before
    /// any canonical bank is advanced. The original frozen window owns inputs.
    /// # Safety
    /// As for ConversationFrame::append_live; bank plans are disjoint and the
    /// owner retains them across its synchronous all-record Commit only.
    pub(in crate::flash::runtime) unsafe fn consumed_inputs(
        &self,
        bank: u32,
        before: Version,
        inputs: &'a [u32],
    ) -> Result<ConsumedInputs<'a>> {
        use modelos_core::memory::state::{self, Commit};
        let prefix = self.frame.live_tokens(bank)?;
        if prefix.len() as u64 != before.position {
            return Err(Error::Stale);
        }
        if !prefix.is_empty() {
            consumed(before, prefix)?;
        }
        let mut version = before;
        let rows = u32::try_from(inputs.len()).map_err(|_| Error::Capacity)?;
        let commit = Commit {
            version: &mut version,
            tokens: inputs.as_ptr().cast(),
            rows,
            keep: rows,
            position: before.position,
        };
        if state::commit_batch(&commit, 1) != 0 {
            return Err(Error::Invalid);
        }
        let append = self.frame.append_live(bank, prefix.len(), inputs)?;
        Ok(ConsumedInputs {
            append,
            bank,
            version,
        })
    }
    /// Only after the original complete Step's canonical Commit succeeded.
    /// Every fallible key operation was checked before that all-record write.
    pub(in crate::flash::runtime) fn consumed(&mut self, pending: ConsumedInputs<'a>) {
        pending.append.publish();
        self.live[pending.bank as usize] = Some(pending.version);
    }
    pub fn retained(&self) -> impl Iterator<Item = ConversationCheckpoint> + '_ {
        self.policy
            .entries
            .iter()
            .flatten()
            .map(|e| e.checkpoint.snapshot)
            .chain(self.slots.iter().flatten().map(|e| e.snapshot))
    }
    fn spare(&self) -> Result<usize> {
        (0..self.frame.layout().slots())
            .find(|slot| {
                self.retained()
                    .chain(self.pending.iter().flatten().copied())
                    .all(|key| key.slot != *slot)
            })
            .ok_or(Error::Capacity)
    }
    /// Select only within the bank whose positional cells hold the key.
    /// Live wins at equal depth. The caller excludes active writers/recovery.
    pub fn resume(
        &mut self,
        bank: u32,
        prompt: &[u32],
    ) -> Option<CheckpointResume<ConversationCheckpoint>> {
        let live = self
            .live_version(bank)
            .and_then(|_| unsafe { self.frame.live_tokens(bank) }.ok());
        if self.bank == Some(bank) {
            return self.policy.resume(prompt, live);
        }
        let best = self
            .slots
            .get(bank as usize)
            .copied()
            .flatten()
            .filter(|e| e.tokens.len() < prompt.len() && prompt.starts_with(e.tokens));
        if let Some(tokens) = live.filter(|t| {
            !t.is_empty()
                && t.len() < prompt.len()
                && prompt.starts_with(t)
                && best.is_none_or(|e| t.len() >= e.tokens.len())
        }) {
            return Some(CheckpointResume::Live {
                position: tokens.len(),
            });
        }
        best.map(|e| CheckpointResume::Snapshot {
            position: e.tokens.len(),
            snapshot: e.snapshot,
        })
    }
    /// Source slot admission hands off ONE deepest matching main key. Its
    /// immutable payload can be shared until the main chain is replaced.
    fn handoff(&mut self) {
        if let Some(bank) = self.bank {
            let sequence = unsafe { self.frame.live_tokens(bank) }.unwrap_or(&[]);
            self.slots[bank as usize] = self.policy.best(sequence);
        }
    }
    /// Prune only this slot before its positional writes, without selecting
    /// it as the main session. No payload or Object is released here.
    pub fn rewriting_slot(&mut self, bank: u32, prompt: &[u32], resume: usize) {
        self.discard_live(bank);
        if let Some(entry) = self.slots.get_mut(bank as usize) {
            if entry.is_some_and(|e| e.tokens.len() > resume || !prompt.starts_with(e.tokens)) {
                *entry = None;
            }
        }
    }
    /// Import a returning slot key into the main chain, as Strata's request
    /// path does. The original bank still owns its positional dependency.
    /// Earlier readers and pending transfers remain the Step owner's job.
    pub fn rewriting(&mut self, bank: u32, prompt: &[u32], resume: usize) {
        self.rewriting_slot(bank, prompt, resume);
        if self.bank != Some(bank) {
            self.handoff();
            let _ = self.policy.clear();
            self.bank = Some(bank);
            if let Some(key) = self.slots[bank as usize].take() {
                let _ = self.policy.record(key);
            }
        }
        let _ = self.policy.rewriting(prompt, resume);
    }
    fn existing(&mut self, bank: u32, position: usize) -> bool {
        if self.bank == Some(bank) {
            self.policy.touch(position).is_some()
        } else {
            self.slots[bank as usize].is_some_and(|e| e.tokens.len() == position)
        }
    }
    /// Stage one save per bank, retaining its distinct reservation until the
    /// whole Step drains. Existing lengths are uses, as source checkpoint_at.
    /// # Safety
    /// As for ConversationFrame::prepare_save. The owner excludes rewrites
    /// and retains every pending record and its mappings through retirement.
    pub unsafe fn prepare_save(
        &mut self,
        version: Version,
        sequence: &[u32],
        serial: u64,
    ) -> Result<Option<ConversationSave<'a>>> {
        let bank = self.bank.ok_or(Error::State)?;
        let position = usize::try_from(version.position).map_err(|_| Error::Capacity)?;
        if position == 0 || self.existing(bank, position) {
            return Ok(None);
        }
        let tokens = consumed(version, sequence)?;
        self.prepare_save_parts(bank, version, tokens, &[], serial)
    }
    /// Freeze a grouped cut from the bank's retained prefix and the actual
    /// accepted window inputs, independently of a reusable Request buffer.
    /// # Safety
    /// As for prepare_save; the prefix and window inputs remain immutable.
    pub(in crate::flash::runtime) unsafe fn prepare_window_save(
        &mut self,
        bank: u32,
        version: Version,
        inputs: &[u32],
        serial: u64,
    ) -> Result<Option<ConversationSave<'a>>> {
        let prefix = self.frame.live_tokens(bank)?;
        self.prepare_save_parts(bank, version, prefix, inputs, serial)
    }
    unsafe fn prepare_save_parts(
        &mut self,
        bank: u32,
        version: Version,
        prefix: &[u32],
        inputs: &[u32],
        serial: u64,
    ) -> Result<Option<ConversationSave<'a>>> {
        if bank >= self.frame.layout().banks {
            return Err(Error::Invalid);
        }
        let position = usize::try_from(version.position).map_err(|_| Error::Capacity)?;
        if position == 0 || self.existing(bank, position) {
            return Ok(None);
        }
        if self.pending[bank as usize].is_some() {
            return Err(Error::State);
        }
        let save =
            self.frame
                .prepare_save_parts(self.spare()?, bank, version, prefix, inputs, serial)?;
        self.pending[bank as usize] = Some(save.checkpoint());
        Ok(Some(save))
    }
    /// Only the exact completed save replaces retained metadata. A sibling's
    /// pending payload and old best key remain reserved independently.
    pub fn saved(&mut self, completed: CachedCheckpoint<'a, ConversationCheckpoint>) -> Result<()> {
        self.cancelled(completed.snapshot)?;
        if self.bank == Some(completed.snapshot.bank) {
            let _ = self.policy.record(completed);
        } else {
            self.slots[completed.snapshot.bank as usize] = Some(completed);
        }
        Ok(())
    }
    pub fn cancelled(&mut self, key: ConversationCheckpoint) -> Result<()> {
        let pending = self
            .pending
            .get_mut(key.bank as usize)
            .ok_or(Error::Invalid)?;
        if *pending != Some(key) {
            return Err(Error::Stale);
        }
        *pending = None;
        Ok(())
    }
    /// Keep a finished or exactly fenced partial request's consumed key
    /// independently of its reusable Request buffer and other banks. Its
    /// live state needs no RAM payload save/restore (source BSlot::ids).
    /// # Safety
    /// The exact canonical Version's state/whole Step fenced in this bank.
    /// All earlier live-key readers/writers drained and no restore is pending.
    /// The source sequence is disjoint from this bank's token records. Keep
    /// positional cells and invalidate live before subsequent state writes.
    pub unsafe fn record_live(
        &mut self,
        bank: u32,
        version: Version,
        sequence: &[u32],
    ) -> Result<()> {
        let tokens = consumed(version, sequence)?;
        self.frame.stage_live(bank, tokens)?;
        self.live[bank as usize] = Some(version);
        Ok(())
    }
    /// A reset or untracked writer invalidates this bank's whole chain.
    /// Withdrawing metadata is not a completed reset or recovery receipt.
    pub fn invalidate(&mut self, bank: u32) {
        self.discard_live(bank);
        if let Some(entry) = self.slots.get_mut(bank as usize) {
            *entry = None;
        }
        if self.bank == Some(bank) {
            let _ = self.policy.clear();
        }
    }
}

#[cfg(test)]
#[path = "checkpoint_slots_tests.rs"]
pub(in crate::flash::runtime) mod tests;
