// SPDX-License-Identifier: MIT
//! Six retained running-state records, one spare and per-bank live keys.
//! The existing Step owns transfers, fences, pending saves and bank recovery.
use super::{
    save::{consumed, ConversationCheckpoint, ConversationSave},
    CachedCheckpoint, CheckpointPolicy, CheckpointResume, ConversationFrame, ConversationLayout,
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
    spare: usize,
    live: [Option<Version>; MAX_REQUESTS],
}
impl<'a> ConversationFrame<'a> {
    /// Retention metadata only; no allocation, state initialization or copy.
    pub fn cache(self) -> ConversationCache<'a> {
        ConversationCache {
            frame: self,
            policy: CheckpointPolicy::new(),
            bank: None,
            spare: 0,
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
    }
    fn spare(&self) -> usize {
        // At most six retained entries in seven physical slots. A completed
        // save is recorded before selecting the evicted/unused slot again.
        (0..ConversationLayout::SLOTS)
            .find(|slot| self.retained().all(|key| key.slot != *slot))
            .unwrap()
    }
    /// Select only within the bank whose positional cells hold this chain.
    /// The caller separately excludes active writers and pending recovery.
    pub fn resume(
        &mut self,
        bank: u32,
        prompt: &[u32],
    ) -> Option<CheckpointResume<ConversationCheckpoint>> {
        let live = self
            .live_version(bank)
            .and_then(|_| unsafe { self.frame.live_tokens(bank) }.ok());
        if self.bank == Some(bank) {
            self.policy.resume(prompt, live)
        } else {
            live.filter(|tokens| {
                !tokens.is_empty() && tokens.len() < prompt.len() && prompt.starts_with(tokens)
            })
            .map(|tokens| CheckpointResume::Live {
                position: tokens.len(),
            })
        }
    }
    /// Withdraw stale keys before any positional rewrite. Switching the
    /// selected bank starts another chain, as Strata's main session does.
    /// Earlier transfer/readers remain the Step owner's responsibility;
    /// this only withdraws metadata and releases no Object or mapping.
    pub fn rewriting(&mut self, bank: u32, prompt: &[u32], resume: usize) {
        self.discard_live(bank);
        if self.bank != Some(bank) {
            let _ = self.policy.clear();
            self.bank = Some(bank);
        } else {
            let _ = self.policy.rewriting(prompt, resume);
        }
        self.spare = self.spare();
    }
    /// Stage a save in the sole unretained slot. Existing lengths are LRU
    /// uses, with no new transfer, exactly as source checkpoint_at does.
    /// # Safety
    /// As for ConversationFrame::prepare_save. No other save/live writer or
    /// reader uses the spare until this save drains; the caller keeps its
    /// pending record and excludes another prepare/rewrite until then.
    pub unsafe fn prepare_save(
        &mut self,
        version: Version,
        sequence: &[u32],
        serial: u64,
    ) -> Result<Option<ConversationSave<'a>>> {
        let bank = self.bank.ok_or(Error::State)?;
        let position = usize::try_from(version.position).map_err(|_| Error::Capacity)?;
        if position == 0 || self.policy.touch(position).is_some() {
            return Ok(None);
        }
        let save = self
            .frame
            .prepare_save(self.spare, bank, version, sequence, serial)?;
        Ok(Some(save))
    }
    /// Accept only the caller's exact completed save retirement. Its tokens
    /// stay in the retained slot; the old victim becomes the next spare.
    /// No payload is moved or released by this metadata publication.
    pub fn saved(&mut self, completed: CachedCheckpoint<'a, ConversationCheckpoint>) -> Result<()> {
        if completed.snapshot.slot != self.spare || Some(completed.snapshot.bank) != self.bank {
            return Err(Error::Stale);
        }
        let _ = self.policy.record(completed);
        self.spare = self.spare();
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
        if self.bank == Some(bank) {
            let _ = self.policy.clear();
            self.spare = 0;
        }
    }
}
