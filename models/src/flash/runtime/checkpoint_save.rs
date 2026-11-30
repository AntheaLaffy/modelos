// SPDX-License-Identifier: MIT
//! The pending-save metadata of the existing Step, not a transfer owner.
//! Only its exact successful drain yields a key for the retention policy.
use super::{CachedCheckpoint, ConversationFrame, Model};
use modelos_core::{
    gpu::{self, page_tables::Mapping},
    image::BankBinding,
    memory::{
        state::{
            self,
            transfer::{CopyPlan, Direction},
        },
        Version,
    },
    model::program::RetiredStep,
    Error, Result,
};

/// A slot in this one frame and bank's retained positional-history chain.
/// The caller keeps its frame, bank assignment and all mappings alive while
/// this key or a restore reader exists. It grants no independent state lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConversationCheckpoint {
    pub slot: usize,
    pub bank: u32,
    pub version: Version,
}

/// Borrowed metadata for a save posted by the caller on its existing Step.
/// There is no new allocator, polling path, Snapshot store or device owner.
#[must_use = "Retain the frame and its mappings through the exact save Step's drainage"]
pub struct ConversationSave<'a> {
    frame: ConversationFrame<'a>,
    checkpoint: ConversationCheckpoint,
    serial: u64,
}
#[must_use = "Retain the checkpoint, frame, bank and mappings through restore drainage"]
pub struct ConversationRestore<'a> {
    frame: ConversationFrame<'a>,
    checkpoint: ConversationCheckpoint,
    serial: u64,
}

pub(super) fn consumed(version: Version, sequence: &[u32]) -> Result<&[u32]> {
    let position = usize::try_from(version.position).map_err(|_| Error::Capacity)?;
    let tokens = sequence.get(..position).ok_or(Error::Invalid)?;
    consumed_parts(version, tokens, &[])?;
    Ok(tokens)
}
fn consumed_parts(version: Version, prefix: &[u32], inputs: &[u32]) -> Result<()> {
    version.checkpoint().map_err(|_| Error::Invalid)?;
    let count = prefix
        .len()
        .checked_add(inputs.len())
        .ok_or(Error::Capacity)?;
    let mut tail = prefix.iter().chain(inputs).rev().copied();
    let last = tail.next().ok_or(Error::Invalid)?;
    let previous = tail
        .next()
        .map(i32::try_from)
        .transpose()
        .map_err(|_| Error::Invalid)?
        .unwrap_or(-1);
    if count as u64 != version.position
        || version.history != [previous, i32::try_from(last).map_err(|_| Error::Invalid)?]
    {
        return Err(Error::Invalid);
    }
    Ok(())
}

impl<'a> ConversationFrame<'a> {
    /// Freeze the actual consumed-input Version and its immutable token key.
    /// The final sampled, unconsumed output stays outside that key.
    /// # Safety
    /// This frame was initialized from the unmodified layout for this Model.
    /// The owner exclusively reserves this unretained slot until drainage;
    /// all prior slot users have drained. `version` is the exact source bank's
    /// already fenced Version, not one derived from a request's frontier.
    /// The source state stays frozen until the caller's save copy completes.
    /// Retain the frame and mappings through every transfer/retained reader.
    #[cfg(test)]
    pub unsafe fn prepare_save(
        &self,
        slot: usize,
        bank: u32,
        version: Version,
        sequence: &[u32],
        serial: u64,
    ) -> Result<ConversationSave<'a>> {
        let tokens = consumed(version, sequence)?;
        self.prepare_save_parts(slot, bank, version, tokens, &[], serial)
    }
    /// # Safety
    /// As for prepare_save. Both spans are frozen actual consumed inputs and
    /// disjoint from the exclusively reserved snapshot key.
    pub(super) unsafe fn prepare_save_parts(
        &self,
        slot: usize,
        bank: u32,
        version: Version,
        prefix: &[u32],
        inputs: &[u32],
        serial: u64,
    ) -> Result<ConversationSave<'a>> {
        consumed_parts(version, prefix, inputs)?;
        // Validate before changing even the slot's metadata.
        self.stage_parts(slot, prefix, inputs)?;
        Ok(ConversationSave {
            frame: *self,
            checkpoint: ConversationCheckpoint {
                slot,
                bank,
                version,
            },
            serial,
        })
    }
    /// Prepare a retained save's running-state restore on the existing Step.
    /// # Safety
    /// The key names this exact frame's immutable retained slot, whose save
    /// completed. Its original bank assignment and positional K/V still hold
    /// this dependency prefix. Exclude bank writers/slot reuse and retain all
    /// backing and mappings until the restore and its metadata retire drain.
    pub unsafe fn prepare_restore(
        &self,
        checkpoint: ConversationCheckpoint,
        serial: u64,
    ) -> Result<ConversationRestore<'a>> {
        let tokens = self.tokens(checkpoint.slot)?;
        if consumed(checkpoint.version, tokens)?.len() != tokens.len() {
            return Err(Error::Stale);
        }
        Ok(ConversationRestore {
            frame: *self,
            checkpoint,
            serial,
        })
    }
}
impl<'a> ConversationSave<'a> {
    pub fn checkpoint(&self) -> ConversationCheckpoint {
        self.checkpoint
    }
    /// Use the same selected-bank/common CopyPlan as the ordinary frame port.
    /// # Safety
    /// The source bank is still frozen at the prepared Version, and this
    /// slot's earlier Region/Plan readers drained. Keep all mappings and the
    /// exclusive slot reservation through the caller's actual save Step.
    pub unsafe fn plan<'p>(
        &'p self,
        model: &Model<'_>,
        bank: &'p BankBinding<'p>,
        live: &'p [&'p Mapping],
    ) -> gpu::Result<CopyPlan<'p>> {
        if bank.selected() != self.checkpoint.bank {
            return Err(gpu::Error::Invalid);
        }
        self.frame
            .plan(model, self.checkpoint.slot, bank, live, Direction::Save)
    }
    /// Return a retention key only after this exact successful save Step.
    /// A failed/cancelled or nonpublishing drain leaves the old policy intact.
    /// An unrelated proof returns this pending record to its owner.
    /// # Safety
    /// This exact Step contained and drained the common CopyPlan's SAVE,
    /// including its real device/data fences. All producers, descriptors and
    /// token records stayed frozen as required by prepare_save/plan. A host
    /// completion or encoded plan alone does not satisfy this contract.
    pub unsafe fn retire(
        self,
        proof: &RetiredStep<'_>,
    ) -> core::result::Result<Option<CachedCheckpoint<'a, ConversationCheckpoint>>, (Error, Self)>
    {
        let serial = match proof {
            Ok(done) => done.id(),
            Err(drained) => drained.id(),
        };
        if serial != self.serial {
            return Err((Error::State, self));
        }
        if proof.is_err() {
            return Ok(None);
        }
        let tokens = match self.frame.tokens(self.checkpoint.slot) {
            Ok(tokens) => tokens,
            Err(error) => return Err((error, self)),
        };
        Ok(Some(CachedCheckpoint {
            tokens,
            snapshot: self.checkpoint,
        }))
    }
}

impl ConversationRestore<'_> {
    /// # Safety
    /// Keep the exact saved slot and this bank's positional prefix immutable;
    /// its earlier Region/Plan readers drained. Retain all mappings through
    /// the consuming Step, including cancellation. No Commit is done here.
    pub unsafe fn plan<'p>(
        &'p self,
        model: &Model<'_>,
        bank: &'p BankBinding<'p>,
        live: &'p [&'p Mapping],
    ) -> gpu::Result<CopyPlan<'p>> {
        if bank.selected() != self.checkpoint.bank {
            return Err(gpu::Error::Invalid);
        }
        self.frame
            .plan(model, self.checkpoint.slot, bank, live, Direction::Restore)
    }
    /// Copy the saved Version only after the exact successful restore Step.
    /// The canonical Memory operation advances the destination's owner epoch.
    /// # Safety
    /// This Step contained and drained this exact RESTORE, including actual
    /// data/MMU fences. `destination` is this bank's exclusive stable Version
    /// record; every producer/reader has drained. An aborted restore leaves
    /// the bank unavailable until its owner restores or resets it successfully;
    /// preserving the Version here does not repair partially written bytes.
    pub unsafe fn retire(
        self,
        proof: &RetiredStep<'_>,
        destination: *mut Version,
    ) -> core::result::Result<bool, (Error, Self)> {
        let serial = match proof {
            Ok(done) => done.id(),
            Err(drained) => drained.id(),
        };
        if serial != self.serial {
            return Err((Error::State, self));
        }
        if proof.is_err() {
            return Ok(false);
        }
        if state::copy_version(destination, &self.checkpoint.version) != 0 {
            return Err((Error::Invalid, self));
        }
        Ok(true)
    }
}
