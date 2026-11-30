// SPDX-License-Identifier: MIT
//! Immutable command sources and declared relocation for dense bindings.
use super::{
    relocation, CopyOperands, CopySlot, RecordedProgram, RecordedRelocations,
    Recording, RelocationSlot, Storage,
};
use crate::{
    gpu::{Error, Result},
    model::graph::TemplateKey,
};

/// The owner's separate CPU destinations for a retained Program.
pub struct TemplateStorage<'a> {
    pub descriptors: &'a mut [u8],
    pub push_words: &'a mut [u32],
    pub relocations: &'a mut [RelocationSlot],
}

/// A shape's finished command bytes retained in independent CPU storage.
/// A manifest records the embedded addresses that may move to another slot.
/// The Step owner validates identities, excludes live readers and
/// holds all Mapping and producer leases when it publishes a preparation.
pub struct ProgramTemplate<'a> {
    key: TemplateKey,
    original: RecordedProgram<'a>,
    copy_slot: Option<CopySlot>,
    relocations: &'a [RelocationSlot],
}

impl<'a> ProgramTemplate<'a> {
    /// Retain the recording, optional COPY port and its relocation manifest
    /// together. On refusal all three exclusive slices return unwritten.
    pub fn retain_relocatable(
        key: TemplateKey,
        recorded: &RecordedProgram<'_>,
        manifest: &RecordedRelocations<'_>,
        copy_slot: Option<CopySlot>,
        storage: TemplateStorage<'a>,
    ) -> core::result::Result<Self, (Error, TemplateStorage<'a>)> {
        let validated = (|| {
            if let Some(slot) = copy_slot {
                slot.recorded_operands(recorded.push_words())?;
            }
            recorded
                .check_retained_capacity(storage.descriptors.len(), storage.push_words.len())?;
            manifest.check_retained_source(recorded, storage.relocations.len())
        })();
        if let Err(error) = validated {
            return Err((error, storage));
        }
        Ok(Self {
            key,
            original: recorded.copy_into(storage.descriptors, storage.push_words),
            copy_slot,
            relocations: manifest.copy_into(storage.relocations),
        })
    }

    pub fn key(&self) -> TemplateKey {
        self.key
    }

    /// Original copy data in declaration order. The binder uses it to match
    /// live values to each port's retained owners before writing a slot.
    pub(crate) fn recorded_copies(&self) -> impl ExactSizeIterator<Item = Result<CopyOperands>> + '_ {
        self.copy_slot
            .iter()
            .map(|slot| slot.recorded_operands(self.original.push_words()))
    }

    /// Restore a private destination from the CPU source, then update the
    /// declared copy operands. An error leaves the destination unpublished.
    /// A retry always starts from the same retained source. Actual Mapping
    /// identities and internal/external Step dependencies stay with the
    /// owner, even when all the encoded addresses compare equal here.
    pub(crate) fn prepare_original(
        &self,
        storage: &mut Storage<'_>,
        copies: &[CopyOperands],
    ) -> Result<Recording> {
        self.check_copy_count(copies)?;
        self.original.restore(storage)?;
        self.patch_copies(storage, copies)?;
        Ok(self.original.recording())
    }

    /// Prepare the same command topology in a different charged slot.
    /// The owner verifies the same Image, code, context and non-slot Mapping
    /// lifetimes and supplies slot-relative COPY operands. Errors leave the
    /// slot unpublished and retry always starts from the retained CPU source.
    pub(crate) fn prepare_relocated(
        &self,
        storage: &mut Storage<'_>,
        copies: &[CopyOperands],
    ) -> Result<Recording> {
        self.check_copy_count(copies)?;
        self.original.restore_relocated(storage)?;
        // Match data ports to their original command before replacing its
        // CB0 and release addresses with those of the new slot.
        self.patch_copies(storage, copies)?;
        relocation::apply(self.relocations, &self.original, storage)
    }

    fn check_copy_count(&self, copies: &[CopyOperands]) -> Result<()> {
        if copies.len() != usize::from(self.copy_slot.is_some()) {
            return Err(Error::Invalid);
        }
        Ok(())
    }

    fn patch_copies(&self, storage: &mut Storage<'_>, copies: &[CopyOperands]) -> Result<()> {
        for (slot, operands) in self.copy_slot.iter().zip(copies) {
            slot.patch(*operands, storage.push_words)?;
        }
        Ok(())
    }
}
