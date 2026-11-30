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

    /// Restore the CPU recording into a charged slot and update its COPY port.
    /// The bind owner establishes whether the slot's Mapping identities changed.
    /// A refused preparation leaves the slot unpublished.
    pub(crate) fn prepare(
        &self,
        storage: &mut Storage<'_>,
        copies: &[CopyOperands],
        relocated: bool,
    ) -> Result<Recording> {
        if copies.len() != usize::from(self.copy_slot.is_some()) {
            return Err(Error::Invalid);
        }
        self.original.restore(storage, relocated)?;
        // COPY patching validates the original release before relocation rewrites it.
        for (slot, operands) in self.copy_slot.iter().zip(copies) {
            slot.patch(*operands, storage.push_words)?;
        }
        if relocated {
            relocation::apply(self.relocations, &self.original, storage)
        } else {
            Ok(self.original.recording())
        }
    }
}
