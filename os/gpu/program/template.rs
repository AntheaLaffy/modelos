// SPDX-License-Identifier: MIT
//! Immutable command sources for replay in the original binding layout.
use super::{CopyOperands, CopySlot, RecordedProgram, Recording, Storage};
use crate::{
    gpu::{Error, Result},
    model::graph::TemplateKey,
};

/// A shape's finished command bytes retained in independent CPU storage.
/// Addresses embedded in this first template form still require the original
/// binding. The Step owner validates identities, excludes live readers and
/// holds all Mapping and producer leases when it publishes a preparation.
pub struct ProgramTemplate<'a> {
    key: TemplateKey,
    original: RecordedProgram<'a>,
    copy_slots: &'a [CopySlot],
}

impl<'a> ProgramTemplate<'a> {
    /// Keep the exact completed command spans in caller-charged storage.
    /// The recorder's temporary storage can be reused after this call.
    pub fn retain(
        key: TemplateKey,
        recorded: &RecordedProgram<'_>,
        descriptors: &'a mut [u8],
        push_words: &'a mut [u32],
        copy_slots: &'a [CopySlot],
    ) -> Result<Self> {
        for (i, slot) in copy_slots.iter().enumerate() {
            if copy_slots[..i]
                .iter()
                .any(|prior| prior.position() == slot.position())
            {
                return Err(Error::Invalid);
            }
            slot.check_recorded(recorded.push_words())?;
        }
        Ok(Self {
            key,
            original: recorded.retain(descriptors, push_words)?,
            copy_slots,
        })
    }

    pub fn key(&self) -> TemplateKey {
        self.key
    }

    pub fn recording(&self) -> Recording {
        self.original.recording()
    }

    /// Restore a private destination from the CPU source, then update the
    /// declared copy operands. An error leaves the destination unpublished.
    /// A retry always starts from the same retained source. Actual Mapping
    /// identities and internal/external Step dependencies stay with the
    /// owner, even when all the encoded addresses compare equal here.
    pub fn prepare_fixed(
        &self,
        storage: &mut Storage<'_>,
        copies: &[CopyOperands],
    ) -> Result<Recording> {
        if copies.len() != self.copy_slots.len() {
            return Err(Error::Invalid);
        }
        self.original.restore(storage)?;
        for (slot, operands) in self.copy_slots.iter().zip(copies) {
            slot.patch(*operands, storage.push_words)?;
        }
        Ok(self.recording())
    }
}
