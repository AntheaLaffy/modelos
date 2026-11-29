// SPDX-License-Identifier: MIT
//! Immutable command sources for replay in the original binding layout.
use super::{ArgumentSlot, CopyOperands, CopySlot, RecordedProgram, Recording, Storage};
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
    arguments: &'a [ArgumentSlot],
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
            slot.recorded_operands(recorded.push_words())?;
        }
        Ok(Self {
            key,
            original: recorded.retain(descriptors, push_words)?,
            copy_slots,
            arguments: &[],
        })
    }

    /// Declare CB0 fields against the retained source before any use.
    /// Two declarations cannot assign different writes to the same bytes.
    pub fn with_arguments(mut self, slots: &'a [ArgumentSlot]) -> Result<Self> {
        for (index, slot) in slots.iter().enumerate() {
            let range = slot.check(self.original.descriptors())?;
            for prior in &slots[..index] {
                let other = prior.check(self.original.descriptors())?;
                if range.start < other.end && other.start < range.end {
                    return Err(Error::Invalid);
                }
            }
        }
        self.arguments = slots;
        Ok(self)
    }

    pub fn key(&self) -> TemplateKey {
        self.key
    }

    /// Original copy data in declaration order. The binder uses it to match
    /// live values to each port's retained owners before writing a slot.
    pub fn recorded_copies(&self) -> impl ExactSizeIterator<Item = Result<CopyOperands>> + '_ {
        self.copy_slots
            .iter()
            .map(|slot| slot.recorded_operands(self.original.push_words()))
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
        self.prepare_fixed_with_arguments(storage, copies, &[])
    }

    /// Like prepare_fixed, with one argument value per declared CB0 field.
    pub fn prepare_fixed_with_arguments(
        &self,
        storage: &mut Storage<'_>,
        copies: &[CopyOperands],
        arguments: &[&[u8]],
    ) -> Result<Recording> {
        if copies.len() != self.copy_slots.len() || arguments.len() != self.arguments.len() {
            return Err(Error::Invalid);
        }
        self.original.restore(storage)?;
        for (slot, operands) in self.copy_slots.iter().zip(copies) {
            slot.patch(*operands, storage.push_words)?;
        }
        for (slot, bytes) in self.arguments.iter().zip(arguments) {
            slot.patch(bytes, storage.descriptor_bytes)?;
        }
        Ok(self.recording())
    }
}
