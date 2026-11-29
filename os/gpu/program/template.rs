// SPDX-License-Identifier: MIT
//! Immutable command sources and declared relocation for dense bindings.
use super::{
    relocation, ArgumentSlot, CopyOperands, CopySlot, RecordedProgram, RecordedRelocations,
    Recording, RelocationSlot, Storage,
};
use crate::{
    gpu::{Error, Result},
    model::graph::TemplateKey,
};

enum CopySlots<'a> {
    Borrowed(&'a [CopySlot]),
    Inline(Option<CopySlot>),
}

impl CopySlots<'_> {
    fn as_slice(&self) -> &[CopySlot] {
        match self {
            Self::Borrowed(slots) => slots,
            Self::Inline(slot) => slot.as_slice(),
        }
    }
}

/// The owner's separate CPU destinations for a retained Program.
pub struct TemplateStorage<'a> {
    pub descriptors: &'a mut [u8],
    pub push_words: &'a mut [u32],
    pub relocations: &'a mut [RelocationSlot],
}

/// A shape's finished command bytes retained in independent CPU storage.
/// Embedded addresses require either the original binding or a relocation
/// manifest. The Step owner validates identities, excludes live readers and
/// holds all Mapping and producer leases when it publishes a preparation.
pub struct ProgramTemplate<'a> {
    key: TemplateKey,
    original: RecordedProgram<'a>,
    copy_slots: CopySlots<'a>,
    arguments: &'a [ArgumentSlot],
    relocations: Option<&'a [RelocationSlot]>,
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
        Self::retain_slots(
            key,
            recorded,
            descriptors,
            push_words,
            CopySlots::Borrowed(copy_slots),
        )
    }

    /// Retain an optional copy port by value. The template can move with
    /// its owning binding without borrowing a copy port from that binding.
    pub fn retain_with_copy_slot(
        key: TemplateKey,
        recorded: &RecordedProgram<'_>,
        descriptors: &'a mut [u8],
        push_words: &'a mut [u32],
        copy_slot: Option<CopySlot>,
    ) -> Result<Self> {
        Self::retain_slots(
            key,
            recorded,
            descriptors,
            push_words,
            CopySlots::Inline(copy_slot),
        )
    }

    fn retain_slots(
        key: TemplateKey,
        recorded: &RecordedProgram<'_>,
        descriptors: &'a mut [u8],
        push_words: &'a mut [u32],
        copy_slots: CopySlots<'a>,
    ) -> Result<Self> {
        check_copy_slots(copy_slots.as_slice(), recorded)?;
        Ok(Self {
            key,
            original: recorded.retain(descriptors, push_words)?,
            copy_slots,
            arguments: &[],
            relocations: None,
        })
    }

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
            check_copy_slots(copy_slot.as_slice(), recorded)?;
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
            copy_slots: CopySlots::Inline(copy_slot),
            arguments: &[],
            relocations: Some(manifest.copy_into(storage.relocations)),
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

    /// Retain the original encoder's relocation points alongside its bytes.
    /// The trace must describe this exact completed command image.
    pub fn with_relocations(
        mut self,
        recorded: RecordedRelocations<'_>,
        retained: &'a mut [RelocationSlot],
    ) -> Result<Self> {
        self.relocations = Some(recorded.retain(&self.original, retained)?);
        Ok(self)
    }

    pub fn is_relocatable(&self) -> bool {
        self.relocations.is_some()
    }

    pub fn key(&self) -> TemplateKey {
        self.key
    }

    /// Original copy data in declaration order. The binder uses it to match
    /// live values to each port's retained owners before writing a slot.
    pub fn recorded_copies(&self) -> impl ExactSizeIterator<Item = Result<CopyOperands>> + '_ {
        self.copy_slots
            .as_slice()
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
        self.check_patch_count(copies, arguments)?;
        self.original.restore(storage)?;
        self.patch(storage, copies, arguments)
    }

    /// Prepare the same command topology in a different charged slot.
    /// The owner verifies the same Image, code, context and non-slot Mapping
    /// lifetimes. Slot-related operands inside CB0 or a CopySlot must be
    /// supplied through their declared data ports. Errors leave the slot
    /// unpublished and retry always starts from the retained CPU source.
    pub fn prepare_relocated(
        &self,
        storage: &mut Storage<'_>,
        copies: &[CopyOperands],
        arguments: &[&[u8]],
    ) -> Result<Recording> {
        let relocations = self.relocations.ok_or(Error::Unsupported)?;
        self.check_patch_count(copies, arguments)?;
        self.original.restore_relocated(storage)?;
        // Match data ports to their original command before replacing its
        // CB0 and release addresses with those of the new slot.
        self.patch(storage, copies, arguments)?;
        relocation::apply(relocations, &self.original, storage)
    }

    /// Reuse a populated CPU slot whose original Program uploads descriptors
    /// to its distinct GPU destination. Only declared data fields are written.
    ///
    /// # Safety
    /// Storage is the same slot populated by this template, with unchanged
    /// command bytes except its declared patches and with all earlier users
    /// actually drained. The CPU descriptor source has no device writer.
    /// The caller verifies the unchanged Space, Context, Channel and
    /// Mapping owners and retains all current operands through drainage.
    pub unsafe fn refresh_fixed_slot(
        &self,
        storage: &mut Storage<'_>,
        copies: &[CopyOperands],
        arguments: &[&[u8]],
    ) -> Result<Recording> {
        self.check_patch_count(copies, arguments)?;
        if storage.descriptor_source.is_none() || storage.initialize_context {
            return Err(Error::Invalid);
        }
        self.original.check_storage(storage)?;
        self.patch(storage, copies, arguments)
    }

    /// Reuse an already materialized second slot without rebuilding its
    /// command addresses or restoring its CPU descriptor image.
    ///
    /// # Safety
    /// As for refresh_fixed_slot, but the slot was materialized by this
    /// template at its current relocation binding. Keep the actual
    /// Mapping, operands and exclusive drained CPU storage alive.
    pub unsafe fn refresh_relocated_slot(
        &self,
        storage: &mut Storage<'_>,
        copies: &[CopyOperands],
        arguments: &[&[u8]],
    ) -> Result<Recording> {
        if self.relocations.is_none() {
            return Err(Error::Unsupported);
        }
        self.check_patch_count(copies, arguments)?;
        if storage.descriptor_source.is_none() {
            return Err(Error::Invalid);
        }
        self.original.check_relocation_storage(storage)?;
        let target = relocation::SlotAddresses::for_storage(storage);
        for (slot, operands) in self.copy_slots.as_slice().iter().zip(copies) {
            slot.on_signal(target.signal)?
                .patch(*operands, storage.push_words)?;
        }
        for (slot, bytes) in self.arguments.iter().zip(arguments) {
            slot.at_base(target.descriptors)?
                .patch(bytes, storage.descriptor_bytes)?;
        }
        relocation::recording_for(&self.original, target)
    }

    fn check_patch_count(&self, copies: &[CopyOperands], arguments: &[&[u8]]) -> Result<()> {
        if copies.len() != self.copy_slots.as_slice().len()
            || arguments.len() != self.arguments.len()
        {
            return Err(Error::Invalid);
        }
        Ok(())
    }

    fn patch(
        &self,
        storage: &mut Storage<'_>,
        copies: &[CopyOperands],
        arguments: &[&[u8]],
    ) -> Result<Recording> {
        for (slot, operands) in self.copy_slots.as_slice().iter().zip(copies) {
            slot.patch(*operands, storage.push_words)?;
        }
        for (slot, bytes) in self.arguments.iter().zip(arguments) {
            slot.patch(bytes, storage.descriptor_bytes)?;
        }
        Ok(self.recording())
    }
}

fn check_copy_slots(slots: &[CopySlot], recorded: &RecordedProgram<'_>) -> Result<()> {
    for (index, slot) in slots.iter().enumerate() {
        if slots[..index]
            .iter()
            .any(|prior| prior.position() == slot.position())
        {
            return Err(Error::Invalid);
        }
        slot.recorded_operands(recorded.push_words())?;
    }
    Ok(())
}
