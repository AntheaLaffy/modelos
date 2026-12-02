// SPDX-License-Identifier: MIT
//! Immutable command sources and declared relocation for dense bindings.
use super::{
    relocation, CoherentFlag, CopyOperands, CopySlot, RecordedProgram,
    Recording, RelocationSlot, Storage,
};
use crate::{
    gpu::{Error, Result},
    memory::state::transfer::MappedRange,
    model::graph::TemplateKey,
};

impl RecordedProgram<'_> {
    fn restore(&self, storage: &mut Storage<'_>) {
        storage.descriptor_bytes[..self.descriptors.len()].copy_from_slice(self.descriptors);
        storage.push_words[..self.push_words.len()].copy_from_slice(self.push_words);
    }
}

/// The owner's separate CPU destinations for a retained Program.
pub struct TemplateStorage<'a> {
    pub descriptors: &'a mut [u8],
    pub push_words: &'a mut [u32],
    pub relocations: &'a mut [RelocationSlot],
}

/// A shape's finished command bytes retained in independent CPU storage.
/// A manifest records the embedded addresses that may move to another slot.
/// The Step owner excludes live readers and retains the Mapping and producer leases.
pub struct ProgramTemplate<'a> {
    key: TemplateKey,
    original: RecordedProgram<'a>,
    patch_end: usize,
}

impl<'a> ProgramTemplate<'a> {
    /// Retain sealed commands and their declared patch sites.
    /// Ordinary and worker COPY slots share the operand order given by copy_slots.
    pub fn retain(
        key: TemplateKey,
        recorded: &RecordedProgram<'_>,
        copy_slots: &[CopySlot],
        storage: TemplateStorage<'a>,
    ) -> core::result::Result<Self, (Error, TemplateStorage<'a>)> {
        let descriptors = &mut storage.descriptors[..recorded.descriptors.len()];
        descriptors.copy_from_slice(recorded.descriptors);
        let push_words = &mut storage.push_words[..recorded.push_words.len()];
        push_words.copy_from_slice(recorded.push_words);
        let relocations = &mut storage.relocations[..recorded.relocations.len()];
        let patch_end = relocation::retain_sites(
            relocations, recorded.relocations, recorded.worker_sites, copy_slots,
        );
        let original = RecordedProgram {
            descriptors, push_words, relocations,
            ..*recorded
        };
        Ok(Self {
            key,
            original,
            patch_end,
        })
    }

    pub fn key(&self) -> TemplateKey {
        self.key
    }

    /// Restore the recording and bind its declared COPY and readback ports.
    /// The slot counts as relocated when its addresses differ from the recorded ones.
    /// `current` says the slot, in CPU memory and on the device, already holds
    /// this recording as an earlier accepted Step left it: only the per-Step
    /// sites are written again and only their descriptor bytes are uploaded.
    pub(crate) fn prepare(
        &self,
        storage: &mut Storage<'_>,
        copies: &[CopyOperands],
        current: bool,
        workers: &[&CoherentFlag<'_>],
        readback: Option<(MappedRange<'_>, MappedRange<'_>)>,
    ) -> Result<Recording> {
        let readback = readback.map(|(_, target)| target.address());
        let relocations = self.original.relocations;
        if !current {
            self.original.restore(storage);
        }
        let addresses = relocation::SlotAddresses::for_storage(storage);
        let relocated = addresses != self.original.addresses;
        // The same-slot prefix contains only worker sites and patchable COPY sites.
        relocation::apply(
            &self.original,
            storage,
            addresses,
            copies,
            if relocated && !current { relocations } else { &relocations[..self.patch_end] },
            workers,
            relocated,
            current,
            readback,
        )
    }
}
