// SPDX-License-Identifier: MIT
//! Immutable command sources and declared relocation for dense bindings.
use super::{
    relocation, CoherentFlag, CopyOperands, CopySlot, RecordedProgram,
    Recording, RelocationSlot, Storage,
};
use crate::{
    gpu::Result,
    memory::state::transfer::MappedRange,
};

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
    original: RecordedProgram<'a>,
    patch_end: usize,
}

impl<'a> ProgramTemplate<'a> {
    /// Copy this immutable source into one leased slot without resolving its ports.
    pub fn stage(&self, storage: &mut Storage<'_>) {
        storage.descriptor_bytes[..self.original.descriptors.len()].copy_from_slice(self.original.descriptors);
        storage.push_words[..self.original.push_words.len()].copy_from_slice(self.original.push_words);
    }

    /// Retain sealed commands and their declared patch sites.
    /// Ordinary and worker COPY slots share the operand order given by copy_slots.
    pub fn retain(
        recorded: &RecordedProgram<'_>,
        copy_slots: &[CopySlot],
        storage: TemplateStorage<'a>,
    ) -> Self {
        let descriptors = &mut storage.descriptors[..recorded.descriptors.len()];
        descriptors.copy_from_slice(recorded.descriptors);
        let push_words = &mut storage.push_words[..recorded.push_words.len()];
        push_words.copy_from_slice(recorded.push_words);
        let relocations = &mut storage.relocations[..recorded.relocations.len()];
        let patch_end = relocation::retain_sites(
            relocations, recorded.relocations, recorded.worker_sites, copy_slots,
        );
        Self {
            original: RecordedProgram {
                descriptors, push_words, relocations,
                ..*recorded
            },
            patch_end,
        }
    }

    /// Bind the prepared recording's declared COPY and argument ports.
    /// The slot counts as relocated when its addresses differ from the recorded ones.
    /// Fenced ranges need only dynamic uploads; materialized CPU ranges keep
    /// their slot relocation even when the preceding Step did not complete.
    pub(crate) fn prepare(
        &self,
        storage: &mut Storage<'_>,
        patches: (&[CopyOperands], &impl Fn(usize) -> u64),
        uploaded: bool,
        materialized: bool,
        prepared: bool,
        workers: &[&CoherentFlag<'_>],
        readback: Option<MappedRange<'_>>,
    ) -> Result<Recording> {
        let readback = readback.map(|target| target.address());
        if !prepared {
            self.stage(storage);
        }
        let addresses = relocation::SlotAddresses::for_storage(storage);
        if !materialized {
            relocation::apply(
                &self.original, storage, addresses, (&[], &|port| [][port]),
                &self.original.relocations[self.patch_end..], &[],
                addresses != self.original.addresses, false, readback,
            )?;
        }
        let relocated = addresses != self.original.addresses;
        // The same-slot prefix contains only worker sites and patchable COPY sites.
        relocation::apply(
            &self.original,
            storage,
            addresses,
            patches,
            &self.original.relocations[..self.patch_end],
            workers,
            relocated,
            uploaded,
            readback,
        )
    }
}
