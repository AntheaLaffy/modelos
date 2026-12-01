// SPDX-License-Identifier: MIT
//! Immutable command sources and declared relocation for dense bindings.
use super::{
    relocation, CoherentFlag, CopyOperands, CopySlot, RecordedProgram,
    Recording, RelocationSlot, Storage,
};
use super::RelocationSite;
use crate::{
    gpu::{Error, Result},
    memory::state::transfer::MappedRange,
    model::graph::TemplateKey,
};

impl RecordedProgram<'_> {
    fn restore(&self, storage: &mut Storage<'_>) -> relocation::SlotAddresses {
        storage.descriptor_bytes[..self.descriptors.len()].copy_from_slice(self.descriptors);
        storage.push_words[..self.push_words.len()].copy_from_slice(self.push_words);
        relocation::SlotAddresses::for_storage(storage)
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
            relocations, recorded.relocations, recorded.worker_sites, recorded.data_sites, copy_slots,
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
    /// The bind owner establishes whether the slot's Mapping identities changed.
    /// A refused preparation leaves the slot unpublished.
    pub(crate) fn prepare(
        &self,
        storage: &mut Storage<'_>,
        copies: &[CopyOperands],
        relocated: bool,
        workers: &[&CoherentFlag<'_>],
        readback: Option<(MappedRange<'_>, MappedRange<'_>)>,
    ) -> Result<Recording> {
        let readback = readback.map(|(_, target)| target.address());
        let relocations = self.original.relocations;
        let addresses = self.original.restore(storage);
        // The same-slot prefix contains only worker sites and patchable COPY sites.
        let recording = relocation::apply(
            &self.original,
            storage,
            addresses,
            copies,
            if relocated { relocations } else { &relocations[..self.patch_end] },
            workers,
            relocated,
            readback,
        )?;
        #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
        self.note_encoded_release(storage, recording);
        Ok(recording)
    }

    #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
    fn note_encoded_release(&self, storage: &Storage<'_>, recording: Recording) {
        let (tail, final_ce) = relocation::sites(self.original.relocations).fold(
            (0, None), |(tail, ce), site| match site {
                RelocationSite::Kernel(site) => (tail.max(site.qmd), ce),
                RelocationSite::Captured { qmd, .. } => (tail.max(qmd), ce),
                RelocationSite::Release { words, .. } if words + 8 == recording.words =>
                    (tail, Some(&storage.push_words[words..words + 8])),
                _ => (tail, ce),
            },
        );
        let qmd = storage.descriptor_bytes[tail..tail + 384].as_chunks::<4>().0;
        let word = |index: usize| u64::from(u32::from_le_bytes(qmd[index]));
        let (ce_release, ce_value) = final_ce.map_or((0, 0), |ce| {
            (u64::from(ce[3]) << 32 | u64::from(ce[4]), u64::from(ce[5]))
        });
        crate::log::defer_note(b"ROLE_PROGRAM_RELEASE_ENCODING push=", &[
            (b"", storage.push.address()), (b" signal=", storage.signal.address()),
            (b" tail_qmd=", storage.descriptors.address() + tail as u64),
            (b" qmd_release=", (word(16) & 0x1ffffff) << 32 | word(15)),
            (b" qmd_value=", word(17)), (b" ce_release=", ce_release), (b" ce_value=", ce_value),
        ]);
    }
}
