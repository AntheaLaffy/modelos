// SPDX-License-Identifier: MIT
//! Immutable command sources and declared relocation for dense bindings.
use super::{
    relocation::{self, RelocationSite, SlotAddresses}, CoherentFlag, CopyOperands, CopySlot,
    Recording, RelocationSlot, Storage,
};
use crate::{
    gpu::{dma, Result},
    memory::state::transfer::MappedRange,
};

/// The owner's separate CPU destinations for a retained Program.
pub struct TemplateStorage<'a> {
    pub descriptors: &'a mut [u8],
    pub push_words: &'a mut [u32],
    pub relocations: &'a mut [RelocationSlot],
}

/// A sealed Program's borrowed command bytes and relocation manifest.
/// `retain` copies them into independent CPU storage. The Step owner excludes
/// live readers and retains the Mapping and producer leases.
pub struct ProgramTemplate<'a> {
    pub(super) addresses: SlotAddresses,
    pub recording: Recording,
    pub descriptors: &'a [u8],
    pub push_words: &'a [u32],
    pub relocations: &'a [RelocationSlot],
    pub(super) patch_end: usize,
}

impl<'a> ProgramTemplate<'a> {
    /// Retain sealed commands and their declared patch sites.
    /// Ordinary and worker COPY slots share the operand order given by copy_slots.
    pub fn retain(
        recorded: &ProgramTemplate<'_>,
        copy_slots: &[CopySlot],
        storage: TemplateStorage<'a>,
    ) -> Self {
        let descriptors = &mut storage.descriptors[..recorded.descriptors.len()];
        descriptors.copy_from_slice(recorded.descriptors);
        let push_words = &mut storage.push_words[..recorded.push_words.len()];
        push_words.copy_from_slice(recorded.push_words);
        let relocations = &mut storage.relocations[..recorded.relocations.len()];
        relocations.copy_from_slice(recorded.relocations);
        for (index, declared) in copy_slots.iter().enumerate() {
            let site = relocations.iter_mut().find(|entry|
                matches!(entry.0, Some(RelocationSite::Copy { slot, .. }) if slot == *declared))
                .expect("declared COPY slot");
            let Some(RelocationSite::Copy { patch, .. }) = &mut site.0 else { unreachable!() };
            *patch = Some(index);
        }
        // Dynamic sites precede static relocation; the upload follows every descriptor patch.
        let mut patch_end = 0;
        for index in 0..relocations.len() {
            if matches!(relocations[index].0.unwrap(),
                RelocationSite::WorkerPublish { .. } | RelocationSite::WorkerAcquire { .. }
                | RelocationSite::Copy { worker: Some(_), .. }
                | RelocationSite::Copy { arguments: Some(_), .. }
                | RelocationSite::Copy { patch: Some(_), .. })
                || matches!(relocations[index].0, Some(RelocationSite::Argument { port, .. }) if port != 0) {
                relocations.swap(patch_end, index);
                patch_end += 1;
            }
        }
        if let Some(upload) = relocations.iter().position(|entry|
            matches!(entry.0, Some(RelocationSite::DescriptorUpload(_)))) {
            relocations.swap(patch_end, upload);
            patch_end += 1;
        }
        Self { descriptors, push_words, relocations, patch_end, ..*recorded }
    }

    /// Bind the retained recording's declared COPY and argument ports.
    /// Fenced ranges upload only changed arguments. Materialized CPU ranges
    /// keep their slot relocation even when the preceding Step did not complete.
    pub(crate) fn prepare(
        &self,
        storage: &mut Storage<'_>,
        (copies, arguments): (&[CopyOperands], &impl Fn(usize) -> u64),
        uploaded: bool,
        materialized: bool,
        workers: &[CoherentFlag<'_>],
        readback: Option<MappedRange<'_>>,
    ) -> Result<Recording> {
        let readback = readback.map(|target| target.address());
        let new = SlotAddresses {
            descriptors: storage.descriptors.address(),
            descriptor_source: storage.descriptor_source.map(|range| range.address()),
            signal: storage.signal.address(),
            reports: storage.timing.map(|timing| timing.range().address()),
        };
        if !materialized {
            storage.descriptor_bytes[..self.descriptors.len()].copy_from_slice(self.descriptors);
            storage.push_words[..self.push_words.len()].copy_from_slice(self.push_words);
        }
        let mut recording = self.recording;
        let (mut first, mut end) = (usize::MAX, 0);
        for site in relocation::sites(&self.relocations[..if materialized { self.patch_end } else { self.relocations.len() }]) {
            match site {
                RelocationSite::WorkerPublish { qmd, port } => {
                    let flag = &workers[port];
                    let words = storage.descriptor_bytes[qmd..qmd + 384].as_chunks_mut::<4>().0;
                    let release = dma::secondary_release_words(flag.range().address(), flag.value());
                    words[24..28].copy_from_slice(&release);
                    first = first.min(qmd + 96);
                    end = end.max(qmd + 112);
                }
                RelocationSite::Copy { slot, worker, patch, arguments: ports } => {
                    let mut operands = patch.map_or(slot.operands, |port| copies[port]);
                    if let Some([source, destination]) = ports {
                        operands.source = arguments(source as usize - 1) + u64::from(operands.source as u32);
                        operands.destination = arguments(destination as usize - 1) + u64::from(operands.destination as u32);
                    }
                    slot.bind(new.signal, worker.map(|port| &workers[port])).write(operands, storage.push_words);
                }
                RelocationSite::Argument { parameter, port, offset, scale } => {
                    let address = if port == 0 { readback.unwrap() } else { arguments(port as usize - 1) } * scale + offset;
                    let bytes = &mut storage.descriptor_bytes[parameter..parameter + 8];
                    if materialized && new.descriptor_source.is_some() && bytes == address.to_le_bytes() { continue; }
                    bytes.copy_from_slice(&address.to_le_bytes());
                    first = first.min(parameter);
                    end = end.max(parameter + 8);
                }
                RelocationSite::Kernel(site) => relocation::kernel(site, new, storage.descriptor_bytes),
                RelocationSite::Captured { qmd, next } => {
                    relocation::patch_qmd(storage.descriptor_bytes, qmd, new, None, next);
                }
                RelocationSite::DescriptorUpload(slot) => {
                    let mut copy = new.descriptor_upload(self.recording.bytes);
                    if uploaded {
                        // A successful Step fenced this retained descriptor range.
                        if first >= end {
                            recording.start = CopySlot::WORDS;
                            recording.copies -= 1;
                            continue;
                        }
                        copy.source += first as u64;
                        copy.destination += first as u64;
                        copy.bytes = (end - first) as u32;
                    }
                    slot.bind(new.signal, None).write(copy, storage.push_words);
                }
                command => command.push_command(
                    new, (&storage.windows, &storage.local), workers, |at, words| {
                        storage.push_words[at..at + words.len()].copy_from_slice(words);
                    },
                )?,
            }
        }
        if recording.roots != 0 {
            recording.first_root = new.descriptor((recording.first_root - self.addresses.descriptors) as usize);
        }
        Ok(recording)
    }
}
