// SPDX-License-Identifier: MIT
//! Device Program staging borrowed from charged retained Mapping owners.
//! No model facts, allocator, upload or submission loop.
use super::{CoherentFlag, RelocationSlot, Sequence};
use crate::gpu::{entry::DriverWindows, launch::LocalStorage, Result};
use crate::memory::state::transfer::MappedRange;
use core::cell::UnsafeCell;
/// All are slices of charged private storage supplied by the existing owner.
/// CPU aliases are unpublished while compiling. Stage/commands/signal cannot
/// alias even via a second VA of the same Object.
pub struct Storage<'a> {
    /// Optional same-owner coherent timestamp reports, outside commands/signal.
    pub timing: Option<super::Timing<'a>>,
    pub descriptors: MappedRange<'a>,
    /// CPU-written source when descriptors name a separate device destination.
    /// The same Program copies the used bytes before its first compute root.
    pub descriptor_source: Option<MappedRange<'a>>,
    pub descriptor_bytes: &'a mut [u8],
    pub push: MappedRange<'a>,
    pub push_words: &'a mut [u32],
    pub signal: MappedRange<'a>,
    pub signal_cpu: &'a UnsafeCell<u32>,
    pub value: u32,
    pub windows: DriverWindows,
    pub local: LocalStorage,
    /// Only when activating a quiescent inherited context. Other Steps retain
    /// that context's existing windows/local pool instead of rewriting it.
    pub initialize_context: bool,
}
impl<'a> Storage<'a> {
    /// Mappings retained by the owner, including the descriptor upload source.
    pub fn ranges(&self) -> impl Iterator<Item = MappedRange<'a>> + Clone {
        [self.descriptors, self.push, self.signal]
            .into_iter()
            .chain(self.timing.map(|timing| timing.range()))
            .chain(self.descriptor_source)
    }

    /// Borrow an unrelocated recording in this exact fixed-address slot.
    /// Its immutable template must bind back into these same command ranges.
    pub fn recorded(&self, recording: super::Recording) -> super::RecordedProgram<'_> {
        super::RecordedProgram {
            layout: super::sequence::RecordedLayout { windows: self.windows, local: self.local },
            addresses: super::relocation::SlotAddresses::for_storage(self),
            recording,
            descriptors: &self.descriptor_bytes[..recording.bytes],
            push_words: &self.push_words[..recording.words],
            relocations: &[],
            worker_sites: 0,
        }
    }

    /// Begin recording into owner-provided, unpublished Program storage.
    /// Declare worker flags before encoding the descriptor-upload prefix.
    pub fn record<'s>(
        &'s mut self,
        relocations: Option<&'s mut [RelocationSlot]>,
        workers: &'s [&'s CoherentFlag<'s>],
    ) -> Result<Sequence<'s>> {
        let mut sequence = Sequence::new(
            self.descriptor_bytes,
            self.descriptors.address(),
            self.push_words,
            &self.windows,
            &self.local,
            self.signal.address(),
            self.value,
            self.initialize_context,
        )?;
        if let Some(relocations) = relocations {
            sequence = sequence.with_relocations(relocations, workers)?;
        }
        if let Some(source) = self.descriptor_source {
            sequence.upload_descriptors(source.address())?;
        }
        if let Some(timing) = self.timing {
            sequence.time_interval(timing.range().address())?;
        }
        Ok(sequence)
    }

}
