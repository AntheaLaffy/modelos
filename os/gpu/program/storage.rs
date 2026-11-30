// SPDX-License-Identifier: MIT
//! Device Program staging borrowed from charged retained Mapping owners.
//! No model facts, allocator, upload or submission loop.
use super::{layout::CONTEXT_ROOT_WORDS, CoherentFlag, RelocationSlot, Sequence};
use crate::gpu::{entry::DriverWindows, launch::{LocalStorage, ROOT_WORDS}, Error, Result};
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
        self.command_ranges().chain(self.descriptor_source)
    }

    pub(super) fn command_ranges(&self) -> impl Iterator<Item = MappedRange<'a>> + Clone {
        [self.descriptors, self.push, self.signal]
            .into_iter()
            .chain(self.timing.map(|timing| timing.range()))
    }

    /// Begin recording into validated, unpublished Program storage.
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
        } else if !workers.is_empty() {
            return Err(Error::Invalid);
        }
        if let Some(source) = self.descriptor_source {
            sequence.upload_descriptors(source.address())?;
        }
        Ok(sequence)
    }

    pub fn validate(&self) -> Result<()> {
        let descriptor_bytes = self.descriptor_bytes.len() as u64;
        if descriptor_bytes > self.descriptors.bytes()
            || self.descriptors.address() & 255 != 0
            || self.descriptors.address() + self.descriptors.bytes() > 1 << 40
            || self.push_words.len() as u64 * 4 > self.push.bytes()
            || self.push.address() & 3 != 0
            || self.push.address() + self.push.bytes() > 1 << 40
            || self.signal.bytes() != 4
            || self.signal.address() & 3 != 0
            || self.value == 0
        {
            return Err(Error::Invalid);
        }
        let mut ranges = self.command_ranges();
        while let Some(range) = ranges.next() {
            if ranges.clone().any(|other| range.overlaps(other)) {
                return Err(Error::Invalid);
            }
        }
        let base_words = if self.initialize_context { CONTEXT_ROOT_WORDS } else { ROOT_WORDS };
        let words = base_words
            + usize::from(self.descriptor_source.is_some()) * super::CopySlot::WORDS
            + usize::from(self.timing.is_some()) * super::Timing::PUSH_WORDS;
        if self.push_words.len() < words {
            return Err(Error::Bounds);
        }
        Ok(())
    }
}
