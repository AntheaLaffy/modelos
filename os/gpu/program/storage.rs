// SPDX-License-Identifier: MIT
//! Device Program staging borrowed from charged retained Mapping owners.
//! No model facts, allocator, upload or submission loop.
use crate::gpu::{entry::DriverWindows, launch::LocalStorage, Error, Result};
use crate::memory::{state::transfer::MappedRange, ObjectId};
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
/// Detect overlap through either VA or two aliases of the same original
/// Object, in every Mapping either range runs through (a KV's extents).
pub fn overlap(a: MappedRange<'_>, b: MappedRange<'_>) -> bool {
    let va = a.address() < b.address() + b.bytes() && b.address() < a.address() + a.bytes();
    va || backing(a).any(|(object, at, bytes)| {
        backing(b)
            .any(|(other, from, length)| object == other && at < from + length && from < at + bytes)
    })
}
/// The Object, Object offset and bytes of `range` in each Mapping it runs
/// through, in VA order: one piece for a range inside one Mapping.
fn backing(range: MappedRange<'_>) -> impl Iterator<Item = (ObjectId, u64, u64)> + '_ {
    let (start, end) = (range.address(), range.address() + range.bytes());
    core::iter::once(range.mapping())
        .chain(range.more().iter().copied())
        .filter_map(move |m| {
            let low = start.max(m.virtual_address());
            let high = end.min(m.virtual_address() + m.bytes());
            (low < high).then(|| {
                (
                    m.object(),
                    m.object_offset() + (low - m.virtual_address()),
                    high - low,
                )
            })
        })
}
impl Storage<'_> {
    pub fn validate(&self) -> Result<usize> {
        if self.descriptor_bytes.len() as u64 > self.descriptors.bytes()
            || self.descriptors.address() & 255 != 0
            || self.descriptors.address() + self.descriptors.bytes() > 1 << 40
            || self.push_words.len() as u64 * 4 > self.push.bytes()
            || self.push.address() & 3 != 0
            || self.push.address() + self.push.bytes() > 1 << 40
            || self.signal.bytes() != 4
            || self.signal.address() & 3 != 0
            || self.value == 0
            || overlap(self.descriptors, self.push)
            || overlap(self.descriptors, self.signal)
            || overlap(self.push, self.signal)
        {
            return Err(Error::Invalid);
        }
        if let Some(timing) = self.timing {
            if [self.descriptors, self.push, self.signal]
                .into_iter()
                .chain(self.descriptor_source)
                .any(|range| overlap(range, timing.range()))
            {
                return Err(Error::Invalid);
            }
        }
        if let Some(source) = self.descriptor_source {
            if self.descriptor_bytes.len() as u64 > source.bytes()
                || overlap(source, self.descriptors)
                || overlap(source, self.push)
                || overlap(source, self.signal)
            {
                return Err(Error::Invalid);
            }
        }
        let words = if self.initialize_context { 21 } else { 8 };
        let words = words
            + if self.descriptor_source.is_some() {
                23
            } else {
                0
            }
            + if self.timing.is_some() {
                super::Timing::PUSH_WORDS
            } else {
                0
            };
        if self.push_words.len() < words {
            return Err(Error::Bounds);
        }
        Ok(words)
    }
}
