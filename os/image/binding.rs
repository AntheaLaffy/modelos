// SPDX-License-Identifier: MIT
//! Per-Instance views borrow the actual fenced mapping records. Image offsets
//! never become GPU addresses by adding an unchecked canonical bank alias.
use super::{FileRange, NativeDirectory, Tensor};
use crate::memory::ObjectId;
use crate::gpu::device::mapping::MappingView;
/// The owner retains this exact Object generation and its mapping through the
/// last Step using the binding. A Move/unmap requires ending that borrow first.
pub struct MappedPart<'a> {
    pub source: FileRange,
    pub mapping: &'a MappingView,
}
#[derive(Clone, Copy, Debug)]
pub struct BoundTensor<'a> { pub source: Tensor<'a>, pub address: u64 }
pub struct NativeBinding<'a> {
    directory: NativeDirectory<'a>,
    parts: &'a [MappedPart<'a>],
}
impl<'a> NativeBinding<'a> {
    pub fn new(directory: NativeDirectory<'a>, parts: &'a [MappedPart<'a>]) -> Result<Self, i32> {
        if parts.is_empty() { return Err(-22); }
        for (i, p) in parts.iter().enumerate() {
            let m = p.mapping;
            let ObjectId { namespace, generation, .. } = m.object;
            if namespace == 0 || generation == 0 || m.ticket == 0 || m.va == 0
                || !m.granule.is_power_of_two() || m.va % m.granule != 0
                || m.bytes == 0 || m.bytes % m.granule != 0
                || p.source.bytes == 0 || p.source.bytes > m.bytes
                || p.source.offset.checked_add(p.source.bytes).is_none()
                || m.va.checked_add(m.bytes).is_none() { return Err(-22); }
            for previous in &parts[..i] {
                let q = previous.source;
                if p.source.offset < q.offset + q.bytes && q.offset < p.source.offset + p.source.bytes {
                    return Err(-22);
                }
                let n = previous.mapping;
                if m.va < n.va + n.bytes && n.va < m.va + m.bytes { return Err(-22); }
            }
        }
        let binding = Self { directory, parts };
        for i in 0..directory.metadata().tensor_count { binding.tensor(directory.tensor(i)?)?; }
        Ok(binding)
    }
    pub fn directory(&self) -> &NativeDirectory<'a> { &self.directory }
    pub fn tensor_named(&self, name: &[u8]) -> Result<BoundTensor<'a>, i32> {
        self.tensor(self.directory.tensor_named(name)?)
    }
    fn tensor(&self, source: Tensor<'a>) -> Result<BoundTensor<'a>, i32> {
        let end = source.offset.checked_add(source.bytes).ok_or(-22)?;
        let mut at = source.offset;
        let mut address = None;
        while at < end {
            let part = self.parts.iter().find(|p| p.source.offset <= at
                && at - p.source.offset < p.source.bytes).ok_or(-22)?;
            let va = part.mapping.va.checked_add(at - part.source.offset).ok_or(-22)?;
            let first = *address.get_or_insert(va);
            if va.checked_sub(first) != Some(at - source.offset) { return Err(-22); }
            at = end.min(part.source.offset + part.source.bytes);
        }
        Ok(BoundTensor { source, address: address.ok_or(-22)? })
    }
}
