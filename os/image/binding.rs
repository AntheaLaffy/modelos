// SPDX-License-Identifier: MIT
//! Per-Instance views borrow actual non-Copy, MMU-fenced Mapping owners. Image offsets
//! never become GPU addresses by adding an unchecked canonical bank alias.
use super::{Error, Result};
use super::{FileRange, NativeDirectory, Tensor};
use crate::gpu::page_tables::Mapping;
/// The owner retains this exact Object generation and its mapping through the
/// last Step using the binding. A Move/unmap requires ending that borrow first.
pub struct MappedPart<'a> {
    pub source: FileRange,
    pub mapping: &'a Mapping,
    /// The rest of this part, in contiguous VA order, over original owners.
    pub more: &'a [&'a Mapping],
}
#[derive(Clone, Copy, Debug)]
pub struct BoundTensor<'a> {
    pub source: Tensor<'a>,
    pub address: u64,
}
pub struct NativeBinding<'a> {
    directory: NativeDirectory<'a>,
    parts: &'a [MappedPart<'a>],
}
impl<'a> NativeBinding<'a> {
    pub fn new(directory: NativeDirectory<'a>, parts: &'a [MappedPart<'a>]) -> Result<Self> {
        if parts.is_empty() {
            return Err(Error::Invalid);
        }
        for (i, p) in parts.iter().enumerate() {
            let m = p.mapping;
            let mut total = 0u64;
            for map in core::iter::once(m).chain(p.more.iter().copied()) {
                let object = map.object();
                if object.namespace == 0
                    || object.generation == 0
                    || !map.granule_bytes().is_power_of_two()
                    || map.virtual_address() % map.granule_bytes() != 0
                    || map.bytes() == 0
                    || map.bytes() % 4096 != 0
                {
                    return Err(Error::Invalid);
                }
                total = total.checked_add(map.bytes()).ok_or(Error::Invalid)?;
            }
            crate::memory::state::transfer::MappedRange::over(m, p.more, 0, total)
                .map_err(|_| Error::Invalid)?;
            if p.source.bytes == 0
                || p.source.bytes > total
                || p.source.offset.checked_add(p.source.bytes).is_none()
            {
                return Err(Error::Invalid);
            }
            for previous in &parts[..i] {
                let q = previous.source;
                if p.source.offset < q.offset + q.bytes
                    && q.offset < p.source.offset + p.source.bytes
                {
                    return Err(Error::Invalid);
                }
                let n = previous.mapping;
                let previous_bytes = core::iter::once(n)
                    .chain(previous.more.iter().copied())
                    .try_fold(0u64, |bytes, map| {
                        bytes.checked_add(map.bytes()).ok_or(Error::Invalid)
                    })?;
                if m.virtual_address() < n.virtual_address() + previous_bytes
                    && n.virtual_address() < m.virtual_address() + total
                {
                    return Err(Error::Invalid);
                }
            }
        }
        let binding = Self { directory, parts };
        for i in 0..directory.metadata().tensor_count {
            binding.tensor(directory.tensor(i)?)?;
        }
        Ok(binding)
    }
    pub fn directory(&self) -> &NativeDirectory<'a> {
        &self.directory
    }
    pub fn mappings(&self) -> impl Iterator<Item = &'a Mapping> + '_ {
        self.parts
            .iter()
            .flat_map(|p| core::iter::once(p.mapping).chain(p.more.iter().copied()))
    }
    pub fn tensor_named(&self, name: &[u8]) -> Result<BoundTensor<'a>> {
        self.tensor(self.directory.tensor_named(name)?)
    }
    /// A tensor over all original extents of its native part. The returned
    /// range retains the same mapping capabilities across a physical seam.
    pub fn mapped_named(
        &self,
        name: &[u8],
    ) -> Result<crate::memory::state::transfer::MappedRange<'a>> {
        let tensor = self.directory.tensor_named(name)?;
        let end = tensor
            .offset
            .checked_add(tensor.bytes)
            .ok_or(Error::Invalid)?;
        let part = self
            .parts
            .iter()
            .find(|part| {
                part.source.offset <= tensor.offset && end <= part.source.offset + part.source.bytes
            })
            .ok_or(Error::Invalid)?;
        crate::memory::state::transfer::MappedRange::over(
            part.mapping,
            part.more,
            tensor.offset - part.source.offset,
            tensor.bytes,
        )
        .map_err(|_| Error::Invalid)
    }
    fn tensor(&self, source: Tensor<'a>) -> Result<BoundTensor<'a>> {
        let end = source
            .offset
            .checked_add(source.bytes)
            .ok_or(Error::Invalid)?;
        let mut at = source.offset;
        let mut address = None;
        while at < end {
            let part = self
                .parts
                .iter()
                .find(|p| p.source.offset <= at && at - p.source.offset < p.source.bytes)
                .ok_or(Error::Invalid)?;
            let va = part
                .mapping
                .virtual_address()
                .checked_add(at - part.source.offset)
                .ok_or(Error::Invalid)?;
            let first = *address.get_or_insert(va);
            if va.checked_sub(first) != Some(at - source.offset) {
                return Err(Error::Invalid);
            }
            at = end.min(part.source.offset + part.source.bytes);
        }
        Ok(BoundTensor {
            source,
            address: address.ok_or(Error::Invalid)?,
        })
    }
}

/// Exact Tensor aliases in Image order, borrowed from the residency owner.
/// A zero Image address is a declaration; the Mapping supplies its real VA.
#[derive(Clone, Copy)]
pub struct TensorBinding<'a> {
    tensors: super::Tensors<'a>,
    mappings: &'a [&'a Mapping],
}
impl<'a> TensorBinding<'a> {
    /// # Safety
    /// These are this exact class's assigned aliases in directory order,
    /// after their MMU fences. Retain mappings, reference slice and Objects
    /// through all readers; payload readiness belongs to the activation Step.
    pub unsafe fn after_residency(
        tensors: super::Tensors<'a>,
        mappings: &'a [&'a Mapping],
    ) -> Result<Self> {
        if mappings.len() != tensors.maps() as usize {
            return Err(Error::Invalid);
        }
        for (i, m) in mappings.iter().enumerate() {
            let a = tensors.alias(i as u32)?;
            let b = tensors.bank(a.bank)?;
            if m.bytes() != b.bytes || (a.va != 0 && a.va != m.virtual_address()) {
                return Err(Error::Stale);
            }
        }
        Ok(Self { tensors, mappings })
    }
    pub fn mappings(&self) -> &'a [&'a Mapping] {
        self.mappings
    }
    pub fn range(
        &self,
        alias: u32,
        offset: u64,
        bytes: u64,
    ) -> Result<crate::memory::state::transfer::MappedRange<'a>> {
        let a = self.tensors.alias(alias)?;
        let bank = self.tensors.bank(a.bank)?;
        if offset > bank.bytes || bytes > bank.bytes - offset {
            return Err(Error::Invalid);
        }
        crate::memory::state::transfer::MappedRange::new(
            self.mappings.get(alias as usize).ok_or(Error::Missing)?,
            offset,
            bytes,
        )
        .map_err(|_| Error::Invalid)
    }
}
