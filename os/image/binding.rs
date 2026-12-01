// SPDX-License-Identifier: MIT
//! Per-Instance views borrow actual non-Copy, MMU-fenced Mapping owners. Image offsets
//! never become GPU addresses by adding an unchecked canonical bank alias.
use super::{Error, Result};
use super::{FileRange, NativeDirectory, Tensor};
use crate::gpu::page_tables::Mapping;
/// The owner retains this exact Object and its mapping through the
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
    /// The owner built `parts` from its own mappings, one per header extent,
    /// each contiguous in VA; nothing here re-checks them.
    pub fn new(directory: NativeDirectory<'a>, parts: &'a [MappedPart<'a>]) -> Self {
        Self { directory, parts }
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
        let source = self.directory.tensor_named(name)?;
        let part = self.part(source)?;
        Ok(BoundTensor {
            source,
            address: part.mapping.virtual_address() + (source.offset - part.source.offset),
        })
    }
    pub fn mapped_named(
        &self,
        name: &[u8],
    ) -> Result<crate::memory::state::transfer::MappedRange<'a>> {
        let tensor = self.directory.tensor_named(name)?;
        let part = self.part(tensor)?;
        crate::memory::state::transfer::MappedRange::over(
            part.mapping,
            part.more,
            tensor.offset - part.source.offset,
            tensor.bytes,
        )
        .map_err(|_| Error::Invalid)
    }
    /// The part whose header extent holds the whole tensor.
    fn part(&self, tensor: Tensor<'a>) -> Result<&'a MappedPart<'a>> {
        let end = tensor.offset + tensor.bytes;
        self.parts
            .iter()
            .find(|part| {
                part.source.offset <= tensor.offset && end <= part.source.offset + part.source.bytes
            })
            .ok_or(Error::Invalid)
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
