// SPDX-License-Identifier: MIT
//! Image source and staging descriptors for the existing activation owners.
//! These pure views allocate, read, map, submit and publish nothing.
use super::{BootCatalogue, FileRange, ModelSource, NativePart};
use crate::{Error, Result};

/// Walk supported source formats in catalogue order, independent of ordinals,
/// names, Image keys or checkpoint geometry. Both formats the catalogue can
/// produce are supported: a native Image and a graph Image sit on a disk the
/// same way, and the activation reads the header before it asks which.
/// Unsupported formats stay unbound.
#[derive(Default)]
pub struct NativeSources {
    next: u32,
}
impl NativeSources {
    pub const fn new() -> Self {
        Self { next: 0 }
    }
    pub fn count(catalogue: &BootCatalogue<'_>) -> Result<usize> {
        let mut count = 0usize;
        for index in 0..catalogue.model_count() {
            if matches!(
                catalogue.model(index).map_err(|_| Error::Invalid)?,
                ModelSource::Native { .. } | ModelSource::Graph { .. }
            ) {
                count = count.checked_add(1).ok_or(Error::Capacity)?;
            }
        }
        Ok(count)
    }
    /// Select the next supported source exactly once; never reopen the first.
    pub fn next(&mut self, catalogue: &BootCatalogue<'_>) -> Result<Option<(u32, ModelSource)>> {
        while self.next < catalogue.model_count() {
            let index = self.next;
            let source = catalogue.model(index).map_err(|_| Error::Invalid)?;
            self.next += 1;
            if matches!(source, ModelSource::Native { .. } | ModelSource::Graph { .. }) {
                return Ok(Some((index, source)));
            }
        }
        Ok(None)
    }
}

/// Logical source composition for the existing reader/upload owners. Opaque
/// weights use the hardware large-page leaf span; parsed parts stay whole.
pub struct StagingRanges {
    whole: FileRange,
    chunk: u64,
}
impl StagingRanges {
    pub fn new(kind: NativePart, whole: FileRange) -> Result<Self> {
        if whole.bytes == 0 || whole.offset.checked_add(whole.bytes).is_none() {
            return Err(Error::Invalid);
        }
        let chunk = if kind == NativePart::Weights {
            crate::gpu::page_tables::backing_geometry().span
        } else {
            whole.bytes
        };
        Ok(Self { whole, chunk })
    }
    pub fn len(&self) -> Result<usize> {
        usize::try_from(self.whole.bytes.div_ceil(self.chunk)).map_err(|_| Error::Capacity)
    }
    pub fn is_empty(&self) -> bool {
        false
    }
    pub fn get(&self, index: usize) -> Result<FileRange> {
        let offset = (index as u64)
            .checked_mul(self.chunk)
            .filter(|n| *n < self.whole.bytes)
            .ok_or(Error::Invalid)?;
        Ok(FileRange {
            offset: self
                .whole
                .offset
                .checked_add(offset)
                .ok_or(Error::Capacity)?,
            bytes: (self.whole.bytes - offset).min(self.chunk),
        })
    }
    /// Position one fenced piece in its complete logical GPU target.
    pub fn destination(whole: FileRange, piece: FileRange) -> Result<u64> {
        let offset = piece
            .offset
            .checked_sub(whole.offset)
            .ok_or(Error::Invalid)?;
        if piece.bytes == 0
            || offset
                .checked_add(piece.bytes)
                .is_none_or(|n| n > whole.bytes)
        {
            return Err(Error::Invalid);
        }
        Ok(offset)
    }
}
