// SPDX-License-Identifier: MIT
//! Charged command capacity for the original native inference composer.
//! This bounds unpublished storage; it creates no Work, Program or fence.
use super::{Model, Registry, Result};
use crate::gpu::Error;

/// One retained descriptor arena and one hardware-bounded pushbuffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StagingLayout {
    pub descriptors: usize,
    pub push_words: usize,
    pub kernels: usize,
}
impl Model<'_> {
    /// Bound the original native forward, including mixed attention and every
    /// split reduction. Each layer has eight helper/attention calls and four
    /// linears with at most two calls each, plus its input norm: seventeen.
    /// Embedding, decode metadata, final norm, head/reduction, cast and argmax
    /// add seven. Gather runs are at most the Image batch, plus counter zero.
    /// Actual emitters still validate and report used extents before posting.
    pub fn native_staging_layout(&self, registry: Registry<'_>) -> Result<StagingLayout> {
        self.validate_registry(registry)?;
        let f = self.facts();
        if f.family != 0 {
            return Err(Error::Unsupported);
        }
        let kernels = (f.layers as usize)
            .checked_mul(17)
            .and_then(|n| n.checked_add(7))
            .ok_or(Error::Bounds)?;
        let bank = registry
            .entries
            .iter()
            .map(|e| e.resources().constant0_bytes)
            .max()
            .ok_or(Error::Missing)?;
        // append aligns CB0 and QMD to 256; the 384B QMD leaves 128B
        // alignment before the next CB0. The first CB0 is already aligned.
        let stride = bank
            .checked_add(255)
            .map(|n| n & !255)
            .and_then(|n| n.checked_add(512))
            .ok_or(Error::Bounds)?;
        let descriptors = kernels.checked_mul(stride).ok_or(Error::Bounds)?;
        let copies = (f.batch as usize).checked_add(1).ok_or(Error::Bounds)?;
        // Each copy has17 CAB5 words and6 acquire words. Each possible
        // compute run has8 root words and6 acquire words. First context
        // setup adds13 words. Conservatively allow one run per kernel.
        let push_words = copies
            .checked_mul(23)
            .and_then(|n| kernels.checked_mul(14).and_then(|k| n.checked_add(k)))
            .and_then(|n| n.checked_add(13))
            .filter(|n| *n < (1 << 21))
            .ok_or(Error::Bounds)?;
        if descriptors > isize::MAX as usize {
            return Err(Error::Bounds);
        }
        Ok(StagingLayout {
            descriptors,
            push_words,
            kernels,
        })
    }
}
