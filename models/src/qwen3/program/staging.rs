// SPDX-License-Identifier: MIT
//! Charged command capacity for the original native inference composer.
//! This bounds unpublished storage; it creates no Work, Program or fence.
use super::{Model, Registry, Result};
use modelos_core::gpu::Error;

use modelos_core::gpu::program::StagingLayout;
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
        self.staging_bound(registry, kernels, f.batch as usize + 1)
    }
    fn staging_bound(
        &self,
        registry: Registry<'_>,
        kernels: usize,
        copies: usize,
    ) -> Result<StagingLayout> {
        let bank = registry
            .entries
            .iter()
            .map(|e| e.resources().constant0_bytes)
            .max()
            .ok_or(Error::Missing)?;
        StagingLayout::for_launches(bank, kernels, kernels, copies)
    }
}
