// SPDX-License-Identifier: MIT
//! Charged command capacity for the original native inference composer.
//! This bounds unpublished storage; it creates no Work, Program or fence.
use super::{Model, Result};

use modelos_core::gpu::program::StagingLayout;
impl Model<'_> {
    /// Bound the original native forward, including mixed attention and every
    /// split reduction. Each layer has eight helper/attention calls and four
    /// linears with at most two calls each, plus its input norm: seventeen.
    /// Embedding, decode metadata, final norm, head/reduction, cast and argmax
    /// add seven. Gather runs are at most the Image batch, plus counter zero.
    /// `bank` is the maximum constant-bank size over the admitted Code entries.
    pub fn native_staging_layout_for_bank(&self, bank: usize) -> Result<StagingLayout> {
        let f = self.binding.directory().metadata();
        let kernels = f.layers as usize * 17 + 7;
        StagingLayout::for_launches(bank, kernels, kernels, f.batch as usize + 1)
    }
}
