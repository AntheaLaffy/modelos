// SPDX-License-Identifier: MIT
//! Original device-token gather and stream broadcast arguments.
//! The Image PLE recipe is evaluated by the common vocabulary recorder.
use modelos_core::gpu::program::Recipe;
use super::{
    product,
    program::Call,
    Model,
};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::gpu::{self, page_tables::Mapping};
type Result<T> = gpu::Result<T>;
#[cfg(test)]
#[path = "prelude_tests.rs"]
mod tests;
/// Decode's original device-token gather. Tokens are produced by the input
/// segment; this recipe emits the unchanged `iq_embed_rows` kernel.
pub struct NativeEmbedding<'a> {
    pub rows: u32,
    pub tokens: MappedRange<'a>,
    pub embeddings: MappedRange<'a>,
}
/// Original `broadcast_streams`, with one grid plane per active token.
pub struct Broadcast<'a> {
    pub rows: u32,
    pub embeddings: MappedRange<'a>,
    pub residual: MappedRange<'a>,
}
/// Original entry keys shared with the Image's kernel catalogue.
pub const NATIVE_EMBEDDING: &str = "17embed_rows_kernelEiPKhmPKilPf";
pub const BROADCAST_STREAMS: &str = "24broadcast_streams_kernelEPKfPfli";
impl<'image> Model<'image> {
    pub(super) fn native_embedding_calls(
        &self,
        p: &NativeEmbedding<'_>,
        role: &crate::flash::program::Entry<'_>,
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let rows = p.rows;
        let weights = self.prompt().weights();
        let g = self.prompt().weights().geometry();
        let w = weights.global(0).map_err(|_| gpu::Error::Invalid)?;
        let block = (0..weights.blocks())
            .map(|i| weights.block(i))
            .find(|b| b.as_ref().is_ok_and(|b| b.kind == w.kind))
            .ok_or(gpu::Error::Missing)?
            .map_err(|_| gpu::Error::Invalid)?;
        let row_bytes = u64::from(g.n / block.elements) * u64::from(block.bytes);
        let table = modelos_core::image::retained_range(
            operands,
            w.native,
            product(&[row_bytes, u64::from(w.ne1), 1])?,
        )?;
        let tokens = p.tokens.sub(0, u64::from(rows) * 4);
        let embeddings = p
            .embeddings
            .sub(0, product(&[u64::from(rows), u64::from(g.n), 4])?);

        let a = Recipe::arguments::<256>([
            (4, (w.kind) as u64), (8, table.address()), (8, row_bytes), (8, tokens.address()),
            (8, u64::from(g.n)), (8, embeddings.address()),
        ]);
        sink(Call::with(&a, role, [g.n / 256, rows, 1], [32, 1, 1], 0))
    }
    pub(super) fn broadcast_calls(
        &self,
        p: &Broadcast<'_>,
        role: &crate::flash::program::Entry<'_>,
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let rows = p.rows;
        let g = self.prompt().weights().geometry();
        let wide = g.n.checked_mul(g.hc).ok_or(gpu::Error::Bounds)?;
        let embeddings = p
            .embeddings
            .sub(0, product(&[u64::from(rows), u64::from(g.n), 4])?);
        let residual = p
            .residual
            .sub(0, product(&[u64::from(rows), u64::from(wide), 4])?);

        let a = Recipe::arguments::<256>([
            (8, embeddings.address()), (8, residual.address()), (8, u64::from(g.n)), (4, (g.hc) as u64),
        ]);
        sink(Call::with(&a, role, [wide.div_ceil(256), rows, 1], [256, 1, 1], 0))
    }
}
