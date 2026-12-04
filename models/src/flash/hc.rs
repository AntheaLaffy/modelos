// SPDX-License-Identifier: MIT
//! Original hyper-connection write and optional following normalization.
//! Each segment uses the same retained Program; no device post or host wait.
use crate::flash::program::Command;
use modelos_core::gpu::program::Recipe;
use super::{
    product,
    program,
    Model,
};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::{self, page_tables::Mapping},
};
type Result<T> = gpu::Result<T>;
#[derive(Clone, Copy)]
pub enum Half {
    Attention,
    Ffn,
}
/// Optional fusion writes the following half's normalized input as well.
pub struct Next<'a> {
    pub layer: u32,
    pub half: Half,
    pub scales: MappedRange<'a>,
    pub normalized: MappedRange<'a>,
}
pub struct Write<'a> {
    pub rows: u32,
    pub residual: MappedRange<'a>,
    pub value: MappedRange<'a>,
    pub injection: MappedRange<'a>,
    pub next: Option<Next<'a>>,
}
impl<'image> Model<'image> {
    pub(super) fn hc_write_calls(
        &self,
        registry: crate::flash::program::Registry<'_>,
        p: &Write<'_>,
        operands: &[&Mapping],
        sink: &mut dyn FnMut(program::Command<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self.prompt().weights().geometry();
        let d = g.n.checked_mul(g.hc).ok_or(gpu::Error::Bounds)?;
        let extent =
            |columns: u32, bytes: u64| product(&[u64::from(p.rows), u64::from(columns), bytes]);
        let residual = p.residual.head(extent(d, 4)?);
        let value = p.value.head(extent(g.n, 4)?);
        let inject = p.injection.head(extent(8, 4)?);
        let base = [(8, residual.address()), (8, value.address()), (8, inject.address()), (8, 8)];

        let (args, index, grid) = if let Some(next) = &p.next {
            let role = match next.half {
                Half::Attention => 0,
                Half::Ffn => 4,
            };
            let norm = self
                .prompt()
                .weights()
                .tensor(next.layer, role)
                .map_err(|_| gpu::Error::Invalid)?;
            let norm = modelos_core::image::retained_range(operands, norm.data, u64::from(d) * 4)?;
            let scales = next.scales.head(extent(g.hc, 4)?);
            let normalized = next.normalized.head(extent(d, 2)?);

            let args = Recipe::arguments::<256>(base.into_iter().chain([
                (8, norm.address()), (4, u64::from(g.eps.to_bits())), (8, scales.address()),
                (8, normalized.address()), (8, 0), (8, u64::from(d)), (4, 0),
            ]));
            (args, 5, p.rows.checked_mul(g.hc).ok_or(gpu::Error::Bounds)?)
        } else {
            (Recipe::arguments::<256>(base.into_iter().chain([(8, u64::from(p.rows))])), 4,
                u32::try_from((u64::from(p.rows) * u64::from(d)).div_ceil(256))
                    .map_err(|_| gpu::Error::Bounds)?)
        };
        sink(Command::Kernel { role: (self.entry(registry, index)?, None, &[], &[]), parameters: args.bytes(), grid: [grid, 1, 1], block: [256, 1, 1], shared: 0 })
    }
}
