// SPDX-License-Identifier: MIT
//! Unchanged E-9 kernel ABIs; the architecture graph supplies their order.
use modelos_core::gpu::program::Recipe;
use super::super::{program::Call, Model};
use modelos_core::{gpu, memory::state::transfer::MappedRange};
type Result<T> = gpu::Result<T>;

impl Model<'_> {
    pub(in crate::flash) fn mtp_identity_calls(
        &self,
        rows: u32,
        output: MappedRange<'_>,
        role: &crate::flash::program::Entry<'_>,
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let output = output.head(u64::from(rows) * 4);

        let a = Recipe::arguments::<256>([(8, output.address()), (8, u64::from(rows))]);
        sink(Call::new(&a, role, [rows.div_ceil(256), 1, 1]))
    }
    pub(in crate::flash) fn mtp_add_calls(
        &self,
        rows: u32,
        hidden: MappedRange<'_>,
        embedded: MappedRange<'_>,
        residual: MappedRange<'_>,
        role: &crate::flash::program::Entry<'_>,
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self.prompt().weights().geometry();
        let wide = g.n.checked_mul(g.hc).ok_or(gpu::Error::Bounds)?;
        let bytes = crate::flash::product(&[u64::from(rows), u64::from(wide), 4])?;
        let hidden = hidden.head(bytes);
        let residual = residual.head(bytes);
        let embedded = embedded.head(crate::flash::product(&[u64::from(rows), u64::from(g.n), 4])?);

        let a = Recipe::arguments::<256>([
            (8, hidden.address()), (8, embedded.address()), (8, residual.address()), (8, u64::from(g.n)),
            (4, (g.hc) as u64),
        ]);
        sink(Call::new(&a, role, [wide.div_ceil(256), rows, 1]))
    }
}
