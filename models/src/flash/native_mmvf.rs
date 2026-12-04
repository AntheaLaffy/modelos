// SPDX-License-Identifier: MIT
//! Original BF16-weight, FP32-input projection ABI at Flash's compiled N2560.
//! Kernel bodies and their row specializations are unchanged original entries.
use crate::flash::program::Command;
use modelos_core::gpu::program::Recipe;
use super::{linear::WeightId};
use modelos_core::{
    gpu::{page_tables::Mapping, Error, Result},
    memory::state::transfer::MappedRange,
};

/// The original N2560 index products use the 256-thread MMVF entry. The
/// single-row ABI differs; 2..6 are exact columns, 7/8 use the generic entry.
pub fn key(rows: u32) -> Result<u32> {
    Ok(match rows { 1..=6 => 256 + rows, 7 | 8 => 57, _ => return Err(Error::Invalid) })
}

pub(in crate::flash) struct Read<'a> {
    pub weight: WeightId,
    pub rows: u32,
    pub input: MappedRange<'a>,
    pub output: MappedRange<'a>,
}
impl super::Model<'_> {
    pub(in crate::flash) fn native_mmvf_calls(
        &self,
        registry: crate::flash::program::Registry<'_>,
        p: &Read<'_>,
        operands: &[&Mapping],
        sink: &mut dyn FnMut(super::program::Command<'_>) -> Result<()>,
    ) -> Result<()> {
        let key = key(p.rows)?;
        let weights = self.prompt().weights();
        let w = match p.weight {
            WeightId::Layer { layer, role } => weights.tensor(layer, role),
            WeightId::Global { role } => weights.global(role),
        }
        .map_err(|_| Error::Invalid)?;
        let outputs = w.ne1.max(1);
        let weight =
            modelos_core::image::retained_range(operands, w.data, u64::from(w.ne0) * u64::from(outputs) * 2)?;
        let input = p.input.head(u64::from(p.rows) * u64::from(w.ne0) * 4);
        let output = p.output.head(u64::from(p.rows) * u64::from(outputs) * 4);

        let role = self.entry(registry, key)?;
        let args = if p.rows == 1 {
            Recipe::arguments::<256>([
                (8, input.address()), (8, weight.address()), (8, output.address()),
                (4, u64::from(w.ne0)),
            ])
        } else {
            Recipe::arguments::<256>([
                (8, input.address()), (8, u64::from(w.ne0)), (8, weight.address()),
                (8, output.address()), (8, u64::from(outputs)), (4, u64::from(w.ne0)),
                (4, u64::from(p.rows)),
            ])
        };
        sink(Command::Kernel { role: (role, None, &[], &[]), parameters: args.bytes(), grid: [outputs, 1, 1], block: [256, 1, 1], shared: 0 })
    }
}
#[cfg(test)]
#[path = "native_mmvf_tests.rs"]
mod tests;
