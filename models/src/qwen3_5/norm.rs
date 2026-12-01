// SPDX-License-Identifier: MIT
//! Original CuTe RMS/residual norm: the Image's frame, this specialization's launch.
use super::{Invocation, Op};
use modelos_core::gpu::{program::Recipe, Result};
use modelos_core::memory::state::transfer::MappedRange;
#[derive(Clone, Copy)]
pub enum Kind {
    Rms,
    Residual,
}
pub struct Norm {
    pub columns: u32,
    pub rows_per_cta: u32,
    pub threads: u32,
    pub shared: u32,
    pub epsilon_bits: u32,
}
impl Norm {
    /// Rms bindings: input, weight, output. Residual: input, residual, weight.
    /// All buffers borrow their actual mapped owners through Step completion.
    pub fn build(&self, recipe: &Recipe<'_>, rows: u32, kind: Kind, views: [MappedRange<'_>; 3]) -> Result<Invocation<96, Op>> {
        let (entry, op): (&[u8], _) = match kind {
            Kind::Rms => (b"rms_norm", Op::RmsNorm),
            Kind::Residual => (b"add_rms_norm", Op::ResidualNorm),
        };
        let args = [rows.into(), self.columns.into(), self.epsilon_bits.into()];
        let l = recipe.launch(recipe.entry(entry)?, &args, &views.map(|v| v.address()))?;
        let mut data = [0; 96];
        data[..l.bytes].copy_from_slice(&l.parameters[..l.bytes]);
        Ok(Invocation {
            op,
            data,
            used: l.bytes,
            grid: [rows.div_ceil(self.rows_per_cta), 1, 1],
            block: [self.threads, 1, 1],
            shared: self.shared,
        })
    }
}
