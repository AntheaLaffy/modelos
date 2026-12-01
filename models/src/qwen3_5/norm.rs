// SPDX-License-Identifier: MIT
//! Original CuTe RMS/residual norm over the shared Qwen argument factory.
use super::{Invocation, Op};
use crate::qwen3::native::helpers::{cute_norm_arguments, ADD_RMS_NORM, RMS_NORM};
use modelos_core::gpu::Result;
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
    pub fn build(&self, rows: u32, kind: Kind, views: [MappedRange<'_>; 3]) -> Result<Invocation<96, Op>> {
        let (kind, op) = match kind {
            Kind::Rms => (RMS_NORM, Op::RmsNorm),
            Kind::Residual => (ADD_RMS_NORM, Op::ResidualNorm),
        };
        let args = cute_norm_arguments(kind, rows, self.epsilon_bits, views.map(|v| v.address()))?;
        let mut data = [0; 96];
        data[..52].copy_from_slice(&args.data[..52]);
        Ok(Invocation {
            op,
            data,
            used: 52,
            grid: [rows.div_ceil(self.rows_per_cta), 1, 1],
            block: [self.threads, 1, 1],
            shared: self.shared,
        })
    }
}
