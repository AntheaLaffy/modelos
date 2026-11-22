// SPDX-License-Identifier: MIT
//! Original CuTe RMS/residual norm over the shared Qwen argument factory.
use super::{Invocation, Op};
use crate::qwen3::native::helpers::{cute_norm_arguments, ADD_RMS_NORM, RMS_NORM};
use modelos_core::gpu::{Error, Result};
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
    pub fn build(&self, rows: u32, kind: Kind, views: [MappedRange<'_>; 3]) -> Result<Invocation> {
        if rows == 0
            || self.columns == 0
            || self.rows_per_cta == 0
            || self.threads == 0
            || self.threads > 1024
        {
            return Err(Error::Bounds);
        }
        let dense = (rows as u64)
            .checked_mul(self.columns as u64)
            .and_then(|n| n.checked_mul(2))
            .ok_or(Error::Bounds)?;
        let weight = self.columns as u64 * 2;
        let (kind, op, sizes) = match kind {
            Kind::Rms => (RMS_NORM, Op::RmsNorm, [dense, weight, dense]),
            Kind::Residual => (ADD_RMS_NORM, Op::ResidualNorm, [dense, dense, weight]),
        };
        for (v, n) in views.iter().zip(sizes) {
            if v.bytes() < n {
                return Err(Error::Bounds);
            }
        }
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
