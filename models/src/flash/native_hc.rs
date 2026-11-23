// SPDX-License-Identifier: MIT
//! Original FusedGrArgs/GrMulti CUDA ABI. These are argument data, not an
//! admitted launch: the graph recorder still requires retained operand and
//! entry bindings. No GPU arithmetic or variant selector lives here.
use super::program::ArgumentBytes;
use modelos_core::gpu::{Error, Result};

pub const MAX_ROWS: usize = 8;
pub const ROW_BYTES: usize = 168;
pub const MULTI_BYTES: usize = MAX_ROWS * ROW_BYTES + 16;
pub const PARAMETERS: usize = MULTI_BYTES + 16;

/// include/strata/kernels/fused_gr.hpp, in its original field order. The
/// source's bool between R_out and bo_prev is part of the ABI.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Row {
    pub residual: u64,
    pub residual_out: u64,
    pub apply: bool,
    pub previous_output: u64,
    pub previous_injection: u64,
    pub norm: u64,
    pub down: u64,
    pub up: u64,
    pub inject: u64,
    pub eps: u32,
    pub low: u64,
    pub scales: u64,
    pub injection_out: u64,
    pub mixed: u64,
    pub q8_down: u64,
    pub q8_up: u64,
    pub q8_inject: u64,
    pub q8_mixed: u64,
    pub q8_count: u64,
    pub down_scale: u64,
    pub up_scale: u64,
}
impl Row {
    fn write(&self, out: &mut ArgumentBytes<PARAMETERS>) {
        out.wide(self.residual);
        out.wide(self.residual_out);
        out.byte(u8::from(self.apply));
        for v in [
            self.previous_output,
            self.previous_injection,
            self.norm,
            self.down,
            self.up,
            self.inject,
        ] {
            out.wide(v);
        }
        out.word(self.eps);
        for v in [
            self.low,
            self.scales,
            self.injection_out,
            self.mixed,
            self.q8_down,
            self.q8_up,
            self.q8_inject,
            self.q8_mixed,
            self.q8_count,
            self.down_scale,
            self.up_scale,
        ] {
            out.wide(v);
        }
    }
}

/// v3/v4 down/up receive GrMulti by value, then partials and sums of squares.
pub struct Parameters(ArgumentBytes<PARAMETERS>);
impl Parameters {
    pub fn new(rows: &[Row], normalized: u64, partials: u64, squares: u64) -> Result<Self> {
        if rows.is_empty() || rows.len() > MAX_ROWS {
            return Err(Error::Invalid);
        }
        let mut bytes = ArgumentBytes::new();
        for i in 0..MAX_ROWS {
            rows.get(i).copied().unwrap_or_default().write(&mut bytes);
        }
        bytes.wide(normalized);
        bytes.word(rows.len() as u32);
        // The following pointers align GrMulti's tail to its original size.
        bytes.wide(partials);
        bytes.wide(squares);
        Ok(Self(bytes))
    }
    pub fn bytes(&self) -> &[u8] {
        self.0.call(0, [1, 1, 1]).parameters
    }
}

#[cfg(test)]
#[path = "native_hc_tests.rs"]
mod tests;
