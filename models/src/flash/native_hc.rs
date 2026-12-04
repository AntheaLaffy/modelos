// SPDX-License-Identifier: MIT
//! Captured FusedGrArgs/GrMulti and post ABI layouts for host comparisons.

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
#[cfg(test)]
#[path = "native_hc_tests.rs"]
mod tests;

pub const POST_KEY: u32 = 286;
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Post {
    pub residual: u64,
    pub value: u64,
    pub injection: u64,
    pub output: u64,
    pub width: u32,
    pub streams: u32,
    pub scale: u32,
}
#[cfg(test)]
#[path = "native_hc_write_tests.rs"]
mod write_tests;
