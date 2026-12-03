// SPDX-License-Identifier: MIT
//! Original verifier GDN argument data. Admission, bank ownership and launch
//! ordering belong to the graph recorder; these types implement no arithmetic.
use modelos_core::gpu::program::{Launch, Recipe};
use modelos_core::gpu::{Error, Result};

pub const MAX_ROWS: usize = 8;
pub const CONV_BYTES: usize = 49;
pub const AB_BYTES: usize = 68;
pub const GROUP_BYTES: usize = 200;
pub const STEP_BYTES: usize = 312;
pub const CONV_KEY: u32 = 101;

/// `gdn_conv_l2_multi_kernel`: `commit` advances history only in the
/// original one-row self-commit case. Multi-row verification leaves it intact.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Conv {
    pub history: u64,
    pub qkv: u64,
    pub weight: u64,
    pub output: u64,
    pub channels: u32,
    pub qk_heads: u32,
    pub eps: u32,
    pub first: u32,
    pub commit: bool,
}
impl Conv {
    pub fn parameters(&self) -> Launch<CONV_BYTES> {
        Recipe::arguments::<CONV_BYTES>([
            (8, self.history), (8, self.qkv), (8, self.weight), (8, self.output), (4, (self.channels) as u64),
            (4, (self.qk_heads) as u64), (4, (self.eps) as u64), (4, (self.first) as u64),
            (1, (u8::from(self.commit)) as u64),
        ])
    }
}

/// Original alpha/beta projections and their gate epilogues, over FP32 mixed
/// rows and the two learned BF16 matrices.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Ab {
    pub mixed: u64,
    pub alpha_weight: u64,
    pub beta_weight: u64,
    pub dt: u64,
    pub ssm_a: u64,
    pub gate: u64,
    pub beta: u64,
    pub hidden: u32,
    pub heads: u32,
    pub rows: u32,
}
impl Ab {
    pub fn parameters(&self) -> Launch<AB_BYTES> {
        Recipe::arguments::<AB_BYTES>([
            (8, self.mixed), (8, self.alpha_weight), (8, self.beta_weight), (8, self.dt), (8, self.ssm_a),
            (8, self.gate), (8, self.beta), (4, (self.hidden) as u64), (4, (self.heads) as u64),
            (4, (self.rows) as u64),
        ])
    }
}

/// Original `GdnGroups`, passed by value even for a single sequence. A zero
/// count selects the ordinary state/keep/row arguments of the recurrence.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Groups {
    pub state: [u64; MAX_ROWS],
    pub keep: [u64; MAX_ROWS],
    pub first: [i32; MAX_ROWS],
    pub rows: [i32; MAX_ROWS],
    pub count: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Step {
    pub state: u64,
    pub convolved: u64,
    pub channels: u32,
    pub gate: u64,
    pub beta: u64,
    pub z: u64,
    pub gamma: u64,
    pub eps: u32,
    pub output: u64,
    pub key_heads: u32,
    pub value_heads: u32,
    pub rows: u32,
    pub keep: u64,
    pub first_output: u32,
    pub q8_output: u64,
    pub groups: Groups,
}
impl Step {
    pub fn parameters(&self) -> Launch<STEP_BYTES> {
        Recipe::arguments([
            (8, self.state), (8, self.convolved), (4, (self.channels) as u64),
            (8, self.gate), (8, self.beta), (8, self.z),
            (8, self.gamma), (4, (self.eps) as u64), (8, self.output),
            (4, (self.key_heads) as u64), (4, (self.value_heads) as u64), (4, (self.rows) as u64),
            (8, self.keep), (4, (self.first_output) as u64), (8, self.q8_output),
        ].into_iter()
            .chain(self.groups.state.into_iter().chain(self.groups.keep).map(|v| (8, v)))
            .chain(self.groups.first.into_iter().chain(self.groups.rows).map(|v| (4, u64::from(v as u32))))
            .chain([(4, u64::from(self.groups.count as u32)), (4, 0)]))
    }
}

/// The source wrapper's exact 1..6 columns and generic eight-column entry.
pub fn ab_key(rows: u32) -> Result<u32> {
    Ok(match rows { 1..=6 => 93 + rows, 7 | 8 => 100, _ => return Err(Error::Invalid) })
}

/// These template booleans are the original ALL_OUT and Q8-output variants;
/// `keep` and group state remain device operands, not host accept decisions.
pub fn step_key(all_output: bool, q8_output: bool) -> u32 {
    102 + u32::from(all_output) * 2 + u32::from(q8_output)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::flash) enum Phase {
    Convolution,
    Gates,
    Recurrence,
}

#[cfg(test)]
#[path = "native_gdn_tests.rs"]
mod tests;
