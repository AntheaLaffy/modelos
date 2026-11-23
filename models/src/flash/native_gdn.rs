// SPDX-License-Identifier: MIT
//! Original verifier GDN argument data. Admission, bank ownership and launch
//! ordering belong to the graph recorder; these types implement no arithmetic.
use super::program::ArgumentBytes;
use modelos_core::gpu::{Error, Result};

pub const MAX_ROWS: usize = 8;
pub const CONV_BYTES: usize = 49;
pub const AB_BYTES: usize = 68;
pub const GROUP_BYTES: usize = 200;
pub const STEP_BYTES: usize = 312;
pub const CONV_KEY: &str = "24gdn_conv_l2_multi_kernelEPfPKfS4_S2_iifib";

pub struct Parameters<const N: usize>(ArgumentBytes<N>);
impl<const N: usize> Parameters<N> {
    pub fn bytes(&self) -> &[u8] {
        self.0.call(0, [1, 1, 1]).parameters
    }
}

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
    pub fn parameters(&self) -> Parameters<CONV_BYTES> {
        let mut a = ArgumentBytes::new();
        for v in [self.history, self.qkv, self.weight, self.output] {
            a.wide(v);
        }
        for v in [self.channels, self.qk_heads, self.eps, self.first] {
            a.word(v);
        }
        a.byte(u8::from(self.commit));
        Parameters(a)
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
    pub fn parameters(&self) -> Parameters<AB_BYTES> {
        let mut a = ArgumentBytes::new();
        for v in [
            self.mixed,
            self.alpha_weight,
            self.beta_weight,
            self.dt,
            self.ssm_a,
            self.gate,
            self.beta,
        ] {
            a.wide(v);
        }
        for v in [self.hidden, self.heads, self.rows] {
            a.word(v);
        }
        Parameters(a)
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
    pub fn parameters(&self) -> Parameters<STEP_BYTES> {
        let mut a = ArgumentBytes::new();
        a.wide(self.state);
        a.wide(self.convolved);
        a.word(self.channels);
        for v in [self.gate, self.beta, self.z, self.gamma] {
            a.wide(v);
        }
        a.word(self.eps);
        a.wide(self.output);
        for v in [self.key_heads, self.value_heads, self.rows] {
            a.word(v);
        }
        a.wide(self.keep);
        a.word(self.first_output);
        a.wide(self.q8_output);
        for v in self.groups.state {
            a.wide(v);
        }
        for v in self.groups.keep {
            a.wide(v);
        }
        for v in self.groups.first {
            a.word(v as u32);
        }
        for v in self.groups.rows {
            a.word(v as u32);
        }
        a.word(self.groups.count as u32);
        // GdnGroups is aligned to eight bytes, including its final padding.
        a.word(0);
        Parameters(a)
    }
}

/// The source wrapper's exact 1..6 columns and generic eight-column entry.
pub fn ab_key(rows: u32) -> Result<&'static str> {
    Ok(match rows {
        1 => "19gdn_ab_multi_kernelILi1ELb1EEEvPKfPKtS6_S4_S4_PfS7_iii",
        2 => "19gdn_ab_multi_kernelILi2ELb1EEEvPKfPKtS6_S4_S4_PfS7_iii",
        3 => "19gdn_ab_multi_kernelILi3ELb1EEEvPKfPKtS6_S4_S4_PfS7_iii",
        4 => "19gdn_ab_multi_kernelILi4ELb1EEEvPKfPKtS6_S4_S4_PfS7_iii",
        5 => "19gdn_ab_multi_kernelILi5ELb1EEEvPKfPKtS6_S4_S4_PfS7_iii",
        6 => "19gdn_ab_multi_kernelILi6ELb1EEEvPKfPKtS6_S4_S4_PfS7_iii",
        7 | 8 => "19gdn_ab_multi_kernelILi8ELb0EEEvPKfPKtS6_S4_S4_PfS7_iii",
        _ => return Err(Error::Invalid),
    })
}
/// These template booleans are the original ALL_OUT and Q8-output variants;
/// `keep` and group state remain device operands, not host accept decisions.
pub fn step_key(all_output: bool, q8_output: bool) -> &'static str {
    match (all_output, q8_output) {
        (false, false) => "26gdn_step_norm_multi_kernelILb0ELb0EEEvPfPKfiS5_S5_S5_S5_fS3_iiiPKiiPNS1_6GdnQ81ENS0_9GdnGroupsE",
        (true, false) => "26gdn_step_norm_multi_kernelILb1ELb0EEEvPfPKfiS5_S5_S5_S5_fS3_iiiPKiiPNS1_6GdnQ81ENS0_9GdnGroupsE",
        (false, true) => "26gdn_step_norm_multi_kernelILb0ELb1EEEvPfPKfiS5_S5_S5_S5_fS3_iiiPKiiPNS1_6GdnQ81ENS0_9GdnGroupsE",
        (true, true) => "26gdn_step_norm_multi_kernelILb1ELb1EEEvPfPKfiS5_S5_S5_S5_fS3_iiiPKiiPNS1_6GdnQ81ENS0_9GdnGroupsE",
    }
}

#[cfg(test)]
#[path = "native_gdn_tests.rs"]
mod tests;
