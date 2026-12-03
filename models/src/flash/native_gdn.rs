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
    pub fn parameters(&self) -> ArgumentBytes<CONV_BYTES> {
        let mut bytes = ArgumentBytes::new();
        bytes.wide(self.history);
        bytes.wide(self.qkv);
        bytes.wide(self.weight);
        bytes.wide(self.output);
        bytes.word(self.channels);
        bytes.word(self.qk_heads);
        bytes.word(self.eps);
        bytes.word(self.first);
        bytes.byte(u8::from(self.commit));
        bytes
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
    pub fn parameters(&self) -> ArgumentBytes<AB_BYTES> {
        let mut bytes = ArgumentBytes::new();
        bytes.wide(self.mixed);
        bytes.wide(self.alpha_weight);
        bytes.wide(self.beta_weight);
        bytes.wide(self.dt);
        bytes.wide(self.ssm_a);
        bytes.wide(self.gate);
        bytes.wide(self.beta);
        bytes.word(self.hidden);
        bytes.word(self.heads);
        bytes.word(self.rows);
        bytes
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
    pub fn parameters(&self) -> ArgumentBytes<STEP_BYTES> {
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
        a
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

/// Original GDN suffix over the shared QKV/Z rows and their state-bank groups.
/// `keep`, when present, is a retained device word initialized to one before
/// the solo self-commit launch. Verification supplies no keep word.
#[derive(Clone, Copy)]
pub(in crate::flash) struct Read<'a, 'b> {
    pub layer: u32,
    pub rows: u32,
    pub bank: &'b modelos_core::image::BankBinding<'a>,
    pub mixed: modelos_core::memory::state::transfer::MappedRange<'a>,
    pub qkv: modelos_core::memory::state::transfer::MappedRange<'a>,
    pub z: modelos_core::memory::state::transfer::MappedRange<'a>,
    pub keep: Option<modelos_core::memory::state::transfer::MappedRange<'a>>,
    pub convolved: modelos_core::memory::state::transfer::MappedRange<'a>,
    pub gate: modelos_core::memory::state::transfer::MappedRange<'a>,
    pub beta: modelos_core::memory::state::transfer::MappedRange<'a>,
    pub output: modelos_core::memory::state::transfer::MappedRange<'a>,
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::flash) enum Phase {
    Convolution,
    Gates,
    Recurrence,
}
impl super::Model<'_> {
    pub(in crate::flash) fn native_gdn_banked_phase_calls(
        &self,
        p: &Read<'_, '_>,
        groups: super::vocabulary::BankGroups<'_, '_>,
        roles: [&crate::flash::program::Entry<'_>; 3],
        phase: Phase,
        operands: &[&modelos_core::gpu::page_tables::Mapping],
        sink: &mut dyn FnMut(super::program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        ab_key(p.rows)?;
        let weights = self.prompt().weights();
        let g = self.prompt().weights().geometry();
        let channels = g.channels().ok_or(Error::Bounds)?;
        let tensor = |role, ne0, ne1, kind| {
            let w = weights.tensor(p.layer, role).map_err(|_| Error::Invalid)?;
            modelos_core::image::retained_range(
                operands,
                w.data,
                u64::from(ne0) * u64::from(ne1) * if kind == 0 { 4 } else { 2 },
            )
        };
        let alpha = tensor(11, g.n, g.hv, 30)?;
        let beta_weight = tensor(12, g.n, g.hv, 30)?;
        let conv_weight = tensor(13, g.conv, channels, 0)?;
        let norm = tensor(14, g.s, 1, 0)?;
        let dt = tensor(15, g.hv, 1, 0)?;
        let ssm_a = tensor(16, g.hv, 1, 0)?;
        let raw = self.state().map_err(|_| Error::Invalid)?;
        let ordinal = p.layer - p.layer / g.attention_interval;
        let (address, n) = raw.gdn_layer(ordinal);
        let state = p.bank.range(address, n).map_err(|_| Error::Invalid)?;
        let at = weights.state().map_err(|_| Error::Invalid)?.gdn_conv_offset;
        let ab = Ab {
            mixed: p.mixed.address(),
            alpha_weight: alpha.address(),
            beta_weight: beta_weight.address(),
            dt: dt.address(),
            ssm_a: ssm_a.address(),
            gate: p.gate.address(),
            beta: p.beta.address(),
            hidden: g.n,
            heads: g.hv,
            rows: p.rows,
        }
        .parameters();
        if phase == Phase::Gates {
            sink(ab.call_with(roles[0], [g.hv, 1, 1], [64, 1, 1], 0))?;
        }
        use super::program::{RowPatch, RowValue::*};
        if phase == Phase::Convolution {
            // A fixed launch per global row. The original ABI indexes both
            // QKV and output by the request-local first scalar.
            for row in 0..p.rows {
                let group = groups.row(row);
                let state = group.bank.range(address, n).map_err(|_| Error::Invalid)?;
                let patches = [
                    RowPatch { offset: 8, row, value: First, scale: u64::from(channels) * 4 },
                    RowPatch { offset: 24, row, value: First, scale: u64::from(channels) * 4 },
                    RowPatch { offset: 40, row, value: Local, scale: 1 << 32 },
                ];
                let conv = Conv {
                    history: state.address() + at,
                    qkv: p.qkv.address() + u64::from(group.first) * u64::from(channels) * 4,
                    weight: conv_weight.address(),
                    output: p.convolved.address() + u64::from(group.first) * u64::from(channels) * 4,
                    channels, qk_heads: 2 * g.hk, eps: g.eps.to_bits(),
                    first: row - group.first, commit: p.keep.is_some(),
                }.parameters();
                sink(conv.call_with(roles[1], [channels / 128, 1, 1], [128, 1, 1], 0)
                    .state(group.bank, &[0]).row(row).patch(&patches))?;
            }
        }
        if phase == Phase::Recurrence {
            // GdnGroups has no count guard. Supply a valid bank at every fixed
            // grid.y entry; zero-width entries perform no recurrence or store.
            let mut table = Groups { count: p.rows as i32, ..Groups::default() };
            let mut patches = [RowPatch { offset: 0, row: 0, value: State, scale: 1 }; MAX_ROWS + MAX_ROWS / 2];
            for row in 0..p.rows {
                let group = groups.row(row);
                table.state[row as usize] = group.bank.range(address, n).map_err(|_| Error::Invalid)?.address();
                table.keep[row as usize] = p.keep.map_or(0, |r| r.address());
                table.first[row as usize] = row as i32;
                table.rows[row as usize] = groups.row_value(row, ActiveRows) as i32;
                patches[row as usize] = RowPatch { offset: 112 + row as usize * 8, row, value: State, scale: 1 };
                if row % 2 == 0 {
                    patches[p.rows as usize + row as usize / 2] = RowPatch { offset: 272 + row as usize * 4, row, value: PairRows, scale: 1 };
                }
            }
            let step = Step {
                state: state.address(), convolved: p.convolved.address(), channels,
                gate: p.gate.address(), beta: p.beta.address(), z: p.z.address(),
                gamma: norm.address(), eps: g.eps.to_bits(), output: p.output.address(),
                key_heads: g.hk, value_heads: g.hv, rows: p.rows,
                keep: p.keep.map_or(0, |r| r.address()), groups: table, ..Step::default()
            }.parameters();
            sink(step.call_with(roles[2], [g.hv, p.rows, 1], [128, 4, 1], 0)
                .state(p.bank, &[0]).patch(&patches[..(p.rows + p.rows.div_ceil(2)) as usize]))?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "native_gdn_tests.rs"]
mod tests;
