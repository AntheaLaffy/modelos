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

/// One sequence's original GDN suffix, after its actual QKV and Z projections.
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
    All,
    Convolution,
    Gates,
    Recurrence,
}
impl super::Model<'_> {
    pub(in crate::flash) fn native_gdn_banked_phase_calls(
        &self,
        p: &Read<'_, '_>,
        groups: super::vocabulary::BankGroups<'_, '_>,
        roles: [u32; 3],
        phase: Phase,
        private: &[modelos_core::memory::state::transfer::MappedRange<'_>],
        operands: &[&modelos_core::gpu::page_tables::Mapping],
        sink: &mut dyn FnMut(super::program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        if groups.rows() != p.rows {
            return Err(Error::Invalid);
        }
        if p.keep.is_some() && groups.groups().iter().any(|g| g.rows != 1) {
            return Err(Error::Unsupported);
        }
        let geometry = self
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| Error::Invalid)?;
        let channels = geometry
            .hk
            .checked_mul(geometry.s)
            .and_then(|n| n.checked_mul(2))
            .and_then(|n| n.checked_add(geometry.zv))
            .ok_or(Error::Bounds)?;
        // Same per-slot slices as Verifier::record_window's batch_rec_ path.
        // Gates share the whole row matrix; state/history never crosses slots.
        for part in [Phase::Convolution, Phase::Gates, Phase::Recurrence] {
            if phase != Phase::All && phase != part {
                continue;
            }
            if part == Phase::Gates {
                self.native_gdn_phase_calls(
                    &Read { keep: None, ..*p },
                    roles,
                    part,
                    private,
                    operands,
                    sink,
                )?;
            } else {
                for group in groups.groups() {
                    let input = Read {
                        layer: p.layer,
                        rows: group.rows,
                        bank: group.bank,
                        mixed: group.slice(p.mixed, u64::from(geometry.n) * 4)?,
                        qkv: group.slice(p.qkv, u64::from(channels) * 4)?,
                        z: group.slice(p.z, u64::from(geometry.zv) * 4)?,
                        keep: p.keep,
                        convolved: group.slice(p.convolved, u64::from(channels) * 4)?,
                        gate: group.slice(p.gate, u64::from(geometry.hv) * 4)?,
                        beta: group.slice(p.beta, u64::from(geometry.hv) * 4)?,
                        output: group.slice(p.output, u64::from(geometry.zv) * 4)?,
                    };
                    self.native_gdn_phase_calls(&input, roles, part, private, operands, sink)?;
                }
            }
        }
        Ok(())
    }
    pub(in crate::flash) fn native_gdn_calls(
        &self,
        p: &Read<'_, '_>,
        roles: [u32; 3],
        private: &[modelos_core::memory::state::transfer::MappedRange<'_>],
        operands: &[&modelos_core::gpu::page_tables::Mapping],
        sink: &mut dyn FnMut(super::program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        self.native_gdn_phase_calls(p, roles, Phase::All, private, operands, sink)
    }
    pub(in crate::flash) fn native_gdn_phase_calls(
        &self,
        p: &Read<'_, '_>,
        roles: [u32; 3],
        phase: Phase,
        private: &[modelos_core::memory::state::transfer::MappedRange<'_>],
        operands: &[&modelos_core::gpu::page_tables::Mapping],
        sink: &mut dyn FnMut(super::program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        use modelos_core::memory::state::transfer::MappedRange;
        ab_key(p.rows)?;
        let weights = self.prompt().weights();
        let g = weights.geometry().map_err(|_| Error::Invalid)?;
        let channels =
            g.hk.checked_mul(g.s)
                .and_then(|n| n.checked_mul(2))
                .and_then(|n| n.checked_add(g.zv))
                .ok_or(Error::Bounds)?;
        if (g.n, g.hk, g.hv, g.s, g.conv, channels) != (2560, 16, 48, 128, 4, 10240)
            || p.layer >= g.layers
            || g.attention_interval < 2
            || p.layer % g.attention_interval == g.attention_interval - 1
            || p.keep.is_some() && p.rows != 1
        {
            return Err(Error::Unsupported);
        }
        fn view<'a>(r: MappedRange<'a>, n: u64) -> Result<MappedRange<'a>> {
            if n > r.bytes() {
                return Err(Error::Bounds);
            }
            MappedRange::new(r.mapping(), r.address() - r.mapping().virtual_address(), n)
        }
        let tensor = |role, ne0, ne1, kind| {
            let w = weights.tensor(p.layer, role).map_err(|_| Error::Invalid)?;
            if (w.ne0, w.ne1.max(1), w.kind) != (ne0, ne1, kind) {
                return Err(Error::Invalid);
            }
            super::program::locate(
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
        let (address, n) = super::state::gdn_layer(raw, ordinal).map_err(|_| Error::Invalid)?;
        let state = self.bank_operand(p.bank, address, n)?;
        let at = weights.state().map_err(|_| Error::Invalid)?.gdn_conv_offset;
        let recurrent = u64::from(g.hv) * u64::from(g.s) * u64::from(g.s) * 4;
        let history = u64::from(channels) * u64::from(g.conv - 1) * 4;
        if at < recurrent
            || at
                .checked_add(history)
                .is_none_or(|end| end > state.bytes())
        {
            return Err(Error::Bounds);
        }
        let rows = u64::from(p.rows);
        let mixed = view(p.mixed, rows * u64::from(g.n) * 4)?;
        let qkv = view(p.qkv, rows * u64::from(channels) * 4)?;
        let z = view(p.z, rows * u64::from(g.zv) * 4)?;
        let keep = p.keep.map(|r| view(r, 4)).transpose()?;
        let h = view(p.convolved, rows * u64::from(channels) * 4)?;
        let gate = view(p.gate, rows * u64::from(g.hv) * 4)?;
        let beta = view(p.beta, rows * u64::from(g.hv) * 4)?;
        let output = view(p.output, rows * u64::from(g.zv) * 4)?;
        let mut reads = [
            mixed,
            qkv,
            z,
            alpha,
            beta_weight,
            conv_weight,
            norm,
            dt,
            ssm_a,
            state,
        ];
        let writes = [h, gate, beta, output, state];
        let nw = if let Some(keep) = keep {
            reads[9] = keep;
            5
        } else {
            4
        };
        super::mmq::aliases(&reads, &writes[..nw], private, operands)?;
        let ab = Ab {
            mixed: mixed.address(),
            alpha_weight: alpha.address(),
            beta_weight: beta_weight.address(),
            dt: dt.address(),
            ssm_a: ssm_a.address(),
            gate: gate.address(),
            beta: beta.address(),
            hidden: g.n,
            heads: g.hv,
            rows: p.rows,
        }
        .parameters();
        if matches!(phase, Phase::All | Phase::Gates) {
            sink(ab.0.call_with(roles[0], [g.hv, 1, 1], [64, 1, 1], 0))?;
        }
        let conv = Conv {
            history: state.address() + at,
            qkv: qkv.address(),
            weight: conv_weight.address(),
            output: h.address(),
            channels,
            qk_heads: 2 * g.hk,
            eps: g.eps.to_bits(),
            first: 0,
            commit: keep.is_some(),
        }
        .parameters();
        if matches!(phase, Phase::All | Phase::Convolution) {
            sink(
                conv.0
                    .call_with(roles[1], [channels / 128, p.rows, 1], [128, 1, 1], 0),
            )?;
        }
        let step = Step {
            state: state.address(),
            convolved: h.address(),
            channels,
            gate: gate.address(),
            beta: beta.address(),
            z: z.address(),
            gamma: norm.address(),
            eps: g.eps.to_bits(),
            output: output.address(),
            key_heads: g.hk,
            value_heads: g.hv,
            rows: p.rows,
            keep: keep.map_or(0, |r| r.address()),
            ..Step::default()
        }
        .parameters();
        if matches!(phase, Phase::All | Phase::Recurrence) {
            sink(step.0.call_with(roles[2], [g.hv, 1, 1], [128, 4, 1], 0))?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "native_gdn_tests.rs"]
mod tests;
