// SPDX-License-Identifier: MIT
//! Original native MoE routing ABI. The graph supplies dataflow; Join and the
//! common engine retain Expert transfers, CPU work and publication ownership.
use modelos_core::gpu::program::{Launch, Recipe};
use modelos_core::{
    gpu::{Error, Result},
    memory::state::transfer::MappedRange,
};
#[derive(Clone, Copy)]
pub struct GroupTables<'a> {
    pub(crate) pointers: MappedRange<'a>,
    pub(crate) starts: MappedRange<'a>,
    pub(crate) counts: MappedRange<'a>,
    pub(crate) tokens: MappedRange<'a>,
    pub(crate) destinations: MappedRange<'a>,
}

/// Strata's verify window plan (`resident_plan`, `verify_kernels.cu`): when
/// every routed Expert of a layer is in the residency table, the layer's
/// group tables (counts, starts, destinations, tokens, pointers) are written
/// on the device, in the pool's layout and order. Otherwise the plan is left
/// empty and `plan_err` is set, and the host plans the layer.
pub const RESIDENT_PLAN_KEY: u32 = 301;

#[cfg(test)]
#[path = "native_moe_tests.rs"]
mod tests;

pub const SWIGLU_KEY: u32 = 265;
pub(crate) const SCALE_KEY: u32 = 266;
/// Original NativeExpertLayout, passed by value to grouped GU and down.
/// Dimensions, GGUF row sizes and blob offsets come from the Image catalogue.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct ExpertLayout {
    pub gu_type: u32,
    pub down_type: u32,
    pub hidden: u64,
    pub feed_forward: u64,
    pub gu_row: u64,
    pub down_row: u64,
    pub up_offset: u64,
    pub down_offset: u64,
    pub bytes: u64,
    pub tail_offset: u64,
    pub hadamard: u32,
    pub signs: u64,
}
impl ExpertLayout {
    pub(crate) fn from_format(f: &super::Format) -> Self {
        Self {
            gu_type: f.gu_type,
            down_type: f.down_type,
            hidden: u64::from(f.n),
            feed_forward: u64::from(f.ff),
            gu_row: f.gu_row,
            down_row: f.down_row,
            up_offset: f.up,
            down_offset: f.down,
            bytes: f.bytes,
            ..Self::default()
        }
    }

}
/// `entries` names token ids for GU and destination ids for down. The input
/// is respectively the mixed Q8_1 rows or the grouped hidden Q8_1 rows.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Grouped {
    pub pointers: u64,
    pub starts: u64,
    pub counts: u64,
    pub entries: u64,
    pub input: u64,
    pub layout: ExpertLayout,
    pub output: u64,
}
impl Grouped {
    pub(crate) fn parameters(&self) -> Launch<256> {
        self.parameters_with(None)
    }
    /// `up` follows the output (gate) pointer for the wide gate/up kernel.
    pub(crate) fn parameters_with(&self, up: Option<u64>) -> Launch<256> {
        Recipe::arguments::<256>([
            (8, self.pointers), (8, self.starts), (8, self.counts),
            (8, self.entries), (8, self.input), (4, (self.layout.gu_type) as u64),
            (4, (self.layout.down_type) as u64), (8, self.layout.hidden), (8, self.layout.feed_forward),
            (8, self.layout.gu_row), (8, self.layout.down_row), (8, self.layout.up_offset),
            (8, self.layout.down_offset), (8, self.layout.bytes), (8, self.layout.tail_offset),
            (4, (self.layout.hadamard) as u64), (8, self.layout.signs), (8, self.output),
        ].into_iter().chain(up.map(|up| (8, up))))
    }
}
pub(crate) fn grouped_gu_key(kind: u32) -> Result<u32> {
    Ok(match kind {
        18 => 267,
        21 => 269,
        22 => 271,
        23 => 273,
        _ => return Err(Error::Unsupported),
    })
}
pub(crate) fn grouped_down_key(kind: u32) -> Result<u32> {
    Ok(match kind {
        20 => 275,
        42 => 277,
        _ => return Err(Error::Unsupported),
    })
}

#[cfg(test)]
#[path = "native_grouped_tests.rs"]
mod grouped_tests;

pub(crate) const COMBINE_KEY: u32 = 279;
/// Qwen4-35B-A3B (n = 2048, top_k = 8) decode kernels, found by name in the
/// Image: gate/up as separate full-warp kernels, the Q4_K down, the top-8 combine
/// and the n = 2048 PLE post-ops, decode and prompt batch forms. Flash-Next keeps its fixed keys above.
pub(crate) const QWEN4_KERNELS: [&[&str]; 13] = [
    &[QWEN4_GU], &["native_gu_multi_kernelILi23ELb0ELb1E"], &[QWEN4_DOWN], &["native_down_multi_kernelILi12ELb1E"],
    &[QWEN4_COMBINE], &["qwen4_ple_cu", "gate_kernel"], &["qwen4_ple_cu", "broadcast_kernel"],
    &["qwen4_ple_cu", "conv_residual_kernel"], &["qwen4_ple_cu", "history_advance_kernel"],
    &["qwen4_ple_cu", "rms_rep_kernel"], &["qwen4_ple_cu", "broadcast_batch_kernel"],
    &["qwen4_ple_cu", "conv_residual_batch_kernel"], &["qwen4_ple_cu", "history_batch_kernel"],
];
const QWEN4_GU: &str = "native_gu_multi_kernelILi23ELb0ELb0E";
const QWEN4_DOWN: &str = "native_down_multi_kernelILi12ELb0E";
const QWEN4_COMBINE: &str = "combine_k8_vec4";
/// The wide path writes gate and up as floats ahead of the Q8_1 rows.
pub(crate) fn wide(g: &super::weights::Geometry) -> bool {
    g.n == 2048
}
/// Bytes of the grouped hidden scratch for `rows` tokens.
pub(crate) fn hidden_bytes(g: &super::weights::Geometry, rows: u32) -> u64 {
    let entries = u64::from(rows) * u64::from(g.top_k);
    super::native_mmvq::q8_bytes(g.ff * rows) * u64::from(g.top_k)
        + if wide(g) { 8 * entries * u64::from(g.ff) } else { 0 }
}
pub(crate) fn combine_role(prompt: &super::prompt::Prompt<'_>, g: &super::weights::Geometry) -> Result<u32> {
    if g.top_k == 10 { return Ok(COMBINE_KEY); }
    prompt.find(&[QWEN4_COMBINE]).ok_or(Error::Missing)
}
/// The recipes name the fixed n = 2560 PLE post-op kernels; an n = 2048 Image
/// runs the same-named kernels built from the qwen4 PLE source instead.
pub(crate) fn ple_role<'a>(prompt: &super::prompt::Prompt<'a>, g: &super::weights::Geometry, role: &'a [u8]) -> Result<&'a [u8]> {
    const KERNELS: [&str; 8] = ["rms_rep_kernel", "gate_kernel", "broadcast_batch_kernel", "broadcast_kernel",
        "conv_residual_batch_kernel", "conv_residual_kernel", "history_batch_kernel", "history_advance_kernel"];
    if !wide(g) { return Ok(role); }
    let name = (0..prompt.kernels()).find(|&i| prompt.program_role(i) == role)
        .and_then(|i| prompt.kernel(i)).map_or("", |e| e.name);
    if !name.contains("native_ple_postops_cu") && !name.contains("6_ple_cu") { return Ok(role); }
    let kernel = KERNELS.iter().find(|k| name.contains(**k)).ok_or(Error::Missing)?;
    prompt.find(&["qwen4_ple_cu", kernel]).map(|i| prompt.program_role(i)).ok_or(Error::Missing)
}
pub(crate) const EXPERT_QUANTIZE_KEY: u32 = 287;
#[cfg(test)]
#[path = "native_ffn_tests.rs"]
mod ffn_tests;
