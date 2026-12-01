// SPDX-License-Identifier: MIT
//! Original Q/K Gemma RMSNorm + partial MRoPE/gate and attention gating ABIs.
use super::{Invocation, Op};
use super::gate::frame;
use modelos_core::gpu::{program::Recipe, Result};
use modelos_core::memory::state::transfer::MappedRange;
pub struct QkRope {
    /// Selected original constexpr geometry: BF16, gate, partial rotary,
    /// Gemma weight shift +1 and the recorded epsilon; each builder names its position/cache ABI.
    pub query_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub rotary_dim: u32,
    pub threads: u32,
    pub shared: u32,
}
pub struct QkStrides {
    pub query_gate: u32,
    pub key: u32,
    pub query_output: u32,
    pub key_output: u32,
    pub gate: u32,
    pub cos_sin: u32,
    pub position_axis: u32,
}
pub struct QkBuffers<'a> {
    pub query_gate: MappedRange<'a>,
    pub key: MappedRange<'a>,
    pub query_output: MappedRange<'a>,
    pub key_output: MappedRange<'a>,
    pub gate: MappedRange<'a>,
    pub query_weight: MappedRange<'a>,
    pub key_weight: MappedRange<'a>,
    pub cos_sin: MappedRange<'a>,
    pub positions: MappedRange<'a>,
    pub axis_map: MappedRange<'a>,
}
/// Original MTP entry uses one-dimensional positions and a BF16 RoPE table.
pub struct RopeBuffers<'a> {
    pub query_gate: MappedRange<'a>,
    pub key: MappedRange<'a>,
    pub query_output: MappedRange<'a>,
    pub key_output: MappedRange<'a>,
    pub gate: MappedRange<'a>,
    pub query_weight: MappedRange<'a>,
    pub key_weight: MappedRange<'a>,
    pub cos_sin: MappedRange<'a>,
    pub positions: MappedRange<'a>,
}
impl QkRope {
    /// Dense original MTP QKV layout, Gemma shift +1, epsilon1e-6,
    /// BF16 partial rotary cache and one position per live token.
    pub fn build_rope(&self, recipe: &Recipe<'_>, rows: u32, b: RopeBuffers<'_>) -> Result<Invocation<128, Op>> {
        let args = [self.query_heads.into(), self.kv_heads.into(), self.head_dim.into(), self.rotary_dim.into()];
        let operands = [b.query_gate, b.key, b.query_output, b.key_output, b.gate, b.query_weight, b.key_weight, b.cos_sin, b.positions];
        self.frame(recipe, b"rope_mtp", &args, &operands, rows)
    }
    /// The model stages positions in [0,cache_rows) and axis_map in [0,3)
    /// through its owner's retained aliases; no device readback is required.
    pub fn build(&self, recipe: &Recipe<'_>, rows: u32, s: QkStrides, b: QkBuffers<'_>) -> Result<Invocation<128, Op>> {
        let args = [s.query_gate, s.key, s.query_output, s.key_output, s.gate, s.cos_sin, s.position_axis].map(i64::from);
        let operands = [b.query_gate, b.key, b.query_output, b.key_output, b.gate, b.query_weight, b.key_weight, b.cos_sin, b.positions, b.axis_map];
        self.frame(recipe, b"rope_packed", &args, &operands, rows)
    }
    fn frame(&self, recipe: &Recipe<'_>, entry: &[u8], args: &[i64], operands: &[MappedRange<'_>], rows: u32) -> Result<Invocation<128, Op>> {
        let grid = [rows, self.query_heads + self.kv_heads, 1];
        frame(recipe, entry, Op::QkRopeGate, args, operands, (grid, [self.threads, 1, 1], self.shared))
    }
}
pub struct SigmoidGate {
    pub hidden: u32,
    pub head_dim: u32,
    pub tile: u32,
    pub threads: u32,
}
impl SigmoidGate {
    pub fn build(
        &self,
        recipe: &Recipe<'_>,
        rows: u32,
        gate_row: u32,
        gate_head: u32,
        input: MappedRange<'_>,
        gate: MappedRange<'_>,
        output: MappedRange<'_>,
    ) -> Result<Invocation<96, Op>> {
        let grid = [rows, self.hidden.div_ceil(self.tile), 1];
        frame(recipe, b"sigmoid_gate", Op::SigmoidGate, &[gate_row.into(), gate_head.into()], &[output, input, gate], (grid, [self.threads, 1, 1], 0))
    }
}
