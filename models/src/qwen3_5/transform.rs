// SPDX-License-Identifier: MIT
//! Original Q/K Gemma RMSNorm + partial MRoPE/gate and attention gating ABIs.
use super::{Invocation, Op};
use modelos_core::gpu::{Error, Result};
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
    pub fn build_rope(
        &self,
        rows: u32,
        b: RopeBuffers<'_>,
    ) -> Result<Invocation<128, Op>> {
        let q = self
            .query_heads
            .checked_mul(self.head_dim)
            .ok_or(Error::Bounds)?;
        let k = self
            .kv_heads
            .checked_mul(self.head_dim)
            .ok_or(Error::Bounds)?;
        let qg = q.checked_mul(2).ok_or(Error::Bounds)?;
        let packed = qg
            .checked_add(k.checked_mul(2).ok_or(Error::Bounds)?)
            .ok_or(Error::Bounds)?;
        let strides = [packed, packed, q, k, q, self.rotary_dim, 0];
        let addresses = [
            b.query_gate.address(),
            b.key.address(),
            b.query_output.address(),
            b.key_output.address(),
            b.gate.address(),
            b.query_weight.address(),
            b.key_weight.address(),
            b.cos_sin.address(),
            b.positions.address(),
        ];
        let mut p = Invocation {
            op: Op::QkRopeGate,
            data: [0; 128],
            used: 120,
            grid: [
                rows,
                self.query_heads
                    .checked_add(self.kv_heads)
                    .ok_or(Error::Bounds)?,
                1,
            ],
            block: [self.threads, 1, 1],
            shared: self.shared,
        };
        for (i, address) in addresses.into_iter().enumerate() {
            p.wide(i * 8, address);
        }
        for (i, stride) in strides.into_iter().enumerate() {
            p.word(72 + 4 * i, stride);
        }
        Ok(p)
    }
    /// The model stages positions in [0,cache_rows) and axis_map in [0,3)
    /// through its owner's retained aliases; no device readback is required.
    pub fn build(
        &self,
        rows: u32,
        s: QkStrides,
        b: QkBuffers<'_>,
    ) -> Result<Invocation<128, Op>> {
        let addresses = [
            b.query_gate.address(),
            b.key.address(),
            b.query_output.address(),
            b.key_output.address(),
            b.gate.address(),
            b.query_weight.address(),
            b.key_weight.address(),
            b.cos_sin.address(),
            b.positions.address(),
            b.axis_map.address(),
        ];
        let mut p = Invocation {
            op: Op::QkRopeGate,
            data: [0; 128],
            used: 128,
            grid: [
                rows,
                self.query_heads
                    .checked_add(self.kv_heads)
                    .ok_or(Error::Bounds)?,
                1,
            ],
            block: [self.threads, 1, 1],
            shared: self.shared,
        };
        for (i, address) in addresses.into_iter().enumerate() {
            p.wide(i * 8, address);
        }
        for (i, stride) in [
            s.query_gate,
            s.key,
            s.query_output,
            s.key_output,
            s.gate,
            s.cos_sin,
            s.position_axis,
        ]
        .into_iter()
        .enumerate()
        {
            p.word(80 + 4 * i, stride);
        }
        // Four alignment bytes and two original null Triton scratch pointers.
        Ok(p)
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
        rows: u32,
        gate_row: u32,
        gate_head: u32,
        input: MappedRange<'_>,
        gate: MappedRange<'_>,
        output: MappedRange<'_>,
    ) -> Result<Invocation<96, Op>> {
        let input = input.address();
        let output = output.address();
        let gate = gate.address();
        let mut p = Invocation {
            op: Op::SigmoidGate,
            data: [0; 96],
            used: 48,
            grid: [rows, self.hidden.div_ceil(self.tile), 1],
            block: [self.threads, 1, 1],
            shared: 0,
        };
        p.wide(0, output);
        p.wide(8, input);
        p.wide(16, gate);
        p.word(24, gate_row);
        p.word(28, gate_head);
        Ok(p)
    }
}
