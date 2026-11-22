// SPDX-License-Identifier: MIT
//! Original Q/K Gemma RMSNorm + partial MRoPE/gate and attention gating ABIs.
use super::{Invocation, Op};
use modelos_core::gpu::{Error, Result};
use modelos_core::memory::state::transfer::MappedRange;
fn span(rows: u32, stride: u32, width: u32) -> Result<u64> {
    if rows == 0 || width == 0 || stride < width || stride > i32::MAX as u32 {
        return Err(Error::Bounds);
    }
    (rows as u64 - 1)
        .checked_mul(stride as u64)
        .and_then(|n| n.checked_add(width as u64))
        .ok_or(Error::Bounds)
}
fn view(v: MappedRange<'_>, elements: u64, width: u64) -> Result<u64> {
    if v.address() % width != 0 || elements.checked_mul(width).is_none_or(|n| n > v.bytes()) {
        return Err(Error::Bounds);
    }
    Ok(v.address())
}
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
        cache_rows: u32,
        b: RopeBuffers<'_>,
    ) -> Result<Invocation<128>> {
        if self.query_heads == 0
            || self.kv_heads == 0
            || self.head_dim == 0
            || self.rotary_dim == 0
            || self.rotary_dim % 2 != 0
            || self.rotary_dim >= self.head_dim
            || cache_rows == 0
            || self.threads == 0
            || self.threads > 1024
        {
            return Err(Error::Bounds);
        }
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
        let widths = [qg, k, q, k, q];
        for (stride, width) in strides[..5].iter().zip(widths) {
            if span(rows, *stride, width)? > i32::MAX as u64 {
                return Err(Error::Bounds);
            }
        }
        let addresses = [
            view(b.query_gate, span(rows, packed, qg)?, 2)?,
            view(b.key, span(rows, packed, k)?, 2)?,
            view(b.query_output, span(rows, q, q)?, 2)?,
            view(b.key_output, span(rows, k, k)?, 2)?,
            view(b.gate, span(rows, q, q)?, 2)?,
            view(b.query_weight, self.head_dim as u64, 2)?,
            view(b.key_weight, self.head_dim as u64, 2)?,
            view(
                b.cos_sin,
                span(cache_rows, self.rotary_dim, self.rotary_dim)?,
                2,
            )?,
            view(b.positions, rows as u64, 8)?,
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
        cache_rows: u32,
        s: QkStrides,
        b: QkBuffers<'_>,
    ) -> Result<Invocation<128>> {
        if self.query_heads == 0
            || self.kv_heads == 0
            || self.head_dim == 0
            || self.rotary_dim == 0
            || self.rotary_dim % 2 != 0
            || self.rotary_dim >= self.head_dim
            || s.position_axis < rows
            || self.threads == 0
            || self.threads > 1024
            || cache_rows == 0
        {
            return Err(Error::Bounds);
        }
        let query = self
            .query_heads
            .checked_mul(self.head_dim)
            .ok_or(Error::Bounds)?;
        let key = self
            .kv_heads
            .checked_mul(self.head_dim)
            .ok_or(Error::Bounds)?;
        let query_gate = query.checked_mul(2).ok_or(Error::Bounds)?;
        // This original entry multiplies token/row strides as signed i32.
        for (stride, width) in [
            (s.query_gate, query_gate),
            (s.key, key),
            (s.query_output, query),
            (s.key_output, key),
            (s.gate, query),
        ] {
            if span(rows, stride, width)? > i32::MAX as u64 {
                return Err(Error::Bounds);
            }
        }
        let positions = 2u64
            .checked_mul(s.position_axis as u64)
            .and_then(|n| n.checked_add(rows as u64))
            .ok_or(Error::Bounds)?;
        if s.position_axis > i32::MAX as u32 {
            return Err(Error::Bounds);
        }
        let addresses = [
            view(b.query_gate, span(rows, s.query_gate, query_gate)?, 2)?,
            view(b.key, span(rows, s.key, key)?, 2)?,
            view(b.query_output, span(rows, s.query_output, query)?, 2)?,
            view(b.key_output, span(rows, s.key_output, key)?, 2)?,
            view(b.gate, span(rows, s.gate, query)?, 2)?,
            view(b.query_weight, self.head_dim as u64, 2)?,
            view(b.key_weight, self.head_dim as u64, 2)?,
            view(b.cos_sin, span(cache_rows, s.cos_sin, self.rotary_dim)?, 4)?,
            view(b.positions, positions, 8)?,
            view(b.axis_map, self.rotary_dim as u64 / 2, 8)?,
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
    ) -> Result<Invocation> {
        if self.hidden == 0
            || self.head_dim == 0
            || self.hidden % self.head_dim != 0
            || self.tile == 0
            || self.threads == 0
            || self.threads > 1024
            || gate_head < self.head_dim
            || gate_head > i32::MAX as u32
        {
            return Err(Error::Bounds);
        }
        let width = (self.hidden / self.head_dim - 1)
            .checked_mul(gate_head)
            .and_then(|n| n.checked_add(self.head_dim))
            .ok_or(Error::Bounds)?;
        let dense = span(rows, self.hidden, self.hidden)?;
        let input = view(input, dense, 2)?;
        let output = view(output, dense, 2)?;
        let gate = view(gate, span(rows, gate_row, width)?, 2)?;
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
