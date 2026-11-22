// SPDX-License-Identifier: MIT
//! Address-free original compiled facts; the common Image selects Programs.
//! Launch geometry is a source witness. Runtime shapes still use the model's
//! checked leaf builders and the sole owner's admitted buffers/resources.
use super::{gdn, image::Schema, linear, norm, prefill, prefill_qkv, transform, Op};
use modelos_core::{
    gpu::{Error, Result},
    image::NativeDirectory,
};
const HEADER: usize = 16;
const RECORD: usize = 72;
fn word(data: &[u8], at: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(
        data.get(at..at.checked_add(4).ok_or(Error::Bounds)?)
            .ok_or(Error::Bounds)?
            .try_into()
            .map_err(|_| Error::Bounds)?,
    ))
}
#[derive(Clone, Copy)]
pub struct Spec {
    pub op: Op,
    pub program: u32,
    facts: [u32; 16],
}
impl Spec {
    pub fn launch_witness(&self) -> ([u32; 3], [u32; 3], u32) {
        (
            self.facts[..3].try_into().unwrap(),
            self.facts[3..6].try_into().unwrap(),
            self.facts[6],
        )
    }
    pub fn constants(&self) -> &[u32] {
        &self.facts[7..]
    }
}
pub struct Table<'a> {
    data: &'a [u8],
    count: u32,
}
impl<'a> Table<'a> {
    pub fn parse(data: &'a [u8], directory: NativeDirectory<'_>) -> Result<Self> {
        if data.get(..8) != Some(&b"MOSSPC01"[..]) || word(data, 8)? != 1 {
            return Err(Error::Invalid);
        }
        let count = word(data, 12)?;
        if HEADER.checked_add((count as usize).checked_mul(RECORD).ok_or(Error::Bounds)?)
            != Some(data.len())
        {
            return Err(Error::Bounds);
        }
        let s = Self { data, count };
        let mut kernels = 0;
        for p in directory.programs() {
            if !p.map_err(|_| Error::Invalid)?.function_only {
                kernels += 1;
            }
        }
        if count != kernels {
            return Err(Error::Invalid);
        }
        for i in 0..count {
            let spec = s.get(i)?;
            let p = directory
                .program(spec.program)
                .map_err(|_| Error::Invalid)?;
            let (grid, block, _) = spec.launch_witness();
            if p.function_only
                || grid.contains(&0)
                || block.contains(&0)
                || block
                    .iter()
                    .try_fold(1u64, |n, v| n.checked_mul(*v as u64))
                    .is_none_or(|n| n > 1024)
            {
                return Err(Error::Invalid);
            }
            for j in 0..i {
                if s.get(j)?.program == spec.program {
                    return Err(Error::Invalid);
                }
            }
        }
        Ok(s)
    }
    pub fn count(&self) -> u32 {
        self.count
    }
    pub fn get(&self, index: u32) -> Result<Spec> {
        if index >= self.count {
            return Err(Error::Bounds);
        }
        let at = HEADER + index as usize * RECORD;
        let mut facts = [0; 16];
        for (i, v) in facts.iter_mut().enumerate() {
            *v = word(self.data, at + 8 + i * 4)?;
        }
        Ok(Spec {
            op: Op::from_word(word(self.data, at)?)?,
            program: word(self.data, at + 4)?,
            facts,
        })
    }
    pub fn select(&self, op: Op, accept: impl Fn(&[u32]) -> bool) -> Result<Spec> {
        let mut result = None;
        for i in 0..self.count {
            let s = self.get(i)?;
            if s.op == op && accept(s.constants()) {
                if result.is_some() {
                    return Err(Error::Invalid);
                }
                result = Some(s);
            }
        }
        result.ok_or(Error::Unsupported)
    }
    pub fn unique(&self, op: Op) -> Result<Spec> {
        self.select(op, |_| true)
    }
    /// Query tiles belong to the selected original typed kernel factory.
    /// Decode16 has no causal mask; prefill64 carries MaskMode1 in its CUBIN.
    pub fn attention(&self, prefill: bool) -> Result<(Spec, u32)> {
        let (op, tile) = if prefill {
            (Op::PrefillAttention, 64)
        } else {
            (Op::PagedAttention, 16)
        };
        Ok((self.unique(op)?, tile))
    }
    /// Gate programs retain their witnessed row shape and factory. A decode
    /// WMMA entry is not a prefill substitute: its BF16 split partials differ.
    pub fn gate_matrix(&self, rows: u32, columns: u32, inner: u32) -> Result<Spec> {
        let mut result = None;
        for i in 0..self.count {
            let spec = self.get(i)?;
            let c = spec.constants();
            if matches!(spec.op, Op::GateMatrix | Op::GateTensor)
                && c[..2] == [columns, inner]
                && (c[4] == rows || (c[4] == 0 && rows == 16 && spec.op == Op::GateMatrix))
            {
                if result.is_some() {
                    return Err(Error::Invalid);
                }
                result = Some(spec);
            }
        }
        result.ok_or(Error::Unsupported)
    }
    pub fn gdn(&self, schema: &Schema<'_>) -> Result<([u32; 3], gdn::Specialization)> {
        let c = self.unique(Op::Convolution)?;
        let r = self.unique(Op::Recurrence)?;
        let n = self.unique(Op::GatedNorm)?;
        let (cc, rc, nc) = (c.constants(), r.constants(), n.constants());
        let [kh, vh, kd, vd, cw] = schema.linear_geometry()?;
        let channels = kh
            .checked_mul(kd)
            .and_then(|v| v.checked_mul(2))
            .and_then(|v| v.checked_add(vh.checked_mul(vd)?))
            .ok_or(Error::Bounds)?;
        if cc[1..6]
            != [
                schema.state_slots()?,
                cw,
                channels,
                vh.checked_mul(vd).ok_or(Error::Bounds)?,
                vh,
            ]
            || cc[6..8] != [1, 0]
            || rc[3..7] != [kh, vh, kd, vd]
            || rc[1] != kd
            || rc[7] != 20f32.to_bits()
            || rc[8] != 1
            || nc[0] != vd
            || nc[1] != 1
            || nc[3] != vd
            || nc[4] != 1
            || nc[5] != 26
        {
            return Err(Error::Unsupported);
        }
        Ok((
            [c.program, r.program, n.program],
            gdn::Specialization {
                key_heads: kh,
                value_heads: vh,
                key_dim: kd,
                value_dim: vd,
                conv_width: cw,
                state_slots: schema.state_slots()?,
                conv_tile: cc[0],
                recurrent_value_tile: rc[0],
                conv_threads: c.facts[3],
                recurrent_threads: r.facts[3],
                norm_threads: n.facts[3],
                recurrent_shared: r.facts[6],
                scale_bits: rc[2],
                epsilon_bits: nc[2],
            },
        ))
    }
    pub fn fp8_quant(
        &self,
        columns: u32,
        input_stride: u32,
    ) -> Result<(u32, linear::Quantization)> {
        let s = self.unique(Op::Fp8Quant)?;
        let c = s.constants();
        if c[3..5] != [0, 1] {
            return Err(Error::Unsupported);
        }
        Ok((
            s.program,
            linear::Quantization {
                columns,
                input_stride,
                block_columns: c[0],
                threads: s.facts[3],
                minimum_bits: c[1],
                maximum_bits: c[2],
            },
        ))
    }
    /// Bind the nine unchanged original prefill entry variants. These are leaf
    /// ABIs only; the owner still provides dense QKV, actual varlen tables and
    /// its complete layer/MLP/attention recipe before any executable Step.
    pub fn prefill(&self, schema: &Schema<'_>) -> Result<([u32; 9], prefill::Specialization)> {
        let ops = [
            Op::PrefillConvolution,
            Op::PrefillGating,
            Op::PrefillL2,
            Op::PrefillCumsum,
            Op::PrefillKkt,
            Op::PrefillRecompute,
            Op::PrefillState,
            Op::PrefillOutput,
            Op::PrefillNorm,
        ];
        let mut specs = [self.unique(ops[0])?; 9];
        for (i, op) in ops.into_iter().enumerate() {
            specs[i] = self.unique(op)?;
        }
        let [kh, vh, kd, vd, cw] = schema.linear_geometry()?;
        let packed = kh
            .checked_mul(kd)
            .and_then(|n| n.checked_mul(2))
            .and_then(|n| n.checked_add(vh.checked_mul(vd)?.checked_mul(2)?))
            .ok_or(Error::Bounds)?;
        let c = specs[0].constants();
        let g = specs[1].constants();
        let l = specs[2].constants();
        let u = specs[3].constants();
        let k = specs[4].constants();
        let r = specs[5].constants();
        let h = specs[6].constants();
        let o = specs[7].constants();
        let n = specs[8].constants();
        let chunk = k[3];
        let stride = vh
            .checked_mul(kd)
            .and_then(|n| n.checked_mul(vd))
            .ok_or(Error::Bounds)?;
        if c[2..6] != [packed - vh * vd, schema.state_slots()?, cw, packed]
            || g[0] != vh
            || g[2..7] != [1, 1f32.to_bits(), 20f32.to_bits(), 2 * vh, 2 * vh]
            || l[0] != kd
            || l[2] != kd
            || u[..3] != [vh, chunk, 4]
            || k[..7] != [vh, kh, kd, chunk, 16, 64, 3]
            || r[..8] != [vh, kh, kd, vd, chunk, 64, 64, 1]
            || h[..9] != [vh, kh, kd, vd, chunk, 32, 61, stride, 0]
            || o[..7] != [vh, kh, kd, vd, chunk, kd, 64]
            || o[8] != 3
            || n[0] != vd
            || n[2] != l[3]
            || n[3..9] != [vd, vh, 30, packed, vd, 0]
        {
            return Err(Error::Unsupported);
        }
        Ok((
            specs.map(|s| s.program),
            prefill::Specialization {
                key_heads: kh,
                value_heads: vh,
                key_dim: kd,
                value_dim: vd,
                conv_width: cw,
                state_slots: schema.state_slots()?,
                conv_tokens: c[0],
                conv_features: c[1],
                gating_heads: g[1],
                l2_rows: l[1],
                chunk,
                norm_rows: n[1],
                epsilon_bits: l[3],
                scale_bits: o[7],
                resources: specs.map(|s| prefill::Resources {
                    threads: s.facts[3],
                    shared: s.facts[6],
                }),
            },
        ))
    }
    pub fn prefill_qkv(&self, schema: &Schema<'_>) -> Result<(u32, prefill_qkv::Materialization)> {
        let s = self.unique(Op::PrefillQkv)?;
        let c = s.constants();
        let [kh, vh, kd, vd, _] = schema.linear_geometry()?;
        if kd != vd
            || kd == 0
            || kd > 512
            || c[..3] != [kh, vh, kd]
            || c[3] == 0
            || c[4] != kd.next_power_of_two()
            || c[5..8] != [1, 1, 1]
        {
            return Err(Error::Unsupported);
        }
        Ok((
            s.program,
            prefill_qkv::Materialization {
                key_heads: kh,
                value_heads: vh,
                dimension: kd,
                token_tile: c[3],
                threads: s.facts[3],
                shared: s.facts[6],
            },
        ))
    }
    pub fn fp8_vector(&self, columns: u32, inner: u32) -> Result<(u32, linear::Gemv)> {
        let s = self.select(Op::Fp8Gemv, |c| c[..2] == [columns, inner])?;
        let c = s.constants();
        Ok((
            s.program,
            linear::Gemv {
                inner,
                columns,
                output_tile: c[2],
                threads: s.facts[3],
                shared: s.facts[6],
            },
        ))
    }
    pub fn norm(&self, kind: norm::Kind) -> Result<(u32, norm::Norm)> {
        let s = self.unique(match kind {
            norm::Kind::Rms => Op::RmsNorm,
            norm::Kind::Residual => Op::ResidualNorm,
        })?;
        let c = s.constants();
        Ok((
            s.program,
            norm::Norm {
                columns: c[0],
                rows_per_cta: c[1],
                threads: s.facts[3],
                shared: s.facts[6],
                epsilon_bits: c[2],
            },
        ))
    }
    pub fn qk_rope(&self) -> Result<(u32, transform::QkRope)> {
        let s = self.unique(Op::QkRopeGate)?;
        let c = s.constants();
        // The existing original entry adapter supports this exact convention.
        if c[5] != 1f32.to_bits() || c[8] != 30 {
            return Err(Error::Unsupported);
        }
        Ok((
            s.program,
            transform::QkRope {
                query_heads: c[0],
                kv_heads: c[1],
                head_dim: c[2],
                rotary_dim: c[3],
                threads: s.facts[3],
                shared: s.facts[6],
            },
        ))
    }
    pub fn sigmoid_gate(&self) -> Result<(u32, transform::SigmoidGate)> {
        let s = self.unique(Op::SigmoidGate)?;
        let c = s.constants();
        if c[3] != 0 {
            return Err(Error::Unsupported);
        }
        Ok((
            s.program,
            transform::SigmoidGate {
                hidden: c[0],
                head_dim: c[1],
                tile: c[2],
                threads: s.facts[3],
            },
        ))
    }
}
