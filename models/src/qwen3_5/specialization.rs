// SPDX-License-Identifier: MIT
//! Address-free original compiled facts; the common Image selects Programs.
//! Launch geometry is a source witness. Runtime shapes still use the model's
//! checked leaf builders and the sole owner's admitted buffers/resources.
use super::{gdn, image::{word, Schema}, linear, norm, prefill, prefill_qkv, transform, Op};
use modelos_core::gpu::{Error, Result};
const HEADER: usize = 16;
const RECORD: usize = 72;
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
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        if data.get(..8) != Some(&b"MOSSPC01"[..]) || word(data, 8)? != 1 {
            return Err(Error::Invalid);
        }
        let count = word(data, 12)?;
        if HEADER.checked_add((count as usize).checked_mul(RECORD).ok_or(Error::Bounds)?)
            != Some(data.len())
        {
            return Err(Error::Bounds);
        }
        Ok(Self { data, count })
    }
    pub fn count(&self) -> u32 {
        self.count
    }
    pub fn get(&self, index: u32) -> Result<Spec> {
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
        for i in 0..self.count {
            let s = self.get(i)?;
            if s.op == op && accept(s.constants()) {
                return Ok(s);
            }
        }
        Err(Error::Unsupported)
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
        for i in 0..self.count {
            let spec = self.get(i)?;
            let c = spec.constants();
            if matches!(spec.op, Op::GateMatrix | Op::GateTensor)
                && c[..2] == [columns, inner]
                && (c[4] == rows || (c[4] == 0 && rows == 16 && spec.op == Op::GateMatrix))
            {
                return Ok(spec);
            }
        }
        Err(Error::Unsupported)
    }
    pub fn gdn(&self, schema: &Schema<'_>) -> Result<([u32; 3], gdn::Specialization)> {
        let c = self.unique(Op::Convolution)?;
        let r = self.unique(Op::Recurrence)?;
        let n = self.unique(Op::GatedNorm)?;
        let (cc, rc, nc) = (c.constants(), r.constants(), n.constants());
        let [kh, vh, kd, vd, cw] = schema.linear_geometry()?;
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
        let c = specs[0].constants();
        let g = specs[1].constants();
        let l = specs[2].constants();
        let chunk = specs[4].constants()[3];
        let o = specs[7].constants();
        let n = specs[8].constants();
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
        let [kh, vh, kd, _, _] = schema.linear_geometry()?;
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
#[cfg(test)]
mod tests {
    use super::{Op, Table};
    extern crate std;
    use std::{vec, vec::Vec};
    use crate::qwen3_5::norm::Kind;
    use modelos_core::gpu::Error;

    /// One record: op, program, then grid, block, shared and nine constants.
    fn record(op: Op, program: u32, grid: [u32; 3], block: [u32; 3], shared: u32, c: [u32; 9]) -> Vec<u8> {
        let mut words = vec![op as u32, program];
        words.extend(grid);
        words.extend(block);
        words.push(shared);
        words.extend(c);
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn table(records: &[Vec<u8>]) -> Vec<u8> {
        let mut data = b"MOSSPC01".to_vec();
        data.extend(1u32.to_le_bytes());
        data.extend((records.len() as u32).to_le_bytes());
        for r in records {
            data.extend(r);
        }
        data
    }

    fn simple(op: Op, program: u32, c: [u32; 9]) -> Vec<u8> {
        record(op, program, [1, 2, 3], [4, 5, 6], 7, c)
    }

    #[test]
    fn table_parse_checks_magic_version_and_exact_length() {
        let data = table(&[simple(Op::RmsNorm, 1, [0; 9])]);
        assert_eq!(Table::parse(&data).unwrap().count(), 1);
        assert!(matches!(Table::parse(&data[..data.len() - 1]), Err(Error::Bounds)));
        let mut long = data.clone();
        long.push(0);
        assert!(matches!(Table::parse(&long), Err(Error::Bounds)));
        let mut magic = data.clone();
        magic[7] = b'2';
        assert!(matches!(Table::parse(&magic), Err(Error::Invalid)));
        let mut version = data;
        version[8] = 2;
        assert!(matches!(Table::parse(&version), Err(Error::Invalid)));
        assert!(Table::parse(&[]).is_err());
    }

    #[test]
    fn spec_exposes_launch_witness_and_constants() {
        let data = table(&[simple(Op::SigmoidGate, 9, [10, 11, 12, 13, 14, 15, 16, 17, 18])]);
        let spec = Table::parse(&data).unwrap().get(0).unwrap();
        assert_eq!((spec.op, spec.program), (Op::SigmoidGate, 9));
        assert_eq!(spec.launch_witness(), ([1, 2, 3], [4, 5, 6], 7));
        assert_eq!(spec.constants(), &[10, 11, 12, 13, 14, 15, 16, 17, 18]);
    }

    #[test]
    fn get_rejects_unknown_ops_and_out_of_range_indices() {
        let mut bad = simple(Op::RmsNorm, 1, [0; 9]);
        bad[..4].copy_from_slice(&47u32.to_le_bytes());
        let data = table(&[bad]);
        let t = Table::parse(&data).unwrap();
        assert!(matches!(t.get(0), Err(Error::Unsupported)));
        assert!(t.get(1).is_err());
    }

    #[test]
    fn select_returns_first_accepted_op_and_unique_the_first_of_its_op() {
        let data = table(&[
            simple(Op::Fp8Gemv, 1, [8, 16, 0, 0, 0, 0, 0, 0, 0]),
            simple(Op::Fp8Gemv, 2, [32, 64, 0, 0, 0, 0, 0, 0, 0]),
        ]);
        let t = Table::parse(&data).unwrap();
        assert_eq!(t.unique(Op::Fp8Gemv).unwrap().program, 1);
        assert_eq!(t.select(Op::Fp8Gemv, |c| c[0] == 32).unwrap().program, 2);
        assert!(matches!(t.select(Op::Fp8Gemv, |c| c[0] == 99), Err(Error::Unsupported)));
        assert!(matches!(t.unique(Op::RmsNorm), Err(Error::Unsupported)));
    }

    #[test]
    fn attention_picks_the_decode_or_prefill_op_with_its_query_tile() {
        let data = table(&[simple(Op::PagedAttention, 3, [0; 9]), simple(Op::PrefillAttention, 4, [0; 9])]);
        let t = Table::parse(&data).unwrap();
        let (decode, tile) = t.attention(false).unwrap();
        assert_eq!((decode.program, tile), (3, 16));
        let (prefill, tile) = t.attention(true).unwrap();
        assert_eq!((prefill.program, tile), (4, 64));
    }

    #[test]
    fn gate_matrix_matches_columns_inner_and_rows() {
        // Constants: columns, inner, _, _, rows.
        let data = table(&[
            simple(Op::GateMatrix, 1, [100, 200, 0, 0, 0, 0, 0, 0, 0]),
            simple(Op::GateTensor, 2, [100, 200, 0, 0, 32, 0, 0, 0, 0]),
        ]);
        let t = Table::parse(&data).unwrap();
        // Rows 0 in the record stands for the 16-row decode kernel.
        assert_eq!(t.gate_matrix(16, 100, 200).unwrap().program, 1);
        assert_eq!(t.gate_matrix(32, 100, 200).unwrap().program, 2);
        assert!(matches!(t.gate_matrix(8, 100, 200), Err(Error::Unsupported)));
        assert!(matches!(t.gate_matrix(32, 100, 201), Err(Error::Unsupported)));
    }

    #[test]
    fn leaf_builders_read_their_constants_and_resources() {
        let data = table(&[
            simple(Op::RmsNorm, 5, [1024, 2, 77, 0, 0, 0, 0, 0, 0]),
            simple(Op::Fp8Gemv, 6, [8, 16, 4, 0, 0, 0, 0, 0, 0]),
            simple(Op::QkRopeGate, 7, [1, 2, 3, 4, 0, 0, 0, 0, 0]),
            simple(Op::SigmoidGate, 8, [5, 6, 7, 0, 0, 0, 0, 0, 0]),
        ]);
        let t = Table::parse(&data).unwrap();
        let (program, norm) = t.norm(Kind::Rms).unwrap();
        assert_eq!(program, 5);
        assert_eq!(
            (norm.columns, norm.rows_per_cta, norm.threads, norm.shared, norm.epsilon_bits),
            (1024, 2, 4, 7, 77)
        );
        assert!(matches!(t.norm(Kind::Residual), Err(Error::Unsupported)));
        let (program, gemv) = t.fp8_vector(8, 16).unwrap();
        assert_eq!(program, 6);
        assert_eq!(
            (gemv.columns, gemv.inner, gemv.output_tile, gemv.threads, gemv.shared),
            (8, 16, 4, 4, 7)
        );
        assert!(t.fp8_vector(8, 17).is_err());
        let (program, rope) = t.qk_rope().unwrap();
        assert_eq!(program, 7);
        assert_eq!(
            (rope.query_heads, rope.kv_heads, rope.head_dim, rope.rotary_dim, rope.threads, rope.shared),
            (1, 2, 3, 4, 4, 7)
        );
        let (program, gate) = t.sigmoid_gate().unwrap();
        assert_eq!(program, 8);
        assert_eq!((gate.hidden, gate.head_dim, gate.tile, gate.threads), (5, 6, 7, 4));
    }
}
