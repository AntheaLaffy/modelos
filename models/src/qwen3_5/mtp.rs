// SPDX-License-Identifier: MIT
//! Original MTP weight/program bindings in the same model-owned Image schema.
//! No allocation, state lease, queue, execution loop or Version publication.
use crate::qwen::binding::{Model, Hybrid};
use super::{
    binding::Tensor,
    image::{wide, word, Schema},
};
use modelos_core::gpu::{program::{Recipe, MAX_PARAMETERS}, Error, Result};
const HEADER: usize = 88;
const RECORD: usize = 44;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Weight {
    Fc = 0,
    Qkv = 1,
    Output = 2,
    GateUp = 3,
    Down = 4,
}
impl Weight {
    pub const ALL: [Self; 5] = [Self::Fc, Self::Qkv, Self::Output, Self::GateUp, Self::Down];
    pub fn name(self) -> &'static [u8] {
        match self {
            Self::Fc => b"mtp.fc.weight",
            Self::Qkv => b"mtp.layers.0.self_attn.qkv_proj.weight",
            Self::Output => b"mtp.layers.0.self_attn.o_proj.weight",
            Self::GateUp => b"mtp.layers.0.mlp.gate_up_proj.weight",
            Self::Down => b"mtp.layers.0.mlp.down_proj.weight",
        }
    }
}
#[derive(Clone, Copy)]
pub struct Descriptor<'a> {
    data: &'a [u8],
    header: [u32; 16],
}
#[derive(Clone, Copy, Debug)]
pub struct Projection {
    pub weight: Weight,
    pub phase: u32,
    pub source_rows: u32,
    pub columns: u32,
    pub inner: u32,
    pub mode: u32,
    pub variant: u32,
    pub splits: u32,
    pub program: u32,
    pub reduction: u32,
    pub reduction_rows: u32,
}
impl<'a> Descriptor<'a> {
    /// The record's own bounds: its header and the length of its projections.
    pub(super) fn parse(data: &'a [u8]) -> Result<Self> {
        if data.get(..8) != Some(&b"MOSMTP01"[..])
            || word(data, 8)? != 1
            || word(data, 12)? as usize != HEADER
            || wide(data, 16)? != data.len() as u64
        {
            return Err(Error::Invalid);
        }
        let mut header = [0; 16];
        for (i, value) in header.iter_mut().enumerate() { *value = word(data, 24 + i * 4)?; }
        let count = header[0];
        if HEADER.checked_add(count as usize * RECORD) != Some(data.len()) {
            return Err(Error::Invalid);
        }
        Ok(Self { data, header })
    }
    pub fn count(&self) -> u32 {
        self.header[0]
    }
    pub fn columns(&self) -> u32 {
        self.header[14]
    }
    pub fn get(&self, i: u32) -> Result<Projection> {
        let at = HEADER + i as usize * RECORD;
        let w = match word(self.data, at)? {
            0 => Weight::Fc,
            1 => Weight::Qkv,
            2 => Weight::Output,
            3 => Weight::GateUp,
            4 => Weight::Down,
            _ => return Err(Error::Invalid),
        };
        Ok(Projection {
            weight: w,
            phase: word(self.data, at + 4)?,
            source_rows: word(self.data, at + 8)?,
            columns: word(self.data, at + 12)?,
            inner: word(self.data, at + 16)?,
            mode: word(self.data, at + 20)?,
            variant: word(self.data, at + 24)?,
            splits: word(self.data, at + 28)?,
            program: word(self.data, at + 32)?,
            reduction: word(self.data, at + 36)?,
            reduction_rows: word(self.data, at + 40)?,
        })
    }
    pub fn projection(&self, weight: Weight, rows: u32) -> Result<Projection> {
        let phase = if rows == 1 {
            0
        } else if rows <= 16 {
            1
        } else {
            2
        };
        for i in 0..self.count() {
            let p = self.get(i)?;
            if p.weight == weight && p.phase == phase {
                return Ok(p);
            }
        }
        Err(Error::Missing)
    }
    pub fn input(&self, schema: &Schema<'_>) -> (u32, super::tensor::MtpInput) {
        let f = schema.facts();
        (
            self.header[2],
            super::tensor::MtpInput {
                hidden: f.hidden,
                vocabulary: f.vocab,
                threads: self.header[3],
                shared: self.header[4],
            },
        )
    }
    pub fn rotary(&self, schema: &Schema<'_>) -> (u32, super::transform::QkRope, u32) {
        let f = schema.facts();
        (
            self.header[5],
            super::transform::QkRope {
                query_heads: f.query_heads,
                kv_heads: f.kv_heads,
                head_dim: f.head_dim,
                rotary_dim: schema.rotary_geometry()[0],
                threads: self.header[6],
                shared: self.header[7],
            },
            self.header[8],
        )
    }
    pub fn gdn(&self, schema: &Schema<'_>) -> Result<(u32, super::gdn::Mtp)> {
        let [kh, vh, kd, vd, _] = schema.linear_geometry();
        if kd != 128 || vd != 128 {
            return Err(Error::Unsupported);
        }
        Ok((
            self.header[9],
            super::gdn::Mtp {
                key_heads: kh,
                value_heads: vh,
                state_columns: self.columns(),
                bias: super::gdn::MtpBias::from_word(self.header[10])?,
                norm_bfloat16: self.header[11] != 0,
                scale_bits: self.header[12],
                epsilon_bits: self.header[13],
            },
        ))
    }
}
impl Projection {
    /// Conservative split-K extent for the original1/16-row draft entries.
    /// The original factory may use fewer than the requested split count.
    pub fn workspace_bytes(&self, rows: u32) -> Result<u64> {
        if !matches!(self.mode, 2 | 3) {
            return Ok(0);
        }
        Ok(rows as u64 * self.columns as u64 * self.splits as u64 * 2)
    }
    /// Exact serial tensor semaphore table from the existing launch geometry.
    pub(crate) fn semaphore_bytes(&self, recipe: &Recipe<'_>, rows: u32) -> Result<u64> {
        if self.mode != 4 {
            return Ok(0);
        }
        let entry: &[u8] = if self.variant == 0 { b"gemm_t128x64_k64" } else { b"gemm_t256x64_k32" };
        let args = [rows.into(), self.columns.into(), self.inner.into(), 2, 4];
        Ok(recipe.launch_frame::<MAX_PARAMETERS>(recipe.entry(entry)?, &args, &[0; 4])?.semaphore_bytes)
    }
}
pub struct Weights<'a> {
    pub descriptor: Descriptor<'a>,
    pub fc: Tensor<'a>,
    pub qkv: Tensor<'a>,
    pub output: Tensor<'a>,
    pub gate_up: Tensor<'a>,
    pub down: Tensor<'a>,
    pub embedding_norm: Tensor<'a>,
    pub hidden_norm: Tensor<'a>,
    pub input_norm: Tensor<'a>,
    pub output_norm: Tensor<'a>,
    pub norm: Tensor<'a>,
    pub query_norm: Tensor<'a>,
    pub key_norm: Tensor<'a>,
    pub rotary: Tensor<'a>,
    pub key_scale: Tensor<'a>,
    pub value_scale: Tensor<'a>,
}
impl Model<'_, Hybrid<'_>> {
    pub fn mtp(&self) -> Result<Weights<'_>> {
        let descriptor = self.schema().mtp();
        let get = |n: &[u8]| self.tensor(n);
        Ok(Weights {
            descriptor,
            fc: get(Weight::Fc.name())?,
            qkv: get(Weight::Qkv.name())?,
            output: get(Weight::Output.name())?,
            gate_up: get(Weight::GateUp.name())?,
            down: get(Weight::Down.name())?,
            embedding_norm: get(b"mtp.pre_fc_norm_embedding.weight")?,
            hidden_norm: get(b"mtp.pre_fc_norm_hidden.weight")?,
            input_norm: get(b"mtp.layers.0.input_layernorm.weight")?,
            output_norm: get(b"mtp.layers.0.post_attention_layernorm.weight")?,
            norm: get(b"mtp.norm.weight")?,
            query_norm: get(b"mtp.layers.0.self_attn.q_norm.weight")?,
            key_norm: get(b"mtp.layers.0.self_attn.k_norm.weight")?,
            rotary: get(b"mtp.layers.0.self_attn.rotary_emb.cos_sin_cache")?,
            key_scale: get(b"mtp.layers.0.self_attn.attn._k_scale")?,
            value_scale: get(b"mtp.layers.0.self_attn.attn._v_scale")?,
        })
    }
}

#[cfg(test)]
mod descriptor_tests {
    use super::{Descriptor, Weight, HEADER, RECORD};
    extern crate std;
    use std::{vec, vec::Vec};
    use modelos_core::gpu::Error;

    fn put(data: &mut [u8], at: usize, value: u32) {
        data[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }

    /// Header, then one record per weight kind 0..4 with phase 0 and 1 words.
    fn descriptor(count: usize) -> Vec<u8> {
        let mut d = vec![0u8; HEADER + count * RECORD];
        d[..8].copy_from_slice(b"MOSMTP01");
        put(&mut d, 8, 1);
        put(&mut d, 12, HEADER as u32);
        let length = d.len() as u64;
        d[16..24].copy_from_slice(&length.to_le_bytes());
        put(&mut d, 24, count as u32);
        d
    }

    fn set_projection(d: &mut [u8], i: usize, weight: u32, phase: u32, program: u32) {
        let at = HEADER + i * RECORD;
        put(d, at, weight);
        put(d, at + 4, phase);
        put(d, at + 32, program);
    }

    #[test]
    fn parse_requires_magic_version_header_and_exact_length() {
        let d = descriptor(2);
        assert_eq!(Descriptor::parse(&d).unwrap().count(), 2);
        assert!(matches!(Descriptor::parse(&d[..d.len() - 1]), Err(Error::Invalid)));
        let mut magic = d.clone();
        magic[0] = b'X';
        assert!(matches!(Descriptor::parse(&magic), Err(Error::Invalid)));
        let mut version = d.clone();
        put(&mut version, 8, 2);
        assert!(matches!(Descriptor::parse(&version), Err(Error::Invalid)));
        let mut header = d.clone();
        put(&mut header, 12, HEADER as u32 + 8);
        assert!(matches!(Descriptor::parse(&header), Err(Error::Invalid)));
        let mut count = d;
        put(&mut count, 24, 3);
        assert!(matches!(Descriptor::parse(&count), Err(Error::Invalid)));
    }

    #[test]
    fn get_reads_each_projection_and_rejects_unknown_weights() {
        let mut d = descriptor(2);
        set_projection(&mut d, 0, 3, 1, 42);
        set_projection(&mut d, 1, 5, 0, 0);
        let t = Descriptor::parse(&d).unwrap();
        let p = t.get(0).unwrap();
        assert_eq!((p.weight, p.phase, p.program), (Weight::GateUp, 1, 42));
        assert!(matches!(t.get(1), Err(Error::Invalid)));
        assert!(t.get(2).is_err());
    }

    #[test]
    fn projection_picks_the_phase_for_the_row_count() {
        let mut d = descriptor(3);
        for (i, phase) in [0, 1, 2].into_iter().enumerate() {
            set_projection(&mut d, i, Weight::Qkv as u32, phase, 10 + phase);
        }
        let t = Descriptor::parse(&d).unwrap();
        for (rows, program) in [(1, 10), (2, 11), (16, 11), (17, 12), (4096, 12)] {
            assert_eq!(t.projection(Weight::Qkv, rows).unwrap().program, program, "rows {rows}");
        }
        assert!(matches!(t.projection(Weight::Down, 1), Err(Error::Missing)));
    }

    #[test]
    fn weights_have_one_distinct_tensor_name_each() {
        let names: Vec<_> = Weight::ALL.iter().map(|w| w.name()).collect();
        for (i, a) in names.iter().enumerate() {
            assert!(a.starts_with(b"mtp."));
            assert!(names[i + 1..].iter().all(|b| a != b));
        }
    }
}
