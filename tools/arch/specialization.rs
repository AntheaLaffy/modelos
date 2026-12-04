// SPDX-License-Identifier: MIT
//! Original compiled facts consumed only by the Image publisher.
use modelos_models::qwen3_5::Op;
use modelos_core::gpu::{Error, Result};
fn word(data: &[u8], at: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(data.get(at..at + 4).ok_or(Error::Bounds)?.try_into().unwrap()))
}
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
            if word(self.data, HEADER + i as usize * RECORD)? != op as u32 { continue; }
            let s = self.get(i)?;
            if accept(s.constants()) { return Ok(s); }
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
}
