// SPDX-License-Identifier: MIT
//! Exact original SM120 nvjet shape templates and fresh admitted tensor views.
//! The common entry binder supplies CB0's self address for inline TMA readers.
use super::{Invocation, Op};
use modelos_core::gpu::{Error, Result};
use modelos_core::memory::state::transfer::MappedRange;
const HEADER: usize = 64;
const PARAMETERS: usize = 640;
const POINTERS: [(usize, usize); 8] = [
    (0, 72),
    (0, 192),
    (1, 64),
    (1, 128),
    (2, 80),
    (2, 88),
    (3, 584),
    (4, 592),
];
fn word(b: &[u8], at: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(
        b.get(at..at + 4)
            .ok_or(Error::Bounds)?
            .try_into()
            .map_err(|_| Error::Bounds)?,
    ))
}
#[derive(Clone, Copy)]
pub struct Template<'a> {
    data: &'a [u8],
    pub rows: u32,
    pub columns: u32,
    pub inner: u32,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared: u32,
}
impl<'a> Template<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        if data.len() != HEADER + PARAMETERS
            || data.get(..8) != Some(b"MOSNVJ01")
            || word(data, 8)? != 1
            || word(data, 12)? as usize != data.len()
            || word(data, 56)? as usize != PARAMETERS
            || word(data, 60)? != 1
        {
            return Err(Error::Invalid);
        }
        let s = Self {
            data,
            rows: word(data, 16)?,
            columns: word(data, 20)?,
            inner: word(data, 24)?,
            shared: word(data, 28)?,
            grid: [word(data, 32)?, word(data, 36)?, word(data, 40)?],
            block: [word(data, 44)?, word(data, 48)?, word(data, 52)?],
        };
        if [s.rows, s.columns, s.inner].contains(&0)
            || s.grid.contains(&0)
            || s.block != [64, 2, 1]
            || [s.rows, s.columns, s.inner]
                .iter()
                .any(|n| *n > i32::MAX as u32)
        {
            return Err(Error::Unsupported);
        }
        let p = &data[HEADER..];
        for (_, at) in POINTERS {
            if p[at..at + 8] != [0; 8] {
                return Err(Error::Invalid);
            }
        }
        if p[8..24] != [0; 16]
            || word(p, 24)? != 1f32.to_bits()
            || word(p, 28)? != 0
            || p[512..560] != [0; 48]
            || p[576..584] != [0; 8]
            || p[600..] != [0; 40]
            || [word(p, 48)?, word(p, 52)?, word(p, 56)?] != [s.columns, s.rows, s.inner]
            || [word(p, 160)?, word(p, 164)?] != [s.inner - 1, s.columns - 1]
            || [word(p, 224)?, word(p, 228)?] != [s.inner - 1, s.rows - 1]
        {
            return Err(Error::Invalid);
        }
        Ok(s)
    }
    /// Quantized input, original FP8 weight, BF16 output, original weight scale,
    /// original input scale. The source uses beta=0 and requires no workspace:
    /// its lone workspace load is overwritten before any register consumer.
    /// These exact source shapes are selected as templates, never interpolated.
    pub fn build(&self, views: [MappedRange<'_>; 5]) -> Result<Invocation<640>> {
        let (m, n, k) = (self.rows as u64, self.columns as u64, self.inner as u64);
        let sizes = [
            m.checked_mul(k),
            n.checked_mul(k),
            m.checked_mul(n).and_then(|n| n.checked_mul(2)),
            Some(4),
            Some(4),
        ];
        for ((v, n), alignment) in views.iter().zip(sizes).zip([16, 16, 2, 4, 4]) {
            if v.bytes() < n.ok_or(Error::Bounds)? || v.address() % alignment != 0 {
                return Err(Error::Bounds);
            }
        }
        let mut call = Invocation {
            op: Op::Fp8Nvjet,
            grid: self.grid,
            block: self.block,
            shared: self.shared,
            data: [0; 640],
            used: 640,
        };
        call.data.copy_from_slice(&self.data[HEADER..]);
        for (role, at) in POINTERS {
            call.wide(at, views[role].address());
        }
        Ok(call)
    }
}
