// SPDX-License-Identifier: MIT
//! Fresh arguments for the measured static-N/K, matrix kernels; one sequential FP32 accumulator.
use crate::qwen3::native::{Error, Result};
pub struct Matrix {
    pub rows: u32,
    pub columns: u32,
    pub inner: u32,
    pub input: u64,
    pub weight: u64,
    pub output: u64,
}
pub struct Launch {
    pub parameters: [u8; 48],
    pub grid: [u32; 3],
    pub shared: u32,
}
impl Matrix {
    pub fn build(&self) -> Result<Launch> {
        let (m, n, k) = (self.rows, self.columns, self.inner);
        if !matches!(m, 4 | 16) {
            return Err(Error::Bounds);
        }
        let (bn, shared) = match (n, k) {
            (1024, 2048) => (16, 16384),
            (1024, 3072) if m == 16 => (16, 16384),
            (4096, 1024) => (32, 24576),
            (6144, 1024) => (64, 20480),
            _ => return Err(Error::Bounds),
        };
        let spans = [
            (self.input, u64::from(m) * u64::from(k) * 2),
            (self.weight, u64::from(n) * u64::from(k) * 2),
            (self.output, u64::from(m) * u64::from(n) * 2),
        ];
        for (i, &(p, bytes)) in spans.iter().enumerate() {
            let end = p.checked_add(bytes).ok_or(Error::Bounds)?;
            if p == 0 || p & 15 != 0 || end > 1u64 << 57 {
                return Err(Error::Invalid);
            }
            if spans[..i].iter().any(|&(q, len)| p < q + len && q < end) {
                return Err(Error::Invalid);
            }
        }
        let mut parameters = [0u8; 48];
        for (offset, value) in [(0, self.input), (8, self.weight), (16, self.output)] {
            parameters[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
        }
        parameters[24..28].copy_from_slice(&m.to_le_bytes());
        // Driver parameters32/40 are unused global/profile scratch pointers.
        // Zero them and padding; N/K are compiled into the selected program.
        Ok(Launch {
            parameters,
            grid: [n.div_ceil(bn), 1, 1],
            shared,
        })
    }
}
