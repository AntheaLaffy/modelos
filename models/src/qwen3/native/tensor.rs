// SPDX-License-Identifier: MIT
//! Source-defined PyTorch embedding, BF16->FP32 copy and ArgMaxOps<float>.
//! TensorInfo/OffsetCalculator/ReduceConfig layouts come from engine headers;
//! no captured stack objects or pointer-bearing parameter templates are used.
use crate::qwen3::native::{Error, Result};
pub const EMBEDDING: u32 = 0;
pub const CAST_LOGITS: u32 = 1;
pub const ARGMAX: u32 = 2;
/// Original PyTorch IntDivider<uint32_t>, whose dividend is <= INT32_MAX.
pub fn integer_divider(d: u32) -> Result<[u32; 3]> {
    if d == 0 || d > i32::MAX as u32 {
        return Err(Error::Bounds);
    }
    let shift = 32 - (d - 1).leading_zeros();
    let magic = ((1u64 << 32) * ((1u64 << shift) - d as u64)) / (d as u64) + 1;
    Ok([d, magic as u32, shift])
}
/// ModelOS's source-defined BF16 row reduction. It needs no partial workspace,
/// reset counters, local stack or imported device function.
#[repr(C)]
pub struct Bf16Argmax {
    pub input: u64,
    pub output: u64,
    pub rows: u32,
    pub columns: u32,
}
impl Bf16Argmax {
    pub fn parameters(&self) -> Result<[u8; 24]> {
        if self.rows == 0
            || self.rows > 65535
            || self.columns == 0
            || self.columns > i32::MAX as u32 / 2
        {
            return Err(Error::Invalid);
        }
        let input_bytes = u64::from(self.rows) * u64::from(self.columns) * 2;
        let output_bytes = u64::from(self.rows) * 8;
        let end = |p: u64, n: u64, alignment: u64| -> Result<u64> {
            if p == 0 || p & (alignment - 1) != 0 {
                return Err(Error::Invalid);
            }
            let end = p.checked_add(n).ok_or(Error::Bounds)?;
            if end > 1 << 57 {
                return Err(Error::Bounds);
            }
            Ok(end)
        };
        let input_end = end(self.input, input_bytes, 2)?;
        let output_end = end(self.output, output_bytes, 8)?;
        if self.input < output_end && self.output < input_end {
            return Err(Error::Invalid);
        }
        let mut data = [0; 24];
        data[..8].copy_from_slice(&self.input.to_le_bytes());
        data[8..16].copy_from_slice(&self.output.to_le_bytes());
        data[16..20].copy_from_slice(&self.rows.to_le_bytes());
        data[20..].copy_from_slice(&self.columns.to_le_bytes());
        Ok(data)
    }
}
#[repr(C)]
pub struct TensorKernel {
    pub kind: u32,
    pub rows: u32,
    pub device_cores: u32,
    pub max_threads_per_sm: u32,
    pub input: u64,
    pub output: u64,
    pub weight: u64,
    pub workspace: u64,
    pub semaphores: u64,
    pub hidden_size: u32,
    pub vocab_size: u32,
}
#[repr(C)]
pub struct TensorLaunch {
    pub data: [u8; 1064],
    pub ranges: [[u32; 2]; 7],
    pub count: u32,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub dynamic_shared: u32,
    pub workspace_bytes: u64,
    pub semaphore_bytes: u64,
}
impl TensorLaunch {
    pub fn argument(&self, index: usize) -> Result<&[u8]> {
        if index >= self.count as usize {
            return Err(Error::Arguments);
        }
        let [at, n] = *self.ranges.get(index).ok_or(Error::Arguments)?;
        self.data
            .get(at as usize..at.checked_add(n).ok_or(Error::Bounds)? as usize)
            .ok_or(Error::Bounds)
    }
    fn word(&mut self, at: usize, v: u32) {
        self.data[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn wide(&mut self, at: usize, v: u64) {
        self.data[at..at + 8].copy_from_slice(&v.to_le_bytes());
    }
    fn divider(&mut self, at: usize, d: u32) -> Result<()> {
        for (i, v) in integer_divider(d)?.into_iter().enumerate() {
            self.word(at + i * 4, v);
        }
        Ok(())
    }
    fn tensor_info(&mut self, at: usize, address: u64, rows: u32, matrix: bool, hidden: u32) {
        self.wide(at, address);
        self.word(at + 8, if matrix { 1 } else { rows });
        if matrix {
            self.word(at + 12, hidden);
        }
        self.word(at + 108, if matrix { hidden } else { 1 });
        if matrix {
            self.word(at + 112, 1);
        }
        self.word(at + 208, if matrix { 2 } else { 1 });
    }
}
fn pointer(p: u64, alignment: u64) -> Result<()> {
    if p == 0 || p >= 1 << 57 || p & (alignment - 1) != 0 {
        return Err(Error::Invalid);
    }
    Ok(())
}
impl TensorKernel {
    pub fn build(&self) -> Result<TensorLaunch> {
        if self.kind > ARGMAX {
            return Err(Error::Unsupported);
        }
        if self.rows == 0 || self.hidden_size == 0 || self.vocab_size == 0 {
            return Err(Error::Invalid);
        }
        // Embedding rows include all flattened prefill tokens; they do not
        // allocate a vocab-sized logits row. Bound the selected kernel's
        // actual tensor byte extent, rather than imposing logits geometry.
        let n = if self.kind == EMBEDDING {
            if self.rows as u64 * self.hidden_size as u64 * 2 > i32::MAX as u64 {
                return Err(Error::Bounds);
            }
            0
        } else {
            let n = self
                .rows
                .checked_mul(self.vocab_size)
                .ok_or(Error::Bounds)?;
            // TensorIterator's uint32 variant also bounds byte offsets.
            if n as u64 * 4 > i32::MAX as u64 {
                return Err(Error::Bounds);
            }
            n
        };
        pointer(self.input, if self.kind == EMBEDDING { 8 } else { 16 })?;
        pointer(self.output, if self.kind == ARGMAX { 8 } else { 16 })?;
        let mut l = TensorLaunch {
            data: [0; 1064],
            ranges: [[0; 2]; 7],
            count: 0,
            grid: [1, 1, 1],
            block: [128, 1, 1],
            dynamic_shared: 0,
            workspace_bytes: 0,
            semaphore_bytes: 0,
        };
        match self.kind {
            EMBEDDING => {
                pointer(self.weight, 16)?;
                l.count = 7;
                l.grid = [8, 1, 1];
                l.ranges = [
                    [0, 216],
                    [216, 216],
                    [432, 216],
                    [648, 4],
                    [652, 4],
                    [656, 4],
                    [664, 8],
                ];
                l.tensor_info(0, self.output, self.rows, true, self.hidden_size);
                l.tensor_info(216, self.weight, self.vocab_size, true, self.hidden_size);
                l.tensor_info(432, self.input, self.rows, false, self.hidden_size);
                // Selected dimension0 already reduced to size1 in matrices.
                l.word(656, self.hidden_size);
                l.wide(664, self.vocab_size as u64);
                // Source bounds assertion needs the real error symbol resolver.
            }
            CAST_LOGITS => {
                l.count = 7;
                l.grid = [(n + 511) / 512, 1, 1];
                l.ranges = [[0, 4], [4, 1], [8, 16], [24, 1], [25, 1], [28, 8], [36, 8]];
                l.word(0, n);
                l.wide(8, self.output);
                l.wide(16, self.input);
                l.data[28] = 15; // c10::ScalarType::BFloat16
                l.word(32, 2); // source element size
                l.data[36] = 6; // c10::ScalarType::Float
                l.word(40, 4); // destination element size
            }
            ARGMAX => {
                if self.device_cores == 0
                    || self.max_threads_per_sm < 512
                    || self.max_threads_per_sm > i32::MAX as u32
                {
                    return Err(Error::Invalid);
                }
                let target = self
                    .device_cores
                    .checked_mul(self.max_threads_per_sm / 512)
                    .ok_or(Error::Bounds)?;
                let height = (1u32 << (31 - self.rows.leading_zeros())).min(16);
                let width = 512 / height;
                // Same setReduceConfig policy: input-contiguous vector4,
                // 512 threads, across-warps and optional across-CTA reduction.
                let values = (self.vocab_size + 511) / 512;
                let splits = if self.rows <= target {
                    ((target as u64 + self.rows as u64 - 1) / self.rows as u64)
                        .clamp(((values + 255) / 256) as u64, ((values + 15) / 16) as u64)
                        as u32
                } else {
                    1
                };
                if splits > 1 {
                    pointer(self.workspace, 16)?;
                    pointer(self.semaphores, 4)?;
                    l.workspace_bytes = 16 * self.rows as u64 * splits as u64;
                    l.semaphore_bytes = 4 * self.rows as u64;
                }
                l.count = 1;
                l.ranges[0] = [0, 1064];
                l.grid = [self.rows, splits, 1];
                l.block = [width, height, 1];
                l.dynamic_shared = 8192;
                l.word(8, f32::NEG_INFINITY.to_bits()); // ident=(negative infinity,index0)
                for (i, v) in [
                    16,
                    self.vocab_size,
                    self.rows,
                    512 * splits,
                    1,
                    splits,
                    1,
                    width,
                    if splits > 1 { 512 } else { 0 },
                    0,
                    0,
                    width,
                    height,
                    512,
                    1,
                    1,
                ]
                .into_iter()
                .enumerate()
                {
                    l.word(24 + 4 * i, v);
                }
                l.word(88, 1);
                l.divider(92, self.vocab_size)?;
                l.word(392, 4);
                l.word(492, 1);
                l.divider(496, self.rows)?;
                l.word(796, 8);
                l.word(800, self.vocab_size * 4);
                l.wide(1000, self.input);
                l.wide(1008, self.output);
                if splits > 1 {
                    l.wide(1032, self.workspace);
                    l.wide(1040, self.semaphores);
                }
                // ops is stateless; unused calculator dimensions/padding zero.
                // accumulate=false, final_output=true, noutputs=1, base_idx=0.
                l.data[1057] = 1;
                l.word(1060, 1);
            }
            _ => return Err(Error::Unsupported),
        }
        Ok(l)
    }
}
