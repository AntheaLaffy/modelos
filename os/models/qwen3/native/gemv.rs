// SPDX-License-Identifier: MIT
//! Ordinary cuBLAS BF16 GEMV, scalar host mode, one live input vector.
//! Strided-batched tensor descriptors are constructed from current bindings;
//! no device addresses or launch records are inputs to this source factory.
use crate::models::qwen3::native::{Error, Result};
#[repr(C)]
pub struct Gemv {
    pub columns: u32,
    pub inner: u32,
    /// Match the selected original entry: build() accepts8or16lanes and
    /// 64threads/CTA; build_128() accepts32lanes and128threads/CTA.
    pub lanes: u32,
    pub reserved: u32,
    pub input: u64,
    pub weight: u64,
    pub output: u64,
}
pub struct GemvLaunch {
    pub parameters: [u8; 152],
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub dynamic_shared: u32,
}
impl Gemv {
    /// BF16 row-major weights times one BF16 vector, FP32 accumulation,
    /// alpha1/beta0. The owner validates complete object extents/leases before
    /// publishing this kernel; all batch strides and scalar pointers are zero.
    pub fn build(&self) -> Result<GemvLaunch> {
        if ![8, 16].contains(&self.lanes) {
            return Err(Error::Invalid);
        }
        self.build_geometry(64 / self.lanes)
    }

    /// Captured vLLM cuBLAS `gemvx` Li7 entry: 128 threads, 32 lanes,
    /// four output rows per CTA. Requires that original production binary;
    /// the ordinary 64-thread entry is not interchangeable with this one.
    /// This constructs arguments only, without selecting or dispatching code.
    pub fn build_128(&self) -> Result<GemvLaunch> {
        if self.lanes != 32 {
            return Err(Error::Invalid);
        }
        self.build_geometry(4)
    }

    fn build_geometry(&self, rows: u32) -> Result<GemvLaunch> {
        let (n, k, lanes) = (self.columns, self.inner, self.lanes);
        if self.reserved != 0
            || n == 0
            || k == 0
            || k % 64 != 0
            || u64::from(n) * u64::from(k) > i32::MAX as u64
        {
            return Err(Error::Invalid);
        }
        for pointer in [self.input, self.weight, self.output] {
            if pointer == 0 || pointer & 15 != 0 || pointer >= 1 << 57 {
                return Err(Error::Invalid);
            }
        }
        let mut p = [0u8; 152];
        for (at, value) in [
            (0, self.weight),
            (16, self.input),
            (32, self.output),
            (48, self.output),
        ] {
            p[at..at + 8].copy_from_slice(&value.to_le_bytes());
        }
        for (at, value) in [
            (64, k),
            (68, n),
            (72, k),
            (76, 1),
            (80, 1),
            (84, 1),
            (88, 1),
            (120, 1f32.to_bits()),
            (140, 64), // Actual library scalar, also 64 in the 128-thread capture.
            (144, lanes),
        ] {
            p[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        Ok(GemvLaunch {
            parameters: p,
            grid: [n.div_ceil(rows), 1, 1],
            block: [lanes, rows, 1],
            dynamic_shared: (lanes + 1) * rows * 4,
        })
    }
}
