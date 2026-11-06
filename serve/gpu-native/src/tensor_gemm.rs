// SPDX-License-Identifier: MIT
//! Fresh cuBLAS CUTLASS tensor-op arguments for the four Qwen prefill linears.
//! These are ordinary production binaries, not ModelOS arithmetic kernels.
//! UniversalParamsBase, pitch-linear access iterator and output iterator
//! constructors define every shape/stride field. No captured launch is input.
use crate::{Error, Result};
#[repr(u32)]
#[derive(Clone, Copy)]
pub enum Kind {
    Qkv,
    Output,
    GateUp,
    Down,
}
#[repr(C)]
pub struct TensorGemm {
    pub kind: Kind,
    pub rows: u32,
    pub input: u64,
    pub weight: u64,
    pub output: u64,
}
pub struct TensorLaunch {
    pub parameters: [u8; 440],
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub dynamic_shared: u32,
}
fn word(p: &mut [u8; 440], at: usize, value: u32) {
    p[at..at + 4].copy_from_slice(&value.to_le_bytes());
}
fn wide(p: &mut [u8; 440], at: usize, value: i64) {
    p[at..at + 8].copy_from_slice(&value.to_le_bytes());
}
impl TensorGemm {
    /// BF16 row-major input times row-major weight transposed, alpha1/beta0.
    /// No split-K or device scalar/gather modes. Current-row and weight object
    /// extents must be validated/pinned by the owner before publishing Ops.
    pub fn build(&self) -> Result<TensorLaunch> {
        let (n, k, tm, tn, tk, iter_a, iter_b, increments, threads, shared) = match self.kind {
            Kind::Qkv => (
                4096u32,
                1024u32,
                128u32,
                128u32,
                32u32,
                48i64,
                48i64,
                [2i64, 4, -2, -2, 16, 128, 256, 32],
                128,
                65536,
            ),
            Kind::Output => (
                1024,
                2048,
                64,
                64,
                32,
                16,
                16,
                [2, 8, 2, 2, 16, 64, 128, 32],
                128,
                81920,
            ),
            Kind::GateUp => (
                6144,
                1024,
                128,
                256,
                32,
                16,
                48,
                [2, 4, 2, 2, 16, 128, 256, 32],
                256,
                73728,
            ),
            Kind::Down => (
                1024,
                3072,
                64,
                64,
                64,
                24,
                24,
                [2, 8, 2, 2, 16, 64, 128, 32],
                128,
                98304,
            ),
        };
        if self.rows == 0 || self.rows > i32::MAX as u32 / n {
            return Err(Error::Invalid);
        }
        for address in [self.input, self.weight, self.output] {
            if address == 0 || address & 15 != 0 || address >= 1 << 57 {
                return Err(Error::Invalid);
            }
        }
        let tiled_m = self.rows.div_ceil(tm);
        let tiled_n = n.div_ceil(tn);
        // CUTLASS GemmIdentityThreadblockSwizzle<8>::get_log_tile.
        let log = if tiled_n >= 6 {
            3
        } else if tiled_n >= 3 {
            2
        } else if tiled_n >= 2 {
            1
        } else {
            0
        };
        let tile = 1 << log;
        let mut p = [0u8; 440];
        for (at, value) in [
            (0, self.rows),
            (4, n),
            (8, k),
            (12, tiled_m),
            (16, tiled_n),
            (20, 1),
            (24, log),
            (32, 1),
            (36, k),
        ] {
            word(&mut p, at, value);
        }
        // Universal mode=kGemm, one K partition. Workspace/semaphore/batch
        // strides and every unused scalar/gather pointer remain zero.
        for (base, iterations) in [(56, iter_a), (88, iter_b)] {
            for (off, value) in [
                (0, i64::from(k)),
                (8, i64::from(k) * if tk == 32 { 16 } else { 8 }),
                (16, 2 * i64::from(tk) - iterations * i64::from(k)),
                (24, 2 * i64::from(tk)),
            ] {
                wide(&mut p, base + off, value);
            }
        }
        for base in [120, 184] {
            for (i, multiple) in increments.into_iter().enumerate() {
                wide(&mut p, base + 8 * i, multiple * i64::from(n));
            }
        }
        // The cuBLAS extended epilogue carries host-mode alpha and a neutral
        // BF16 QNaN activation bound. A zero bound would introduce a ReLU.
        word(&mut p, 312, 1f32.to_bits());
        word(&mut p, 336, 0x7fff);
        for (i, address) in [self.input, self.weight, self.output, self.output]
            .into_iter()
            .enumerate()
        {
            p[344 + 8 * i..352 + 8 * i].copy_from_slice(&address.to_le_bytes());
        }
        Ok(TensorLaunch {
            parameters: p,
            grid: [tiled_m * tile, tiled_n.div_ceil(tile), 1],
            block: [threads, 1, 1],
            dynamic_shared: shared,
        })
    }
}
