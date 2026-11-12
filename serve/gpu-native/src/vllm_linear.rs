// SPDX-License-Identifier: MIT
//! Owner-bound Qwen3-8B linear lowering to unchanged vLLM 0.32 entries.
//! Only the original source-qualified row shapes are admitted. No device code.
use crate::{
    gemm::WmmaGemm,
    gemv::Gemv,
    tensor_gemm::{TensorMatrix, Variant},
    Error, Result,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Qkv,
    Output,
    GateUp,
    Down,
    Head,
}
impl Stage {
    pub fn dimensions(self) -> (u32, u32) {
        match self {
            Self::Qkv => (6144, 4096),
            Self::Output => (4096, 4096),
            Self::GateUp => (24576, 4096),
            Self::Down => (4096, 12288),
            Self::Head => (151936, 4096),
        }
    }
}

/// A variant identifies both the original whole module and its entry, never
/// merely a thread count. The owner must bind this identity from the admitted
/// source bank and retain all input/weight/output objects through completion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Entry {
    Gemv64,
    Gemv128,
    Wmma16,
    TensorQkv,
    TensorOther,
}
impl Entry {
    pub fn identity(self) -> (&'static str, &'static str) {
        let (sha, name) = match self {
            Self::Gemv64 => ("dc4d0f9a9a0ed68a6d9bd2e7abc19d7a8cf6de5609bcc71d0f56aaa7b9343b75", "_ZN8internal5gemvx6kernelIii13__nv_bfloat16S2_S2_fLb0ELb1ELb1ELb0ELi6ELb0E18cublasGemvParamsExIi30cublasGemvTensorStridedBatchedIKS2_ES6_S4_IS2_EfEEENSt9enable_ifIXntT5_EvE4typeET11_"),
            Self::Gemv128 => ("dc4d0f9a9a0ed68a6d9bd2e7abc19d7a8cf6de5609bcc71d0f56aaa7b9343b75", "_ZN8internal5gemvx6kernelIii13__nv_bfloat16S2_S2_fLb0ELb1ELb1ELb0ELi7ELb0E18cublasGemvParamsExIi30cublasGemvTensorStridedBatchedIKS2_ES6_S4_IS2_EfEEENSt9enable_ifIXntT5_EvE4typeET11_"),
            Self::Wmma16 => ("6bdc5d10d01e5a6a75c5916d42f881d9b04ae720fe89c3481b73f44838aa1148", "_ZN7cutlass7Kernel2I68cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align8EEvNT_6ParamsE"),
            Self::TensorQkv => ("1c54dc88b4166bc8c73c55acdedfa9b8634caea3bd41c5735b433374564394a6", "_ZN7cutlass7Kernel2I67cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x256_32x4_tn_align8EEvNT_6ParamsE"),
            Self::TensorOther => ("1c54dc88b4166bc8c73c55acdedfa9b8634caea3bd41c5735b433374564394a6", "_ZN7cutlass7Kernel2I67cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x64_64x3_tn_align8EEvNT_6ParamsE"),
        };
        (sha, name)
    }
}

pub struct Linear {
    pub stage: Stage,
    pub rows: u32,
    pub input: u64,
    pub weight: u64,
    pub output: u64,
}
pub struct Launch {
    pub entry: Entry,
    parameters: [u8; 440],
    bytes: usize,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub dynamic_shared: u32,
}
impl Launch {
    pub fn parameters(&self) -> &[u8] {
        &self.parameters[..self.bytes]
    }
}
impl Linear {
    /// BF16 contiguous tensors, alpha1/beta0, one unsplit output. Head rows
    /// are selected rows, not the prefill row count. Complete model scheduling,
    /// aliases and leases remain owner responsibilities; this is not activation.
    pub fn build(&self) -> Result<Launch> {
        use Entry::*;
        let entry = match (self.rows, self.stage) {
            (1, Stage::Output | Stage::Head) => Gemv64,
            (1, _) => Gemv128,
            (16, Stage::Qkv | Stage::Output | Stage::GateUp | Stage::Down) => Wmma16,
            // Actual128-row QKV uses this generic entry. Other widths retain
            // its qualified2048 N/K contracts with fresh M128 and unsplit1.
            // This is not a claim to reproduce vLLM's split-K policy at B128.
            (128, Stage::Qkv | Stage::Output | Stage::GateUp | Stage::Down) => TensorOther,
            (2048, Stage::Qkv) => TensorQkv,
            (2048, Stage::Output | Stage::GateUp | Stage::Down) => TensorOther,
            _ => return Err(Error::Unsupported),
        };
        let (n, k) = self.stage.dimensions();
        // Check the whole fresh operand spans, including weights, before
        // constructing arguments. This is address arithmetic, not lease proof.
        for (pointer, elements) in [
            (self.input, u64::from(self.rows) * u64::from(k)),
            (self.weight, u64::from(n) * u64::from(k)),
            (self.output, u64::from(self.rows) * u64::from(n)),
        ] {
            if pointer == 0 || pointer & 15 != 0 {
                return Err(Error::Invalid);
            }
            if pointer.checked_add(elements * 2).ok_or(Error::Bounds)? > 1 << 57 {
                return Err(Error::Bounds);
            }
        }
        let mut result = Launch {
            entry,
            parameters: [0; 440],
            bytes: 0,
            grid: [0; 3],
            block: [0; 3],
            dynamic_shared: 0,
        };
        let mut bind = |p: &[u8], grid, block, shared| {
            result.parameters[..p.len()].copy_from_slice(p);
            result.bytes = p.len();
            result.grid = grid;
            result.block = block;
            result.dynamic_shared = shared;
        };
        match entry {
            Gemv64 | Gemv128 => {
                let g = Gemv {
                    columns: n,
                    inner: k,
                    lanes: if entry == Gemv128 { 32 } else { 16 },
                    reserved: 0,
                    input: self.input,
                    weight: self.weight,
                    output: self.output,
                };
                let p = if entry == Gemv128 {
                    g.build_128()?
                } else {
                    g.build()?
                };
                bind(&p.parameters, p.grid, p.block, p.dynamic_shared);
            }
            Wmma16 => {
                let p = WmmaGemm {
                    rows: self.rows,
                    columns: n,
                    inner: k,
                    splits: 1,
                    input: self.input,
                    weight: self.weight,
                    source: self.output,
                    output: self.output,
                }
                .build()?;
                bind(&p.parameters, p.grid, p.block, p.dynamic_shared);
            }
            TensorQkv | TensorOther => {
                let p = TensorMatrix {
                    variant: if entry == TensorQkv {
                        Variant::Tile64x256K32FourStage
                    } else {
                        Variant::Tile128x64K64ThreeStage
                    },
                    rows: self.rows,
                    columns: n,
                    inner: k,
                    splits: 1,
                    input: self.input,
                    weight: self.weight,
                    source: self.output,
                    output: self.output,
                    semaphore: 0,
                }
                .build()?;
                bind(&p.parameters, p.grid, p.block, p.dynamic_shared);
            }
        }
        Ok(result)
    }
}
