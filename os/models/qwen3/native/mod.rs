// SPDX-License-Identifier: MIT
//! Qwen3 architecture composition over original registered kernels. Models
//! depend on the device interface; the GPU module imports no architecture.
pub(crate) use crate::gpu::cubin::align;
pub use crate::gpu::{channel, dma, launch, program};
pub use crate::gpu::{Cubin, Error, Kernel, Parameter, Result, Section};
pub mod attention;
pub mod copy;
pub mod extend;
pub mod flashinfer;
pub mod flashinfer_plan;
pub mod gemm;
pub mod gemv;
pub mod helpers;
pub mod loss;
pub mod model;
pub mod tensor;
pub mod tensor_gemm;
pub mod unsplit;
pub mod vllm;
pub mod vllm_attention;
pub mod vllm_copy;
pub mod vllm_embedding;
pub mod vllm_forward;
pub mod vllm_linear;
pub mod vllm_metadata;
pub mod vllm_output;
pub mod vllm_qk_rope;
pub mod vllm_residual;
pub mod vllm_stage;

/// Actual selected Image dimensions, independent of the registered entry's
/// supported shape/format contract (which each constructor checks separately).
pub fn dimensions(image: &super::Model<'_>) -> Result<vllm_linear::Dimensions> {
    let f = image.facts();
    let d = vllm_linear::Dimensions {
        hidden: f.hidden,
        query: f.query_heads.checked_mul(f.head_dim).ok_or(Error::Bounds)?,
        kv: f.kv_heads.checked_mul(f.head_dim).ok_or(Error::Bounds)?,
        intermediate: f.intermediate,
        vocabulary: f.vocab,
    };
    d.validate()?;
    Ok(d)
}

/// Known-input and Memory-reserved KV token metadata for the native family.
pub mod metadata;
/// Owner-bound inference scratch and current-round argument construction.
pub mod workspace;

/// Image-sized caller-owned scratch for the original paged forward.
pub mod paged_workspace;
