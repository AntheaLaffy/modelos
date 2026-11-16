// SPDX-License-Identifier: MIT
//! Qwen3 architecture composition over original registered kernels. Models
//! depend on the device interface; the GPU module imports no architecture.
pub(crate) use modelos_core::gpu::cubin::align;
pub use modelos_core::gpu::{channel, dma, launch, program};
pub use modelos_core::gpu::{Cubin, Error, Kernel, Parameter, Result, Section};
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
pub mod paged_kernels;
pub mod paged_attention;
pub mod group_copy;
pub mod embedding_norm;
pub mod paged_ops;
pub mod linear;
pub mod paged_metadata;
pub mod greedy;
pub mod qk_rope;
pub mod residual_norm;
pub mod paged_attention_stage;

/// Actual selected Image dimensions, independent of the registered entry's
/// supported shape/format contract (which each constructor checks separately).
pub fn dimensions(image: &super::Model<'_>) -> Result<linear::Dimensions> {
    let f = image.facts();
    let d = linear::Dimensions {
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

/// Op/shape entry tables shared by the original parameter factories.
pub mod selection;
