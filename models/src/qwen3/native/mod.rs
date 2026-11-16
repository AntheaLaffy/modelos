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

/// Known-input and Memory-reserved KV token metadata for the native family.
pub mod metadata;
/// Owner-bound inference scratch and current-round argument construction.
pub mod workspace;

/// Op/shape entry tables shared by the original parameter factories.
pub mod selection;
