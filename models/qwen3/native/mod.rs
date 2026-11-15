// SPDX-License-Identifier: MIT
//! Qwen3 architecture composition over original registered kernels. Models
//! depend on the device interface; the GPU module imports no architecture.
pub use crate::gpu::{Error, Result, Cubin, Kernel, Parameter, Section};
pub use crate::gpu::{launch, channel, dma, transfer, program};
pub(crate) use crate::gpu::cubin::align;
pub mod attention;
pub mod copy;
pub mod extend;
pub mod flashinfer;
pub mod flashinfer_plan;
pub mod gemm;
pub mod gemv;
pub mod vllm_linear;
pub mod vllm_attention;
pub mod vllm_copy;
pub mod vllm_stage;
pub mod vllm;
pub mod vllm_embedding;
pub mod vllm_residual;
pub mod vllm_qk_rope;
pub mod vllm_forward;
pub mod vllm_output;
pub mod vllm_metadata;
pub mod helpers;
pub mod model;
pub mod tensor;
pub mod tensor_gemm;
pub mod unsplit;
pub mod loss;
