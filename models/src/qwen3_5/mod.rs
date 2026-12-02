// SPDX-License-Identifier: MIT
//! Qwen3.5 hybrid attention semantics over original SGLang kernels.
//! Image metadata supplies geometry and specialization; the OS keeps all
//! allocation, mapping, version publication and device submission ownership.
pub mod gdn;

mod program;
pub use modelos_core::gpu::program::Invocation;
pub use program::Op;
pub mod attention;
pub mod binding;
pub mod blockscaled;
pub mod fp8_matrix;
pub mod gate;
pub mod image;
pub mod linear;
pub mod norm;
pub mod plan;
pub mod quantization;
pub mod state;
pub mod tensor;
pub mod transform;
pub use binding::Model;
pub(crate) mod activation;
pub mod checkpoint;
pub mod commands;
pub(crate) mod compile;
pub mod forward;
pub mod layers;
pub mod metadata;
pub mod nvjet;
pub mod prefill;
pub mod prefill_qkv;
pub mod prompt;
pub mod prompt_tables;
pub(crate) mod rounds;
pub mod sampling;
pub mod specialization;
pub(crate) mod speculation;
pub mod workspace;

pub mod mtp;

pub mod arch;

pub(crate) fn invalid(_: modelos_core::gpu::Error) -> modelos_core::Error {
    modelos_core::Error::Invalid
}
