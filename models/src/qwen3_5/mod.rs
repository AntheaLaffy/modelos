// SPDX-License-Identifier: MIT
//! Qwen3.5 hybrid attention semantics over original SGLang kernels.
//! Image metadata supplies geometry and specialization; the OS keeps all
//! allocation, mapping, version publication and device submission ownership.
pub mod gdn;

mod program;
pub use program::{Invocation,Op};
pub mod linear;
pub mod blockscaled;
pub mod quantization;
pub mod attention;
pub mod plan;
pub mod fp8_matrix;
pub mod kv_store;
pub mod gate;
pub mod transform;
pub mod norm;
pub mod pointwise;
pub mod tensor;
pub mod image;
pub mod state;
pub mod binding;
pub use binding::Model;
pub mod specialization;
pub mod workspace;
pub mod observation;
pub mod commands;
pub mod layers;
pub mod sampling;
pub mod forward;
pub mod metadata;
mod compile;
pub mod rounds;
pub mod activation;
pub mod checkpoint;
pub mod prefill;
pub mod prefill_qkv;
pub mod nvjet;
pub mod prompt_tables;
pub mod prompt;

pub mod mtp;
