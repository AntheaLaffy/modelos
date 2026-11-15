// SPDX-License-Identifier: MIT
//! Transitional import surface for architecture composition. Device code is
//! owned once in os/dev/gpu; model adapters move into models/qwen3 next.
pub use device::{Error, Result};
pub use device::cubin::{Cubin, Kernel, Parameter, Section};
pub(crate) use device::cubin::align;
pub mod attention;
pub use crate::memory::state;
pub mod copy;
pub mod ffi;
pub use device::program;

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
pub use device::waits as wait_chain;

pub mod loss;


#[path = "../../../os/dev/gpu/mod.rs"]
pub mod device;
pub use device::{channel, dma, launch, transfer};
pub use device::checkpoint as checkpoint_copy;

#[path = "../../../os/dev/gpu/state_owner.rs"]
pub mod state_owner;
