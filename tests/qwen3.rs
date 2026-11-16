// SPDX-License-Identifier: MIT
//! Original Qwen operator/argument composition, using the sole OS crate.
#[path="qwen3/attention.rs"] mod attention;
#[path="qwen3/copy.rs"] mod copy;
#[path="qwen3/extend.rs"] mod extend;
#[path="qwen3/flashinfer.rs"] mod flashinfer;
#[path="qwen3/flashinfer_plan.rs"] mod flashinfer_plan;
#[path="qwen3/gemm.rs"] mod gemm;
#[path="qwen3/gemv.rs"] mod gemv;
#[path="qwen3/helpers.rs"] mod helpers;
#[path="qwen3/loss.rs"] mod loss;
#[path="qwen3/matmul_variants.rs"] mod matmul_variants;
#[path="qwen3/model.rs"] mod model;
#[path="qwen3/tensor.rs"] mod tensor;
#[path="qwen3/tensor_gemm.rs"] mod tensor_gemm;
