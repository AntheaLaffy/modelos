// SPDX-License-Identifier: MIT
//! Original Qwen operator/argument composition, using the sole OS crate.
#[path = "qwen3/frames.rs"]
mod frames;
#[path = "qwen3/matmul_variants.rs"]
mod matmul_variants;
#[path = "qwen3/model.rs"]
mod model;
#[path = "qwen3/tensor.rs"]
mod tensor;
#[path = "../tools/arch/graph.rs"]
mod graph;
#[path = "../tools/arch/recipe.rs"]
mod recipe;
