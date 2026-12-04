// SPDX-License-Identifier: MIT
//! Original Qwen operator/argument composition, using the sole OS crate.
#[path = "qwen3/frames.rs"]
mod frames;
#[path = "qwen3/matmul_variants.rs"]
mod matmul_variants;
#[path = "qwen3/recipe_rules.rs"]
mod recipe_rules;
#[path = "qwen3/model.rs"]
mod model;
#[path = "../tools/arch/graph.rs"]
mod graph;
#[path = "../tools/arch/recipe.rs"]
mod recipe;
#[path = "support/qwen_forward.rs"]
mod forward;
