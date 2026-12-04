// SPDX-License-Identifier: MIT
//! Live round data for the original native compiler, using the one owner.
//! Stable layer and final-row records support the retained Program recorder.
use crate::qwen;
use crate::qwen3::native::model::{ForwardConfig, Layer};
use modelos_core::memory::state::transfer::MappedRange;

/// Per-round data borrowed through this Instance's accepted Step drainage.
/// This is a payload port, not an input allocator or another execution loop.
pub struct NativeInputs<'a> {
    pub range: MappedRange<'a>,
    /// The KV's one range over every extent (`Model::initialize_metadata`).
    pub kv: MappedRange<'a>,
    pub zeros: MappedRange<'a>,
}

/// Charged workspace, layers and final rows retained by activation.
/// Mutation is private to Native while no accepted reader exists.
#[derive(Clone, Copy)]
pub struct NativeRounds<'a> {
    pub model: &'a qwen::binding::Model<'a>,
    pub config: ForwardConfig,
    pub layers: &'a [Layer],
    pub inputs: &'a NativeInputs<'a>,
}
