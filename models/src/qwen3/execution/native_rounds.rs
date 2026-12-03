// SPDX-License-Identifier: MIT
//! Live round data for the original native compiler, using the one owner.
//! Stable layer and final-row records support the retained Program recorder.
use crate::qwen;
use super::*;
use qwen3::native::{
    model::{ForwardConfig, Layer},
    workspace::{self, WorkspaceLayout},
};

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
    pub(crate) model: &'a qwen::binding::Model<'a>,
    pub(super) config: ForwardConfig,
    pub(super) layers: &'a [Layer],
    pub(super) inputs: &'a NativeInputs<'a>,
}
impl<'a> NativeRounds<'a> {
    /// Bind actual model scratch and immovable private CPU argument records.
    /// # Safety
    /// The workspace Mapping's MMU fence has completed. Every layer weight/KV
    /// address refers to this model's initialized, retained Objects. Forward
    /// kernels overwrite scratch before reading it; no other writer/move may
    /// touch it through drainage.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn after_mapping(
        model: &'a qwen::binding::Model<'a>,
        registry: Registry<'a>,
        workspace: MappedRange<'a>,
        layers: &'a [Layer],
        inputs: &'a NativeInputs<'a>,
        kv_slots: u32,
        compute_units: u32,
    ) -> Result<Self> {
        let layout = WorkspaceLayout::for_model(model).map_err(|_| Error::Invalid)?;

        Ok(Self {
            model,
            config: layout.bind(model, workspace.address(), kv_slots, compute_units,
                workspace::norm_abi(registry).map_err(|_| Error::Invalid)?)
                .map_err(|_| Error::Invalid)?,
            layers,
            inputs,
        })
    }
}
