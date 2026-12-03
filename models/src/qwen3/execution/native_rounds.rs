// SPDX-License-Identifier: MIT
//! Live round data for the original native compiler, using the one owner.
//! Stable layer and final-row records support the retained Program recorder.
use crate::qwen;
use super::*;
use qwen3::native::{
    model::{ForwardConfig, Layer},
    workspace::{self, WorkspaceLayout},
};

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
    pub(super) fn checkpoint<'r>(
        &'r self,
        reservation: &'r modelos_core::memory::KvReservation,
        copy: modelos_core::model::runtime::StateCopy,
        prompt: &[u32],
    ) -> Result<qwen::checkpoint::Checkpoint<'r, 'r>> {
        let facts = self.model.binding.directory().metadata();
        qwen::checkpoint::Checkpoint::dense(
            self.inputs.kv,
            self.layers,
            facts.kv_heads,
            facts.head_dim,
            reservation,
            copy,
            prompt,
        )
    }
}
