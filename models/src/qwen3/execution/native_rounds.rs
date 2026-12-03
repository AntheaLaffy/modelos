// SPDX-License-Identifier: MIT
//! Live round data for the original native compiler, using the one owner.
//! Stable layer and final-row records support the retained Program recorder.
use crate::qwen;
use super::*;
use qwen3::native::{
    model::{Forward, ForwardConfig, Layer},
    workspace::{self, WorkspaceLayout},
};

/// Charged workspace, layers and final rows retained by activation.
/// Mutation is private to Native while no accepted reader exists.
#[derive(Clone, Copy)]
pub struct NativeRounds<'a> {
    pub(crate) model: &'a qwen::binding::Model<'a>,
    config: ForwardConfig,
    layers: &'a [Layer],
    pub(super) inputs: &'a NativeInputs<'a>,
    last: *mut u32,
}
impl<'a> NativeRounds<'a> {
    /// Bind actual model scratch and immovable private CPU argument records.
    /// # Safety
    /// The workspace Mapping's MMU fence has completed. Every layer weight/KV
    /// address refers to this model's initialized, retained Objects. Forward
    /// kernels overwrite scratch before reading it; no other writer/move may
    /// touch it through drainage. last is pinned external charged storage
    /// and this Instance alone may write them between accepted Steps. In
    /// particular no observer retains references across the next prepare.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn after_mapping(
        model: &'a qwen::binding::Model<'a>,
        registry: Registry<'a>,
        workspace: MappedRange<'a>,
        layers: &'a [Layer],
        inputs: &'a NativeInputs<'a>,
        last: &'a mut [u32],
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
            last: last.as_mut_ptr(),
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
    // Binding retained this model and these rounds together. Only its idle
    // Native owner updates their records after the preceding Program drains.
    pub(super) unsafe fn prepare(
        &self,
        c: &Compiler<'a>,
        phase: Phase,
        work: &'a [Work],
        output: MappedRange<'a>,
    ) -> (Forward<'a>, &'a [u32], bool) {
        let mut leading = 0;
        let mut extend = false;
        let mut sample = false;
        let last = core::slice::from_raw_parts_mut(self.last, work.len());
        let mut config = self.config;
        for (i, w) in work.iter().enumerate() {
            config.rows += w.count;
            last[i] = config.rows - 1;
            let prompt = c.inputs.prompt(*w).len();
            let decode = w.position as usize >= prompt;
            if decode {
                leading += 1;
            } else {
                extend = true;
            }
            sample |= (w.position + w.count) as usize >= prompt;
        }

        config.outputs = work.len() as u32;
        config.phase = u32::from(phase == Phase::Decode);
        config.decode_rows = if extend { leading } else { 0 };
        config.max_extend = if config.phase == 0 {
            work[config.decode_rows as usize..].iter().map(|w| w.count).max().unwrap()
        } else { 1 };
        config.tokens = output.address();
        // Decode and single-request tails use the retained hidden row directly.
        if config.phase == 1 || work.len() == 1 {
            config.selected = config.hidden + u64::from(last[0]) * u64::from(config.hidden_size) * 2;
        }
        (Forward { layers: self.layers, config }, last, sample)
    }
}
