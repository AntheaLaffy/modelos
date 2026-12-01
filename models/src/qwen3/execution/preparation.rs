// SPDX-License-Identifier: MIT
//! Qwen's geometry and original dense lowering over charged Program storage.
use crate::{
    activation::preparation::{retention_error, Preparation},
    qwen3::{native::model, program::InputUpload, Model},
};
use modelos_core::{
    gpu::program::Storage,
    image::modules::Registry,
    model::{graph::Graph, program::{InstalledProgram, SlotLease}},
    Result,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Geometry {
    Dense(model::ForwardConfig, bool),
    Hybrid(u32, [u64; 16]),
}

impl<'a> Preparation<'a, Geometry> {
    /// Record and retain one fixed-geometry dense sampled Program from the
    /// original Qwen encoder. The caller still owns the slot lease and no GPU
    /// submission or Step is created here.
    ///
    /// # Safety
    /// The caller is the exclusive idle owner. `model`, `plan`, Registry,
    /// metadata ranges and `slot` are the same live binding; every
    /// backing remains retained through cache removal and all later Flights.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn record_dense(
        &self,
        model: &Model<'a>,
        plan: &model::Forward<'_>,
        last_rows: &[u32],
        registry: Registry<'a>,
        slot: &SlotLease<'_, 'a>,
        upload: &InputUpload<'a>,
        context: &Storage<'a>,
        sampled: bool,
    ) -> Result<&InstalledProgram<'a>> {
        let rows = plan.config.rows;
        let mut config = plan.config;
        config.tokens = 0; // The explicit readback relocation is a binding, not geometry.
        let geometry = Geometry::Dense(config, sampled);
        // Decode and single-output rows are canonical; hidden passes do not
        // gather. Multi-output prefill embeds its exact last-row Copy walk,
        // so record that layout anew without imposing a cache-size limit.
        if config.phase == 1 || config.outputs == 1 || !sampled {
            if let Some(program) = self.cached(geometry) {
                return Ok(program);
            }
        }
        let facts = crate::qwen3::arch::facts(&plan.config, plan.config.outputs);
        let passes = [modelos_core::model::graph::PassShape {
            id: 0,
            rows,
            segments: if sampled { 0b11 } else { 0b01 },
        }];
        let shapes = [modelos_core::model::graph::ShapeClass {
            id: crate::qwen3::arch::DENSE_SAMPLE_CLASS,
            passes: &passes,
        }];
        let architecture = model.architecture().map_err(|_| modelos_core::Error::Invalid)?;
        let graph = Graph::parse(architecture)?
            .with_facts(&facts)?
            .with_shape_classes(&shapes);
        // prepare_program_step retains the preceding cache until its actual
        // ticket retires. Only this now-idle owner can reuse its CPU arenas.
        self.recycle_template();
        let (mut storage, relocations) = self.slot_recording_storage(slot, context)?;
        let (recorded, copy_slot) = model
            .record_native_relocatable(
                &graph,
                plan,
                last_rows,
                registry,
                &mut storage,
                InputUpload { ..*upload },
                (relocations, slot.storage().readback),
                sampled,
            )
            .map_err(retention_error)?;
        self.retain_and_install(
            &graph,
            crate::qwen3::arch::DENSE_SAMPLE_CLASS,
            if sampled { 3 } else { 1 },
            &recorded,
            &[copy_slot],
            slot,
            geometry,
            sampled,
        )
    }

}
