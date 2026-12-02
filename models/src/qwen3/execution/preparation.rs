// SPDX-License-Identifier: MIT
//! Qwen's geometry and original dense lowering over charged Program storage.
use crate::{
    activation::preparation::{retention_error, Preparation},
    qwen3::{native::model, program::InputUpload, Model},
};
use modelos_core::{
    gpu::{self, entry::DriverWindows, launch::LocalStorage, program::CopySlot},
    model::graph::compose,
    image::modules::Registry,
    model::program::{InstalledProgram, SlotLease},
    Result,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Geometry {
    Dense(model::ForwardConfig, bool),
    Hybrid(u32, [u64; 16]),
}

#[cfg(test)]
#[path = "dense_program_tests.rs"]
mod tests;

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
        windows: DriverWindows,
        local: LocalStorage,
        sampled: bool,
        copies: &mut [core::mem::MaybeUninit<CopySlot>],
    ) -> Result<&InstalledProgram<'a>> {
        let rows = plan.config.rows;
        let mut config = plan.config;
        config.tokens = 0; // The explicit readback relocation is a binding, not geometry.
        let geometry = Geometry::Dense(config, sampled);
        if let Some(program) = self.cached(geometry) {
            return Ok(program);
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
        let graph = model
            .architecture()
            .with_facts(&facts)?
            .with_shape_classes(&shapes);
        // prepare_program_step retains the preceding cache until its actual
        // ticket retires. Only this now-idle owner can reuse its CPU arenas.
        self.recycle_template();
        let (mut storage, relocations) = self.slot_recording_storage(slot, windows, local)?;
        let readback = slot.storage().readback;
        let mut sequence = storage.record(Some(relocations), &[]).map_err(retention_error)?;
        copies[0].write(sequence.copy(
            upload.source.address(),
            upload.destination.address(),
            upload.bytes,
            None,
        ).map_err(retention_error)?);
        let mut copy_count = 1;
        let recipe = model.recipe().map_err(|_| modelos_core::Error::Invalid)?;
        let layers = 0..plan.config.layer_count + 1;
        let segments = if sampled { 0b11 } else { 0b01 };
        let rows = plan.config.rows;
        sequence.append(|sequence| compose(&graph, plan, layers, segments, rows, 0, gpu::Error::from, |op, layer, _, o| {
            plan.lower(&recipe, last_rows, sampled, op, layer, o, &mut |command| match command {
                model::Op::Kernel(call) => {
                    let entry = registry.find(|s| s.role == call.role)?;
                    // A model-shaped original kernel declares its launch
                    // resource requirement in the Image; older records omit
                    // the hint (0) and keep the recipe's shared bytes.
                    let shared = match entry.source().dynamic_shared {
                        0 => call.shared,
                        shared => shared,
                    };
                    entry.launch(sequence, call.parameters, call.grid, call.block, shared, None)?;
                    if call.role == b"argmax" {
                        let bytes = u64::from(plan.config.outputs) * 8;
                        sequence.readback_argument(model::ARGMAX_OUTPUT_OFFSET, readback, bytes)?;
                    }
                    Ok(())
                }
                model::Op::Copy { source, destination, bytes } => {
                    let port = sequence.copy(source, destination, bytes, None)?;
                    if op == "select" {
                        copies[copy_count].write(port);
                        copy_count += 1;
                    }
                    Ok(())
                }
            })
        })).map_err(retention_error)?;
        let recorded = sequence.finish_template().map_err(retention_error)?;
        self.retain_and_install(
            &graph,
            crate::qwen3::arch::DENSE_SAMPLE_CLASS,
            if sampled { 3 } else { 1 },
            &recorded,
            core::slice::from_raw_parts(copies.as_ptr().cast(), copies.len()),
            slot,
            geometry,
        )
    }

}
