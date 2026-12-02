// SPDX-License-Identifier: MIT
//! Qwen's geometry and original dense lowering over charged Program storage.
use crate::qwen::binding::Model;
use crate::{
    activation::preparation::{retention_error, Preparation},
    qwen3::native::model,
};
use modelos_core::{
    gpu::{self, entry::DriverWindows, launch::LocalStorage, program::{CopyOperands, CopySlot, Step}},
    model::graph::compose,
    image::modules::Registry,
    model::program::{InstalledProgram, SlotLease},
    Result,
};

extern crate alloc;
use alloc::vec::Vec;
use crate::qwen3_5::{image::Schema, workspace::Layout};

#[derive(Eq)]
pub enum Geometry {
    Dense(model::ForwardConfig, bool),
    Hybrid(u32, [u64; 16], Option<(u32, u32)>, Vec<Layout>),
}

// Layouts are retained binding data; the original command shape is the key.
impl PartialEq for Geometry {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Dense(a, b), Self::Dense(c, d)) => (a, b) == (c, d),
            (Self::Hybrid(a, b, c, _), Self::Hybrid(d, e, f, _)) => (a, b, c) == (d, e, f),
            _ => false,
        }
    }
}

#[cfg(test)]
#[path = "dense_program_tests.rs"]
mod tests;

impl<'a> Preparation<'a, Geometry> {
    /// Reuse layouts with their retained Program; new pass shapes live on the
    /// current recording's stack until installed in the same preparation entry.
    pub(crate) unsafe fn hybrid_layout(
        &self,
        schema: &Schema<'_>,
        layouts: &mut heapless::Vec<Layout, 5>,
        rows: u32,
        prompt: Option<(u32, u32)>,
    ) -> gpu::Result<Layout> {
        let shape = (rows, prompt);
        if let Some(layout) = layouts.iter().find(|l| l.shape() == shape) {
            return Ok(*layout);
        }
        let cached = (&*self.cache.get()).iter().flat_map(|(geometry, _)| match geometry {
            Geometry::Hybrid(_, _, _, layouts) => layouts.as_slice(),
            _ => &[],
        }).find(|l| l.shape() == shape).copied();
        let layout = match cached {
            Some(layout) => layout,
            None => Layout::for_shape(schema, rows, prompt)?,
        };
        layouts.push(layout).unwrap(); // Target plus the four original draft shapes.
        Ok(layout)
    }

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
        upload: &CopyOperands,
        windows: DriverWindows,
        local: LocalStorage,
        sampled: bool,
        copies: &mut [core::mem::MaybeUninit<CopySlot>],
    ) -> Result<&InstalledProgram<'a>> {
        let mut config = plan.config;
        config.tokens = 0; // The explicit readback relocation is a binding, not geometry.
        let geometry = Geometry::Dense(config, sampled);
        if let Some(program) = self.cached(&geometry) {
            return Ok(program);
        }
        let facts = crate::qwen::arch::dense_facts(&plan.config, plan.config.outputs);
        let graph = model.architecture().with_facts(&facts)?;
        slot.begin_recording();
        let (mut storage, relocations) = self.slot_recording_storage(slot, windows, local)?;
        let readback = slot.storage().readback;
        let mut sequence = storage.record(Some(relocations), &[]);
        copies[0].write(sequence.copy(
            upload.source,
            upload.destination,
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
                Step::Kernel { role, parameters, grid, block, shared } => {
                    let entry = registry.find(|s| s.role == role)?;
                    // A model-shaped original kernel declares its launch
                    // resource requirement in the Image; older records omit
                    // the hint (0) and keep the recipe's shared bytes.
                    let shared = match entry.source().dynamic_shared {
                        0 => shared,
                        shared => shared,
                    };
                    entry.launch(sequence, parameters, grid, block, shared, None)?;
                    if role == b"argmax" {
                        sequence.argument(model::ARGMAX_OUTPUT_OFFSET, 0, readback.address())?;
                    }
                    Ok(())
                }
                Step::Copy { source, destination, bytes } => {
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
            &recorded,
            core::slice::from_raw_parts(copies.as_ptr().cast(), copies.len()),
            geometry,
        )
    }

}
