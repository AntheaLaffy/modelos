// SPDX-License-Identifier: MIT
//! Qwen's declared shapes and original dense lowering over charged Program storage.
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

use modelos_core::model::graph::TemplateKey;

#[cfg(test)]
#[path = "dense_program_tests.rs"]
mod tests;

impl<'a> Preparation<'a> {
    /// Record and retain one fixed-geometry dense sampled Program from the
    /// original Qwen encoder. The caller still owns the slot lease and no GPU
    /// submission or Step is created here. The returned slot-local COPY operands
    /// come from the same lowering on recording and replay.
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
    ) -> Result<(&InstalledProgram<'a>, &[CopyOperands])> {
        let config = &plan.config;
        let mut key = TemplateKey {
            image: self.image, shape: crate::qwen::arch::DENSE_SAMPLE_CLASS,
            mask: if sampled { 0b11 } else { 0b01 }, dimensions: [0; 20],
        };
        // Original dense kernels embed row/output counts and the decode-prefix
        // split in their scalar arguments and launches. Extend lengths instead
        // come from qo; only ceil(max_extend / 64) changes its launch grid.
        key.dimensions[..5].copy_from_slice(&[
            config.rows.into(), config.outputs.into(), config.phase.into(),
            config.decode_rows.into(), config.max_extend.div_ceil(64).into(),
        ]);
        let cached = self.cached(&key);
        let (_, cpu) = self.step_storage(slot)?;
        // The charged slot keeps operands beside recording ports until installation.
        let copies = cpu.add(crate::activation::preparation::StepStorage::new::<()>(1).bytes).cast::<CopyOperands>();
        let ports = copies.add(last_rows.len() + 1).cast::<core::mem::MaybeUninit<CopySlot>>();
        copies.write(*upload);
        let facts = crate::qwen::arch::dense_facts(&plan.config, plan.config.outputs);
        let graph = model.architecture().with_facts(&facts);
        if cached.is_none() { slot.begin_recording(); }
        let (mut storage, relocations) = self.slot_recording_storage(slot, windows, local);
        let readback = slot.storage().readback;
        let mut sequence = cached.is_none().then(|| storage.record(Some(relocations), &[]));
        if let Some(sequence) = sequence.as_mut() {
            (*ports).write(sequence.copy(upload.source, upload.destination, upload.bytes, None).map_err(retention_error)?);
        }
        let mut copy_count = 1;
        compose(&graph, plan, if cached.is_some() { config.layer_count } else { 0 }..config.layer_count + 1, key.mask, config.rows, 0, gpu::Error::from, |op, layer, _, o| {
            if cached.is_some() && op != "select" { return Ok(()); }
            plan.lower(&model.family, last_rows, sampled, op, layer, o, &mut |command| match command {
                Step::Kernel { role, parameters, grid, block, shared } => {
                    let sequence = sequence.as_mut().unwrap();
                    registry.find(|s| s.role == role)?.launch(sequence, parameters, grid, block, shared, None)?;
                    if role == b"argmax" {
                        sequence.argument(model::ARGMAX_OUTPUT_OFFSET, 0, readback.address());
                    }
                    Ok(())
                }
                Step::Copy { source, destination, bytes } => {
                    if let Some(sequence) = sequence.as_mut() {
                        let port = sequence.copy(source, destination, bytes, None)?;
                        if op == "select" { (*ports.add(copy_count)).write(port); }
                    }
                    if op == "select" {
                        copies.add(copy_count).write(CopyOperands { source, destination, bytes });
                        copy_count += 1;
                    }
                    Ok(())
                }
            })
        }).map_err(retention_error)?;
        let program = if let Some(sequence) = sequence {
            let recorded = sequence.finish_template().map_err(retention_error)?;
            self.retain_and_install(&recorded, core::slice::from_raw_parts(ports.cast(), copy_count), key)?
        } else { cached.unwrap() };
        Ok((program, core::slice::from_raw_parts(copies, copy_count)))
    }

}
