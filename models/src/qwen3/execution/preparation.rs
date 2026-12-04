// SPDX-License-Identifier: MIT
//! Qwen's declared shapes and original dense lowering over charged Program storage.
use crate::qwen::binding::Model;
use crate::{
    activation::preparation::{retention_error, Preparation},
    qwen3::native::model,
};
use modelos_core::{
    gpu::{self, entry::DriverWindows, launch::LocalStorage, program::{CopyOperands, CopySlot, ProgramTemplate, Step}},
    model::graph::compose,
    image::{modules::Registry, activation::resources::ProgramImage},
    model::program::SlotLease,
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
    /// are filled once for recording or replay, independently of graph composition.
    ///
    /// # Safety
    /// The caller owns the idle slot. `model`, `plan`, Registry,
    /// metadata ranges and `slot` are the same live binding; its current
    /// backing remains retained through the bound Step fence. C7 owns the template.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn record_dense(
        &self,
        model: &Model<'a>,
        plan: &model::Forward<'_>,
        last_rows: &[u32],
        registry: Registry<'a>,
        slot: &SlotLease<'_, 'a>,
        uploads: impl Iterator<Item = CopyOperands>,
        windows: DriverWindows,
        local: LocalStorage,
        sampled: bool,
    ) -> Result<(&ProgramTemplate<'a>, &[CopyOperands])> {
        let config = &plan.config;
        let mut key = TemplateKey {
            image: self.image, shape: crate::qwen::arch::DENSE_SAMPLE_CLASS,
            mask: if sampled { 0b11 } else { 0b01 }, dimensions: [0; 20],
        };
        // Original dense kernels embed row/output counts and the decode-prefix
        // split in their scalar arguments and launches. Extend lengths instead
        // come from qo; only ceil(max_extend / 64) changes its launch grid.
        key.dimensions[..4].copy_from_slice(&[
            config.rows.into(), config.outputs.into(),
            if config.phase == 1 { config.rows.into() } else { config.decode_rows.into() },
            if config.phase == 1 { 0 } else { config.max_extend.div_ceil(64).into() },
        ]);
        let cpu = slot.aliases().extra.as_mut_ptr().cast::<u8>();
        // The charged slot keeps operands beside recording ports until installation.
        let frame = crate::activation::preparation::StepStorage::new::<model::ForwardConfig>();
        cpu.add(frame.frame).cast::<model::ForwardConfig>().write(plan.config);
        let copies = cpu.add(frame.bytes).cast::<CopyOperands>();
        let ports = copies.add(2 * last_rows.len() + 1).cast::<core::mem::MaybeUninit<CopySlot>>();
        // An exact contiguous hidden-row view supplies the head without a transfer.
        let bytes = u64::from(config.hidden_size) * 2;
        let select_count = if sampled && !(config.selected == config.hidden + u64::from(last_rows[0]) * bytes
            && last_rows.windows(2).all(|r| r[1] == r[0] + 1)) { last_rows.len() } else { 0 };
        let mut copy_count = 0;
        for copy in uploads.chain(last_rows.iter().take(select_count).enumerate().map(|(i, &row)| CopyOperands {
            source: config.hidden + u64::from(row) * bytes,
            destination: config.selected + i as u64 * bytes, bytes: bytes as u32,
        })) {
            copies.add(copy_count).write(copy);
            copy_count += 1;
        }
        let upload_count = copy_count - select_count;
        let copies = core::slice::from_raw_parts(copies, copy_count);
        key.dimensions[4..6].copy_from_slice(&[config.kv_slots, copy_count as u64]);
        if let Some((_, ProgramImage::Native(program))) = self.cached(&key, false) { return Ok((program, copies)); }
        slot.begin_recording();
        let (mut storage, relocations) = self.slot_recording_storage(slot, windows, local);
        let mut config = plan.config;
        let mut layers = plan.layers.to_vec();
        let fields = core::slice::from_raw_parts_mut(core::ptr::addr_of_mut!(config).byte_add(core::mem::offset_of!(model::ForwardConfig, ids)).cast(), plan.config.addresses().len());
        let layer_fields = core::slice::from_raw_parts_mut(layers.as_mut_ptr().cast::<u64>(), layers.len() * 10);
        for (port, field) in fields.iter_mut().chain(layer_fields).enumerate() { *field = (port as u64 + 1) << 32; }
        let plan = model::Forward { config, layers: &layers };
        let mut sequence = storage.record(relocations, &[]);
        for (i, copy) in copies.iter().take(upload_count).enumerate() {
            (*ports.add(i)).write(sequence.copy(copy.source, copy.destination, copy.bytes, None).map_err(retention_error).map_err(super::stage(61))?);
        }
        let facts = crate::qwen::arch::dense_facts(&config, config.outputs);
        let graph = model.architecture().with_facts(&facts);
        compose(&graph, &plan, 0..config.layer_count + 1, key.mask, config.rows, 0, gpu::Error::from, |op, layer, _, o| {
            if op == "select" {
                for (i, copy) in copies.iter().enumerate().skip(upload_count) {
                    (*ports.add(i)).write(sequence.copy(copy.source, copy.destination, copy.bytes, None)?);
                }
                return Ok(());
            }
            plan.lower(&model.family, u32::from_le_bytes(facts[9]), last_rows, sampled, op, layer, o, &mut |command, pointers| match command {
                Step::Kernel { role, parameters, grid, block, shared } => {
                    let entry = registry.find(|s| s.role == role)?;
                    sequence.kernel(entry.resources(), entry.template(), parameters, grid, block, shared, None, entry.vendor)?;
                    for pointer in pointers {
                        let value = u64::from_le_bytes(parameters[pointer..pointer + 8].try_into().unwrap());
                        sequence.argument(pointer, (value >> 32) as u16, value & !u64::from(u32::MAX), 1);
                    }
                    Ok(())
                }
                Step::Copy { source, destination, bytes } => {
                    sequence.copy(source, destination, bytes, None)?;
                    sequence.copy_arguments([(source >> 32) as u16, (destination >> 32) as u16]);
                    Ok(())
                },
            })
        }).map_err(retention_error).map_err(super::stage(62))?;
        let recorded = sequence.finish_template().map_err(retention_error).map_err(super::stage(63))?;
        let program = self.retain_and_install(&recorded, core::slice::from_raw_parts(ports.cast(), copy_count), key).map_err(super::stage(64))?;
        Ok((program, copies))
    }

}
