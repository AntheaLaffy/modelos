// SPDX-License-Identifier: MIT
//! Qwen's declared shapes and original dense lowering over charged Program storage.
use crate::qwen::binding::Model;
use crate::{
    activation::preparation::Preparation,
    qwen3::native::model,
};
use modelos_core::{
    gpu::{self, entry::DriverWindows, launch::LocalStorage, program::{CopyOperands, ProgramTemplate, Step}},
    model::graph::compose,
    image::modules::Registry,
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
            shape: crate::qwen::arch::DENSE_SAMPLE_CLASS,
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
        // The charged slot keeps the current COPY operands through replay.
        let frame = crate::activation::preparation::StepStorage::new::<model::ForwardConfig>();
        cpu.add(frame.frame).cast::<model::ForwardConfig>().write(plan.config);
        let copies = cpu.add(frame.bytes).cast::<CopyOperands>();
        // An exact contiguous hidden-row view supplies the head without a transfer.
        let bytes = u64::from(config.hidden_size) * 2;
        let select_count = if sampled && !(config.selected == config.hidden + u64::from(last_rows[0]) * bytes
            && last_rows.windows(2).all(|r| r[1] == r[0] + 1)) { last_rows.len() } else { 0 };
        let reset: gpu::program::Launch = model.family.launch_frame(model.family.entry(b"argmax")?,
            &[config.outputs.into(), config.vocab_size.into(), 1, 512], &[0; 4])?;
        let reset = (sampled && reset.semaphore_bytes != 0).then_some(CopyOperands {
            source: config.counter_zero, destination: config.counters, bytes: reset.semaphore_bytes as u32,
        });
        let mut copy_count = 0;
        for copy in uploads.chain(last_rows.iter().take(select_count).enumerate().map(|(i, &row)| CopyOperands {
            source: config.hidden + u64::from(row) * bytes,
            destination: config.selected + i as u64 * bytes, bytes: bytes as u32,
        })).chain(reset) {
            copies.add(copy_count).write(copy);
            copy_count += 1;
        }
        let upload_count = copy_count - select_count - usize::from(reset.is_some());
        let copies = core::slice::from_raw_parts(copies, copy_count);
        key.dimensions[4..6].copy_from_slice(&[config.kv_slots, copy_count as u64]);
        if let Some(program) = self.cached(&key, #[cfg(target_os = "linux")] None, None, &[])?.0 { return Ok((program, copies)); }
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
            sequence.copy(copy.source, copy.destination, copy.bytes, None, Some(i))?;
        }
        let facts = crate::qwen::arch::dense_facts(&config, config.outputs);
        let graph = model.architecture().with_facts(&facts);
        compose(&graph, &plan, 0..config.layer_count + 1, key.mask, config.rows, (0, &[]), gpu::Error::from, |op, layer, _, o| {
            if op == "select" {
                for (i, copy) in copies.iter().enumerate().skip(upload_count).take(select_count) {
                    sequence.copy(copy.source, copy.destination, copy.bytes, None, Some(i))?;
                }
                return Ok(());
            }
            plan.lower(&model.family, u32::from_le_bytes(facts[9]), last_rows, sampled, op, layer, o, &mut |command, pointers| match command {
                Step::Kernel { role, parameters, grid, block, shared } => {
                    let entry = registry.entries.iter().find(|entry| entry.source().role == role).ok_or(gpu::Error::Missing)?;
                    sequence.kernel(entry.resources(), entry.template(), parameters, grid, block, shared, None, entry.vendor)?;
                    for pointer in pointers {
                        let value = u64::from_le_bytes(parameters[pointer..pointer + 8].try_into().unwrap());
                        sequence.argument(pointer, (value >> 32) as u16, value & !u64::from(u32::MAX), 1);
                    }
                    Ok(())
                }
                Step::Copy { bytes, .. } => {
                    let copy = copies[copy_count - 1];
                    sequence.copy(copy.source, copy.destination, bytes, None, Some(copy_count - 1))?;
                    Ok(())
                },
            })
        })?;
        let recorded = sequence.finish_template()?;
        let program = self.retain_and_install(&recorded, key).map_err(super::stage(64))?;
        Ok((program, copies))
    }

}
