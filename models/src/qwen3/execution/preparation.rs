// SPDX-License-Identifier: MIT
//! Qwen's declared shapes and original dense lowering over charged Program storage.
use crate::qwen::binding::Model;
use crate::qwen3::native::model;
use modelos_core::{
    gpu::{self, entry::DriverWindows, launch::LocalStorage, program::{CopyOperands, ProgramTemplate, Step}},
    model::graph::compose,
    image::modules::Registry,
    model::{program::SlotLease, PreparationHandoff},
    Result,
};

use modelos_core::model::graph::TemplateKey;

#[cfg(test)]
#[path = "dense_program_tests.rs"]
mod tests;

/// Retain one fixed-geometry dense Program and fill its slot-local COPY
/// operands for recording or replay. The caller owns the idle slot lease.
///
/// # Safety
/// The caller owns the idle slot. `model`, `plan`, Registry,
/// metadata ranges and `slot` are the same live binding; its current
/// backing remains retained through the bound Step fence. C7 owns the template.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn record_dense<'s, 'a>(
    preparation: &'s PreparationHandoff<'a>,
    model: &Model<'a>,
    plan: &model::Forward<'_>,
    last_rows: &[u32],
    registry: Registry<'a>,
    slot: &SlotLease<'_, 'a>,
    uploads: impl Iterator<Item = CopyOperands>,
    windows: DriverWindows,
    local: LocalStorage,
    sampled: bool,
    (sampled_rows, host_logits): (u128, u64),
) -> Result<(&'s ProgramTemplate<'a>, &'s [CopyOperands])> {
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
    let selected = last_rows.chunk_by(|a, b| *b == *a + 1).take(
        if sampled && config.selected != config.hidden + u64::from(last_rows[0]) * bytes { last_rows.len() } else { 0 });
    let (mut copy_count, mut upload_count) = (0, 0);
    // Adjacent tails share one COPY and its acquire, with identical row bytes.
    for copy in uploads.inspect(|_| upload_count += 1).chain(selected.scan(config.selected, |destination, rows| {
        let copy = CopyOperands { source: config.hidden + u64::from(rows[0]) * bytes,
            destination: *destination, bytes: (rows.len() as u64 * bytes) as u32 };
        *destination += u64::from(copy.bytes);
        Some(copy)
    })) {
        copies.add(copy_count).write(copy);
        copy_count += 1;
    }
    let copies = core::slice::from_raw_parts(copies, copy_count);
    key.dimensions[7] = sampled_rows as u64;
    key.dimensions[8] = (sampled_rows >> 64) as u64;
    key.dimensions[4..7].copy_from_slice(&[config.kv_slots, upload_count as u64, (copy_count - upload_count) as u64]);
    if let Some(program) = preparation.template.cached(&key, None, None, &[])?.0 { return Ok((program, copies)); }
    slot.begin_recording();
    let (mut storage, relocations) = slot.recording_storage(windows, local);
    let mut sequence = storage.record(relocations, &[]);
    for (i, copy) in copies.iter().take(upload_count).enumerate() {
        sequence.copy(copy.source, copy.destination, copy.bytes, None, Some(i))?;
    }
    let graph = model.architecture();
    let mut facts: [_; 10] = core::array::from_fn(|i| graph.fact(i as u32).to_le_bytes());
    facts[1] = config.rows.to_le_bytes();
    facts[7..9].fill(config.outputs.to_le_bytes());
    let graph = graph.with_facts(&facts);
    compose(&graph, plan, 0..config.layer_count + 1, key.mask, config.rows, (0, &[]), gpu::Error::from, |op, layer, _, o| {
        if op == "select" {
            for (i, copy) in copies.iter().enumerate().skip(upload_count) {
                sequence.copy(copy.source, copy.destination, copy.bytes, None, Some(i))?;
            }
            return Ok(());
        }
        plan.lower(&model.family, u32::from_le_bytes(facts[9]), last_rows, sampled, op, layer, o, &mut |command, pointers| match command {
            Step::Kernel { role, parameters, grid, block, shared } => {
                let entry = registry.entries.iter().find(|entry| entry.source().role == role).ok_or(gpu::Error::Missing)?;
                sequence.kernel(entry.resources(), entry.template(), parameters, grid, block, shared, None, entry.vendor)?;
                for (offset, port, base, scale) in pointers { sequence.argument(offset, port, base, scale)?; }
                Ok(())
            }
            Step::Copy { source, destination, bytes } => {
                sequence.copy(source, destination, bytes, None, None)?;
                sequence.copy_arguments(core::array::from_fn(|_| { let (_, port, base, _) = pointers.next().unwrap(); (port, base) }));
                Ok(())
            },
        })
    })?;
    // Consecutive sampled rows share one readback COPY and acquire.
    let mut rows = (0..config.outputs).filter(|row| sampled_rows >> row & 1 != 0).peekable();
    while let Some(row) = rows.next() {
        let mut count = 1;
        while rows.next_if_eq(&(row + count)).is_some() { count += 1; }
        let offset = u64::from(row) * u64::from(config.vocab_size) * 4;
        sequence.copy(config.logits_f32 + offset, host_logits + offset, count * config.vocab_size * 4, None, None)?;
        sequence.copy_arguments([(25, config.logits_f32), ((1 + config.addresses().len() + plan.layers.len() * 10) as u16, host_logits)]);
    }
    preparation.template.install(&sequence.finish_template()?, key).map(|program| (program, copies)).map_err(super::stage(64))
}
