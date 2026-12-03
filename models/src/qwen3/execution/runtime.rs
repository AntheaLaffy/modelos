// SPDX-License-Identifier: MIT
//! Qwen implementation of the OS runtime port in caller-retained storage.
//! The binding owns the original device/compiler, never another Step
//! loop. Moving an OS handle does not move this model-owned argument frame.
use super::{read_cells, stage, Binding, RetainedRound, Source};
use modelos_core::{
    engine::policy::{
        batch::{PassDemand, PassLimit, ReadyRequest, TokenBudget},
        StepRound,
    },
    gpu::execution::GpuDevice,
    memory::Version,
    model::{self as os_model, Runtime},
    Error, Phase, Result, Work,
};

impl<'a> Runtime<'a> for Binding<'a> {
    fn drafts(&mut self, w: Work) -> modelos_core::engine::policy::abi::Drafts {
        let inputs = &self.compiler.inputs;
        let state = self.speculation(w);
        let proposals = state.proposals(w.position, w.token);
        let mut drafts = modelos_core::engine::policy::abi::Drafts {
            outcome: inputs.outcome(w).take(),
            mtp_len: proposals.len() as u32,
            widest: 2,
            ..modelos_core::engine::policy::abi::Drafts::EMPTY
        };
        drafts.mtp[..proposals.len()].copy_from_slice(proposals);
        drafts
    }
    fn queue_id(&self) -> u32 {
        self.queue_id
    }
    fn device_mut(&mut self) -> &mut GpuDevice<'a, 'a> {
        self.device.as_mut().unwrap()
    }
    fn devices_mut(&mut self) -> (&mut (dyn modelos_core::Device + 'a), Option<&mut dyn modelos_core::Device>, Option<&mut dyn modelos_core::Device>) {
        #[cfg(target_os = "linux")]
        if let Some(vendor) = self.vendor.as_mut() { return (vendor, None, None); }
        (self.device.as_mut().unwrap(), None, None)
    }
    fn link(&mut self) -> u64 { self.device.as_ref().map_or(0, |d| d.channel().link()) }
    fn training_mappings(&self) -> &'a [&'a modelos_core::gpu::page_tables::Mapping] {
        self.compiler.mappings
    }
    fn reserve(&mut self, w: Work, p: &[u32], b: u32) -> Result<()> {
        self.compiler.inputs.reserve(w, p, b)
    }
    fn prompt(&self, w: Work) -> Result<&[u32]> {
        Ok(self.compiler.inputs.prompt(w))
    }
    fn consumed(&self, w: Work) -> Result<&[u32]> {
        self.compiler.inputs.consumed(w)
    }
    fn committed_output(&self, w: Work) -> Result<Option<u32>> {
        let inputs = &self.compiler.inputs;
        Ok(if inputs.reservation(w).writer().is_some() || w.count != 1 {
            None
        } else {
            inputs.speculation(w).cached(w.position, w.token)
        })
    }
    fn release(&mut self, w: Work) -> Result<()> {
        self.compiler.inputs.release(w)
    }
    fn preferred_prefix_tokens(&self, position: u32, maximum: u32) -> Result<Option<u32>> {
        if let Source::Hybrid(rounds) = self.compiler.model {
            let chunk = rounds.metadata.layout.gdn_chunk;
            // Keep splits on original GDN chunks, outside its intermediate solve.
            let boundary = (position + maximum) / chunk * chunk;
            Ok(boundary.checked_sub(position).filter(|&tokens| tokens != 0))
        } else {
            // Append-only KV can project an earlier committed prefix with
            // SavePrefix. Finish this prompt in its ordinary row budget;
            // the Store still saves prompt_len - 1 for identical-prompt hits.
            Ok(None)
        }
    }
    fn mixed(&self) -> bool {
        let model = self.compiler.model;
        model.facts().family == 0 || model.hybrid()
    }
    fn program_capacity(&self) -> (usize, usize) {
        self.compiler.model.architecture().program_capacity()
    }
    fn program_facts<'p>(
        &self,
        phase: Phase,
        work: &[Work],
        ready: &mut [ReadyRequest],
        demands: &mut [PassDemand],
        limits: &'p mut [PassLimit],
    ) -> Result<(usize, TokenBudget<'p>)> {
        if self.compiler.model.hybrid() {
            use crate::qwen::arch::{HYBRID_DECODE_CLASS, HYBRID_FULL_TARGET_CLASS, HYBRID_PREFILL_CLASS, HYBRID_PREFILL_TARGET_CLASS};
            let graph = self.compiler.model.architecture();
            let batch_slots = graph.shape_classes().next().unwrap().batch_slots;
            let supports_mtp = graph.shape_class(HYBRID_DECODE_CLASS).is_some_and(|shape| shape.passes().len() > 1);
            let mtp = supports_mtp && work.len() < batch_slots as usize;
            let class = match (phase == Phase::Decode, mtp) {
                (true, true) => HYBRID_DECODE_CLASS, (true, false) => HYBRID_FULL_TARGET_CLASS,
                (false, true) => HYBRID_PREFILL_CLASS, (false, false) => HYBRID_PREFILL_TARGET_CLASS,
            };
            let shape = graph.shape_class(class).ok_or(Error::Invalid)?;
            let passes = shape.passes().len();
            let ceiling = shape.passes().next().unwrap().rows;
            let mut used = 0;
            for (w, request) in work.iter().zip(ready.iter_mut()) {
                let prompt = self.compiler.inputs.prompt(*w).len() as u32;
                request.ready_tokens = if w.position < prompt {
                    request.ready_tokens.min(prompt - w.position).min(ceiling)
                } else { 1 };
                let capacity = self.compiler.inputs.reservation(*w).capacity();
                let proposals = if phase == Phase::Decode && supports_mtp {
                    (self.speculation(*w).proposals(w.position, w.token).len() as u32)
                        .min(capacity.saturating_sub(w.position + 2))
                } else { 0 };
                // The planner admits the target-only action for every Request,
                // then tries this Request's preferred verification widths.
                for rows in core::iter::once(request.ready_tokens).chain((2..=1 + proposals).rev()) {
                    let end = w.position + rows;
                    for pass in shape.passes() {
                        if pass.id == 2 && (end == capacity || !(phase == Phase::Decode && rows > 1)
                            && !(end >= prompt && capacity - end >= 3)) { continue; }
                        let physical = rows.min(pass.rows);
                        demands[used] = PassDemand {
                            request: request.key, pass: pass.id, target_rows: physical,
                            target_query_work: u64::from(physical) * (u64::from(end) + u64::from(pass.id == 2)),
                        };
                        used += 1;
                    }
                }
            }
            for (pass, limit) in shape.passes().zip(limits.iter_mut()) {
                // Draft shapes run per Request; their whole-batch budget also
                // covers the target shape's admitted Request slots.
                let rows = pass.rows.max(batch_slots);
                *limit = PassLimit {
                    pass: pass.id,
                    physical_rows: rows,
                    query_work: u64::from(rows) * u64::from(self.compiler.model.facts().sequence),
                    per_request_rows: pass.rows,
                };
            }
            // The admitted Image may give this round a smaller prompt budget.
            limits[0].physical_rows = ceiling;
            limits[0].per_request_rows = ceiling;
            limits[0].query_work = u64::from(ceiling) * u64::from(self.compiler.model.facts().sequence);
            return Ok((
                used,
                TokenBudget {
                    round: if work.len() > 1 {
                        StepRound::Slots
                    } else if phase == Phase::Prefill {
                        StepRound::Prefill
                    } else {
                        StepRound::Window
                    },
                    useful_tokens: u64::from(ceiling),
                    passes: &limits[..passes],
                    batch_slots,
                },
            ));
        }

        let graph = self.compiler.model.architecture();
        let shape = graph.shape_classes().next().ok_or(Error::Invalid)?;
        let pass = shape.passes().next().unwrap();
        let prompt = phase == Phase::Prefill;
        let mut rows = 0;
        for ((item, request), demand) in work.iter().zip(ready.iter_mut()).zip(demands.iter_mut()) {
            let remaining =
                (self.compiler.inputs.prompt(*item).len() as u32).saturating_sub(item.position);
            request.ready_tokens = if !prompt || remaining == 0 {
                1
            } else {
                request.ready_tokens.min(remaining).min(pass.rows)
            };
            rows += request.ready_tokens;
            *demand = PassDemand {
                request: request.key,
                pass: pass.id,
                target_rows: request.ready_tokens,
                target_query_work: u64::from(request.ready_tokens),
            };
        }
        let limit = limits.first_mut().ok_or(Error::Capacity)?;
        *limit = PassLimit {
            pass: pass.id,
            physical_rows: pass.rows,
            query_work: u64::from(rows),
            per_request_rows: if prompt { pass.rows } else { 1 },
        };
        Ok((
            work.len(),
            TokenBudget {
                round: StepRound::Slots,
                useful_tokens: u64::from(rows),
                passes: &limits[..1],
                batch_slots: shape.batch_slots,
            },
        ))
    }
    fn program_slots(&self) -> &'a os_model::program::BindingSlots<'a> {
        self.compiler.stable_preparation.slots()
    }
    fn prepare_program_step(
        &mut self, phase: Phase, batch: &[Work], intent: modelos_core::engine::policy::batch::BatchIntent<'_>, slot: &mut os_model::program::SlotLease<'a, 'a>,
    ) -> Result<()> {
        let Source::Qwen(rounds) = self.compiler.model else {
            let Source::Hybrid(rounds) = self.compiler.model else { unreachable!() };
            return self.prepare_hybrid_program(rounds, phase, batch, intent, slot).or_else(|error| {
                if self.device.is_none() { self.clear_prepared()?; }
                Err(error)
            });
        };
        let preparation = self.compiler.stable_preparation;
        unsafe {
            let aliases = slot.aliases();
            let last = core::slice::from_raw_parts_mut(aliases.readback.as_ptr().cast::<u32>().cast_mut(), batch.len());
            let mut config = rounds.config;
            let (mut leading, mut extend) = (0, false);
            for (i, w) in batch.iter().enumerate() {
                config.rows += w.count;
                last[i] = config.rows - 1;
                if w.position >= self.compiler.inputs.prompt(*w).len() as u32 { leading += 1; }
                else { extend = true; }
            }
            config.outputs = batch.len() as u32;
            config.phase = u32::from(phase == Phase::Decode);
            config.decode_rows = if extend { leading } else { 0 };
            config.max_extend = if config.phase == 0 {
                batch[config.decode_rows as usize..].iter().map(|w| w.count).max().unwrap()
            } else { 1 };
            config.tokens = slot.storage().readback.address();
            if config.phase == 1 || batch.len() == 1 {
                config.selected = config.hidden + u64::from(last[0]) * u64::from(config.hidden_size) * 2;
            }
            let sampled = batch.iter().any(|w| w.position + w.count >= self.compiler.inputs.prompt(*w).len() as u32);
            let mut forward = crate::qwen3::native::model::Forward { config, layers: rounds.layers };
            let layout = crate::qwen3::native::metadata::Metadata::write_inputs(
                batch, if phase == Phase::Decode { batch.len() as u32 } else { forward.config.decode_rows },
                self.compiler.inputs.words(), self.compiler.model.facts().sequence,
                batch.iter().map(|w| self.compiler.inputs.slot_ids(*w)),
                core::slice::from_raw_parts_mut(aliases.rows.as_ptr().cast::<u8>().cast_mut(), aliases.rows.len()),
            );
            let f = &mut forward.config;
            f.counter_zero = rounds.inputs.zeros.address();
            for (address, offset) in [(&mut f.ids, layout.ids), (&mut f.positions, layout.positions),
                (&mut f.slots, layout.slots), (&mut f.lengths, layout.lengths), (&mut f.indptr, layout.indptr),
                (&mut f.indices, layout.indices), (&mut f.qo, layout.qo)] {
                *address = rounds.inputs.range.address() + offset;
            }
            let upload = modelos_core::gpu::program::CopyOperands {
                source: aliases.storage.rows.address(), destination: rounds.inputs.range.address(), bytes: layout.indices as u32,
            };
            let (program, copies) = preparation.record_dense(
                rounds.model, &forward, last, self.compiler.registry,
                slot, core::iter::once(upload).chain(self.compiler.inputs.index_copies(batch,
                    forward.config.indices, 8, batch.iter().enumerate().map(|(i, w)|
                        w.position + u32::from(i < if phase == Phase::Decode { batch.len() } else { forward.config.decode_rows as usize })))),
                self.compiler.windows.unwrap(), self.compiler.local.unwrap(), sampled,
            ).map_err(stage(6))?;
            slot.program = Some((program, copies, sampled));
        }
        Ok(())
    }
    fn seal_program_step(
        &mut self,
        phase: Phase,
        step: modelos_core::step::Step<'a>,
        plan: (
            modelos_core::engine::policy::batch::BatchIntent<'_>,
            os_model::program::SlotLease<'a, 'a>,
        ),
        _checkout_worker_copy: &mut dyn FnMut() -> Option<modelos_core::gpu::copy::Lease<'a>>,
    ) -> Result<os_model::program::ProgramStep<'a>> {
        let batch = step.batch();
        let (_, slot) = plan;
        let rounds = match self.compiler.model {
            Source::Qwen(rounds) => rounds,
            Source::Hybrid(_) => return self.seal_hybrid_program(step, slot),
        };
        unsafe {
            let inputs = &mut self.compiler.inputs;
            let assignments = inputs.cpu.add(inputs.layout.assignments).cast::<crate::qwen3::native::metadata::KvAssignment<'a>>();
            for (i, &w) in batch.iter().enumerate() { assignments.add(i).write(inputs.assignment(w, rounds.inputs.kv)); }
            inputs.assigned = core::slice::from_raw_parts(assignments, batch.len());
        }
        let (_, copies, sampled) = slot.program.unwrap();
        let output = unsafe {
            let aliases = slot.aliases();
            self.compiler.inputs.seal_tokens(batch, aliases.rows.as_ptr().cast::<u64>().cast_mut());
            core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
            &*aliases.readback
        };
        self.compiler.inputs.retain_indices(batch, copies[0].destination + u64::from(copies[0].bytes));
        let config = unsafe { &*slot.aliases().extra.as_ptr().cast::<u8>()
            .add(crate::activation::preparation::StepStorage::new::<crate::qwen3::native::model::ForwardConfig>().frame)
            .cast::<crate::qwen3::native::model::ForwardConfig>() };
        let fields = config.addresses();
        self.bind_program_step(slot, step, output, &|port| if port < fields.len() { fields[port] }
            else { let port = port - fields.len(); rounds.layers[port / 10].addresses()[port % 10] }, RetainedRound::Target { sampled })
    }
    fn retire(&mut self, proof: os_model::program::CompletedStep<'_>, out: &mut [u32]) -> Result<()> {
        if matches!(self.retained, Some(RetainedRound::Mtp(_))) { return self.retire_mtp(proof, out); }
        let Some(RetainedRound::Target { sampled }) = self.retained.as_ref() else { return Err(Error::State); };
        let step_batch = proof.batch();
        let publish = proof.succeeded();
        if !publish { self.compiler.inputs.retain_indices(&[], 0); }
        let validation = if !publish {
            Err(Error::State)
        } else if *sampled {
            match proof.readback() {
                Some(cells) => read_cells(cells, &mut out[..step_batch.len()], self.compiler.model.facts().vocab),
                None => Err(Error::Engine),
            }
        } else {
            out.fill(0);
            Ok(())
        };
        // GDN mutates its committed row in place. Append-only KV abort cannot
        // roll that row back. Keep the same Program/writer/pins for recovery;
        // do not expose the preceding Version or let a new round reuse it.
        // A withdrawn preparation accepted no Op and changed no GDN bytes.
        if self.compiler.model.hybrid() && proof.was_accepted() && validation.is_err() {
            self.in_place_failed = true;
            return Err(Error::Engine);
        }
        if validation.is_ok() {
            unsafe { self.compiler.inputs.commit_work(&proof, step_batch, &[]) }
        } else {
            self.compiler.inputs.assigned.iter()
                .for_each(|a| unsafe { a.reservation().release_writer_after_fence() });
        }
        self.clear_prepared()?;
        self.retained = None;
        self.compiler.inputs.assigned = &[];
        validation
    }
    unsafe fn restore(
        &mut self,
        work: Work,
        version: &Version,
        done: &os_model::program::CompletedStep<'_>,
    ) -> Result<()> {
        self.compiler.inputs.reservation(work).restore_after_fence(done, version);
        self.compiler.inputs.set_speculation(work, crate::qwen3_5::speculation::Speculation::EMPTY);
        Ok(())
    }
    fn version(&self, work: Work) -> Result<Version> {
        if self.in_place_failed {
            return Err(Error::Engine);
        }
        Ok(self.compiler.inputs.reservation(work).version())
    }
    fn checkpoint_layout(
        &self,
        w: Work,
        copy: os_model::StateCopy,
    ) -> Result<Option<os_model::CheckpointLayout>> {
        let (reservation, prompt) = self.checkpoint_inputs(w, copy)?;
        Ok(match &self.compiler.model {
            Source::Hybrid(rounds) => rounds.checkpoint(reservation, copy, prompt)?,
            Source::Qwen(rounds) => Some(rounds.checkpoint(reservation, copy, prompt)?),
        }.map(|v| v.layout()))
    }
    fn checkpoint(
        &self,
        w: Work,
        copy: os_model::StateCopy,
        _layout: os_model::CheckpointLayout,
        schema: &mut [u8],
        regions: &mut [modelos_core::memory::Region],
    ) -> Result<()> {
        let (reservation, prompt) = self.checkpoint_inputs(w, copy)?;
        match &self.compiler.model {
            Source::Hybrid(rounds) => rounds.checkpoint(reservation, copy, prompt)?.ok_or(Error::State)?,
            Source::Qwen(rounds) => rounds.checkpoint(reservation, copy, prompt)?,
        }.encode(schema, regions).map(|_| ())
    }
    fn detach(&mut self) -> Result<modelos_core::gpu::channel::Channel<'a>> {
        if !self.is_idle() {
            return Err(Error::State);
        }
        let device = self.device.take().unwrap();
        match device.into_channel() {
            Ok(channel) => Ok(channel),
            Err(device) => {
                self.device = Some(device);
                Err(Error::Engine)
            }
        }
    }

    fn is_idle(&self) -> bool {
        Binding::is_idle(self)
    }
}
