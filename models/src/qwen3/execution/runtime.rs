// SPDX-License-Identifier: MIT
//! Qwen implementation of the OS runtime port in caller-retained storage.
//! The binding owns the original device/compiler, never another Step
//! loop. Moving an OS handle does not move this model-owned argument frame.
extern crate alloc;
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
        let inputs = &self.inputs;
        if !inputs.sampling(w).is_greedy() { return modelos_core::engine::policy::abi::Drafts::EMPTY; }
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
        self.mappings
    }
    fn reserve(&mut self, w: Work, p: &[u32], b: u32) -> Result<()> {
        self.inputs.reserve(w, p, b)
    }
    fn set_sampling(&mut self, w: Work, sampling: modelos_core::engine::Sampling) -> Result<()> {
        self.inputs.set_sampling(w, sampling)
    }
    fn prompt(&self, w: Work) -> Result<&[u32]> {
        Ok(self.inputs.prompt(w))
    }
    fn consumed(&self, w: Work) -> Result<&[u32]> {
        let start = self.inputs.bank(w);
        Ok(&self.inputs.words()[start..start + self.inputs.reservation(w).version().position as usize])
    }
    fn committed_output(&self, w: Work) -> Result<Option<u32>> {
        let inputs = &self.inputs;
        Ok(if !inputs.sampling(w).is_greedy() || inputs.reservation(w).writer() || w.count != 1 {
            None
        } else {
            inputs.speculation(w).cached(w.position, w.token)
        })
    }
    fn release(&mut self, w: Work) -> Result<()> {
        self.inputs.release(w)
    }
    fn preferred_prefix_tokens(&self, position: u32, maximum: u32) -> Result<Option<u32>> {
        if let Source::Hybrid(rounds) = self.model {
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
        let model = self.model;
        model.facts().family == 0 || matches!(model, Source::Hybrid(_))
    }
    fn program_capacity(&self) -> (usize, usize) {
        self.model.architecture().program_capacity()
    }
    fn program_facts<'p>(
        &self,
        phase: Phase,
        ready: &mut [ReadyRequest],
        demands: &mut [PassDemand],
        limits: &'p mut [PassLimit],
    ) -> Result<(usize, TokenBudget<'p>)> {
        use crate::qwen::arch::{HYBRID_DECODE_CLASS, HYBRID_FULL_TARGET_CLASS, HYBRID_PREFILL_CLASS, HYBRID_PREFILL_TARGET_CLASS};
        let graph = self.model.architecture();
        let hybrid = matches!(self.model, Source::Hybrid(_));
        let first = graph.shape_classes().next().ok_or(Error::Invalid)?;
        let batch_slots = first.batch_slots;
        let supports_mtp = hybrid && graph.shape_class(HYBRID_DECODE_CLASS).is_some_and(|shape| shape.passes().len() > 1);
        let shape = if hybrid {
            let mtp = supports_mtp && ready.len() < batch_slots as usize;
            let class = match (phase == Phase::Decode, mtp) {
                (true, true) => HYBRID_DECODE_CLASS, (true, false) => HYBRID_FULL_TARGET_CLASS,
                (false, true) => HYBRID_PREFILL_CLASS, (false, false) => HYBRID_PREFILL_TARGET_CLASS,
            };
            graph.shape_class(class).ok_or(Error::Invalid)?
        } else { first };
        let passes = if hybrid { shape.passes().len() } else { 1 };
        let ceiling = if let Source::Hybrid(rounds) = self.model {
            rounds.model.schema().recipe.rows(if phase == Phase::Prefill { b"gdn_prompt" } else { b"sample" })
                .max().ok_or(Error::Invalid)?.min(shape.passes().next().unwrap().rows)
        } else { shape.passes().next().unwrap().rows };
        let mut used = 0;
        for request in ready.iter_mut() {
            let w = request.work;
            let prompt = self.inputs.prompt(w).len() as u32;
            request.ready_tokens = if (hybrid || phase == Phase::Prefill) && w.position < prompt {
                request.ready_tokens.min(prompt - w.position).min(ceiling)
            } else { 1 };
            let capacity = self.inputs.reservation(w).capacity();
            let proposals = if phase == Phase::Decode && supports_mtp && self.inputs.sampling(w).is_greedy() {
                request.proposals.min(capacity.saturating_sub(w.position + 2))
            } else { 0 };
            // Admit target progress before trying the Request's wider verification.
            for tokens in core::iter::once(request.ready_tokens).chain((2..=1 + proposals).rev()) {
                let end = w.position + tokens;
                for pass in shape.passes().take(passes) {
                    if hybrid && pass.id != 0 && !self.inputs.sampling(w).is_greedy() { continue; }
                    if hybrid && pass.id == 2 && (end == capacity || !(phase == Phase::Decode && tokens > 1)
                        && !(end >= prompt && capacity - end >= 3)) { continue; }
                    let physical = tokens.min(pass.rows);
                    demands[used] = PassDemand {
                        request: request.work.handle, pass: pass.id, target_rows: physical,
                        target_query_work: u64::from(physical) * if hybrid { u64::from(end) + u64::from(pass.id == 2) } else { 1 },
                    };
                    used += 1;
                }
            }
        }
        for (index, (pass, limit)) in shape.passes().take(passes).zip(limits.iter_mut()).enumerate() {
            // Hybrid draft limits cover every admitted Request; target keeps its row ceiling.
            let physical_rows = if hybrid && index != 0 { pass.rows.max(batch_slots) } else { ceiling };
            *limit = PassLimit {
                pass: pass.id, physical_rows,
                query_work: if hybrid { u64::from(physical_rows) * u64::from(self.model.facts().sequence) } else { u64::from(ceiling) },
                per_request_rows: if !hybrid && phase != Phase::Prefill { 1 } else { pass.rows },
            };
        }
        Ok((used, TokenBudget {
            round: if !hybrid || ready.len() > 1 { StepRound::Slots }
                else if phase == Phase::Prefill { StepRound::Prefill } else { StepRound::Window },
            useful_tokens: u64::from(ceiling),
            passes: &mut limits[..passes], batch_slots,
        }))
    }
    fn program_slots(&self) -> &'a os_model::program::BindingSlots<'a> {
        &self.stable_preparation.slots
    }
    fn prepare_program_step(
        &mut self, phase: Phase, batch: &[Work], intent: modelos_core::engine::policy::batch::BatchIntent<'_>, slot: &mut os_model::program::SlotLease<'a, 'a>,
    ) -> Result<()> {
        let Source::Qwen(rounds) = self.model else {
            let Source::Hybrid(rounds) = self.model else { unreachable!() };
            return self.prepare_hybrid_program(rounds, phase, batch, intent, slot).or_else(|error| {
                if self.device.is_none() { self.clear_prepared()?; }
                Err(error)
            });
        };
        let preparation = self.stable_preparation;
        unsafe {
            let aliases = slot.aliases();
            let last = core::slice::from_raw_parts_mut(aliases.readback.as_ptr().cast::<u32>().cast_mut(), batch.len());
            let mut config = rounds.config;
            let (mut leading, mut extend, mut sampled, mut sampled_rows) = (0, 0, false, 0u128);
            for (i, w) in batch.iter().enumerate() {
                config.rows += w.count;
                last[i] = config.rows - 1;
                let prompt = self.inputs.prompt(*w).len() as u32;
                sampled |= w.position + w.count >= prompt;
                if w.position + w.count >= prompt && !self.inputs.sampling(*w).is_greedy() { sampled_rows |= 1 << i; }
                if w.position >= prompt { leading += 1; }
                else { extend = extend.max(w.count); }
            }
            let host_logits = aliases.storage.rows.address() + aliases.storage.rows.bytes()
                - u64::from(self.model.facts().batch) * u64::from(config.vocab_size) * 4;
            config.outputs = batch.len() as u32;
            config.phase = u32::from(phase == Phase::Decode);
            config.decode_rows = if extend != 0 { leading } else { 0 };
            config.max_extend = if config.phase == 0 { extend.max(1) } else { 1 };
            config.tokens = slot.storage().readback.address();
            if config.rows - batch[0].count == config.outputs - 1 {
                config.selected = config.hidden + u64::from(last[0]) * u64::from(config.hidden_size) * 2;
            }
            let mut forward = crate::qwen3::native::model::Forward { config, layers: rounds.layers };
            let layout = crate::qwen3::native::metadata::Metadata::write_inputs(
                batch, if phase == Phase::Decode { batch.len() as u32 } else { forward.config.decode_rows },
                self.inputs.words(), self.model.facts().sequence,
                batch.iter().map(|w| self.inputs.reservation(*w)),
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
            let (program, copies) = super::preparation::record_dense(
                preparation, rounds.model, &forward, last, self.registry,
                slot, core::iter::once(upload).chain(self.inputs.index_copies(batch,
                    forward.config.indices, batch.iter().enumerate().map(|(i, w)|
                        w.position + u32::from(i < if phase == Phase::Decode { batch.len() } else { forward.config.decode_rows as usize })))),
                self.windows.unwrap(), self.local.unwrap(), sampled, (sampled_rows, host_logits),
            ).map_err(stage(6))?;
            slot.program = Some((program, copies, sampled));
        }
        Ok(())
    }
    fn seal_program_step(
        &mut self,
        _phase: Phase,
        step: modelos_core::step::Step<'a>,
        plan: (
            modelos_core::engine::policy::batch::BatchIntent<'_>,
            os_model::program::SlotLease<'a, 'a>,
        ),
        _checkout_worker_copy: &mut dyn FnMut() -> Option<modelos_core::gpu::copy::Lease<'a>>,
    ) -> Result<os_model::program::ProgramStep<'a>> {
        let batch = step.batch();
        let (_, slot) = plan;
        let rounds = match self.model {
            Source::Qwen(rounds) => rounds,
            Source::Hybrid(_) => return self.seal_hybrid_program(step, slot),
        };
        unsafe {
            let inputs = &mut self.inputs;
            let assignments = inputs.cpu.add(inputs.layout.assignments).cast::<&'a modelos_core::memory::KvReservation>();
            // The owner retains these arena reservations until the Step fence.
            for (i, &w) in batch.iter().enumerate() { assignments.add(i).write(&*(inputs.reservation(w) as *const _)); }
            inputs.assigned = core::slice::from_raw_parts(assignments, batch.len());
        }
        let (_, copies, sampled) = slot.program.unwrap();
        let output = unsafe {
            let aliases = slot.aliases();
            self.inputs.seal_tokens(batch, aliases.rows.as_ptr().cast::<u64>().cast_mut());
            core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
            &*aliases.readback
        };
        self.inputs.retain_indices(batch, copies[0].destination + u64::from(copies[0].bytes));
        let config = unsafe { &*slot.aliases().extra.as_ptr().cast::<u8>()
            .add(crate::activation::preparation::StepStorage::new::<crate::qwen3::native::model::ForwardConfig>().frame)
            .cast::<crate::qwen3::native::model::ForwardConfig>() };
        let offset = slot.storage().rows.bytes() - u64::from(self.model.facts().batch) * u64::from(config.vocab_size) * 4;
        let host_logits = slot.storage().rows.address() + offset;
        self.staged_logits = unsafe { slot.aliases().rows.as_ptr().cast::<u8>().add(offset as usize).cast() };
        let fields = config.addresses();
        self.bind_program_step(slot, step, output, &|port| if port < fields.len() { fields[port] }
            else if port == fields.len() + rounds.layers.len() * 10 { host_logits }
            else { let port = port - fields.len(); rounds.layers[port / 10].addresses()[port % 10] }, RetainedRound::Target { sampled })
    }
    fn retire(&mut self, proof: os_model::program::CompletedStep<'_>, out: &mut [u32]) -> Result<()> {
        let retained = self.retained.as_mut().ok_or(Error::State)?;
        let validation = (|| {
            if !proof.succeeded() {
                self.inputs.retain_indices(&[], 0);
                return Err(Error::State);
            }
            match retained {
                RetainedRound::Mtp(flight) => flight.retire(&proof, &mut self.inputs, out),
                RetainedRound::Target { sampled } => {
                    if *sampled {
                        let cells = proof.readback().ok_or(Error::Engine)?;
                        read_cells(cells, &mut out[..proof.batch().len()], self.model.facts().vocab)?;
                        for (i, &w) in proof.batch().iter().enumerate() {
                            let sampling = self.inputs.sampling(w);
                            if sampling.is_greedy() || w.position + w.count < self.inputs.prompt(w).len() as u32 { continue; }
                            let vocab = self.model.facts().vocab as usize;
                            let logits = unsafe { core::slice::from_raw_parts(self.staged_logits.add(i * vocab), vocab) };
                            out[i] = modelos_core::engine::sample_logits_f32(logits, sampling, u64::from(w.position + w.count)).ok_or(Error::Invalid)?;
                        }
                    } else { out.fill(0); }
                    unsafe { self.inputs.commit_work(&proof, proof.batch(), &[]) };
                    Ok(())
                }
            }
        })();
        // Accepted GDN writes cannot be rolled back by append-only KV abort.
        // Preserve the flight and writers until the failed Instance recovers.
        if matches!(self.model, Source::Hybrid(_)) && proof.was_accepted() && validation.is_err() {
            self.in_place_failed = true;
            return Err(Error::Engine);
        }
        if validation.is_err() {
            for assignment in self.inputs.assigned {
                unsafe { assignment.release_writer_after_fence() };
            }
        }
        self.clear_prepared()?;
        self.retained = None;
        self.inputs.assigned = &[];
        validation
    }
    unsafe fn restore(
        &mut self,
        work: Work,
        version: &Version,
        done: &os_model::program::CompletedStep<'_>,
    ) -> Result<()> {
        self.inputs.reservation(work).restore_after_fence(done, version);
        self.inputs.set_speculation(work, crate::qwen3_5::speculation::Speculation::EMPTY);
        Ok(())
    }
    fn version(&self, work: Work) -> Result<Version> {
        if self.in_place_failed {
            return Err(Error::Engine);
        }
        Ok(self.inputs.reservation(work).version())
    }
    fn committed_kv(&self, work: Work) -> Option<&modelos_core::memory::KvReservation> {
        matches!(self.model, Source::Qwen(_)).then(|| self.inputs.reservation(work))
    }
    unsafe fn borrow_prefix(&mut self, work: Work, prefix: alloc::rc::Rc<modelos_core::memory::state::kv::KvPrefix>) {
        self.inputs.reservation(work).borrow_prefix(prefix);
        self.inputs.write_indices(work);
    }
    fn checkpoint_layout(
        &self, w: Work, copy: os_model::StateCopy,
    ) -> Result<Option<os_model::CheckpointLayout>> {
        match self.model {
            Source::Hybrid(rounds) => crate::qwen::checkpoint::Checkpoint::hybrid(
                rounds.model.schema(), rounds.layout, rounds.state, self.inputs.reservation(w),
            ).layout(copy),
            Source::Qwen(_) => Ok(None),
        }
    }
    fn checkpoint(
        &self, w: Work, _copy: os_model::StateCopy, layout: os_model::CheckpointLayout,
        regions: &mut [modelos_core::memory::Region],
    ) -> Result<()> {
        match self.model {
            Source::Hybrid(rounds) => crate::qwen::checkpoint::Checkpoint::hybrid(
                rounds.model.schema(), rounds.layout, rounds.state, self.inputs.reservation(w),
            ).project(layout, regions),
            Source::Qwen(_) => Err(Error::State),
        }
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
        #[cfg(target_os = "linux")]
        if self.vendor.is_some() { return self.retained.is_none() && !self.in_place_failed; }
        self.retained.is_none() && !self.in_place_failed
            && self.device.as_ref().is_some_and(|device| !device.channel().in_flight())
    }
}
