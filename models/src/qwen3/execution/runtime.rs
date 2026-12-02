// SPDX-License-Identifier: MIT
//! Qwen implementation of the OS runtime port in caller-retained storage.
//! The binding owns the original device/compiler, never another Step
//! loop. Moving an OS handle does not move this model-owned argument frame.
use super::{read_cells, stage, Binding, RetainedRound};
use modelos_core::{
    engine::policy::{
        batch::{PassDemand, PassLimit, ReadyRequest, TokenBudget},
        StepRound,
    },
    gpu::execution::GpuDevice,
    memory::Version,
    model::{self as os_model, Runtime},
    Error, Image, Phase, Result, Work,
};

impl<'a> Binding<'a> {
    /// Retain the initialized execution frame through OS admission and retirement.
    pub fn binding(&'a mut self) -> os_model::Binding<'a> {
        os_model::Binding::after_retention(self)
    }
}
impl<'a> Runtime<'a> for Binding<'a> {
    fn load(&mut self, _: &Image) -> Result<()> {
        Ok(())
    }
    fn drafts(&mut self, w: Work) -> modelos_core::engine::policy::abi::Drafts {
        let inputs = &self.compiler.inputs;
        let state = inputs.speculation(w);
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
    fn normalize(&self, batch: &mut [Work], quantum: u32) -> Result<()> {
        for w in batch {
            w.count = self.compiler.inputs.round_rows(*w, quantum);
        }
        Ok(())
    }
    fn shape(&self) -> modelos_core::engine::policy::Shape {
        if self.compiler.model.hybrid() {
            let rows = self.prompt_rows();
            // One original prompt wave is the shared row budget, including
            // decode rows in mixed batches. The owner divides it before
            // freezing each Request's ready_tokens.
            return modelos_core::engine::policy::Shape {
                window: rows,
                each: rows,
                prefill: rows,
                slots: 0,
            };
        }
        modelos_core::engine::policy::Shape {
            each: self.prompt_rows(),
            ..modelos_core::engine::policy::Shape::OPEN
        }
    }
    fn preferred_prefix_tokens(&self, position: u32, maximum: u32) -> Result<Option<u32>> {
        if let Some(rounds) = self.compiler.hybrid.as_ref() {
            let chunk = rounds
                .model
                .compiled()
                .and_then(|table| table.prefill(rounds.model.schema()))
                .map_err(|_| Error::Invalid)?
                .1
                .chunk;
            crate::qwen3_5::prefill::preferred_prefix_tokens(position, maximum, chunk)
                .map_err(|_| Error::Invalid)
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
    fn program_pass_count(&self) -> usize {
        let shapes = if self.compiler.model.hybrid() {
            crate::qwen::arch::hybrid_shapes(self.uses_mtp())
        } else {
            crate::qwen::arch::dense_shapes()
        };
        shapes
            .iter()
            .map(|shape| shape.passes.len())
            .max()
            .unwrap_or(0) * if self.uses_mtp() { 3 } else { 1 }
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
            let passes = if self.uses_mtp() { 3 } else { 1 };

            let ceiling = if phase == Phase::Decode {
                16
            } else {
                self.prompt_rows()
            };
            let mut used = 0;
            for (w, request) in work.iter().zip(ready.iter_mut()) {
                let prompt = self.compiler.inputs.prompt(*w).len() as u32;
                request.ready_tokens = if w.position < prompt {
                    request.ready_tokens.min(prompt - w.position).min(ceiling)
                } else { 1 };
                let capacity = self.compiler.inputs.reservation(*w).capacity();
                let proposals = if phase == Phase::Decode && self.uses_mtp() {
                    (self.compiler.inputs.speculation(*w).proposals(w.position, w.token).len() as u32)
                        .min(capacity.saturating_sub(w.position + 2))
                } else { 0 };
                // The planner admits the target-only action for every Request,
                // then tries this Request's preferred verification widths.
                for rows in core::iter::once(request.ready_tokens).chain((2..=1 + proposals).rev()) {
                    let end = w.position + rows;
                    for pass in 0..passes {
                        if pass != 0 && work.len() == 16 { continue; }
                        if pass == 2 && (end == capacity || !(phase == Phase::Decode && rows > 1)
                            && !(end >= prompt && capacity - end >= 3)) { continue; }
                        let physical = if pass == 2 { 1 } else { rows };
                        demands[used] = PassDemand {
                            request: request.key, pass: pass as u16, target_rows: physical,
                            target_query_work: u64::from(physical) * (u64::from(end) + u64::from(pass == 2)),
                        };
                        used += 1;
                    }
                }
            }
            for (i, limit) in limits[..passes].iter_mut().enumerate() {
                let rows = if i == 0 {
                    ceiling
                } else if i == 1 {
                    crate::qwen3_5::workspace::PROMPT_WAVE_ROWS
                } else {
                    16
                };
                *limit = PassLimit {
                    pass: i as u16,
                    physical_rows: rows,
                    query_work: u64::from(rows) * u64::from(self.compiler.model.facts().sequence),
                    per_request_rows: rows,
                };
            }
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
                    batch_slots: 16,
                },
            ));
        }

        let prompt = phase == Phase::Prefill;
        for (item, request) in work.iter().zip(ready.iter_mut()) {
            let remaining =
                (self.compiler.inputs.prompt(*item).len() as u32).saturating_sub(item.position);
            request.ready_tokens = if !prompt || remaining == 0 {
                1
            } else {
                request.ready_tokens.min(remaining)
            };
        }
        let rows = ready
            .iter()
            .map(|request| request.ready_tokens).sum::<u32>();

        let query_work = u64::from(rows);

        let limit = limits.first_mut().ok_or(Error::Capacity)?;
        for (request, demand) in ready.iter_mut().zip(demands.iter_mut()) {
            *demand = PassDemand {
                request: request.key,
                pass: 0,
                target_rows: request.ready_tokens,
                target_query_work: u64::from(request.ready_tokens),
            };
        }
        *limit = PassLimit {
            pass: 0,
            physical_rows: rows,
            query_work,
            per_request_rows: if prompt { rows } else { 1 },
        };
        Ok((
            work.len(),
            TokenBudget {
                round: StepRound::Slots,
                useful_tokens: u64::from(rows),
                passes: &limits[..1],
                batch_slots: work.len() as u32,
            },
        ))
    }
    fn program_slots(&self) -> Option<&'a os_model::program::BindingSlots<'a>> {
        Some(self.compiler.stable_preparation.slots())
    }
    fn prepare_program_step(&self, slot: &os_model::program::SlotLease<'a, 'a>) -> Result<()> {
        unsafe { self.compiler.stable_preparation.prepare_program_step(
            slot, self.compiler.windows, self.compiler.local,
        ) }
    }
    fn seal_program_step(
        &mut self,
        phase: Phase,
        step: modelos_core::step::Step<'a>,
        plan: (
            modelos_core::engine::policy::batch::BatchIntent<'_>,
            Option<os_model::program::SlotLease<'a, 'a>>,
        ),
        _checkout_worker_copy: &mut dyn FnMut() -> Option<modelos_core::gpu::copy::Lease<'a>>,
    ) -> Result<os_model::program::ProgramStep<'a>> {
        let batch = step.batch();
        let preparation = self.compiler.stable_preparation;
        let (intent, slot) = (plan.0, plan.1.unwrap());
        if self.compiler.model.hybrid() {
            return self.prepare_hybrid_program(phase, step, (intent, slot));
        }
        let rounds = self.compiler.automatic.ok_or(Error::State)?;
        let output_range = slot.storage().readback;
        let (mut forward, last_rows, sampled) =
            unsafe { rounds.prepare(&self.compiler, phase, batch, output_range) }.map_err(stage(1))?;
        let assignments = unsafe {
            self.compiler
                .inputs
                .prepare_assignments(batch, rounds.inputs.kv)
        }
        .map_err(stage(2))?;
        let prepared = (|| unsafe {
            let (source, cpu) = preparation.slot_rows(&slot).map_err(stage(3))?;
            let upload = rounds.inputs.prepare_in(
                &self.compiler, &mut forward, batch, assignments, source, cpu,
            ).map_err(stage(4))?;
            let (_, output) = preparation.slot_readback(&slot).map_err(stage(5))?;
            let (_, cpu) = preparation.step_storage(&slot)?;
            let cpu = cpu.add(crate::activation::preparation::StepStorage::new::<()>(1).bytes);
            let count = 1 + if sampled && forward.phase == 0 && batch.len() > 1 { batch.len() } else { 0 };
            let ports = core::slice::from_raw_parts_mut(cpu.cast(), count);
            let program = preparation.record_dense(
                rounds.model, &forward, last_rows, self.compiler.registry,
                &slot, &upload, self.compiler.windows, self.compiler.local, sampled, ports,
            ).map_err(stage(6))?;
            let copies = core::slice::from_raw_parts_mut(cpu.cast::<modelos_core::gpu::program::CopyOperands>(), count);
            copies[0] = modelos_core::gpu::program::CopyOperands {
                source: upload.source.address(), destination: upload.destination.address(), bytes: upload.bytes,
            };
            let bytes = u64::from(forward.hidden_size) * 2;
            for i in 1..count {
                copies[i] = modelos_core::gpu::program::CopyOperands {
                    source: forward.hidden + u64::from(last_rows[i-1]) * bytes,
                    destination: forward.selected + (i-1) as u64 * bytes, bytes: bytes as u32,
                };
            }
            Ok((program, &*copies, output))
        })();
        let step = prepared.and_then(|(program, copies, output)| {
            self.bind_target_step(program, slot, copies, step, output, sampled)
        });
        if step.is_err() {
            unsafe { self.compiler.inputs.clear_assignments() };
        }
        step
    }
    fn retire(&mut self, proof: os_model::program::CompletedStep<'_>, out: &mut [u32]) -> Result<()> {
        if matches!(self.retained, Some(RetainedRound::Mtp(_))) { return self.retire_mtp(proof, out); }
        let Some(RetainedRound::Target { sampled, output }) = self.retained.as_ref() else { return Err(Error::State); };
        let (sampled, output) = (*sampled, *output);
        let (step_id, step_batch) = (proof.id(), proof.batch());
        let publish = proof.succeeded();
        let validation = if !publish {
            Err(Error::State)
        } else if sampled {
            read_cells(output, out, self.compiler.model.facts().vocab)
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
        let state = if validation.is_ok() {
            unsafe { self.compiler.inputs.commit_work(&proof, step_batch, &[]) }
        } else {
            self.compiler.inputs.assignments().iter()
                .for_each(|a| unsafe { a.reservation().release_writer_after_fence() });
            Ok(())
        };
        // An unknown publication/abort failure retains the actual Program,
        // immutable Step and all pins for recovery; it cannot become idle.
        if let Err(error) = state {
            #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
            modelos_core::log::note(
                b"ROLE_NATIVE_RETIRE commit_failed serial=",
                &[(b"", step_id), (b" code=", error as u64)],
            );
            if self.compiler.model.hybrid() {
                self.in_place_failed = true;
            }
            return Err(error);
        }
        self.device.as_mut().unwrap().clear_prepared()?;
        self.retained = None;
        unsafe { self.compiler.inputs.clear_assignments() };
        validation
    }
    unsafe fn restore(
        &mut self,
        work: Work,
        version: &Version,
        done: &os_model::program::CompletedStep<'_>,
    ) -> Result<()> {
        self.compiler.inputs.restore(work, version, done)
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
        let compiler = &self.compiler;
        if compiler.model.hybrid() {
            let hybrid = compiler.hybrid.as_ref().ok_or(Error::State)?;
            let view = hybrid.checkpoint(reservation, compiler.mappings, copy, prompt)?;
            return Ok(view.map(|v| v.layout()));
        }
        let view = compiler.automatic.as_ref().ok_or(Error::State)?;
        Ok(Some(view.checkpoint(reservation, compiler.mappings, copy, prompt)?.layout()))
    }
    fn checkpoint(
        &self,
        w: Work,
        copy: os_model::StateCopy,
        schema: &mut [u8],
        regions: &mut [modelos_core::memory::Region],
    ) -> Result<os_model::CheckpointLayout> {
        let (reservation, prompt) = self.checkpoint_inputs(w, copy)?;
        let compiler = &self.compiler;
        if compiler.model.hybrid() {
            let hybrid = compiler.hybrid.as_ref().ok_or(Error::State)?;
            let view = hybrid.checkpoint(reservation, compiler.mappings, copy, prompt)?;
            return view.ok_or(Error::State)?.encode(schema, regions);
        }
        let view = compiler.automatic.as_ref().ok_or(Error::State)?;
        view.checkpoint(reservation, compiler.mappings, copy, prompt)?
            .encode(schema, regions)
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

#[cfg(test)]
#[path = "mtp_policy_tests.rs"]
mod tests;
