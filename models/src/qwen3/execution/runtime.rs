// SPDX-License-Identifier: MIT
//! Qwen implementation of the OS runtime port in caller-retained storage.
//! These states own the original binding/device/compiler, never another Step
//! loop. Moving an OS handle does not move this model-owned argument frame.
use super::{read_cells, validate_cells, Binding, Native, RetainedRound};
use modelos_core::{
    engine::policy::{
        batch::{PassDemand, PassLimit, ReadyRequest, TokenBudget},
        StepRound,
    },
    gpu::execution::GpuDevice,
    memory::Version,
    model::{self as os_model, Runtime},
    step::Node,
    Error, Image, Phase, Result, Work,
};

enum State<'a> {
    Binding(Binding<'a>),
    Native(Native<'a>),
    Moving,
}
/// Exact model-owned storage requirement, included in the charged argument
/// frame at activation. No allocator, global table or fixed capacity is added.
pub struct RuntimeSlot<'a> {
    state: State<'a>,
}
impl<'a> RuntimeSlot<'a> {
    pub fn new(binding: Binding<'a>) -> Self {
        Self {
            state: State::Binding(binding),
        }
    }
    /// Borrow only an initial/refused binding; a loaded owner cannot be rebound.
    pub fn binding(&'a mut self) -> os_model::Binding<'a> {
        os_model::Binding::after_retention(self)
    }
    fn native(&self) -> &Native<'a> {
        match &self.state {
            State::Native(n) => n,
            _ => panic!("loaded model handle"),
        }
    }
    fn native_mut(&mut self) -> &mut Native<'a> {
        match &mut self.state {
            State::Native(n) => n,
            _ => panic!("loaded model handle"),
        }
    }
}
impl<'a> Runtime<'a> for RuntimeSlot<'a> {
    fn load(&mut self, _: &Image) -> Result<()> {
        let state = core::mem::replace(&mut self.state, State::Moving);
        match state {
            State::Binding(b) => {
                self.state = State::Native(b.load());
                Ok(())
            }
            other => {
                self.state = other;
                Err(Error::State)
            }
        }
    }
    fn queue_id(&self) -> u32 {
        self.native().queue_id
    }
    fn device_mut(&mut self) -> &mut GpuDevice<'a, 'a> {
        &mut self.native_mut().device
    }
    fn reserve(&mut self, w: Work, p: &[u32], b: u32) -> Result<()> {
        let native = self.native_mut();
        native.compiler.inputs.reserve(w, p, b)
    }
    fn prompt(&self, w: Work) -> Result<&[u32]> {
        Ok(self.native().compiler.inputs.prompt(w))
    }
    fn consumed(&self, w: Work) -> Result<&[u32]> {
        self.native().compiler.inputs.consumed(w)
    }
    fn committed_output(&self, w: Work) -> Result<Option<u32>> {
        let inputs = &self.native().compiler.inputs;
        Ok(if inputs.reservation(w).writer().is_some() || w.count != 1 {
            None
        } else {
            inputs.speculation(w).cached(w.position, w.token)
        })
    }
    fn release(&mut self, w: Work) -> Result<()> {
        self.native_mut().compiler.inputs.release(w)
    }
    fn normalize(&self, batch: &mut [Work], quantum: u32) -> Result<()> {
        let this = self.native();
        for w in batch {
            w.count = this.compiler.inputs.round_rows(*w, quantum);
        }
        Ok(())
    }
    fn shape(&self) -> modelos_core::engine::policy::Shape {
        if self.native().compiler.model.hybrid() {
            let rows = self.native().prompt_rows();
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
            each: self.native().prompt_rows(),
            ..modelos_core::engine::policy::Shape::OPEN
        }
    }
    fn preferred_prefix_tokens(&self, position: u32, maximum: u32) -> Result<Option<u32>> {
        let this = self.native();
        if let Some(rounds) = this.compiler.hybrid.as_ref() {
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
        let model = self.native().compiler.model;
        model.facts().family == 0 || model.hybrid()
    }
    fn program_pass_count(&self) -> usize {
        let native = self.native();
        let shapes = if native.compiler.model.hybrid() {
            crate::qwen3_5::arch::hybrid_shapes(native.uses_mtp())
        } else {
            crate::qwen3::arch::dense_shapes()
        };
        shapes
            .iter()
            .map(|shape| shape.passes.len())
            .max()
            .unwrap_or(0) * if native.uses_mtp() { 3 } else { 1 }
    }
    fn program_facts<'p>(
        &self,
        phase: Phase,
        work: &[Work],
        ready: &mut [ReadyRequest],
        demands: &mut [PassDemand],
        limits: &'p mut [PassLimit],
    ) -> Result<(usize, TokenBudget<'p>)> {
        let native = self.native();
        if native.compiler.model.hybrid() {
            let passes = if native.uses_mtp() { 3 } else { 1 };

            let ceiling = if phase == Phase::Decode {
                16
            } else {
                native.prompt_rows()
            };
            let mut used = 0;
            for (w, request) in work.iter().zip(ready.iter_mut()) {
                let prompt = native.compiler.inputs.prompt(*w).len() as u32;
                request.ready_tokens = if w.position < prompt {
                    request.ready_tokens.min(prompt - w.position).min(ceiling)
                } else { 1 };
                let capacity = native.compiler.inputs.reservation(*w).capacity();
                let proposals = if phase == Phase::Decode && native.uses_mtp() {
                    (native.compiler.inputs.speculation(*w).proposals(w.position, w.token).len() as u32)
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
                    query_work: u64::from(rows) * u64::from(native.compiler.model.facts().sequence),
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
                (native.compiler.inputs.prompt(*item).len() as u32).saturating_sub(item.position);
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
        Some(self.native().compiler.stable_preparation.slots())
    }
    fn prepare_program_step(
        &mut self,
        phase: Phase,
        batch: &'a [Work],
        id: os_model::program::StepId,
        plan: (
            modelos_core::engine::policy::batch::BatchIntent<'_>,
            os_model::program::SlotLease<'a, 'a>,
        ),
        _checkout_worker_copy: &mut dyn FnMut() -> Option<modelos_core::gpu::copy::Lease<'a>>,
    ) -> Result<os_model::program::ProgramStep<'a>> {
        self.native_mut()
            .prepare_program_step(phase, batch, id, plan)
    }
    fn prepare(
        &mut self,
        _: Phase,
        _: &'a [Work],
        _: u64,
        _: &mut [Node<'static>],
        _: &mut dyn FnMut() -> Option<modelos_core::gpu::copy::Lease<'a>>,
    ) -> Result<usize> {
        Err(Error::Invalid)
    }

    fn retire(&mut self, proof: os_model::program::CompletedStep<'_>, out: &mut [u32]) -> Result<()> {
        let native = self.native_mut();
        if matches!(native.retained, Some(RetainedRound::Mtp(_))) { return native.retire_mtp(proof, out); }
        let Some(RetainedRound::Target { sampled, output }) = native.retained.as_ref() else { return Err(Error::State); };
        let (sampled, output) = (*sampled, *output);
        let (step_id, step_batch) = (proof.id(), proof.batch());
        let publish = proof.succeeded();
        let validation = if !publish {
            Err(Error::State)
        } else if sampled {
            validate_cells(output, native.compiler.model.facts().vocab)
        } else {
            Ok(())
        };
        // GDN mutates its committed row in place. Append-only KV abort cannot
        // roll that row back. Keep the same Program/writer/pins for recovery;
        // do not expose the preceding Version or let a new round reuse it.
        // A withdrawn preparation accepted no Op and changed no GDN bytes.
        if native.compiler.model.hybrid() && proof.was_accepted() && validation.is_err() {
            native.in_place_failed = true;
            return Err(Error::Engine);
        }
        let state = if validation.is_ok() {
            unsafe { native.compiler.inputs.commit_work(&proof, step_batch, &[]) }
        } else {
            native.compiler.inputs.assignments().iter()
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
            if native.compiler.model.hybrid() {
                native.in_place_failed = true;
            }
            return Err(error);
        }
        let result = validation.map(|()| {
            if sampled {
                read_cells(output, out);
            } else {
                out.fill(0);
            }
        });
        native.device.clear_prepared()?;
        native.retained = None;
        unsafe { native.compiler.inputs.clear_assignments() };
        result
    }
    unsafe fn restore(
        &mut self,
        work: Work,
        version: &Version,
        done: &os_model::program::CompletedStep<'_>,
    ) -> Result<()> {
        self.native().compiler.inputs.restore(work, version, done)
    }
    fn version(&self, work: Work) -> Result<Version> {
        let this = self.native();
        if this.in_place_failed {
            return Err(Error::Engine);
        }
        Ok(this.compiler.inputs.reservation(work).version())
    }
    fn checkpoint_layout(
        &self,
        w: Work,
        copy: os_model::StateCopy,
    ) -> Result<Option<os_model::CheckpointLayout>> {
        let native = self.native();
        let (reservation, prompt) = native.checkpoint_inputs(w, copy)?;
        let compiler = &native.compiler;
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
        let native = self.native();
        let (reservation, prompt) = native.checkpoint_inputs(w, copy)?;
        let compiler = &native.compiler;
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
        if !matches!(&self.state, State::Native(native) if native.is_idle()) {
            return Err(Error::State);
        }
        let state = core::mem::replace(&mut self.state, State::Moving);
        match state {
            State::Native(native) => match native.detach() {
                Ok(channel) => Ok(channel),
                Err((error, native)) => {
                    self.state = State::Native(native);
                    Err(error)
                }
            },
            other => {
                self.state = other;
                Err(Error::State)
            }
        }
    }
    fn is_idle(&self) -> bool {
        self.native().is_idle()
    }
}

#[cfg(test)]
#[path = "mtp_policy_tests.rs"]
mod tests;
