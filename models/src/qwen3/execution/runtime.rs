// SPDX-License-Identifier: MIT
//! Qwen implementation of the OS runtime port in caller-retained storage.
//! These states own the original binding/device/compiler, never another Step
//! loop. Moving an OS handle does not move this model-owned argument frame.
use super::{Binding, Native};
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
    cpu: Option<modelos_core::engine::CpuDevice<'a, 1>>,
}
impl<'a> RuntimeSlot<'a> {
    pub fn new(binding: Binding<'a>) -> Self {
        Self {
            state: State::Binding(binding),
            cpu: None,
        }
    }
    pub(crate) fn attach_mtp_worker(
        &mut self,
        worker: &'a super::mtp::MtpWorker<'a>,
        cpu: modelos_core::engine::CpuDevice<'a, 1>,
    ) {
        if let State::Binding(binding) = &mut self.state {
            binding.compiler.mtp_worker = Some(worker);
        } else {
            unreachable!("initial hybrid binding");
        }
        self.cpu = Some(cpu);
    }
    /// Borrow only an initial/refused binding; a loaded owner cannot be rebound.
    pub fn binding(&'a mut self) -> Result<os_model::Binding<'a>> {
        if !matches!(self.state, State::Binding(_)) {
            return Err(Error::State);
        }
        Ok(os_model::Binding::after_retention(self))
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
    fn load(&mut self, image: &Image) -> Result<()> {
        let state = core::mem::replace(&mut self.state, State::Moving);
        match state {
            State::Binding(b) => match b.load(image) {
                Ok(n) => {
                    self.state = State::Native(n);
                    Ok(())
                }
                Err((e, b)) => {
                    self.state = State::Binding(b);
                    Err(e)
                }
            },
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
    fn devices_mut(
        &mut self,
    ) -> (
        &mut GpuDevice<'a, 'a>,
        Option<&mut dyn modelos_core::Device>,
    ) {
        let State::Native(native) = &mut self.state else {
            panic!("loaded model handle");
        };
        (
            &mut native.device,
            self.cpu
                .as_mut()
                .map(|cpu| cpu as &mut dyn modelos_core::Device),
        )
    }
    fn validate_image(&self, i: &Image) -> Result<()> {
        self.native().compiler.validate_image(i)
    }
    fn reserve(&mut self, w: Work, p: &[u32], b: u32) -> Result<()> {
        let native = self.native_mut();
        native.compiler.inputs.reserve(w, p, b)
    }
    fn prompt(&self, w: Work) -> Result<&[u32]> {
        self.native().compiler.inputs.prompt(w)
    }
    fn consumed(&self, w: Work) -> Result<&[u32]> {
        self.native().compiler.inputs.consumed(w)
    }
    fn committed_output(&self, w: Work) -> Result<Option<u32>> {
        self.native().compiler.inputs.cached(w)
    }
    fn release(&mut self, w: Work) -> Result<()> {
        let this = self.native_mut();
        if this
            .retained
            .as_ref()
            .is_some_and(|p| p.batch.iter().any(|old| old.handle == w.handle))
        {
            return Err(Error::State);
        }
        this.compiler.inputs.release(w)?;
        #[cfg(all(feature = "kernel", target_os = "none"))]
        {
            // Keep the already-fenced peak if the per-round ring overflowed,
            // but identical Request releases contain no new peak observation.
            // Retry a full ring rather than marking an unrecorded line sent.
            if this.fenced_peak.0 == 0 || this.reported_peak == Some(this.fenced_peak) {
                return Ok(());
            }
            use modelos_core::log::{put, put_hex, ring};
            let mut line = [0u8; 224];
            let mut at = put(&mut line, 0, b"ROLE_NATIVE_SHAPE fenced_peak key=");
            for (name, value) in [
                (b"" as &[u8], this.compiler.model.facts().key),
                (b" serial=", this.fenced_peak.2),
                (b" requests=", u64::from(this.fenced_peak.0)),
                (b" logical_rows=", this.fenced_peak.1),
            ] {
                at = put(&mut line, at, name);
                at = put_hex(&mut line, at, value);
            }
            at = put(&mut line, at, b"; actual_published_step\n");
            if ring::try_record(&line[..at]) {
                this.reported_peak = Some(this.fenced_peak);
            }
        }
        Ok(())
    }
    fn normalize(&self, batch: &mut [Work], quantum: u32) -> Result<()> {
        let this = self.native();
        for w in batch {
            w.count = this.compiler.inputs.round_rows(*w, quantum)?;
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
            .unwrap_or(0)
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
            let mut spare = 16usize - work.len();
            let mut used = 0;
            for (w, request) in work.iter().zip(ready.iter_mut()) {
                let prompt = native.compiler.inputs.prompt(*w)?.len() as u32;
                let prefill = w.position < prompt;
                let useful = if prefill {
                    request.ready_tokens.min(prompt - w.position).min(ceiling)
                } else {
                    1
                };

                let rows = if phase == Phase::Decode && native.uses_mtp() {
                    native.mtp_rows(Work { count: 1, ..*w }, &mut spare)?
                } else {
                    useful
                };
                request.ready_tokens = useful;
                let end = w.position + rows;
                let capacity = native.compiler.inputs.reservation(*w).capacity();

                for pass in 0..passes {
                    if pass != 0 && work.len() == 16 {
                        continue;
                    }
                    if pass == 2
                        && (end == capacity
                            || (!(phase == Phase::Decode && rows > 1)
                                && !(end >= prompt && capacity - end >= 3)))
                    {
                        continue;
                    }
                    let physical = if pass == 2 { 1 } else { rows };
                    demands[used] = PassDemand {
                        request: request.key,
                        pass: pass as u16,
                        target_rows: physical,
                        target_query_work: u64::from(physical)
                            * (u64::from(end) + u64::from(pass == 2)),
                    };
                    used += 1;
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
                (native.compiler.inputs.prompt(*item)?.len() as u32).saturating_sub(item.position);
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
        checkout_worker_copy: &mut dyn FnMut() -> Option<modelos_core::gpu::copy::Lease<'a>>,
    ) -> Result<os_model::program::ProgramStep<'a>> {
        self.native_mut()
            .prepare_program_step(phase, batch, id, plan, checkout_worker_copy)
    }
    fn prepare(
        &mut self,
        _: Phase,
        _: &'a [Work],
        _: u64,
        _: &mut [Node<'static>],
    ) -> Result<usize> {
        Err(Error::Invalid)
    }

    fn retire(&mut self, proof: os_model::program::CompletedStep<'_>, out: &mut [u32]) -> Result<()> {
        self.native_mut().retire(proof, out)
    }
    unsafe fn restore(
        &mut self,
        work: Work,
        version: &Version,
        done: &os_model::program::CompletedStep<'_>,
    ) -> Result<()> {
        let this = self.native();
        if !this.is_idle() {
            return Err(Error::State);
        }
        this.compiler.inputs.restore(work, version, done)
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
        if let Some(worker) = self.native().compiler.mtp_worker {
            worker.stop()?;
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
