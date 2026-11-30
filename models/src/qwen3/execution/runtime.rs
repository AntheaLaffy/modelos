// SPDX-License-Identifier: MIT
//! Qwen implementation of the OS runtime port in caller-retained storage.
//! These states own the original binding/device/compiler, never another Step
//! loop. Moving an OS handle does not move this model-owned argument frame.
use super::{Binding, Native, Round};
use modelos_core::{
    gpu::execution::GpuDevice,
    memory::Version,
    model::{self as os_model, ProgramInfo, Runtime},
    step::Node,
    Error, Image, Phase, Result, Work,
};

/// The schema of copied immutable Qwen round arguments across the OS port.
struct RoundType;
impl os_model::RoundSchema for RoundType {
    type Data<'a> = Round<'a>;
}
impl<'a> Round<'a> {
    /// Borrow this typed data only for the queue call; the model copies the
    /// original value and retains its operand lifetimes until Step drainage.
    pub fn borrowed<'r>(&'r self) -> os_model::Round<'r, 'a> {
        os_model::Round::borrow::<RoundType>(self)
    }
}
enum State<'a> {
    Binding(Binding<'a>),
    Native(Native<'a>),
    Moving,
}
/// Exact model-owned storage requirement, included in the charged argument
/// frame at activation. No allocator, global table or fixed capacity is added.
pub struct RuntimeSlot<'a> {
    activation_id: u64,
    state: State<'a>,
    cpu: Option<modelos_core::engine::CpuDevice<'a, 1>>,
    mtp_worker: Option<&'a super::mtp::MtpWorker<'a>>,
}
impl<'a> RuntimeSlot<'a> {
    pub fn new(binding: Binding<'a>) -> Self {
        Self {
            activation_id: binding.activation_id(),
            state: State::Binding(binding),
            cpu: None,
            mtp_worker: None,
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
        self.mtp_worker = Some(worker);
        self.cpu = Some(cpu);
    }
    /// Borrow only an initial/refused binding; a loaded owner cannot be rebound.
    pub fn binding(&'a mut self) -> Result<os_model::Binding<'a>> {
        if !matches!(self.state, State::Binding(_)) {
            return Err(Error::State);
        }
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
    fn activation_id(&self) -> u64 {
        self.activation_id
    }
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
    fn retain_binding(&mut self, activation_id: u64) {
        let state = core::mem::replace(&mut self.state, State::Moving);
        self.state = match state {
            State::Native(n) => State::Binding(n.into_binding(activation_id)),
            other => other,
        };
        self.activation_id = activation_id;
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
    unsafe fn queue(&mut self, round: os_model::Round<'_, 'a>) -> Result<()> {
        let data = round.get::<RoundType>().ok_or(Error::Invalid)?;
        self.native_mut().queue(*data)
    }
    fn validate_image(&self, i: &Image) -> Result<()> {
        self.native().validate_image(i)
    }
    fn reserve(&mut self, w: Work, p: &[u32], b: u32) -> Result<()> {
        self.native_mut().reserve(w, p, b)
    }
    fn prompt(&self, w: Work) -> Result<&[u32]> {
        self.native().prompt(w)
    }
    fn consumed(&self, w: Work) -> Result<&[u32]> {
        self.native().compiler.inputs.consumed(w)
    }
    fn committed_output(&self, w: Work) -> Result<Option<u32>> {
        self.native().compiler.inputs.cached(w)
    }
    fn release(&mut self, w: Work) -> Result<()> {
        self.native_mut().release(w)
    }
    fn normalize(&self, b: &mut [Work], q: u32) -> Result<()> {
        self.native().normalize(b, q)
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
        self.native().preferred_prefix_tokens(position, maximum)
    }
    fn mixed(&self) -> bool {
        self.native().mixed()
    }
    fn program_pass_count(&self) -> usize {
        if cfg!(feature = "kernel") && self.program_slots().is_some() {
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
        } else {
            0
        }
    }
    fn program_facts<'p>(
        &self,
        phase: Phase,
        work: &[Work],
        ready: &mut [modelos_core::engine::policy::batch::ReadyRequest],
        demands: &mut [modelos_core::engine::policy::batch::PassDemand],
        limits: &'p mut [modelos_core::engine::policy::batch::PassLimit],
    ) -> Result<
        Option<(
            usize,
            modelos_core::engine::policy::batch::TokenBudget<'p>,
            modelos_core::engine::policy::batch::SpecCosts,
        )>,
    > {
        #[cfg(not(feature = "kernel"))]
        {
            let _ = (phase, work, ready, demands, limits);
            return Ok(None);
        }
        #[cfg(feature = "kernel")]
        {
            let native = self.native();
            if native.compiler.stable_preparation.is_none() {
                return Ok(None);
            }
            if native.compiler.model.hybrid() {
                use modelos_core::engine::policy::{
                    batch::{PassDemand, PassLimit, SpecCosts, TokenBudget},
                    StepRound,
                };
                if !native.uses_mtp() {
                    return Ok(None);
                }
                if work.is_empty() || work.len() != ready.len() || work.len() > 16 {
                    return Err(Error::Invalid);
                }
                if demands.len() < work.len() * 3 || limits.len() < 3 {
                    return Err(Error::Capacity);
                }
                let ceiling = if phase == Phase::Decode {
                    16
                } else {
                    native.prompt_rows()
                };
                let mut spare = 16usize - work.len();
                let mut used = 0;
                for (w, request) in work.iter().zip(ready.iter_mut()) {
                    if request.key.slot != w.handle.slot
                        || request.key.generation != w.handle.generation
                        || request.key.request != w.request
                    {
                        return Err(Error::Stale);
                    }
                    let prompt = native.compiler.inputs.prompt(*w)?.len() as u32;
                    let prefill = w.position < prompt;
                    let useful = if prefill {
                        request.ready_tokens.min(prompt - w.position).min(ceiling)
                    } else {
                        1
                    };
                    if useful == 0 {
                        return Err(Error::Invalid);
                    }
                    let rows = if phase == Phase::Decode {
                        native.mtp_rows(Work { count: 1, ..*w }, &mut spare)?
                    } else {
                        useful
                    };
                    request.ready_tokens = useful;
                    request.max_proposals = 0;
                    let end = w.position.checked_add(rows).ok_or(Error::Capacity)?;
                    let capacity = native.compiler.inputs.reservation(*w)?.capacity();
                    if end > capacity {
                        return Err(Error::Capacity);
                    }
                    for pass in 0..3 {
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
                            proposal_rows: 0,
                            proposal_query_work: 0,
                        };
                        used += 1;
                    }
                }
                for (i, limit) in limits[..3].iter_mut().enumerate() {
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
                        query_work: u64::from(rows)
                            * u64::from(native.compiler.model.facts().sequence),
                        per_request_rows: rows,
                        proposal_rows: 0,
                    };
                }
                return Ok(Some((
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
                        passes: &limits[..3],
                        prefill_quantum: native.prompt_rows(),
                        batch_slots: 16,
                    },
                    SpecCosts::default(),
                )));
            }
            if work.is_empty()
                || work.len() != ready.len()
                || work.len() > native.compiler.model.facts().batch as usize
            {
                return Ok(None);
            }
            let prompt = phase == Phase::Prefill;
            if prompt && work.len() != 1 {
                return Ok(None);
            }
            for (item, request) in work.iter().zip(ready.iter()) {
                if (item.position < item.count) != prompt
                    || request.key.slot != item.handle.slot
                    || request.key.generation != item.handle.generation
                    || request.key.request != item.request
                {
                    return Err(Error::Stale);
                }
            }
            let rows = if prompt {
                ready[0].ready_tokens
            } else {
                u32::try_from(work.len()).map_err(|_| Error::Capacity)?
            };
            if rows == 0 {
                return Ok(None);
            }
            let query_work = u64::from(rows);
            if demands.len() < work.len() {
                return Err(Error::Capacity);
            }
            let limit = limits.first_mut().ok_or(Error::Capacity)?;
            for ((item, request), demand) in
                work.iter().zip(ready.iter_mut()).zip(demands.iter_mut())
            {
                let request_rows = if prompt { item.count } else { 1 };
                if !prompt {
                    request.ready_tokens = 1;
                }
                request.max_proposals = 0;
                *demand = modelos_core::engine::policy::batch::PassDemand {
                    request: request.key,
                    pass: 0,
                    target_rows: request_rows,
                    target_query_work: u64::from(request_rows),
                    proposal_rows: 0,
                    proposal_query_work: 0,
                };
            }
            *limit = modelos_core::engine::policy::batch::PassLimit {
                pass: 0,
                physical_rows: rows,
                query_work,
                per_request_rows: if prompt { rows } else { 1 },
                proposal_rows: 0,
            };
            Ok(Some((
                work.len(),
                modelos_core::engine::policy::batch::TokenBudget {
                    round: if prompt {
                        modelos_core::engine::policy::StepRound::Prefill
                    } else {
                        modelos_core::engine::policy::StepRound::Window
                    },
                    useful_tokens: u64::from(rows),
                    passes: &limits[..1],
                    prefill_quantum: if prompt { rows } else { 1 },
                    batch_slots: work.len() as u32,
                },
                modelos_core::engine::policy::batch::SpecCosts::default(),
            )))
        }
    }
    fn program_slots(&self) -> Option<&'a os_model::program::BindingSlots<'a>> {
        let native = self.native();
        native
            .compiler
            .stable_preparation
            .map(|preparation| preparation.slots())
    }
    fn prepare_program_step(
        &mut self,
        phase: Phase,
        batch: &'a [Work],
        id: os_model::program::StepId,
        plan: (
            modelos_core::engine::policy::batch::PendingStep<'_>,
            os_model::program::SlotLease<'a, 'a>,
        ),
        checkout_worker_copy: &mut dyn FnMut() -> Option<modelos_core::gpu::copy::Lease<'a>>,
    ) -> Result<os_model::program::PreparedProgramStep<'a>> {
        self.native_mut()
            .prepare_program_step(phase, batch, id, plan, checkout_worker_copy)
    }
    fn prepare(
        &mut self,
        p: Phase,
        b: &'a [Work],
        s: u64,
        nodes: &mut [Node<'static>],
    ) -> Result<usize> {
        if self.native().uses_mtp() {
            return Err(Error::State);
        }
        // A native round is one dispatch; it is one node.
        let node = self.native_mut().prepare(p, b, s)?;
        *nodes.first_mut().ok_or(Error::Capacity)? = node;
        Ok(1)
    }

    fn retire(&mut self, proof: os_model::program::RetiredStep<'_>, out: &mut [u32]) -> Result<()> {
        self.native_mut().retire(proof, out)
    }
    unsafe fn restore(
        &self,
        work: Work,
        version: &Version,
        done: &os_model::program::CompletedStep<'_>,
    ) -> Result<()> {
        self.native().restore(work, version, done)
    }
    fn version(&self, w: Work) -> Result<Version> {
        self.native().version(w)
    }
    fn checkpoint_layout(
        &self,
        w: Work,
        copy: os_model::StateCopy,
    ) -> Result<Option<os_model::CheckpointLayout>> {
        self.native().checkpoint_layout(w, copy)
    }
    fn checkpoint(
        &self,
        w: Work,
        copy: os_model::StateCopy,
        schema: &mut [u8],
        regions: &mut [modelos_core::memory::Region],
    ) -> Result<os_model::CheckpointLayout> {
        self.native().checkpoint(w, copy, schema, regions)
    }
    fn info(&self) -> Option<ProgramInfo> {
        self.native().info()
    }
    fn descriptors(&self) -> Option<&[u8]> {
        self.native().descriptors()
    }
    fn detach(&mut self) -> Result<modelos_core::gpu::channel::Channel<'a>> {
        if !matches!(&self.state, State::Native(native) if native.is_idle()) {
            return Err(Error::State);
        }
        if let Some(worker) = self.mtp_worker {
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
