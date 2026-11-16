// SPDX-License-Identifier: MIT
//! Instance model binding and per-round compilation through ONE native Device.
use crate::models::runtime::{Binding, Native, ProgramInfo, Round};
use crate::{
    step::{Device, Status, Step},
    ActivationState, ActivationStep, Error, Phase, Result, Work,
};

/// One Instance's model binding and the Step each round compiles through the
/// native Device. A `Gpu` owns at most one Step at a time.
pub struct Gpu<'a> {
    pub(crate) native: Option<Native<'a>>,
    pending: Option<Binding<'a>>,
    pub(crate) format: u32,
    pub(crate) mixed: bool,
    pub(crate) gather_ns: u64,
    pub(crate) bounds: Option<crate::Envelope>,
    pub(crate) identity: Option<crate::Identity>,
    pub(crate) name: [u8; 256],
    pub(crate) image_key: u64,
    task: Option<Step<'a, 1>>,
    serial: u64,
    count: usize,
    pub(crate) quantum: u32,
    batch: *mut Work,
    capacity: usize,
}
impl<'a> Gpu<'a> {
    /// An unbound `Gpu`: no model, no pending binding, no Step.
    pub const fn new() -> Self {
        Self {
            native: None,
            pending: None,
            format: 0,
            mixed: false,
            gather_ns: 0,
            bounds: None,
            identity: None,
            name: [0; 256],
            image_key: 0,
            task: None,
            serial: 0,
            count: 0,
            quantum: 0,
            batch: core::ptr::null_mut(),
            capacity: 0,
        }
    }
    /// A `Gpu` holding `binding` until `load_model` takes it.
    pub fn with_binding(binding: impl Into<Binding<'a>>) -> Self {
        let mut gpu = Self::new();
        gpu.pending = Some(binding.into());
        gpu
    }
    /// Hold `binding` for the next `load_model`. Requires an idle `Gpu`.
    pub(crate) fn stage_binding(&mut self, binding: Binding<'a>) -> Result<()> {
        if self.native.is_some() || self.pending.is_some() || self.task.is_some() {
            return Err(Error::State);
        }
        self.pending = Some(binding);
        Ok(())
    }
    /// Take the pending binding, if any, and check it against `image`.
    pub(crate) fn load_model(&mut self, image: &crate::Image) -> Result<()> {
        if self.task.is_some() {
            return Err(Error::State);
        }
        if let Some(binding) = self.pending.take() {
            match binding.load(image) {
                Ok(native) => {
                    self.mixed = native.mixed();
                    self.native = Some(native);
                }
                Err((error, binding)) => {
                    self.pending = Some(binding);
                    return Err(error);
                }
            }
        }
        if let Some(native) = self.native.as_ref() {
            if !native.is_idle() {
                return Err(Error::State);
            }
            native.validate_image(image)?;
        }
        Ok(())
    }
    /// The token ids `work` carries, as the bound model recorded them.
    pub fn owned_prompt(&self, work: Work) -> Result<&[u32]> {
        self.native.as_ref().ok_or(Error::State)?.prompt(work)
    }
    /// Whether this `Gpu` can take a binding: no model, binding or Step held.
    pub(crate) fn can_bind_model(&self) -> bool {
        self.native.is_none() && self.pending.is_none() && self.task.is_none()
    }
    /// Whether a model is bound, so rounds may be queued.
    pub fn is_native(&self) -> bool {
        self.native.is_some()
    }
    /// # Safety
    /// See model::Native queue contract: every target is the actual initialized
    /// current-round input, with all producers/mappings retained through drain.
    pub unsafe fn queue_round(&mut self, round: impl Into<Round<'a>>) -> Result<()> {
        if self.task.is_some() {
            return Err(Error::State);
        }
        self.native.as_mut().ok_or(Error::State)?.queue(round.into())
    }
    /// A private metadata observation, not a checkpoint or copied KV lease.
    pub fn request_version(&self, work: Work) -> Result<crate::memory::state::Version> {
        self.native.as_ref().ok_or(Error::State)?.version(work)
    }
    /// # Safety
    /// The exact known-input KV prefix was restored into this private span and
    /// all data/MMU/visibility users drained in step. No new state copy occurs.
    pub unsafe fn restore_request_prefix(
        &mut self,
        work: Work,
        version: &crate::memory::state::Version,
        step: &dyn crate::ActivationStep,
    ) -> Result<()> {
        if self.task.is_some() {
            return Err(Error::State);
        }
        self.native
            .as_ref()
            .ok_or(Error::State)?
            .restore(work, version, step)
    }
    /// Cancel the WHOLE current Step logically; accepted device work still drains.
    pub fn cancel_step(&mut self) -> Result<()> {
        self.task.as_mut().ok_or(Error::State)?.cancel();
        Ok(())
    }
    /// The program the bound model currently holds.
    pub fn current_program(&self) -> Option<ProgramInfo> {
        self.native.as_ref().and_then(|n| n.info())
    }
    /// The bound model's program descriptors, when it has loaded one.
    pub fn descriptor_bytes(&self) -> Option<&[u8]> {
        self.native.as_ref().and_then(|n| n.descriptors())
    }
    /// The original owner-charged immutable Work copy; retained through Step or
    /// recovery. No borrow of the caller's reusable scheduler batch survives.
    pub(crate) unsafe fn bind_batch_storage(&mut self, batch: *mut Work, capacity: usize) {
        debug_assert!(self.task.is_none());
        self.batch = batch;
        self.capacity = capacity;
    }
    /// Compile and post one round over `work`, copied into the bound storage.
    /// Returns whether the round already completed.
    pub(crate) fn post_gpu(&mut self, phase: Phase, work: &[Work]) -> Result<bool> {
        if self.task.is_some() {
            return Err(Error::State);
        }
        if work.is_empty() || work.len() > self.capacity || self.batch.is_null() {
            return Err(Error::Invalid);
        }
        let native = self.native.as_mut().ok_or(Error::State)?;
        self.serial = self.serial.checked_add(1).ok_or(Error::Capacity)?;
        unsafe {
            core::ptr::copy_nonoverlapping(work.as_ptr(), self.batch, work.len());
        }
        let rows = unsafe { core::slice::from_raw_parts_mut(self.batch, work.len()) };
        native.normalize(rows, self.quantum)?;
        let batch: &'a [Work] = rows;
        let node = native.prepare(phase, batch, self.serial)?;
        self.count = batch.len();
        self.task = Some(Step::new(self.serial, &[node], batch)?);
        self.task
            .as_mut()
            .unwrap()
            .post_ready(&mut [native.device_mut()])?;
        Ok(false)
    }
    /// Drain the current Step into `output`. Returns whether it completed; a
    /// quarantined device leaves the `Gpu` unusable until it is released.
    pub(crate) fn poll_gpu(&mut self, output: &mut [u32]) -> Result<bool> {
        if output.len() != self.count {
            return Err(Error::Invalid);
        }
        let native = self.native.as_mut().ok_or(Error::State)?;
        let task = self.task.as_mut().ok_or(Error::State)?;
        task.post_ready(&mut [native.device_mut()])?;
        if !task.is_drained() {
            match native.device_mut().poll() {
                Ok(Some(completion)) => task.complete(0, completion)?,
                Ok(None) => return Ok(false),
                Err(_) => {
                    task.quarantine();
                    return Err(Error::Quarantined);
                }
            }
        }
        if !task.is_drained() {
            return Ok(false);
        }
        let publish = task.status() == Status::Complete;
        let result = native.retire(task, output, publish);
        if !native.is_idle() {
            task.quarantine();
            return Err(Error::Quarantined);
        }
        self.task = None;
        result?;
        Ok(true)
    }
    /// Drop the binding and any model. Requires an idle `Gpu` with no Step.
    pub(crate) fn release_model(&mut self) -> Result<()> {
        if self.task.is_some() || self.native.as_ref().is_some_and(|n| !n.is_idle()) {
            return Err(Error::State);
        }
        self.native = None;
        self.pending = None;
        self.mixed = false;
        Ok(())
    }
}
impl Default for Gpu<'_> {
    fn default() -> Self {
        Self::new()
    }
}

/// Serialized owner data port over the existing Instance and native compiler.
impl<'a> crate::Instance<crate::engine::ModelGpu<'a>> {
    /// Deliver actual fenced model resources to THIS registered Image Instance.
    /// Readiness follows the exact same activation Step used to admit Binding;
    /// parsing/registering metadata alone cannot reach this boundary. Failure
    /// returns the original resource owner so its recovery remains reachable.
    pub fn bind_model_activation(
        &mut self,
        binding: impl Into<Binding<'a>>,
        step: &dyn ActivationStep,
    ) -> core::result::Result<(), (Error, Binding<'a>)> {
        let binding = binding.into();
        if self.state() != crate::InstanceState::Activating
            || self.step_in_flight()
            || !self.engine.can_bind_model()
            || step.activation_id() != binding.activation_id()
            || !step.activation_batch_empty()
            || step.activation_state() != ActivationState::Complete
        {
            return Err((Error::State, binding));
        }
        let activation_id = binding.activation_id();
        let native = match binding.load(self.image()) {
            Ok(native) => native,
            Err(pair) => return Err(pair),
        };
        if let Err(error) = self.complete_activation(step) {
            // Binding::load creates a fresh Device and no current Program;
            // it has submitted no Op and is safe to return without a fence.
            return Err((error, native.into_binding(activation_id)));
        }
        self.engine.mixed = native.mixed();
        self.engine.native = Some(native);
        Ok(())
    }

    /// Queue original model arguments for the next scheduler-selected Step.
    /// The adapter compares exact normalized Work before publishing a Program.
    /// # Safety
    /// Same initialized operands and retain-through-drain contract as
    /// ModelGpu::queue_round. This is called by the one owner between Steps.
    pub unsafe fn queue_model_round(&mut self, round: impl Into<Round<'a>>) -> Result<()> {
        if self.step_in_flight() {
            return Err(Error::State);
        }
        self.engine.queue_round(round)
    }
}
