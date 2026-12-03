// SPDX-License-Identifier: MIT
//! Training updates over Image-owned operands and the original Program Device.
//! A Job leases weights, Adam moments and a private gradient scratch object
//! through forward, backward and optimizer fences. Image retains the mapped
//! backing between updates; gradient contents have only update lifetime.
use crate::gpu::execution::{GpuDevice, Submission};
use crate::memory::{self, Lease, ObjectId, ObjectMemory};
use crate::model::program::StepTicket;
use crate::step::{Node, Op, Status, Step};
use crate::{Error, Result};

/// One equally sized weight/moment/gradient group in the same ObjectMemory.
#[derive(Clone, Copy, Debug)]
pub struct Parameter {
    pub weight: ObjectId,
    pub first_moment: ObjectId,
    pub second_moment: ObjectId,
    pub gradient: ObjectId,
}
impl Parameter {
    fn objects(self) -> [ObjectId; 4] {
        [self.weight, self.first_moment, self.second_moment, self.gradient]
    }
}
/// One update at a time. An abandoned accepted update retains its operand
/// pins: only the real device fences or recovery permit their release.
pub struct Job<'a, const P: usize> {
    parameters: [Parameter; P],
    leases: [[Option<Lease>; 4]; P],
    ticket: StepTicket<'a, ()>,
    programs: [Option<Submission<'a>>; 3],
    phase: usize,
    active: bool,
    fenced_updates: u64,
}
impl<'a, const P: usize> Job<'a, P> {
    pub fn bind(parameters: [Parameter; P]) -> Self {
        Self {
            parameters,
            leases: core::array::from_fn(|_| core::array::from_fn(|_| None)),
            ticket: StepTicket::new(Step::new(0, &[], &[]).unwrap(), (), None),
            programs: [None, None, None], phase: 0,
            active: false, fenced_updates: 0,
        }
    }
    pub fn active(&self) -> bool { self.active }
    pub fn fenced_updates(&self) -> u64 { self.fenced_updates }
    pub fn failed(&self) -> bool { !self.active && self.status() != Status::Complete }
    pub fn status(&self) -> Status { self.ticket.step.status() }
    pub fn cancel(&mut self) { self.ticket.cancel(); }
    /// Pin the Image's original operands for a fresh, globally unique Step.
    /// Scratch is already mapped and private; no second gradient allocation
    /// or GPU mapping is invented by admission.
    pub fn begin<const O: usize, const R: usize>(
        &mut self, memory: &mut ObjectMemory<O, R>, id: u64, programs: [Submission<'a>; 3],
    ) -> Result<()> {
        if self.active || self.failed() || id <= self.ticket.step.id() {
            return Err(Error::State);
        }
        for i in 0..P {
            for (j, object) in self.parameters[i].objects().into_iter().enumerate() {
                match memory.pin(object) {
                    Ok(lease) => self.leases[i][j] = Some(lease),
                    Err(error) => {
                        self.unpin(memory)?;
                        return Err(error.into());
                    }
                }
            }
        }
        let nodes = core::array::from_fn::<_, 3, _>(|phase| Node {
            device: 0, op: Op::Gpu, after: phase as u16,
        });
        self.ticket = StepTicket::new(Step::new(id, &nodes, &[]).unwrap(), (), None);
        self.programs = programs.map(Some);
        self.phase = 0;
        self.active = true;
        Ok(())
    }
    fn unpin<const O: usize, const R: usize>(&mut self, memory: &mut ObjectMemory<O, R>) -> Result<()> {
        for row in &mut self.leases {
            for lease in row {
                if let Some(pin) = lease.take() { memory.unpin(pin)?; }
            }
        }
        Ok(())
    }
    /// Release the update's leases only after all accepted Ops drained.
    /// A failed/cancelled update closes the Job; its weights may have changed.
    pub fn finish<const O: usize, const R: usize>(
        &mut self, memory: &mut ObjectMemory<O, R>,
    ) -> Result<Status> {
        if !self.active { return Err(Error::State); }
        if !self.ticket.step.is_drained() { return Err(memory::Error::Busy.into()); }
        for parameter in &self.parameters {
            for object in parameter.objects() { memory.get(object)?; }
        }
        let status = self.ticket.step.status();
        self.unpin(memory)?;
        self.active = false;
        self.fenced_updates += u64::from(status == Status::Complete);
        Ok(status)
    }
    fn prepare(&mut self, device: &mut GpuDevice<'a, 'a>) -> crate::Result<()> {
        if let Some(submission) = self.programs[self.phase].take() {
            if let Err(error) = device.prepare(submission) {
                self.ticket.step.refuse(error);
                return Err(error);
            }
        }
        Ok(())
    }
    /// One turn of the existing owner pass, using its exclusive original GPU.
    /// No successor Program is prepared before its predecessor's real fence.
    /// # Safety
    /// Use the SAME exclusive Device for every phase. The Image retains
    /// initialized commands, outputs and all operands through this Job's drain.
    /// These are self-contained GPU Programs with their COPY dependencies;
    /// no unposted CPU peer or owner readback is required between phases.
    pub unsafe fn poll(&mut self, device: &mut GpuDevice<'a, 'a>) -> crate::Result<bool> {
        if !self.ticket.step.is_drained() {
            self.prepare(device)?;
            unsafe { self.ticket.poll(&mut [device]) }?;
            if self.ticket.step.completed_node(self.phase as u16).is_ok() {
                device.clear_prepared()?;
                self.phase += 1;
            }
        }
        if self.ticket.step.is_drained() {
            device.clear_prepared()?;
            Ok(true)
        } else { Ok(false) }
    }
}

impl<'a> crate::step::Gpu<'a> {
    pub(crate) fn training_active(&self) -> bool {
        self.training.as_ref().is_some_and(Job::active)
    }
    pub(crate) fn training_queued(&self) -> bool {
        self.training.as_ref().is_some_and(|job| job.active()
            && !job.ticket.step.has_posted_work() && !job.ticket.step.is_drained())
    }
    pub(crate) fn post_training(&mut self) -> crate::Result<usize> {
        let job = self.training.as_mut().unwrap();
        let device = self.native.as_mut().ok_or(crate::Error::State)?.device_mut();
        job.prepare(device)?;
        unsafe { job.ticket.post(&mut [device]) }
    }
    pub(crate) fn poll_training(&mut self) -> crate::Result<Option<Status>> {
        if self.training_queued() { return Ok(None); }
        let Some(job) = self.training.as_mut() else { return Ok(None) };
        if !unsafe { job.poll(self.native.as_mut().ok_or(crate::Error::State)?.device_mut()) }? {
            return Ok(None);
        }
        let status = unsafe { crate::platform::objects::with_memory(|memory| job.finish(memory)) }?;
        self.training_result = Some((status, job.fenced_updates()));
        self.training = None;
        Ok(Some(status))
    }
}

/// Control-body ABI: little-endian u64 GPU addresses of weight, first moment,
/// second moment and private gradient scratch, followed by three records of
/// (push VA, word count, coherent release VA, release value).
/// Programs and operands are initialized by the deployed Image, not HTTP.
/// The sole owner serializes this call with activation, serving and polling.
pub(crate) unsafe fn submit(instance: u64, body: &[u8]) -> crate::Result<()> {
    use crate::{Error as E, InstanceState};
    if body.len() != 128 { return Err(E::Invalid); }
    let word = |i: usize| u64::from_le_bytes(body[8*i..8*i+8].try_into().unwrap());
    let instance = crate::engine::owner::registry::get(instance)?;
    if instance.state() != InstanceState::Ready || instance.holds_requests()
        || instance.placement_request().is_some()
    { return Err(E::State); }
    let native = instance.engine.native.as_ref().ok_or(E::State)?;
    if !native.is_idle() || !instance.engine.prefix.is_idle() { return Err(E::State); }
    let mappings = native.training_mappings();
    let range = |address: u64, bytes: u64| -> crate::Result<_> {
        mappings.iter().copied().find(|m| address >= m.virtual_address()
            && address.checked_add(bytes).is_some_and(|end| end <= m.virtual_address() + m.bytes()))
            .map(|m| crate::memory::MemoryRegion::mapped(m, address - m.virtual_address(), bytes))
            .ok_or(E::Invalid)
    };
    let mut parameters = [None; 4];
    for i in 0..4 {
        let mapped = range(word(i), 1)?;
        let m = mapped.mapping();
        let object = crate::platform::objects::with_memory(|memory| memory.get(m.object()))?;
        if m.virtual_address() != word(i) || m.object_offset() != 0 || m.bytes() != object.bytes
            || parameters[..i].contains(&Some(m.object()))
        { return Err(E::Invalid); }
        parameters[i] = Some(m.object());
    }
    let ids = parameters.map(Option::unwrap);
    let bytes = crate::platform::objects::with_memory(|memory| memory.get(ids[0]))?.bytes;
    for id in &ids[1..] {
        if crate::platform::objects::with_memory(|memory| memory.get(*id))?.bytes != bytes {
            return Err(E::Invalid);
        }
    }
    let mut programs = [None, None, None];
    for (phase, slot) in programs.iter_mut().enumerate() {
        let at = 4 + phase * 4;
        let words = word(at+1);
        if !(1..u64::from(crate::gpu::channel::PUSH_WORD_LIMIT)).contains(&words) { return Err(E::Invalid); }
        let bytes = words * 4;
        let value = u32::try_from(word(at+3)).map_err(|_| E::Invalid)?;
        if word(at) % 4 != 0 || word(at+2) % 4 != 0 { return Err(E::Invalid); }
        let push = range(word(at), bytes)?;
        let signal = range(word(at+2), 4)?;
        let m = signal.mapping();
        let object = crate::platform::objects::with_memory(|memory| memory.get(m.object()))?;
        if object.location.tier != crate::memory::Tier::Ram || ids.contains(&m.object()) { return Err(E::Invalid); }
        let offset = m.object_offset() + word(at+2) - m.virtual_address();
        for i in 0..3 {
            let command = range(word(4+4*i), word(5+4*i).checked_mul(4).ok_or(E::Invalid)?)?;
            let c = command.mapping();
            let at = c.object_offset() + command.address() - c.virtual_address();
            if c.object() == m.object() && offset < at + command.bytes() && at < offset + 4 {
                return Err(E::Invalid);
            }
        }
        let physical = object.location.address + offset;
        let release = &*((crate::platform::objects::map_base() + physical) as *const core::cell::UnsafeCell<u32>);
        *slot = Some(Submission::new(true, push, release, value, mappings));
    }
    instance.flush_prefix()?;
    let mut job = Job::bind([Parameter {
        weight: ids[0], first_moment: ids[1], second_moment: ids[2], gradient: ids[3],
    }]);
    let id = crate::model::program::next_id(instance.engine.serial)?;
    crate::platform::objects::with_memory(|memory| job.begin(memory, id, programs.map(Option::unwrap)))?;
    instance.engine.planned_slot = None;
    instance.engine.serial = id;
    instance.engine.training = Some(job);
    instance.engine.training_result = None;
    Ok(())
}
