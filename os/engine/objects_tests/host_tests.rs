//! The production Gpu over a host model. Only the model and its devices are
//! stood in: a Runtime that echoes a token per row, and a CPU device whose
//! fence the test delays or fails.
extern crate std;
use self::std::{boxed::Box, collections::BTreeMap, vec::Vec};
use super::*;
use crate::gpu::channel::{Aliases, Pending};
use crate::gpu::execution::{Flight, GpuDevice};
use crate::memory::state::{SchemaWorkspace, Version};
use crate::model::runtime::{Binding, Runtime};
use crate::model::{CheckpointLayout, StateCopy};
use crate::resources::{
    table::Table, Completion, Device, Op, Posted, Producer, Release, Rows, Ticket,
};
use crate::step::Node;
use core::cell::{Cell, RefCell, UnsafeCell};

/// What a test changes while its Instance runs.
#[derive(Default)]
pub(crate) struct Knobs {
    /// Device polls that answer "running" before a Step fences.
    pub polls: Cell<u32>,
    pub fail_poll: Cell<bool>,
    pub fail_post: Cell<bool>,
    /// The error the next prepared Step refuses with.
    pub fail_prepare: Cell<Option<Error>>,
    /// The most rows of one prompt a Step takes; 0 for no limit.
    pub cap: Cell<u32>,
    pub committed: Cell<Option<(Work, u32)>>,
    pub committed_reads: Cell<u32>,
    pub join_reads: Cell<u32>,
    pub join_at_prepare: RefCell<Vec<u32>>,
    /// Every Step's phase and its rows as (request, position).
    pub steps: RefCell<Vec<(Phase, Vec<(u32, u32)>)>>,
    /// The tokens the model's state codec says a request has consumed when a
    /// save is asked; 0 for a model with no codec.
    pub consumed: Cell<u64>,
    /// The model has no preferred block boundary for a prefix split.
    pub plain: Cell<bool>,
    /// The quantum each Step's rows were bounded by.
    pub quanta: RefCell<Vec<u32>>,
}
struct HostCpu {
    knobs: &'static Knobs,
    ticket: Option<Ticket>,
}
impl Device for HostCpu {
    fn post(&mut self, ticket: Ticket, _: &Op<'_>, _: &[Work]) -> Result<Posted> {
        if self.knobs.fail_post.get() {
            return Err(Error::Engine);
        }
        self.ticket = Some(ticket);
        Ok(Posted::Accepted)
    }
    fn poll(&mut self) -> Result<Option<Completion>> {
        if self.knobs.fail_poll.get() {
            return Err(Error::Engine);
        }
        if self.knobs.polls.get() > 0 {
            self.knobs.polls.set(self.knobs.polls.get() - 1);
            return Ok(None);
        }
        Ok(self.ticket.take().map(|ticket| Completion {
            ticket,
            result: Ok(()),
            busy_ns: 0,
        }))
    }
}
/// The Join bank a model owns: `resident` names the keys already in VRAM.
struct Join {
    layers: u32,
    entries: u32,
    strategy: Vec<UnsafeCell<u32>>,
    targets: Vec<UnsafeCell<u32>>,
    resident: Vec<bool>,
}
struct Host {
    knobs: &'static Knobs,
    mixed: bool,
    prompts: BTreeMap<u32, Vec<u32>>,
    batch: Vec<Work>,
    gpu: GpuDevice<'static, 'static>,
    cpu: HostCpu,
    join: Option<Join>,
}
/// An idle channel over leaked memory, which the device fences never touch.
fn channel() -> crate::Channel<'static> {
    let fifo = Box::leak(Box::new([0u64; 8]));
    let userd = Box::leak(Box::new([0u32; 36]));
    let bell = Box::leak(Box::new([0u32; 37]));
    let pending = Box::leak(Box::new([Pending::FREE; 7]));
    unsafe {
        crate::Channel::inherit_engine(
            Aliases {
                fifo: fifo.as_mut_ptr(),
                entries: 8,
                userd: userd.as_mut_ptr(),
                userd_bytes: 144,
                doorbell: bell.as_mut_ptr(),
                doorbell_bytes: 148,
                token: 7,
            },
            Table::from_raw_parts(pending.as_mut_ptr(), 7),
            crate::gpu::channel::Engine::Compute,
        )
        .unwrap()
    }
}
impl Runtime<'static> for Host {
    fn load(&mut self, _: &Image) -> Result<()> {
        Ok(())
    }
    fn queue_id(&self) -> u32 {
        0
    }
    fn device_mut(&mut self) -> &mut GpuDevice<'static, 'static> {
        &mut self.gpu
    }
    fn devices_mut(
        &mut self,
    ) -> (&mut GpuDevice<'static, 'static>, Option<&mut dyn Device>, Option<&mut dyn Device>) {
        (&mut self.gpu, Some(&mut self.cpu), None)
    }
    fn reserve(&mut self, work: Work, prompt: &[u32], _: u32) -> Result<()> {
        self.prompts.insert(work.handle.slot, prompt.to_vec());
        Ok(())
    }
    fn prompt(&self, work: Work) -> Result<&[u32]> {
        self.prompts
            .get(&work.handle.slot)
            .map(Vec::as_slice)
            .ok_or(Error::State)
    }
    fn committed_output(&self, work: Work) -> Result<Option<u32>> {
        self.knobs.committed_reads.set(self.knobs.committed_reads.get() + 1);
        Ok(self
            .knobs
            .committed
            .get()
            .filter(|(known, _)| *known == work)
            .map(|(_, token)| token))
    }
    fn release(&mut self, work: Work) -> Result<()> {
        self.prompts.remove(&work.handle.slot);
        Ok(())
    }
    fn preferred_prefix_tokens(&self, _position: u32, maximum: u32) -> Result<Option<u32>> {
        Ok((!self.knobs.plain.get()).then_some(maximum))
    }
    fn checkpoint_layout(&self, _: Work, copy: StateCopy) -> Result<Option<CheckpointLayout>> {
        let position = match copy {
            StateCopy::Save => self.knobs.consumed.get(),
            StateCopy::SavePrefix(n) => u64::from(n),
            _ => return Ok(None),
        };
        if self.knobs.consumed.get() == 0 {
            return Ok(None);
        }
        let version = Version {
            position,
            history: [9, 10],
            valid: 1,
            reserved: 0,
        };
        Ok(Some(CheckpointLayout {
            version,
            frozen: version,
            schema_bytes: 32,
            space: SchemaWorkspace {
                records: 32,
                regions: 32,
                bytes: 32 + core::mem::size_of::<crate::memory::Region>() as u64 * 2,
                region_capacity: 2,
                map_capacity: 0,
                map_bytes: 0,
                payload_bytes: 16,
            },
        }))
    }
    fn normalize(&self, batch: &mut [Work], quantum: u32) -> Result<()> {
        self.knobs.quanta.borrow_mut().push(quantum);
        let cap = match self.knobs.cap.get() {
            0 => u32::MAX,
            cap => cap,
        };
        for w in batch {
            w.count = if w.position < w.count {
                (w.count - w.position).min(quantum).min(cap)
            } else {
                1
            };
        }
        Ok(())
    }
    fn program_facts<'p>(
        &self, phase: Phase, work: &[Work],
        ready: &mut [crate::engine::policy::batch::ReadyRequest],
        demands: &mut [crate::engine::policy::batch::PassDemand],
        limits: &'p mut [crate::engine::policy::batch::PassLimit],
    ) -> Result<(usize, crate::engine::policy::batch::TokenBudget<'p>)> {
        use crate::engine::policy::{batch::*, StepRound};
        let cap = match self.knobs.cap.get() { 0 => u32::MAX, cap => cap };
        let mut rows = 0;
        for (ready, demand) in ready.iter_mut().zip(demands) {
            ready.ready_tokens = ready.ready_tokens.min(cap);
            rows += ready.ready_tokens;
            *demand = PassDemand { request: ready.key, pass: 0,
                target_rows: ready.ready_tokens, target_query_work: u64::from(ready.ready_tokens) };
        }
        limits[0] = PassLimit { pass: 0, physical_rows: rows,
            query_work: u64::from(rows), per_request_rows: rows };
        Ok((work.len(), TokenBudget { round: if work.len() > 1 { StepRound::Slots }
            else if phase == Phase::Prefill { StepRound::Prefill } else { StepRound::Window },
            useful_tokens: u64::from(rows), passes: &limits[..1], batch_slots: work.len() as u32 }))
    }
    fn mixed(&self) -> bool {
        self.mixed
    }
    fn join_policy(&self) -> Option<crate::model::join::Bank<'_>> {
        let join = self.join.as_ref()?;
        // Safety: the host model owns these cells and hands them out only to
        // a between-Steps round.
        unsafe {
            Some(crate::model::join::Bank::from_coherent(
                join.layers,
                join.entries,
                &join.strategy,
                &join.targets,
            ))
        }
    }
    fn read_join(&self, out: &mut crate::engine::policy::abi::Join, _: &[Work], _: crate::engine::policy::batch::BatchIntent<'_>) -> Result<()> {
        let join = self.join.as_ref().unwrap();
        self.knobs.join_reads.set(self.knobs.join_reads.get() + 1);
        for layer in 0..join.layers {
            for key in 0..join.entries {
                let resident = join.resident[(layer * join.entries + key) as usize];
                crate::engine::policy::abi::Join::set_fact(&mut out.resident, layer, key, resident);
                crate::engine::policy::abi::Join::set_fact(&mut out.probe, layer, key, resident);
            }
        }
        Ok(())
    }
    fn seal_program_step(
        &mut self,
        phase: Phase,
        mut step: crate::step::Step<'static>,
        _: (crate::engine::policy::batch::BatchIntent<'_>, Option<crate::model::program::SlotLease<'static, 'static>>),
        _: &mut dyn FnMut() -> Option<crate::gpu::copy::Lease<'static>>,
    ) -> Result<crate::model::program::ProgramStep<'static>> {
        let batch = step.batch();
        if let Some(join) = &self.join {
            *self.knobs.join_at_prepare.borrow_mut() = join.targets.iter()
                .map(|cell| unsafe { cell.get().read() }).collect();
        }
        if let Some(error) = self.knobs.fail_prepare.get() {
            return Err(error);
        }
        self.knobs.steps.borrow_mut().push((
            phase,
            batch.iter().map(|w| (w.request, w.position)).collect(),
        ));
        self.batch = batch.to_vec();
        step.append(Node {
            device: 1,
            op: Op::Cpu {
                kernel: 0,
                args: 0,
                rows: Rows {
                    first: 0,
                    count: batch.len() as u32,
                },
                producer: Producer::NONE,
                release: Release::NONE,
            },
            after: 0,
        })?;
        step.seal();
        Ok(crate::model::program::ProgramStep::new(step, None, None))
    }
    fn retire(
        &mut self,
        _: crate::model::program::CompletedStep<'_>,
        out: &mut [u32],
    ) -> Result<()> {
        for (w, token) in self.batch.iter().zip(out) {
            *token = (w.token + w.position + w.count + 1) % 100;
        }
        Ok(())
    }
    unsafe fn restore(
        &mut self,
        _: Work,
        _: &crate::memory::Version,
        _: &crate::model::program::CompletedStep<'_>,
    ) -> Result<()> {
        Err(Error::State)
    }
    fn version(&self, _: Work) -> Result<crate::memory::Version> {
        Err(Error::State)
    }
    fn detach(&mut self) -> Result<crate::Channel<'static>> {
        Ok(channel())
    }
    fn is_idle(&self) -> bool {
        true
    }
}
/// A host model binding and the knobs that steer it.
pub(crate) fn gpu(
    mixed: bool,
    join: Option<(u32, u32, &[(u32, u32)])>,
) -> (Binding<'static>, &'static Knobs) {
    let knobs: &'static Knobs = Box::leak(Box::default());
    (binding(knobs, mixed, join), knobs)
}
/// A host model: what the Image owner hands an Instance at its first
/// activation or at a wake.
pub(crate) fn binding(
    knobs: &'static Knobs,
    mixed: bool,
    join: Option<(u32, u32, &[(u32, u32)])>,
) -> Binding<'static> {
    let join = join.map(|(layers, entries, resident)| {
        let cells = (layers * entries) as usize;
        let mut facts = self::std::vec![false; cells];
        for &(layer, key) in resident {
            facts[(layer * entries + key) as usize] = true;
        }
        Join {
            layers,
            entries,
            strategy: (0..layers).map(|_| UnsafeCell::new(0)).collect(),
            targets: (0..cells).map(|_| UnsafeCell::new(0)).collect(),
            resident: facts,
        }
    });
    let flights = Box::leak(Box::new([Flight::FREE; 7]));
    let host = Box::leak(Box::new(Host {
        knobs,
        mixed,
        prompts: BTreeMap::new(),
        batch: Vec::new(),
        gpu: GpuDevice::new(channel(), flights),
        cpu: HostCpu {
            knobs,
            ticket: None,
        },
        join,
    }));
    Binding::after_retention(host)
}
