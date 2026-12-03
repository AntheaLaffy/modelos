//! The production Gpu over a host model. Only the model and its devices are
//! stood in: a Runtime that echoes a token per row, and a CPU device whose
//! fence the test delays or fails.
extern crate std;
use self::std::{boxed::Box, collections::BTreeMap, vec::Vec};
use super::*;
use crate::gpu::channel::{Aliases, Pending};
use crate::gpu::execution::GpuDevice;
use crate::memory::state::{SchemaWorkspace, Version};
use crate::model::runtime::Runtime;
use crate::model::{CheckpointLayout, StateCopy};
use crate::resources::{
    Completion, Device, Op, Posted, Producer, Release, Rows, Ticket,
};
use crate::step::Node;
use crate::model::program::{self, BindingSlots, BoundProgram, SlotLease, SlotStorage};
use crate::memory::state::transfer::MappedRange;
use crate::gpu::page_tables::Mapping;
use core::cell::{Cell, RefCell, UnsafeCell};

/// What a test changes while its Instance runs.
#[derive(Default)]
pub(crate) struct Knobs {
    /// Device polls that answer "running" before a Step fences.
    pub polls: Cell<u32>,
    pub fail_poll: Cell<bool>,
    pub fail_completion: Cell<Option<Error>>,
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
}
struct HostCpu {
    knobs: &'static Knobs,
    ticket: Option<Ticket>,
}
impl Device for HostCpu {
    fn post(&mut self, ticket: Ticket, _: &Op<'_>, _: &[Work]) -> Result<Posted> {
        self.ticket = Some(ticket);
        if self.knobs.fail_post.get() {
            return Err(Error::Engine);
        }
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
            result: self.knobs.fail_completion.get().map_or(Ok(()), Err),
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
    resident: Box<[u8; crate::engine::policy::abi::JOIN_BITS]>,
}
struct Host {
    knobs: &'static Knobs,
    mixed: bool,
    prompts: BTreeMap<u32, Vec<u32>>,
    batch: Vec<Work>,
    gpu: GpuDevice<'static, 'static>,
    cpu: HostCpu,
    join: Option<Join>,
    slots: &'static BindingSlots<'static>,
}
/// An idle channel over leaked memory, which the device fences never touch.
pub(crate) fn channel() -> crate::Channel<'static> {
    channel_fifo(8).0
}
pub(crate) fn channel_fifo(entries: usize) -> (crate::Channel<'static>, *const u64) {
    let fifo = Box::leak(std::vec![0u64; entries].into_boxed_slice());
    let userd = Box::leak(Box::new([0u32; 36]));
    let bell = Box::leak(Box::new([0u32; 37]));
    let pending = Box::leak(std::vec![Pending::FREE; entries - 1].into_boxed_slice());
    unsafe {
        (crate::Channel::inherit_engine(
            Aliases {
                fifo: fifo.as_mut_ptr(),
                entries: entries as u32,
                userd: userd.as_mut_ptr(),
                userd_bytes: 144,
                doorbell: bell.as_mut_ptr(),
                doorbell_bytes: 148,
                token: 7,
            },
            core::slice::from_raw_parts_mut(pending.as_mut_ptr(), pending.len()),
            crate::gpu::channel::Engine::Compute,
        )
        .unwrap(), fifo.as_ptr())
    }
}
pub(crate) fn areas(map: &Mapping) -> SlotStorage<'_> {
    let range = |offset, bytes| MappedRange::new(map, offset, bytes);
    SlotStorage {
        rows: range(0, 4096),
        descriptor_source: Some(range(4096, 8192)),
        descriptors: range(12288, 8192),
        push: range(20480, 4096),
        readback: range(24576, 4),
        signal: range(24580, 4),
        extra: Some(range(25088, 32)),
    }
}

// Retain the real Object, mapping and slot owner for the host Runtime.
pub(crate) fn slots() -> &'static BindingSlots<'static> {
    let owner = Box::leak(Box::new(program::test_support::Owner::new()));
    let mapping = Box::leak(Box::new(owner.map_in(crate::memory::Tier::Ram, 0x500000000, 32768)));
    Box::leak(Box::new(BindingSlots::new(
        program::test_support::preparation(SlotStorage { descriptor_source: None, ..areas(mapping) }), None,
    )))
}

// Only device arithmetic is emulated; tickets own an installed, bound Program.
pub(crate) fn bound(slot: SlotLease<'static, 'static>) -> BoundProgram<'static, 'static, 'static> {
    use crate::gpu::{entry::DriverWindows, launch::LocalStorage, program::{RelocationSlot, Storage, TemplateStorage}};
    let areas = slot.storage();
    let mut storage = Storage {
        timing: None, descriptors: areas.descriptors, descriptor_source: areas.descriptor_source,
        descriptor_bytes: Box::leak(Box::new([0; 8192])), push: areas.push,
        push_words: Box::leak(Box::new([0; 256])), signal: areas.signal,
        signal_cpu: Box::leak(Box::new(UnsafeCell::new(0))), value: 1,
        windows: DriverWindows { shared: 0x5000000000, local: 0x6000000000 },
        local: LocalStorage { address: 0, bytes: 0, bytes_per_thread: 0, tpc_slots: 0 },
        initialize_context: false,
    };
    let mut sites = [core::mem::MaybeUninit::uninit(); 8];
    let mut sequence = storage.record(RelocationSlot::initialize(&mut sites), &[]);
    sequence.copy(areas.rows.address(), areas.readback.address(), 4, None).unwrap();
    let recorded = sequence.finish_template().unwrap();
    let program = Box::leak(Box::new(crate::gpu::program::ProgramTemplate::retain(&recorded, &[], TemplateStorage {
        descriptors: Box::leak(Box::new([0; 8192])), push_words: Box::leak(Box::new([0; 256])),
        relocations: RelocationSlot::initialize(Box::leak(Box::new([core::mem::MaybeUninit::uninit(); 8]))),
    })));
    unsafe { program::bind(program, slot, storage, (&[], &|port| [][port]), &[]) }.unwrap()
}
impl Runtime<'static> for Host {
    fn queue_id(&self) -> u32 {
        0
    }
    fn device_mut(&mut self) -> &mut GpuDevice<'static, 'static> {
        &mut self.gpu
    }
    fn devices_mut(
        &mut self,
    ) -> (&mut (dyn Device + 'static), Option<&mut dyn Device>, Option<&mut dyn Device>) {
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
    fn program_slots(&self) -> &'static BindingSlots<'static> { self.slots }
    fn program_capacity(&self) -> (usize, usize) { (1, 1) }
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
    fn policy_sources(&self) -> (&[u8; crate::engine::policy::abi::JOIN_BITS], &[u8; crate::engine::policy::abi::JOIN_BITS]) {
        let resident = &*self.join.as_ref().unwrap().resident;
        (resident, resident)
    }
    fn read_join(&self, _out: &mut crate::engine::policy::abi::Join, _: &[Work], _: crate::engine::policy::batch::BatchIntent<'_>) -> Result<()> {
        self.knobs.join_reads.set(self.knobs.join_reads.get() + 1);
        Ok(())
    }
    fn seal_program_step(
        &mut self,
        phase: Phase,
        mut step: crate::step::Step<'static>,
        plan: (crate::engine::policy::batch::BatchIntent<'_>, crate::model::program::SlotLease<'static, 'static>),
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
        Ok(unsafe { program::ProgramBinding::Native(bound(plan.1)).prepare_step(step, None) })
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
) -> (&'static mut dyn Runtime<'static>, &'static Knobs) {
    let knobs: &'static Knobs = Box::leak(Box::default());
    (binding(knobs, mixed, join), knobs)
}
/// A host model: what the Image owner hands an Instance at its first
/// activation or at a wake.
pub(crate) fn binding(
    knobs: &'static Knobs,
    mixed: bool,
    join: Option<(u32, u32, &[(u32, u32)])>,
) -> &'static mut dyn Runtime<'static> {
    let join = join.map(|(layers, entries, resident)| {
        let cells = (layers * entries) as usize;
        let mut facts = Box::new([0; crate::engine::policy::abi::JOIN_BITS]);
        for &(layer, key) in resident {
            crate::engine::policy::abi::Join::set_fact(&mut facts, layer, key, true);
        }
        Join {
            layers,
            entries,
            strategy: (0..layers + 2).map(|_| UnsafeCell::new(0)).collect(),
            targets: (0..cells).map(|_| UnsafeCell::new(0)).collect(),
            resident: facts,
        }
    });
    let host = Box::leak(Box::new(Host {
        knobs,
        mixed,
        prompts: BTreeMap::new(),
        batch: Vec::new(),
        gpu: GpuDevice::new(channel()),
        cpu: HostCpu {
            knobs,
            ticket: None,
        },
        join,
        slots: slots(),
    }));
    host
}
