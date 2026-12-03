use modelos_core::{
    engine::Status,
    gpu::{channel::{Aliases, Channel, Engine, Pending, Table}, execution::{GpuDevice, Submission}},
    memory::{Error as MemoryError, MemoryRegion, ObjectMemory, Tier},
    training::{Job, Parameter},
    Error,
};
use std::cell::UnsafeCell;
#[allow(dead_code)]
#[path = "../support/gpu_program.rs"]
mod support;

struct RegistersData {
    fifo: [u64; 4], userd: [u32; 36], doorbell: [u32; 37], pending: [Pending; 3],
}
struct Registers(UnsafeCell<RegistersData>);
impl Registers {
    fn new() -> Self {
        Self(UnsafeCell::new(RegistersData { fifo: [0; 4], userd: [0; 36],
            doorbell: [0; 37], pending: [Pending::FREE; 3] }))
    }
    fn entry(&self, index: usize) -> u64 {
        unsafe { core::ptr::read_volatile(core::ptr::addr_of!((*self.0.get()).fifo).cast::<u64>().add(index)) }
    }
    unsafe fn channel(&self) -> Channel<'_> {
        let r = &mut *self.0.get();
        Channel::inherit_engine(Aliases {
            fifo: r.fifo.as_mut_ptr(), entries: 4,
            userd: r.userd.as_mut_ptr(), userd_bytes: 144,
            doorbell: r.doorbell.as_mut_ptr(), doorbell_bytes: 148, token: 7,
        }, Table::from_raw_parts(r.pending.as_mut_ptr(), 3), Engine::Compute).unwrap()
    }
}

#[test]
fn forward_backward_optimizer_use_original_channel_and_keep_gradients_until_last_fence() {
    let mut owner = support::Owner::new();
    let maps = core::array::from_fn::<_, 5, _>(|i| owner.map_in(Tier::Ram, 0x10000 + i as u64 * 4096, 4096));
    let mappings = maps.each_ref();
    let parameters = [Parameter { weight: maps[0].object(), first_moment: maps[1].object(),
        second_moment: maps[2].object(), gradient: maps[3].object() }];
    let signal = UnsafeCell::new(9u32);
    let registers = Registers::new();
    let mut device = GpuDevice::new(unsafe { registers.channel() });
    let mut job = Job::bind(parameters);
    let programs = || core::array::from_fn(|i| unsafe { Submission::new(true,
        MemoryRegion::mapped(&maps[4], i as u64 * 16, 16), &signal, 9, &mappings) });
    job.begin(&mut owner.memory, 10, programs()).unwrap();
    for phase in 0..3 {
        assert!(!unsafe { job.poll(&mut device) }.unwrap());
        assert_eq!(unsafe { *signal.get() }, !9, "the original Channel resets a reused release");
        assert_eq!(device.in_flight(), 1);
        assert_eq!(registers.entry(phase), (0x14000 + phase as u64 * 16) | (4 << 42) | (1 << 41));
        assert!(device.prepared().unwrap().requires_compute());
        assert_eq!(job.fenced_updates(), 0);
        assert_eq!(job.finish(&mut owner.memory), Err(Error::State));
        assert_eq!(owner.memory.free(parameters[0].gradient), Err(MemoryError::Busy));
        // Hardware seam: only the emulated final release completes this phase.
        unsafe { core::ptr::write_volatile(signal.get(), 9); }
        assert_eq!(unsafe { job.poll(&mut device) }.unwrap(), phase == 2);
        assert_eq!(device.in_flight(), 0);
        assert!(device.prepared().is_none());
        assert_eq!(job.status() == Status::Complete, phase == 2);
    }
    let mut foreign = ObjectMemory::<16, 16>::new(92);
    assert_eq!(job.finish(&mut foreign), Err(Error::Invalid));
    assert_eq!(job.finish(&mut owner.memory).unwrap(), Status::Complete);
    assert_eq!(job.fenced_updates(), 1);
    assert!(!job.active());
    assert_eq!(job.begin(&mut owner.memory, 10, programs()), Err(Error::State));
    job.begin(&mut owner.memory, 11, programs()).unwrap();
    job.cancel();
    assert!(unsafe { job.poll(&mut device) }.unwrap());
    assert_eq!(job.finish(&mut owner.memory).unwrap(), Status::Cancelled);
    assert!(job.failed());
    assert_eq!(job.begin(&mut owner.memory, 12, programs()), Err(Error::State));
    // Mapped Image scratch survives the Step and retires with its real Mapping.
    drop(job);
    for mapping in maps { owner.retire(mapping); }
}

#[test]
fn cancellation_drains_the_accepted_program_without_posting_backward_or_optimizer() {
    let mut owner = support::Owner::new();
    let maps = core::array::from_fn::<_, 5, _>(|i| owner.map_in(Tier::Ram, 0x10000 + i as u64 * 4096, 4096));
    let mappings = maps.each_ref();
    let p = Parameter { weight: maps[0].object(), first_moment: maps[1].object(),
        second_moment: maps[2].object(), gradient: maps[3].object() };
    let signal = UnsafeCell::new(0u32);
    let registers = Registers::new();
    let mut device = GpuDevice::new(unsafe { registers.channel() });
    let mut job = Job::bind([p]);
    job.begin(&mut owner.memory, 40, core::array::from_fn(|_| unsafe { Submission::new(true,
        MemoryRegion::mapped(&maps[4], 0, 16), &signal, 7, &mappings) })).unwrap();
    assert!(!unsafe { job.poll(&mut device) }.unwrap());
    job.cancel();
    assert!(!unsafe { job.poll(&mut device) }.unwrap());
    assert_eq!(job.finish(&mut owner.memory), Err(Error::State));
    unsafe { core::ptr::write_volatile(signal.get(), 7); }
    assert!(unsafe { job.poll(&mut device) }.unwrap());
    assert_eq!(job.finish(&mut owner.memory).unwrap(), Status::Cancelled);
    assert_eq!(job.fenced_updates(), 0);
    assert!(job.failed());
    assert_eq!(device.in_flight(), 0);
    assert!(device.prepared().is_none());
    assert_eq!(job.status(), Status::Cancelled);
    assert_eq!(registers.entry(1), 0, "cancellation never posts backward");
    drop(job);
    for mapping in maps { owner.retire(mapping); }
}

#[test]
fn failed_admission_releases_only_the_new_attempts_pins() {
    let mut owner = support::Owner::new();
    let maps = core::array::from_fn::<_, 4, _>(|i| owner.map_in(Tier::Ram, 0x10000 + i as u64 * 4096, 4096));
    let foreign = support::Owner::new();
    let missing = foreign.memory.get(maps[3].object()).err();
    assert_eq!(missing, Some(MemoryError::Missing));
    let p = Parameter { weight: maps[0].object(), first_moment: maps[1].object(),
        second_moment: maps[2].object(), gradient: maps[3].object() };
    let invalid = Parameter { gradient: missing_gradient(&mut owner), ..p };
    let mut job = Job::bind([invalid]);
    let signal = UnsafeCell::new(0u32);
    let mappings = maps.each_ref();
    let programs = core::array::from_fn(|_| unsafe { Submission::new(true,
        MemoryRegion::mapped(&maps[0], 0, 16), &signal, 1, &mappings) });
    assert_eq!(job.begin(&mut owner.memory, 50, programs), Err(Error::Invalid));
    assert!(!job.active());
    assert_eq!(job.finish(&mut owner.memory), Err(Error::State));
    drop(job);
    for mapping in maps { owner.retire(mapping); }
}
fn missing_gradient(owner: &mut support::Owner) -> modelos_core::memory::ObjectId {
    let id = owner.memory.allocate(modelos_core::memory::Kind::Gradient, Tier::Ram, 1024, 64).unwrap();
    owner.memory.free(id).unwrap();
    id
}
