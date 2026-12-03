use super::*;
use crate::{Error,
    gpu::channel::{Aliases, Channel, Engine, Pending, Table},
    memory::{Error as MemoryError, MemoryRegion, Tier},
    model::program::{BindingSlots, SlotStorage, test_support as support},
};
use core::cell::UnsafeCell;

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

fn slots(mapping: &crate::gpu::page_tables::Mapping) -> BindingSlots<'_> {
    let area = crate::memory::state::transfer::MappedRange::new(mapping, 0, 16);
    BindingSlots::new(support::preparation(SlotStorage { rows: area, descriptor_source: None,
        descriptors: area, push: area, readback: area, signal: area, extra: None }), None)
}

#[test]
fn forward_backward_optimizer_use_original_channel_and_keep_gradients_until_last_fence() {
    let mut owner = support::Owner::new();
    let maps = core::array::from_fn::<_, 5, _>(|i| owner.map_in(Tier::Ram, 0x10000 + i as u64 * 4096, 4096));
    {
        let mappings = maps.each_ref();
        let parameters = [Parameter { weight: maps[0].object(), first_moment: maps[1].object(),
            second_moment: maps[2].object(), gradient: maps[3].object() }];
        let signal = UnsafeCell::new(9u32);
        let registers = Registers::new();
        let mut device = GpuDevice::new(unsafe { registers.channel() });
        let slots = slots(&maps[4]);
        let mut spare = crate::engine::step::Storage::default();
        for update in 0..2 {
            let programs = core::array::from_fn(|i| unsafe { InstalledProgram::image(
                MemoryRegion::mapped(&maps[4], i as u64 * 16, 16), &signal, 9) });
            let mut job = Job::begin(parameters, programs, &mut owner.memory).unwrap();
            for phase in 0..3 {
                let step = Step::open_in(10 + update * 3 + phase as u64, &[], spare);
                let mut task = unsafe { job.bind_step(step, slots.reserve().unwrap(), &mut device, &mappings) }.unwrap();
                unsafe { task.poll(&mut [&mut device]) }.unwrap();
                assert!(unsafe { task.retirement() }.is_none());
                assert_eq!(unsafe { *signal.get() }, !9, "the original Channel resets a reused release");
                assert_eq!(device.channel().count(), 1);
                assert_eq!(registers.entry((update as usize * 3 + phase) % 4),
                    (0x14000 + phase as u64 * 16) | (4 << 42) | (1 << 41));
                assert!(slots.reserve().is_none());
                assert_eq!(owner.memory.free(parameters[0].gradient), Err(MemoryError::Busy));
                unsafe { core::ptr::write_volatile(signal.get(), 9); task.poll(&mut [&mut device]) }.unwrap();
                let proof = unsafe { task.retirement() }.unwrap();
                assert_eq!(proof.status(), Status::Complete);
                assert_eq!(job.finish(&mut owner.memory, &proof).unwrap(), (phase == 2).then_some(Status::Complete));
                device.clear_prepared().unwrap();
                spare = task.into_storage();
                assert_eq!(device.channel().count(), 0);
            }
        }
    }
    for mapping in maps { owner.retire(mapping); }
}

#[test]
fn cancellation_drains_the_accepted_program_without_posting_backward_or_optimizer() {
    let mut owner = support::Owner::new();
    let maps = core::array::from_fn::<_, 5, _>(|i| owner.map_in(Tier::Ram, 0x10000 + i as u64 * 4096, 4096));
    {
        let mappings = maps.each_ref();
        let p = Parameter { weight: maps[0].object(), first_moment: maps[1].object(),
            second_moment: maps[2].object(), gradient: maps[3].object() };
        let signal = UnsafeCell::new(0u32);
        let registers = Registers::new();
        let mut device = GpuDevice::new(unsafe { registers.channel() });
        let slots = slots(&maps[4]);
        let programs = core::array::from_fn(|_| unsafe { InstalledProgram::image(
            MemoryRegion::mapped(&maps[4], 0, 16), &signal, 7) });
        let mut job = Job::begin([p], programs, &mut owner.memory).unwrap();
        let mut task = unsafe { job.bind_step(Step::open(40, &[]), slots.reserve().unwrap(), &mut device, &mappings) }.unwrap();
        unsafe { task.poll(&mut [&mut device]) }.unwrap();
        task.cancel();
        unsafe { task.poll(&mut [&mut device]) }.unwrap();
        assert!(unsafe { task.retirement() }.is_none());
        assert_eq!(owner.memory.free(p.gradient), Err(MemoryError::Busy));
        unsafe { core::ptr::write_volatile(signal.get(), 7); task.poll(&mut [&mut device]) }.unwrap();
        let proof = unsafe { task.retirement() }.unwrap();
        assert_eq!(job.finish(&mut owner.memory, &proof).unwrap(), Some(Status::Cancelled));
        device.clear_prepared().unwrap();
        assert_eq!(device.channel().count(), 0);
        assert_eq!(registers.entry(1), 0, "cancellation never posts backward");
    }
    for mapping in maps { owner.retire(mapping); }
}

#[test]
fn failed_admission_releases_only_the_new_attempts_pins() {
    let mut owner = support::Owner::new();
    let maps = core::array::from_fn::<_, 4, _>(|i| owner.map_in(Tier::Ram, 0x10000 + i as u64 * 4096, 4096));
    let missing = owner.memory.allocate(crate::memory::Kind::Gradient, Tier::Ram, 1024, 64).unwrap();
    owner.memory.free(missing).unwrap();
    let p = Parameter { weight: maps[0].object(), first_moment: maps[1].object(),
        second_moment: maps[2].object(), gradient: missing };
    let signal = UnsafeCell::new(0u32);
    let programs = || core::array::from_fn(|_| unsafe { InstalledProgram::image(
        MemoryRegion::mapped(&maps[0], 0, 16), &signal, 1) });
    assert!(matches!(Job::begin([p], programs(), &mut owner.memory), Err(Error::Invalid)));
    let mut job = Job::begin([Parameter { gradient: maps[3].object(), ..p }], programs(), &mut owner.memory).unwrap();
    job.release(&mut owner.memory).unwrap();
    drop(job);
    for mapping in maps { owner.retire(mapping); }
}
