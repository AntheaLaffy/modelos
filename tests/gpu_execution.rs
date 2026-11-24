// SPDX-License-Identifier: MIT
//! Real Step/Channel/ObjectMemory/PTE adapters, CPU-emulated GPU releases only.
use modelos_core::memory::state::transfer::{CopyPlan, Direction, MappedRange};
use modelos_core::{
    engine::{Device, Node, Op, Posted, Status, Step, Ticket},
    gpu::{
        channel::{Aliases, Channel, Pending, Table},
        execution::{Flight, GpuDevice, Key, Submission},
        page_tables::{Hardware, Mapping, PageTables, Quiescent},
    },
    memory::{self, Kind, Location, ObjectMemory, Range, Tier},
    Error,
};
use std::{cell::UnsafeCell, collections::BTreeMap};
#[derive(Default)]
struct Mmu {
    pte: BTreeMap<u64, u64>,
    fenced: bool,
}
impl Hardware for Mmu {
    type Fence = u64;
    fn read(&mut self, p: Location) -> memory::Result<u64> {
        Ok(*self.pte.get(&p.address).unwrap_or(&0))
    }
    fn write(&mut self, p: Location, v: u64) -> memory::Result<()> {
        self.pte.insert(p.address, v);
        Ok(())
    }
    fn flush(&mut self) -> memory::Result<()> {
        Ok(())
    }
    fn invalidate(&mut self, _: Location) -> memory::Result<u64> {
        Ok(1)
    }
    fn completed(&mut self, _: &u64) -> memory::Result<bool> {
        Ok(self.fenced)
    }
}
struct Owner {
    memory: ObjectMemory<64, 64>,
    tables: PageTables<64>,
    hw: Mmu,
    q: Quiescent,
}
impl Owner {
    fn new() -> Self {
        let mut memory = ObjectMemory::new(19);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 0x100000,
                    bytes: 40 << 30,
                },
            )
            .unwrap();
        Self {
            memory,
            tables: PageTables::new_in(
                Location {
                    tier: Tier::Ram,
                    address: 0x1000,
                },
                Range {
                    address: 0x10000,
                    bytes: 1 << 39,
                },
                Tier::Ram,
            )
            .unwrap(),
            hw: Mmu::default(),
            q: unsafe { Quiescent::after_work_fence() },
        }
    }
    fn map(&mut self) -> Mapping {
        self.map_at(0x10000, 4096)
    }
    fn map_at(&mut self, va: u64, bytes: u64) -> Mapping {
        let object = self
            .memory
            .allocate(
                Kind::Program,
                Tier::Ram,
                bytes,
                if bytes >= 2 << 20 { 2 << 20 } else { 4096 },
            )
            .unwrap();
        self.alias(object, va)
    }
    fn alias(&mut self, object: memory::ObjectId, va: u64) -> Mapping {
        self.hw.fenced = false;
        let pending = self
            .tables
            .map(&mut self.memory, &mut self.hw, object, va, &self.q)
            .unwrap();
        let (error, pending) = pending
            .finish(&mut self.tables, &mut self.hw)
            .err()
            .unwrap();
        assert_eq!(error, memory::Error::Busy);
        self.hw.fenced = true;
        pending.finish(&mut self.tables, &mut self.hw).ok().unwrap()
    }
    fn retire(&mut self, mapping: Mapping) {
        let id = mapping.object();
        let pending = self
            .tables
            .unmap(&mut self.memory, &mut self.hw, mapping, &self.q)
            .ok()
            .unwrap();
        pending
            .finish(&mut self.memory, &mut self.tables, &mut self.hw)
            .ok()
            .unwrap();
        self.memory.free(id).unwrap();
    }
}
struct RegistersData {
    fifo: [u64; 4],
    userd: [u32; 36],
    doorbell: [u32; 37],
    pending: [Pending; 3],
}
struct Registers {
    data: UnsafeCell<RegistersData>,
}
impl Registers {
    fn new() -> Self {
        Self {
            data: UnsafeCell::new(RegistersData {
                fifo: [0; 4],
                userd: [0; 36],
                doorbell: [0; 37],
                pending: [Pending::FREE; 3],
            }),
        }
    }
    // CPU hardware-emulation storage is interior mutable. Its retained shared
    // borrow permits volatile observations without aliasing a live &mut owner.
    unsafe fn inherit(&self) -> Channel<'_> {
        let r = &mut *self.data.get();
        Channel::inherit_fenced(
            Aliases {
                fifo: r.fifo.as_mut_ptr(),
                entries: 4,
                userd: r.userd.as_mut_ptr(),
                userd_bytes: 144,
                doorbell: r.doorbell.as_mut_ptr(),
                doorbell_bytes: 148,
                token: 7,
            },
            Table::from_raw_parts(r.pending.as_mut_ptr(), 3),
        )
        .unwrap()
    }
    fn userd(&self, i: usize) -> u32 {
        assert!(i < 36);
        unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of!((*self.data.get()).userd)
                    .cast::<u32>()
                    .add(i),
            )
        }
    }
    fn doorbell(&self, i: usize) -> u32 {
        assert!(i < 37);
        unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of!((*self.data.get()).doorbell)
                    .cast::<u32>()
                    .add(i),
            )
        }
    }
    fn fifo(&self, i: usize) -> u64 {
        assert!(i < 4);
        unsafe {
            core::ptr::read_volatile(
                core::ptr::addr_of!((*self.data.get()).fifo)
                    .cast::<u64>()
                    .add(i),
            )
        }
    }
}
fn key(i: usize) -> Key {
    Key {
        program: 30 + i as u64,
        segment: 2,
        bindings: 99,
    }
}
fn op(i: usize) -> Op<'static> {
    let k = key(i);
    Op::Gpu {
        program: k.program,
        segment: k.segment,
        bindings: k.bindings,
    }
}
unsafe fn release(word: &UnsafeCell<u32>, v: u32) {
    core::ptr::write_volatile(word.get(), v);
}
#[test]
fn exact_step_tickets_fifo_credit_and_wrap_follow_only_program_release() {
    let mut owner = Owner::new();
    let mapping = owner.map();
    let mappings = [&mapping];
    let words: [UnsafeCell<u32>; 4] = std::array::from_fn(|_| UnsafeCell::new(7));
    let submissions: Vec<_> = (0..4)
        .map(|i| {
            unsafe { Submission::new(key(i), 0x10000 + i as u64 * 32, 8, &words[i], 7, &mappings) }
                .unwrap()
        })
        .collect();
    let registers = Registers::new();
    let channel = unsafe { registers.inherit() };
    let mut flights = [Flight::FREE; 3];
    let mut device = GpuDevice::new(channel, &submissions, &mut flights)
        .ok()
        .unwrap();
    let nodes: Vec<_> = (0..4)
        .map(|i| Node {
            device: 0,
            op: op(i),
            after: &[],
        })
        .collect();
    let mut step = Step::<4>::new(81, &nodes, &[]).unwrap();
    assert_eq!(device.depth(), 3);
    assert_eq!(step.post_ready(&mut [&mut device]), Ok(3));
    assert_eq!(device.in_flight(), 3);
    assert_eq!(device.poll(), Ok(None));
    assert_eq!(registers.userd(35), 3);
    assert_eq!(registers.doorbell(36), 7);
    assert_eq!(registers.fifo(0), 0x10000 | (8 << 42) | (1 << 41));
    assert_eq!(
        owner.memory.free(mapping.object()),
        Err(memory::Error::Busy)
    );
    // Returning a Channel with accepted work is refused and preserves it.
    device = device.into_channel().err().unwrap();
    unsafe { release(&words[0], 7) };
    let completion = device.poll().unwrap().unwrap();
    assert_eq!(completion.ticket, Ticket { step: 81, op: 0 });
    step.complete(0, completion).unwrap();
    assert_eq!(step.complete(0, completion), Err(Error::Stale));
    assert_eq!(step.post_ready(&mut [&mut device]), Ok(1));
    assert_eq!(registers.userd(35), 0);
    assert_eq!(device.release_word(), (words[1].get(), 7));
    for (i, word) in words.iter().enumerate().skip(1) {
        unsafe { release(word, 7) };
        let done = device.poll().unwrap().unwrap();
        assert_eq!(
            done.ticket,
            Ticket {
                step: 81,
                op: i as u16
            }
        );
        step.complete(0, done).unwrap();
    }
    assert_eq!(step.status(), Status::Complete);
    assert_eq!(device.poll(), Ok(None));
    let channel = device.into_channel().ok().unwrap();
    assert!(!channel.in_flight());
    assert_eq!(channel.put(), 0);
    drop(channel);
    drop(submissions);
    owner.retire(mapping);
}
#[test]
fn cancellation_keeps_accepted_program_and_refuses_unposted_success() {
    let mut owner = Owner::new();
    let mapping = owner.map();
    let mappings = [&mapping];
    let words = [UnsafeCell::new(0), UnsafeCell::new(0)];
    let submissions: Vec<_> = (0..2)
        .map(|i| {
            unsafe { Submission::new(key(i), 0x10000 + i as u64 * 32, 8, &words[i], 11, &mappings) }
                .unwrap()
        })
        .collect();
    let registers = Registers::new();
    let channel = unsafe { registers.inherit() };
    let mut flights = [Flight::FREE; 3];
    let mut device = GpuDevice::new(channel, &submissions, &mut flights)
        .ok()
        .unwrap();
    let nodes = [
        Node {
            device: 0,
            op: op(0),
            after: &[],
        },
        Node {
            device: 0,
            op: op(1),
            after: &[0],
        },
    ];
    let mut step = Step::<2>::new(8, &nodes, &[]).unwrap();
    assert_eq!(step.post_ready(&mut [&mut device]), Ok(1));
    step.cancel();
    assert_eq!(step.status(), Status::Draining);
    assert_eq!(step.post_ready(&mut [&mut device]), Ok(0));
    assert_eq!(device.poll(), Ok(None));
    assert!(step
        .complete(
            0,
            modelos_core::engine::Completion {
                busy_ns: 0,
                ticket: Ticket { step: 8, op: 1 },
                result: Ok(())
            }
        )
        .is_err());
    unsafe { release(&words[0], 11) };
    step.complete(0, device.poll().unwrap().unwrap()).unwrap();
    assert_eq!(step.status(), Status::Cancelled);
    assert_eq!(registers.userd(35), 1);
    assert!(device.into_channel().is_ok());
    drop(submissions);
    owner.retire(mapping);
}
#[test]
fn admission_preserves_original_channel_and_never_guesses_a_program_mapping() {
    let mut owner = Owner::new();
    let mapping = owner.map();
    let mappings = [&mapping];
    let word = UnsafeCell::new(0);
    assert!(unsafe { Submission::new(key(0), 0x11000, 8, &word, 1, &mappings) }.is_err());
    assert!(unsafe { Submission::new(key(0), 0x10ffc, 2, &word, 1, &mappings) }.is_err());
    assert!(unsafe { Submission::new(key(0), 0x10000, 0, &word, 1, &mappings) }.is_err());
    let a = unsafe { Submission::new(key(0), 0x10000, 8, &word, 1, &mappings) }.unwrap();
    let b = unsafe { Submission::new(key(0), 0x10040, 8, &word, 1, &mappings) }.unwrap();
    let registers = Registers::new();
    let mut flights = [Flight::FREE; 3];
    let channel = unsafe { registers.inherit() };
    let (error, channel) = GpuDevice::new(channel, &[], &mut flights[..2])
        .err()
        .unwrap();
    assert_eq!(error, Error::Invalid);
    let (error, channel) = GpuDevice::new(channel, &[a, b], &mut flights)
        .err()
        .unwrap();
    assert_eq!(error, Error::Invalid);
    let submissions =
        [unsafe { Submission::new(key(0), 0x10000, 8, &word, 1, &mappings) }.unwrap()];
    let mut device = GpuDevice::new(channel, &submissions, &mut flights)
        .ok()
        .unwrap();
    assert_eq!(
        device.post(Ticket { step: 1, op: 0 }, &op(1), &[]),
        Err(Error::Invalid)
    );
    assert_eq!(registers.userd(35), 0);
    assert_eq!(registers.doorbell(36), 0);
    assert_eq!(
        device.post(Ticket { step: 1, op: 0 }, &op(0), &[]),
        Ok(Posted::Accepted)
    );
    assert_eq!(
        device.post(Ticket { step: 1, op: 0 }, &op(0), &[]),
        Err(Error::Stale)
    );
    // Same linked Program/release cannot be concurrently reused by another Op.
    assert_eq!(
        device.post(Ticket { step: 2, op: 0 }, &op(0), &[]),
        Ok(Posted::Busy)
    );
    unsafe { release(&word, 1) };
    assert_eq!(
        device.poll().unwrap().unwrap().ticket,
        Ticket { step: 1, op: 0 }
    );
    assert_eq!(
        device.post(Ticket { step: 2, op: 0 }, &op(0), &[]),
        Ok(Posted::Accepted)
    );
    assert_eq!(device.poll(), Ok(None));
    unsafe { release(&word, 1) };
    device.poll().unwrap().unwrap();
    assert!(device.into_channel().is_ok());
    drop(submissions);
    owner.retire(mapping);
}

use modelos_core::gpu::dma::DmaCopy;
fn region(address: u64, bytes: u64, mirror: u64) -> memory::Region {
    memory::Region {
        address,
        bytes,
        offset: 0,
        mirror,
        role: 7,
        layer: 13,
    }
}
#[test]
fn checkpoint_restore_mirror_is_one_program_and_cancellation_drains_the_same_step() {
    let mut owner = Owner::new();
    let main = owner.map();
    let mirror = owner.map_at(0x20000, 4096);
    let snapshot = owner.map_at(0x30000, 4096);
    let signal = owner.map_at(0x40000, 4096);
    let push = owner.map_at(0x50000, 4096);
    let live = [&main, &mirror];
    let regions = [region(0x10000, 4096, 0x20000)];
    let plan = CopyPlan::new(
        &regions,
        &live,
        MappedRange::new(&snapshot, 0, 4096).unwrap(),
        Direction::Restore,
    )
    .unwrap();
    assert_eq!(
        (
            plan.copy_count(),
            plan.word_count(),
            plan.payload_bytes(),
            plan.transfer_bytes()
        ),
        (2, 28, 4096, 8192)
    );
    let mut copies: [DmaCopy; 2] = std::array::from_fn(|_| DmaCopy {
        source: 0,
        destination: 0,
        bytes: 0,
        release: 0,
        value: 0,
    });
    let mut commands = [0; 28];
    let encoded = plan
        .encode(
            &mut copies,
            &mut commands,
            MappedRange::new(&signal, 0, 4).unwrap(),
            9,
        )
        .unwrap();
    assert_eq!(
        (
            copies[0].source,
            copies[0].destination,
            copies[1].source,
            copies[1].destination
        ),
        (0x30000, 0x10000, 0x30000, 0x20000)
    );
    assert_eq!(commands[10] & 3, 2);
    assert_eq!(commands[21] & 3, 1);
    assert_eq!(&commands[24..26], &[0x40000, 9]);
    let operands = [&main, &mirror, &snapshot, &signal, &push];
    let release_word = UnsafeCell::new(0);
    // Host aliases are emulated here: this does not execute these CE words or
    // copy payload. The actual GPU program end supplies this release in use.
    let submissions = [unsafe {
        Submission::new(
            key(0),
            0x50000,
            encoded.words as u32,
            &release_word,
            9,
            &operands,
        )
    }
    .unwrap()];
    let registers = Registers::new();
    let channel = unsafe { registers.inherit() };
    let mut flights = [Flight::FREE; 3];
    let mut device = GpuDevice::new(channel, &submissions, &mut flights)
        .ok()
        .unwrap();
    let mut step = Step::<1>::new(
        61,
        &[Node {
            device: 0,
            op: op(0),
            after: &[],
        }],
        &[],
    )
    .unwrap();
    assert_eq!(step.post_ready(&mut [&mut device]), Ok(1));
    assert_eq!(registers.userd(35), 1);
    step.cancel();
    assert_eq!(step.status(), Status::Draining);
    assert_eq!(device.poll(), Ok(None));
    for m in &operands {
        assert_eq!(owner.memory.free(m.object()), Err(memory::Error::Busy));
    }
    unsafe { release(&release_word, 9) };
    step.complete(0, device.poll().unwrap().unwrap()).unwrap();
    assert_eq!(step.status(), Status::Cancelled);
    assert!(device.into_channel().is_ok());
    drop(submissions);
    drop(plan);
    owner.retire(main);
    owner.retire(mirror);
    owner.retire(snapshot);
    owner.retire(signal);
    owner.retire(push);
}
#[test]
fn checkpoint_refuses_physical_aliases_and_validates_before_writing_staging() {
    let mut owner = Owner::new();
    let main = owner.map();
    let alias = owner.alias(main.object(), 0x20000);
    let snapshot = owner.map_at(0x30000, 4096);
    let signal = owner.map_at(0x40000, 4096);
    let live = [&main, &alias];
    let regions = [region(0x10000, 4096, 0x20000)];
    assert!(CopyPlan::new(
        &regions,
        &live,
        MappedRange::new(&snapshot, 0, 4096).unwrap(),
        Direction::Restore
    )
    .is_err());
    let regions = [region(0x10000, 4096, 0)];
    assert!(CopyPlan::new(
        &regions,
        &[&main],
        MappedRange::new(&alias, 0, 4096).unwrap(),
        Direction::Save
    )
    .is_err());
    assert!(CopyPlan::new(
        &regions,
        &[&alias],
        MappedRange::new(&snapshot, 0, 4096).unwrap(),
        Direction::Save
    )
    .is_err());
    let live = [&main];
    let plan = CopyPlan::new(
        &regions,
        &live,
        MappedRange::new(&snapshot, 0, 4096).unwrap(),
        Direction::Save,
    )
    .unwrap();
    let mut copies = [DmaCopy {
        source: 99,
        destination: 98,
        bytes: 97,
        release: 96,
        value: 95,
    }];
    let mut commands = [0xcccccccc; 17];
    assert!(plan
        .encode(
            &mut copies,
            &mut commands[..16],
            MappedRange::new(&signal, 0, 4).unwrap(),
            1
        )
        .is_err());
    assert!(plan
        .encode(
            &mut copies,
            &mut commands,
            MappedRange::new(&alias, 0, 4).unwrap(),
            1
        )
        .is_err());
    assert_eq!(
        (copies[0].source, copies[0].destination, copies[0].bytes),
        (99, 98, 97)
    );
    assert_eq!(commands, [0xcccccccc; 17]);
    plan.encode(
        &mut copies,
        &mut commands,
        MappedRange::new(&signal, 0, 4).unwrap(),
        1,
    )
    .unwrap();
    assert_eq!(
        (copies[0].source, copies[0].destination, copies[0].bytes),
        (0x10000, 0x30000, 4096)
    );
}
#[test]
fn checkpoint_plans_above_four_gibibytes_without_truncating_offsets() {
    let mut owner = Owner::new();
    let bytes = (4u64 << 30) + 4096;
    let main = owner.map_at(0x200000, bytes);
    let snapshot = owner.map_at(0x1000000000, bytes);
    let signal = owner.map_at(0x10000, 4096);
    let live = [&main];
    let regions = [region(main.virtual_address(), bytes, 0)];
    let plan = CopyPlan::new(
        &regions,
        &live,
        MappedRange::new(&snapshot, 0, bytes).unwrap(),
        Direction::Save,
    )
    .unwrap();
    assert_eq!((plan.copy_count(), plan.word_count()), (5, 61));
    assert_eq!(plan.payload_bytes(), bytes);
    let mut copies: Vec<_> = (0..5)
        .map(|_| DmaCopy {
            source: 0,
            destination: 0,
            release: 0,
            bytes: 0,
            value: 0,
        })
        .collect();
    let mut commands = [0; 61];
    plan.encode(
        &mut copies,
        &mut commands,
        MappedRange::new(&signal, 0, 4).unwrap(),
        1,
    )
    .unwrap();
    assert_eq!(copies[4].source, main.virtual_address() + (4u64 << 30));
    assert_eq!(
        copies[4].destination,
        snapshot.virtual_address() + (4u64 << 30)
    );
    assert_eq!(copies[4].bytes, 4096);
    assert_eq!(copies.iter().map(|c| c.bytes as u64).sum::<u64>(), bytes);
    // Only Object/PTE metadata and command buffers exist in this CPU test.
    // It does not allocate/copy a host payload or qualify a physical >4GiB DMA.
}

#[test]
fn piecewise_copy_reuses_command_and_signal_only_after_actual_step_drain() {
    let mut owner = Owner::new();
    let mapping = owner.map();
    let mappings = [&mapping];
    let word = UnsafeCell::new(1);
    let registers = Registers::new();
    let channel = unsafe { registers.inherit() };
    let mut flights = [Flight::FREE; 3];
    let mut device = GpuDevice::new(channel, &[], &mut flights).ok().unwrap();
    for piece in 0..3 {
        let submission =
            unsafe { Submission::copy(key(piece), 0x10000, 8, &word, 1, &mappings) }.unwrap();
        device.prepare(submission).unwrap();
        let mut step = Step::<1>::new(
            101 + piece as u64,
            &[Node {
                device: 0,
                op: op(piece),
                after: &[],
            }],
            &[],
        )
        .unwrap();
        assert_eq!(step.post_ready(&mut [&mut device]), Ok(1));
        assert_eq!(device.clear_prepared(), Err(Error::State));
        assert_eq!(
            device.poll(),
            Ok(None),
            "an earlier piece's signal is not this completion"
        );
        unsafe { release(&word, 1) };
        let completed = device.poll().unwrap().unwrap();
        assert_eq!(
            completed.ticket,
            Ticket {
                step: 101 + piece as u64,
                op: 0
            }
        );
        step.complete(0, completed).unwrap();
        assert_eq!(step.status(), Status::Complete);
        assert!(step.is_drained());
        device.clear_prepared().unwrap();
    }
    assert_eq!(registers.userd(35), 3);
    assert!(device.into_channel().is_ok());
    owner.retire(mapping);
}

#[test]
fn separately_backed_copy_keeps_its_own_prepared_program_and_step_fence() {
    for copy_first in [false, true] {
        let mut owner = Owner::new();
        let mapping = owner.map();
        let mappings = [&mapping];
        let words: [UnsafeCell<u32>; 2] = std::array::from_fn(|_| UnsafeCell::new(0));
        let registers = Registers::new();
        let mut flights = [Flight::FREE; 3];
        let mut device = GpuDevice::new(unsafe { registers.inherit() }, &[], &mut flights)
            .ok()
            .unwrap();
        let compute =
            || unsafe { Submission::new(key(0), 0x10000, 8, &words[0], 17, &mappings).unwrap() };
        let copy =
            || unsafe { Submission::copy(key(1), 0x10040, 8, &words[1], 29, &mappings).unwrap() };
        device.prepare(compute()).unwrap();
        let mut step = Step::<2>::open(117, &[]).unwrap();
        step.append(Node {
            device: 0,
            op: op(0),
            after: &[],
        })
        .unwrap();
        assert_eq!(step.post_ready(&mut [&mut device]), Ok(1));
        assert_eq!(device.prepare(compute()), Err(Error::State));
        // The original compute commands remain pinned. Only the independent
        // transfer frame is recorded while they are in flight.
        assert_eq!(device.prepare_copy(compute()), Err(Error::Invalid));
        let collision =
            unsafe { Submission::copy(key(0), 0x10040, 8, &words[1], 29, &mappings).unwrap() };
        assert_eq!(device.prepare_copy(collision), Err(Error::Invalid));
        device.prepare_copy(copy()).unwrap();
        assert_eq!(device.prepared().unwrap().key(), key(0));
        assert_eq!(device.copy_prepared().unwrap().key(), key(1));
        step.append(Node {
            device: 0,
            op: op(1),
            after: &[],
        })
        .unwrap();
        step.seal().unwrap();
        assert_eq!(step.post_ready(&mut [&mut device]), Ok(1));
        assert_eq!(device.in_flight(), 2);
        assert_eq!(device.prepare_copy(copy()), Err(Error::State));
        assert_eq!(device.clear_copy(), Err(Error::State));
        step.cancel();
        assert!(!step.is_drained());
        // These are CPU-emulated release receipts, not execution or overlap
        // qualification. Each prepared slot must retire its exact Step ticket.
        let first = usize::from(copy_first);
        unsafe { release(&words[first], if copy_first { 29 } else { 17 }) };
        let completed = device.poll().unwrap().unwrap();
        assert_eq!(
            completed.ticket,
            Ticket {
                step: 117,
                op: first as u16
            }
        );
        step.complete(0, completed).unwrap();
        assert!(!step.is_drained());
        assert_eq!(device.clear_prepared(), Err(Error::State));
        if copy_first {
            device.clear_copy().unwrap();
            assert!(device.copy_prepared().is_none());
            assert_eq!(device.prepared().unwrap().key(), key(0));
        } else {
            assert_eq!(device.clear_copy(), Err(Error::State));
        }
        let second = 1 - first;
        unsafe { release(&words[second], if copy_first { 17 } else { 29 }) };
        let completed = device.poll().unwrap().unwrap();
        assert_eq!(
            completed.ticket,
            Ticket {
                step: 117,
                op: second as u16
            }
        );
        step.complete(0, completed).unwrap();
        assert_eq!(step.status(), Status::Cancelled);
        assert!(step.is_drained());
        device.clear_copy().unwrap();
        device.clear_prepared().unwrap();
        assert!(device.into_channel().is_ok());
        owner.retire(mapping);
    }
}

#[test]
fn device_duration_is_observed_only_after_original_fence_and_never_gates_completion() {
    use modelos_core::gpu::program::Timing;
    #[repr(align(16))]
    struct Reports([UnsafeCell<u64>; 4]);
    let reports = Reports(std::array::from_fn(|_| UnsafeCell::new(0)));
    let mut owner = Owner::new();
    let mapping = owner.map();
    let mappings = [&mapping];
    let timing =
        unsafe { Timing::after_mapping(MappedRange::new(&mapping, 256, 32).unwrap(), &reports.0) }
            .unwrap();
    let signal = UnsafeCell::new(0);
    let submissions: Vec<_> = (0..2)
        .map(|i| {
            unsafe {
                Submission::copy(key(i), 0x10000, 8, &signal, 1, &mappings)
                    .unwrap()
                    .with_timing(timing)
            }
            .unwrap()
        })
        .collect();
    let registers = Registers::new();
    let channel = unsafe { registers.inherit() };
    let mut flights = [Flight::FREE; 3];
    let mut device = GpuDevice::new(channel, &submissions, &mut flights)
        .ok()
        .unwrap();
    assert_eq!(
        device.post(Ticket { step: 201, op: 0 }, &op(0), &[]),
        Ok(Posted::Accepted)
    );
    unsafe {
        core::ptr::write_volatile(reports.0[1].get(), 100);
        core::ptr::write_volatile(reports.0[3].get(), 350);
    }
    assert_eq!(
        device.poll(),
        Ok(None),
        "valid time reports are not an Op fence"
    );
    assert_eq!(device.last_duration(), None);
    unsafe { release(&signal, 1) };
    let first = device.poll().unwrap().unwrap();
    assert_eq!(
        (first.ticket, first.busy_ns, first.result),
        (Ticket { step: 201, op: 0 }, 250, Ok(()))
    );
    assert_eq!(device.last_duration().unwrap().start_ns, 100);
    assert_eq!(
        device.post(Ticket { step: 202, op: 0 }, &op(1), &[]),
        Ok(Posted::Accepted)
    );
    unsafe {
        core::ptr::write_volatile(reports.0[1].get(), 700);
        core::ptr::write_volatile(reports.0[3].get(), 600);
        release(&signal, 1)
    };
    let second = device.poll().unwrap().unwrap();
    assert_eq!(
        (second.ticket, second.busy_ns, second.result),
        (Ticket { step: 202, op: 0 }, 0, Ok(()))
    );
    assert_eq!(
        device.last_duration(),
        None,
        "missing/regressing time is an observation, not a failure"
    );
    assert!(device.into_channel().is_ok());
    drop(submissions);
    owner.retire(mapping);
}
