// SPDX-License-Identifier: MIT
//! Prompt continuation control on real CPU queues and retained mappings.
extern crate std;
#[path = "../../../../tests/support/gpu_program.rs"]
mod test_owner;
use super::*;
use crate::flash;
use test_owner::Owner;
#[path = "../../../../tests/support/flash_registry.rs"]
mod flash_registry;
use modelos_core::gpu::{
    bootstrap::{Context, Contexts, Doorbell, PendingStorage, Ram, Role},
    channel::Pending,
    copy,
};
mod boot_paths {
    extern crate std;
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../tests/support/paths.rs"
    ));
}
use modelos_core::{
    engine::{CpuKernels, CpuQueue},
    memory::{Kind, Range, Tier},
    model::graph::{Graph, Places},
    step::{Device, Rows, Status, Step},
};
use std::alloc::{alloc_zeroed, dealloc, Layout};

struct CopyRegisters {
    context: Context,
    memory: modelos_core::memory::ObjectMemory<64, 128>,
    leases: std::vec::Vec<modelos_core::memory::Lease>,
    ram: std::vec::Vec<std::vec::Vec<core::cell::UnsafeCell<u64>>>,
    bell: std::vec::Vec<u32>,
    pending: std::vec::Vec<Pending>,
}
impl CopyRegisters {
    fn new(context: Context) -> Self {
        let ranges: std::vec::Vec<_> = (0..16)
            .filter(|&i| i != 1)
            .map(|i| Range {
                address: context.page(i).unwrap(),
                bytes: if i == 0 { 8192 } else { 4096 },
            })
            .chain([Range {
                address: context.error_page(),
                bytes: 4096,
            }])
            .collect();
        let after = ranges.iter().map(|r| r.address + r.bytes).max().unwrap();
        let mut memory = modelos_core::memory::ObjectMemory::new(u64::from(context.channel()));
        let pending_bytes = ((context.fifo_entries() - 1) * core::mem::size_of::<Pending>()) as u64;
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: after + 65536,
                    bytes: pending_bytes,
                },
            )
            .unwrap();
        let pending_object = memory
            .allocate(Kind::Program, Tier::Ram, pending_bytes, 64)
            .unwrap();
        let mut leases = std::vec::Vec::new();
        let mut ram = std::vec::Vec::new();
        for range in ranges {
            memory.add_range(Tier::Ram, range).unwrap();
            let object = memory.import(Kind::Program, Tier::Ram, range).unwrap();
            leases.push(memory.pin(object).unwrap());
            ram.push(
                (0..range.bytes / 8)
                    .map(|_| core::cell::UnsafeCell::new(0))
                    .collect(),
            );
        }
        leases.push(memory.pin(pending_object).unwrap());
        Self {
            context,
            memory,
            leases,
            ram,
            bell: std::vec![0; 16384],
            pending: std::vec![Pending::FREE; context.fifo_entries()-1],
        }
    }
    unsafe fn inherit(&mut self) -> Channel<'_> {
        let ram: std::vec::Vec<_> = self
            .ram
            .iter()
            .zip(&self.leases)
            .map(|(cells, lease)| {
                let bytes = core::slice::from_raw_parts(
                    cells.as_ptr().cast::<core::cell::UnsafeCell<u8>>(),
                    cells.len() * 8,
                );
                Ram::after_mapping(&self.memory, lease, bytes).unwrap()
            })
            .collect();
        let bell =
            Doorbell::after_mapping(self.context.doorbell().address, &mut self.bell).unwrap();
        let pending = PendingStorage::after_mapping(
            &self.memory,
            self.leases.last().unwrap(),
            &mut self.pending,
        )
        .unwrap();
        self.context.inherit(&ram, bell, pending).ok().unwrap()
    }
}

// Same pool adapter as the owner. These aliases emulate only the inherited
// copy channels' hardware release stores; no GPU payload is computed.
struct CopyPort<'a> {
    pool: &'a copy::Pool<'a>,
    loan: Option<copy::Loan<'a>>,
    pending: [*mut Pending; 2],
}
impl<'a> CopyPort<'a> {
    fn device<'b, 'op>(&'b mut self, gpu: &'b mut GpuDevice<'op, 'a>) -> copy::Device<'b, 'op, 'a> {
        unsafe { copy::Device::new(gpu, Some(self.pool), &mut self.loan) }
    }
    fn complete<const N: usize>(&mut self, slot: &mut FlashSlot<'a>, step: &mut Step<'_, N>) {
        if let Some(loan) = self.loan.as_ref() {
            let pending = self.pending[(loan.id() - 2) as usize];
            let active = (0..7)
                .map(|i| unsafe { pending.add(i).read_volatile() })
                .find(|p| p.ticket != 0)
                .expect("the original copy channel holds an accepted ticket");
            unsafe { active.release.write_volatile(active.value) };
        } else {
            let (word, value) = slot.device.as_ref().unwrap().release_word();
            unsafe { word.write_volatile(value) };
        }
        let done = self
            .device(slot.device.as_mut().unwrap())
            .poll()
            .unwrap()
            .unwrap();
        step.complete(0, done).unwrap();
        assert!(
            self.loan.is_none(),
            "the collected copy returns its own lease"
        );
    }
}
struct Source<'a>(&'a crate::flash::walk::Filler);
std::thread_local! {
    static JOIN_WRITES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
fn published_probe_join(
    keys: &[i32],
    resident: &[bool],
    probe: &[bool],
    pcie: u32,
    room: usize,
    out: &mut [u32],
) -> Result<modelos_core::model::join::Strategy> {
    assert_eq!(resident.len(), probe.len());
    assert_eq!(out.len(), resident.len());
    for &key in keys {
        assert!(
            resident[key as usize],
            "the fixture explicitly owns these cache hits"
        );
    }
    let strategy =
        modelos_core::engine::policy::join_split(keys, resident, probe, pcie, room, out)?;
    JOIN_WRITES.with(|n| n.set(n.get() + 1));
    Ok(strategy)
}
fn published_resident_join(
    _: &[i32],
    resident: &[bool],
    _: &[bool],
    _: u32,
    _: usize,
    out: &mut [u32],
) -> Result<modelos_core::model::join::Strategy> {
    use modelos_core::model::join::{Strategy, Target};
    // Policy supplies the eligibility dictionary. Membership is left to the
    // original GPU count/order/place recipe; the writer never scans keys.
    for (target, &present) in out.iter_mut().zip(resident) {
        *target = if present {
            Target::Resident
        } else {
            Target::Cpu
        } as u32;
    }
    JOIN_WRITES.with(|n| n.set(n.get() + 1));
    Ok(Strategy::Resident)
}
fn published_scan_join(
    _: &[i32],
    _: &[bool],
    _: &[bool],
    _: u32,
    _: usize,
    out: &mut [u32],
) -> Result<modelos_core::model::join::Strategy> {
    out.fill(modelos_core::model::join::Target::Probe as u32);
    JOIN_WRITES.with(|n| n.set(n.get() + 1));
    Ok(modelos_core::model::join::Strategy::Scan)
}
fn forbidden_late_join(
    _: &[i32],
    _: &[bool],
    _: &[bool],
    _: u32,
    _: usize,
    _: &mut [u32],
) -> Result<modelos_core::model::join::Strategy> {
    panic!("prepared policy must not call a writer inside its Step")
}
impl CpuKernels for Source<'_> {
    fn run(&mut self, kernel: u64, args: u64, rows: Rows) -> core::task::Poll<Result<()>> {
        if kernel == crate::flash::walk::PROMPT_ROUTE {
            return core::task::Poll::Ready(unsafe { Composition::run_prompt_route(args, rows) });
        }
        assert_eq!(kernel, crate::flash::walk::PROMPT_SOURCE);
        // Same mailbox executed by Walk::run; no PLE payload, Expert
        // arithmetic or GPU result is supplied by this control fixture.
        unsafe { self.0.test_run_prompt_source(args) }
    }
}

// Drive the same service boundary as the owner, with real collected source
// tickets. Only FIFO consumption and release stores are emulated here.
fn append_prompt_copy<'a, const N: usize>(
    slot: &mut FlashSlot<'a>,
    step: &mut Step<'_, N>,
    cpu: &mut dyn Device,
    copy: &mut CopyPort<'a>,
) -> usize {
    let mut nodes = [Node {
        device: 0,
        op: Op::Gpu {
            program: 0,
            segment: 0,
            bindings: 0,
        },
        after: &[],
    }];
    let primary = slot.device.as_ref().unwrap().prepared().map(|s| s.key());
    let ring = slot.native.as_ref().unwrap().ring;
    let n = Runtime::service(slot, step, &mut nodes).unwrap();
    assert_eq!(
        slot.device.as_ref().unwrap().prepared().map(|s| s.key()),
        primary
    );
    if n == 0 {
        return 0;
    }
    assert_eq!(n, 1);
    let round = slot.native.as_ref().unwrap();
    assert!(round.transfer.is_some());
    assert!(round.source.is_none());
    assert!(
        round.fill.is_some(),
        "the copy still owns its actual RAM source"
    );
    assert_eq!(
        round.ring, ring,
        "recording does not publish a new interval"
    );
    assert!(round.staged.is_none());
    let composition = slot.composition.unwrap();
    let first = composition.stream_ring(0).unwrap();
    let second = composition.stream_ring(1).unwrap();
    assert_eq!(first.bytes(), second.bytes());
    assert!(first.address() + first.bytes() <= second.address());
    if matches!(
        round.phase,
        super::Phase::GroupGpu | super::Phase::ScanCompute
    ) {
        assert_ne!(
            round.transfer.unwrap().ring,
            ring,
            "compute keeps its own interval"
        );
    }
    assert!(!slot
        .device
        .as_ref()
        .unwrap()
        .copy_prepared()
        .unwrap()
        .requires_compute());
    step.append(nodes[0]).unwrap();
    let put = slot.device.as_ref().unwrap().channel().put();
    assert_eq!(
        step.post_ready(&mut [&mut copy.device(slot.device.as_mut().unwrap()), cpu]),
        Ok(1)
    );
    if copy.pool.table().independent {
        assert_eq!(
            copy.loan.as_ref().unwrap().id() as usize,
            copy.pool.table().preferred.unwrap()
        );
        assert_eq!(
            slot.device.as_ref().unwrap().channel().put(),
            put,
            "the native copy uses COPY4/5 beside the retained compute FIFO"
        );
    } else {
        assert!(copy.loan.is_none());
        assert_ne!(
            slot.device.as_ref().unwrap().channel().put(),
            put,
            "the ablation posts this native copy on the compute FIFO"
        );
    }
    n
}

fn collect_prompt_copy<'a, const N: usize>(
    slot: &mut FlashSlot<'a>,
    step: &mut Step<'_, N>,
    copy: &mut CopyPort<'a>,
) {
    if slot.native.as_ref().unwrap().transfer.is_none()
        || slot.device.as_ref().unwrap().in_flight() == 0
    {
        return;
    }
    let ring = slot.native.as_ref().unwrap().ring;
    assert_eq!(slot.device.as_ref().unwrap().in_flight(), 1);
    copy.complete(slot, step);
    let round = slot.native.as_ref().unwrap();
    assert_eq!(round.ring, ring);
    assert!(
        round.staged.is_none(),
        "only continuation publishes the fenced interval"
    );
    assert!(round.fill.is_some());
}
#[test]
fn composed_operands_retain_all_activation_publishers_when_ram_maps_arrive_late() {
    composed_operands(modelos_core::model::activation::RESOURCE_MAPS);
}
/// A KV in its most extents: Resources lists its format roles, then each
/// extent after the first (`RESOURCE_MAPPINGS`), beside every other
/// publisher and the whole RAM pool.
#[test]
fn composed_operands_hold_a_kv_in_every_extent() {
    composed_operands(modelos_core::model::activation::RESOURCE_MAPPINGS);
}
/// The charged operand snapshot with `resources` Mappings from Resources.
fn composed_operands(resources: usize) {
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(move || {
            use modelos_core::model::activation::{ACCEPTANCE_MAPS, CODE_STAGING_MAPS};
            let data =
                super::super::tests::physical_parts_from("/local-nvme/model-disks/flash-parts.raw")
                    .unwrap();
            let model = Model::parse(&data).unwrap();
            let mut raw = std::vec![0; crate::flash::arch::GRAPH_BYTES];
            let n = crate::flash::arch::prompt_pass(&model, &mut raw).unwrap();
            let graph = Graph::parse(&raw[..n]).unwrap();
            let layout = CompositionLayout::new(&model, &graph, 170, 512).unwrap();
            let allocation =
                Layout::from_size_align(layout.frame.size().next_multiple_of(4096), 2 << 20)
                    .unwrap();
            let cpu = unsafe { alloc_zeroed(allocation) };
            assert!(!cpu.is_null());
            let mut owner = Owner::new();
            let physical = Range {
                address: cpu as u64,
                bytes: allocation.size() as u64,
            };
            owner.memory.add_range(Tier::Ram, physical).unwrap();
            let object = owner
                .memory
                .import(Kind::Program, Tier::Ram, physical)
                .unwrap();
            let host = owner.map_object(object, 0xa400000000);
            let arena = owner.map(0xa800000000, layout.arena_bytes);
            let mut frame = unsafe {
                CompositionFrame::initialize(
                    layout,
                    core::slice::from_raw_parts_mut(cpu, layout.frame.size()),
                )
            }
            .unwrap();
            unsafe {
                frame.bind_mapping(MappedRange::new(&host, 0, layout.frame.size() as u64).unwrap())
            }
            .unwrap();
            let composition = frame
                .finish(
                    graph,
                    MappedRange::new(&arena, 0, layout.arena_bytes).unwrap(),
                )
                .unwrap();
            // The original publishers keep distinct mappings alive; Code may
            // additionally repeat references to a shared module. No GPU payload
            // or completion is emulated by this metadata/lease fixture.
            let bindings: std::vec::Vec<_> = (0..model.prompt().kernels())
                .filter_map(|i| model.kernel_binding(i).unwrap())
                .collect();
            let mut modules: std::collections::BTreeSet<_> =
                bindings.iter().map(|b| b.bank).collect();
            let (printf, asm) = model.prompt().symbol_modules();
            modules.extend([printf, asm]);
            let module_index: std::collections::BTreeMap<_, _> = modules
                .iter()
                .enumerate()
                .map(|(i, &bank)| (bank, i))
                .collect();
            let base_count = model.image().program_aliases() as usize
                + model.image().tensors.maps() as usize
                + model.image().controls().maps() as usize
                + modules.len()
                + CODE_STAGING_MAPS
                + resources
                + ACCEPTANCE_MAPS
                + modelos_core::model::MAX_CACHE_CHUNKS;
            let ram_count = modelos_core::memory::tier::POOL_CHUNKS;
            let maps: std::vec::Vec<_> = (0..base_count + ram_count)
                .map(|i| owner.map(0xb000000000 + i as u64 * 4096, 4096))
                .collect();
            let base: std::vec::Vec<_> = maps[..base_count].iter().collect();
            let pool: std::vec::Vec<_> = maps[base_count..].iter().collect();
            let mut published = base.clone();
            published.extend(
                bindings
                    .iter()
                    .map(|binding| base[module_index[&binding.bank]]),
            );
            std::eprintln!(
                "native mapping publishers: modules={} base={} pool_limit={} charged_slots={}",
                modules.len(),
                base_count,
                ram_count,
                layout.host(HostBuffer::OperandMappings).bytes as usize
                    / core::mem::size_of::<&Mapping>()
            );
            for count in [0, 51, ram_count] {
                let snapshot = unsafe { composition.retain_mappings(&published, &pool[..count]) }
                    .unwrap_or_else(|e| panic!("snapshot after {count} RAM aliases: {e:?}"));
                assert_eq!(snapshot.len(), base_count + count);
                for (actual, expected) in
                    snapshot.iter().zip(base.iter().chain(pool[..count].iter()))
                {
                    assert!(core::ptr::eq(*actual, *expected));
                }
                let duplicate = [base[0], pool[0]];
                if count != 0 {
                    let again =
                        unsafe { composition.retain_mappings(snapshot, &duplicate) }.unwrap();
                    assert_eq!(again.len(), base_count + count);
                }
            }
            // The charged snapshot holds them all and refuses a Mapping more.
            let slots = layout.host(HostBuffer::OperandMappings).bytes as usize
                / core::mem::size_of::<&Mapping>();
            assert!(slots >= base_count + ram_count);
            let extra: std::vec::Vec<_> = (base_count + ram_count..=slots)
                .map(|i| owner.map(0xb000000000 + i as u64 * 4096, 4096))
                .collect();
            let mut over = published.clone();
            over.extend(extra.iter());
            assert!(matches!(
                unsafe { composition.retain_mappings(&over, &pool) },
                Err(modelos_core::Error::Capacity)
            ));
            drop(over);
            drop(composition);
            for map in maps.into_iter().chain(extra) {
                owner.retire(map);
            }
            owner.retire(arena);
            owner.retire(host);
            unsafe {
                dealloc(cpu, allocation);
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn copy_commands_keep_their_bank_until_the_original_device_ticket_drains() {
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(|| {
            use core::cell::UnsafeCell;
            use modelos_core::{
                gpu::{
                    channel::{Aliases, Channel, Pending},
                    execution::{Flight, GpuDevice, Key, Submission},
                },
                resources::table::Table,
            };
            let data =
                super::super::tests::physical_parts_from("/local-nvme/model-disks/flash-parts.raw")
                    .unwrap();
            let model = Model::parse(&data).unwrap();
            let mut raw = std::vec![0; crate::flash::arch::GRAPH_BYTES];
            let n = crate::flash::arch::prompt_pass(&model, &mut raw).unwrap();
            let graph = Graph::parse(&raw[..n]).unwrap();
            let layout = CompositionLayout::new(&model, &graph, 170, 512).unwrap();
            let allocation =
                Layout::from_size_align(layout.frame.size().next_multiple_of(4096), 2 << 20)
                    .unwrap();
            let cpu = unsafe { alloc_zeroed(allocation) };
            assert!(!cpu.is_null());
            let mut owner = Owner::new();
            let physical = Range {
                address: cpu as u64,
                bytes: allocation.size() as u64,
            };
            owner.memory.add_range(Tier::Ram, physical).unwrap();
            let object = owner
                .memory
                .import(Kind::Program, Tier::Ram, physical)
                .unwrap();
            let host = owner.map_object(object, 0xa400000000);
            let arena = owner.map(0xa800000000, layout.arena_bytes);
            let a = owner.map_in(Tier::Ram, 0xb000000000, 4096);
            let b = owner.map_in(Tier::Ram, 0xb000200000, 4096);
            let retained = [&host, &arena, &a, &b];
            let mut frame = unsafe {
                CompositionFrame::initialize(
                    layout,
                    core::slice::from_raw_parts_mut(cpu, layout.frame.size()),
                )
            }
            .unwrap();
            unsafe {
                frame.bind_mapping(MappedRange::new(&host, 0, layout.frame.size() as u64).unwrap())
            }
            .unwrap();
            let composition = frame
                .finish(
                    graph,
                    MappedRange::new(&arena, 0, layout.arena_bytes).unwrap(),
                )
                .unwrap();
            let sources = [
                MappedRange::new(&a, 0, 4096).unwrap(),
                MappedRange::new(&b, 0, 4096).unwrap(),
            ];
            let ring = composition.device(DeviceBuffer::StreamRing).unwrap();
            let destination = view(ring, 0, 8192).unwrap();
            // Actual channel/Step ownership; FIFO consumption and release stores
            // are emulated. No GPU packet or numerical payload is executed here.
            let mut fifo = [0u64; 4];
            let mut userd = [0u32; 36];
            let mut bell = [0u32; 37];
            let mut pending = [Pending::FREE; 3];
            let channel = unsafe {
                Channel::inherit_fenced(
                    Aliases {
                        fifo: fifo.as_mut_ptr(),
                        entries: 4,
                        userd: userd.as_mut_ptr(),
                        userd_bytes: 144,
                        doorbell: bell.as_mut_ptr(),
                        doorbell_bytes: 148,
                        token: 7,
                    },
                    Table::from_raw_parts(pending.as_mut_ptr(), pending.len()),
                )
            }
            .unwrap();
            let mut flights = [Flight::FREE; 3];
            let mut device = GpuDevice::new(channel, &[], &mut flights).ok().unwrap();
            let key = |segment| Key {
                program: 92,
                segment,
                bindings: 7,
            };
            let primary = composition.host(HostBuffer::MtpBatch).unwrap();
            let primary_cpu = unsafe {
                core::slice::from_raw_parts_mut(
                    composition.host_pointer(HostBuffer::MtpBatch).cast::<u32>(),
                    8,
                )
            };
            primary_cpu.fill(0x17551755);
            let saved_primary = primary_cpu.to_vec();
            let main_signal = UnsafeCell::new(0);
            device
                .prepare(
                    unsafe {
                        Submission::new(key(1), primary.address(), 8, &main_signal, 17, &retained)
                    }
                    .unwrap(),
                )
                .unwrap();
            let mut step = Step::<2>::open(92, &[]).unwrap();
            step.append(Node {
                device: 0,
                op: Op::Gpu {
                    program: 92,
                    segment: 1,
                    bindings: 7,
                },
                after: &[],
            })
            .unwrap();
            assert_eq!(step.post_ready(&mut [&mut device]), Ok(1));
            let copy_op = unsafe {
                composition.prepare_copy(&mut device, &sources, destination, &retained, key(2), 29)
            }
            .unwrap();
            assert!(device.prepared().unwrap().requires_compute());
            assert!(!device.copy_prepared().unwrap().requires_compute());
            assert_eq!(
                primary_cpu,
                &saved_primary[..],
                "copy recording leaves the primary command bank alone"
            );
            let bank = layout.host(HostBuffer::CopyCommands);
            let snapshot = || unsafe {
                core::slice::from_raw_parts(
                    composition.host_pointer(HostBuffer::CopyCommands),
                    bank.bytes as usize,
                )
                .to_vec()
            };
            let recorded = snapshot();
            assert_eq!(
                unsafe {
                    composition.prepare_copy(
                        &mut device,
                        &sources,
                        destination,
                        &retained,
                        key(3),
                        47,
                    )
                }
                .err(),
                Some(Error::State)
            );
            assert_eq!(
                snapshot(),
                recorded,
                "an unposted retained bank is not overwritten"
            );
            step.append(Node {
                device: 0,
                op: copy_op,
                after: &[],
            })
            .unwrap();
            step.seal().unwrap();
            assert_eq!(step.post_ready(&mut [&mut device]), Ok(1));
            assert_eq!(device.in_flight(), 2);
            let posted = snapshot();
            assert_eq!(
                unsafe {
                    composition.prepare_copy(
                        &mut device,
                        &sources,
                        destination,
                        &retained,
                        key(3),
                        47,
                    )
                }
                .err(),
                Some(Error::State)
            );
            assert_eq!(
                snapshot(),
                posted,
                "refusal precedes command or signal writes"
            );
            step.cancel();
            assert_eq!(step.status(), Status::Draining);
            for op in [0, 1] {
                let (word, value) = device.release_word();
                unsafe { core::ptr::write_volatile(word, value) };
                let done = device.poll().unwrap().unwrap();
                assert_eq!(done.ticket.op, op);
                step.complete(0, done).unwrap();
                if op == 0 {
                    assert!(!step.is_drained());
                    assert_eq!(device.clear_copy(), Err(Error::State));
                }
            }
            assert_eq!(step.status(), Status::Cancelled);
            device.clear_copy().unwrap();
            device.clear_prepared().unwrap();
            unsafe {
                composition.prepare_copy(&mut device, &sources, destination, &retained, key(3), 47)
            }
            .unwrap();
            device.clear_copy().unwrap();
            drop(device);
            drop(composition);
            owner.retire(a);
            owner.retire(b);
            owner.retire(arena);
            owner.retire(host);
            unsafe { dealloc(cpu, allocation) };
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn prompt_inputs_retire_on_the_same_step_without_publishing_an_unfinished_prefix() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = super::super::tests::physical_parts().expect("Workspace Flash parts");
            let model = Model::parse(&data).unwrap();
            let mut graph_bytes = std::vec![0; crate::flash::arch::GRAPH_BYTES];
            let n = crate::flash::arch::prompt_pass(&model, &mut graph_bytes).unwrap();
            let graph = Graph::parse(&graph_bytes[..n]).unwrap();
            let layout = CompositionLayout::new(&model, &graph, 170, 512).unwrap();
            let allocation =
                Layout::from_size_align(layout.frame.size().next_multiple_of(4096), 2 << 20)
                    .unwrap();
            let cpu = unsafe { alloc_zeroed(allocation) };
            assert!(!cpu.is_null());
            let mut owner = test_owner::Owner::new();
            let physical = Range {
                address: cpu as u64,
                bytes: allocation.size() as u64,
            };
            owner.memory.add_range(Tier::Ram, physical).unwrap();
            let object = owner
                .memory
                .import(Kind::Program, Tier::Ram, physical)
                .unwrap();
            let host = owner.map_object(object, 0xa400000000);
            let arena = owner.map(0xa800000000, layout.arena_bytes);
            let mut frame = unsafe {
                CompositionFrame::initialize(
                    layout,
                    core::slice::from_raw_parts_mut(cpu, layout.frame.size()),
                )
            }
            .unwrap();
            let raw_state = model
                .image()
                .part(modelos_core::image::Part::State)
                .unwrap()
                .unwrap();
            let state_rows = crate::flash::state::access_region_count(raw_state).unwrap();
            assert_eq!(
                frame.state_counts().len(),
                state_rows * model.live().slots.count as usize
            );
            assert_eq!(frame.state_counts().observations().count(), 0);
            unsafe {
                frame.bind_mapping(MappedRange::new(&host, 0, layout.frame.size() as u64).unwrap())
            }
            .unwrap();
            let composition = frame
                .finish(
                    graph,
                    MappedRange::new(&arena, 0, layout.arena_bytes).unwrap(),
                )
                .unwrap();
            let schema = model.slot_schema(0).unwrap();
            let maps: std::vec::Vec<_> = if schema.ranges() == 0 {
                let mut state = std::vec::Vec::new();
                model
                    .visit_state_ranges(0, |r| {
                        state.push(r);
                        Ok(())
                    })
                    .unwrap();
                let tensors = &model.image().tensors;
                (0..tensors.maps())
                    .filter_map(|i| {
                        let alias = tensors.alias(i).unwrap();
                        let bank = tensors.bank(alias.bank).unwrap();
                        state
                            .iter()
                            .any(|r| alias.va <= r.selected && r.selected < alias.va + bank.bytes)
                            .then(|| owner.map(alias.va, bank.bytes))
                    })
                    .collect()
            } else {
                (0..schema.ranges())
                    .map(|i| {
                        let r = schema.range(i).unwrap();
                        owner.map(r.selected, r.bytes)
                    })
                    .collect()
            };
            let retained: std::vec::Vec<_> = maps.iter().collect();
            let bank =
                unsafe { modelos_core::image::BankBinding::after_activation(schema, &retained) }
                    .unwrap();
            let batch = [Work {
                handle: modelos_core::Handle {
                    slot: 0,
                    generation: 1,
                },
                request: 17,
                position: 1,
                token: 8,
                count: 2,
            }];
            let filler = crate::flash::walk::Filler::new();
            // Emulated pool assignment: only mapping publication is tested;
            // neither pool's payload is consumed or claimed initialized.
            let pool_a = owner.map_in(Tier::Ram, 0xf700000000, 8192);
            let pool_b = owner.map_in(Tier::Ram, 0xf710000000, 8192);
            let first = [&pool_a];
            let next = [&pool_b];
            let published = core::cell::Cell::new(&first[..]);
            for mode in 0..3 {
                published.set(&first);
                let requested = filler.state().requested;
                let mut slot = FlashSlot::device_less(73, &model);
                slot.filler = Some(&filler);
                unsafe { slot.bind_pool_mappings(&published) };
                slot.bind_composition(&composition);
                let mut banks = [None; MAX_REQUESTS];
                banks[0] = Some(&bank);
                slot.bind_state_banks(banks);
                // The actual Runtime port links each physical view to its
                // own charged row. Interleaving A,B,A must retain both A
                // samples instead of using only Instance's last-row input.
                let (gdn, _) = crate::flash::state::gdn_layer(raw_state, 0).unwrap();
                let qsa = crate::flash::state::qsa_layer(raw_state, 0).unwrap();
                let addresses = [
                    gdn.next_multiple_of(65536),
                    qsa.pool.key.next_multiple_of(65536),
                    gdn.next_multiple_of(65536),
                ];
                let binding = modelos_core::gpu::fault::Binding {
                    version: 1,
                    channel: 9,
                    instance: 0x20000,
                    bytes: 4096,
                    aperture: 2,
                    roots: 1,
                    owned: 1,
                    reserved: 0,
                };
                let mut latest = None;
                for (address, count) in addresses.into_iter().zip([11, 7, 5]) {
                    let view = slot.access_view(address, 65536).unwrap().unwrap();
                    assert!(view.counter.is_some());
                    let event = modelos_core::gpu::access::Event {
                        address,
                        instance: binding.instance,
                        instance_aperture: 2,
                        aperture: 0,
                        physical: false,
                        count,
                        subregions: 5,
                        bank: 1,
                        tag: 3,
                        engine: 0,
                        peer: 0,
                    };
                    unsafe {
                        modelos_core::memory::access::observe_state(
                            &owner.memory,
                            &mut latest,
                            &view,
                            event,
                            &binding,
                            65536,
                            100 + mode,
                        )
                    }
                    .unwrap()
                    .unwrap();
                }
                let counts = slot.state_counts().unwrap();
                assert_eq!(counts.observations().count(), 2);
                let a = counts
                    .observations()
                    .find(|r| r.role == 0 && r.layer == 0)
                    .unwrap();
                let b = counts
                    .observations()
                    .find(|r| r.role == 5 && r.layer == 0)
                    .unwrap();
                assert_eq!(
                    (
                        a.counts.notifications,
                        a.counts.accesses,
                        b.counts.notifications,
                        b.counts.accesses
                    ),
                    (2, 16, 1, 7)
                );
                assert_eq!(
                    (a.bank, b.bank, a.epoch, b.epoch),
                    (0, 0, 100 + mode, 100 + mode)
                );
                assert_eq!(latest, Some(a));
                slot.reserve(batch[0], &[7, 8, 9, 10, 11], 3).unwrap();
                // Bank ownership and committed values are emulated; no
                // preceding GPU execution is claimed by this test.
                let request = slot.requests[0].as_mut().unwrap();
                request.bank = Some(0);
                request.frontier = 1;
                let mut nodes = [Node {
                    device: 0,
                    op: Op::Cpu {
                        kernel: 0,
                        args: 0,
                        rows: Rows { first: 0, count: 0 },
                        producer: modelos_core::step::Producer::NONE,
                        release: modelos_core::step::Release::NONE,
                    },
                    after: &[],
                }];
                assert_eq!(slot.prepare_prompt(&batch, 91, &mut nodes), Ok(1));
                assert!(slot.round_open());
                assert!(!slot.is_idle());
                assert!(slot
                    .native
                    .as_ref()
                    .unwrap()
                    .operands
                    .iter()
                    .any(|&m| core::ptr::eq(m, &pool_a)));
                // Model-side publication writes the shared cell, without
                // borrowing Slot while the owner holds its Runtime port.
                let runtime: &mut dyn Runtime = &mut slot;
                published.set(&next);
                assert!(!runtime.is_idle());
                assert!(slot
                    .native
                    .as_ref()
                    .unwrap()
                    .operands
                    .iter()
                    .any(|&m| core::ptr::eq(m, &pool_a)));
                assert!(!slot
                    .native
                    .as_ref()
                    .unwrap()
                    .operands
                    .iter()
                    .any(|&m| core::ptr::eq(m, &pool_b)));
                assert_eq!(filler.state().requested, requested, "staging starts no I/O");
                let mut step = Step::<2>::open(91, &batch).unwrap();
                step.append(nodes[0]).unwrap();
                let mut output = [0xdeadbeef];
                // A drained foreign Step must not clear a staged source
                // whose actual accepted Op could still execute later.
                let mut foreign = Step::<2>::open(92, &batch).unwrap();
                foreign.cancel();
                assert_eq!(
                    slot.retire(unsafe { foreign.retirement() }.unwrap(), &mut output),
                    Err(Error::Stale)
                );
                if mode == 0 {
                    step.cancel();
                } else {
                    let mut queue = CpuQueue::<1>::new();
                    let (mut device, mut worker) = queue.split().unwrap();
                    // Same descriptor, remapped to device 0 for this fixture's
                    // sole CPU port, while production uses the walk at 1.
                    let node = Node {
                        device: 0,
                        op: nodes[0].op,
                        after: &[],
                    };
                    step = Step::<2>::open(91, &batch).unwrap();
                    step.append(node).unwrap();
                    step.post_ready(&mut [&mut device]).unwrap();
                    assert_eq!(filler.state().requested, requested);
                    if mode == 1 {
                        step.cancel();
                        assert_eq!(step.status(), Status::Draining);
                    }
                    assert!(worker.run_one(&mut Source(&filler)));
                    assert!(!step.is_drained());
                    let done = device.poll().unwrap().unwrap();
                    step.complete(0, done).unwrap();
                    if mode == 2 {
                        // The input CPU Op really completed. A missing GPU
                        // registry makes the continuation fail before post;
                        // this is a failure case, never a completed prefix.
                        assert_eq!(slot.continue_round(91, 1, &mut nodes), Err(Error::State));
                        step.seal().unwrap();
                        assert_eq!(
                            slot.retire(unsafe { step.retirement() }.unwrap(), &mut output),
                            Err(Error::State)
                        );
                    }
                }
                let proof = match unsafe { step.retirement() }.unwrap() {
                    Ok(done) => Err(done.reject(Error::State)),
                    Err(drained) => Err(drained),
                };
                slot.retire(proof, &mut output).unwrap();
                assert_eq!(slot.requests[0].as_ref().unwrap().frontier, 1);
                assert_eq!(output, [0xdeadbeef]);
                assert!(slot.is_idle());
                assert!(!slot.round_open());
                published.set(&[]);
                // The same input mailbox can be used after actual drainage.
                let c = slot.composition.unwrap();
                let inputs = unsafe { c.prompt_inputs(&model, &[7, 8, 9, 10], 1, 1) }.unwrap();
                let source = unsafe {
                    filler.prepare_prompt_inputs(&model, inputs.ple_rows, inputs.ple_output)
                }
                .unwrap();
                unsafe { filler.abandon_prompt_source(source) }.unwrap();
            }
            drop(composition);
            drop(bank);
            drop(retained);
            owner.retire(pool_a);
            owner.retire(pool_b);
            for mapping in maps {
                owner.retire(mapping);
            }
            owner.retire(host);
            owner.retire(arena);
            unsafe { dealloc(cpu, allocation) };
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn current_placement_share_keeps_cold_sources_on_cpu_and_exact_miss_order() {
    let ids = [4, 1, 3, 2, 0, 4, 1, 2];
    // Resident 1/0 stay on GPU. Miss order is 4,3,2; only the last two
    // are eligible at share 192. Warm 4 must not replace cold 3 in it.
    let mut cpu = [false; 5];
    cpu_assignment(
        &ids,
        &mut cpu,
        192,
        16,
        |e| Ok([0, 1].contains(&e)),
        |e| [4, 2].contains(&e),
    )
    .unwrap();
    assert_eq!(cpu, [false, false, false, true, true]);
    cpu_assignment(&ids, &mut cpu, 0, 16, |e| Ok([0, 1].contains(&e)), |_| true).unwrap();
    assert_eq!(cpu, [false, false, true, true, true]);
    cpu_assignment(
        &ids,
        &mut cpu,
        256,
        1,
        |e| Ok([0, 1].contains(&e)),
        |_| true,
    )
    .unwrap();
    assert_eq!(cpu, [false, false, true, true, false]);
    assert_eq!(
        cpu_assignment(&[-1], &mut cpu, 0, 16, |_| Ok(false), |_| false),
        Err(Error::Invalid)
    );
    assert_eq!(
        cpu_assignment(&[5], &mut cpu, 0, 16, |_| Ok(false), |_| false),
        Err(Error::Invalid)
    );
    // Compare the actual policy writer and table consumer to the old
    // private helper, including duplicates, cold eligible suffix entries,
    // zero/full shares and a room smaller than the selected share.
    use modelos_core::model::join::{Strategy, Table};
    let resident = [true, true, false, false, false];
    for probe in [[false; 5], [true; 5], [false, false, true, false, true]] {
        for pcie in [0, 1, 127, 128, 192, 255, 256] {
            for room in [0, 1, 2, 16] {
                cpu_assignment(
                    &ids,
                    &mut cpu,
                    pcie,
                    room,
                    |e| Ok(resident[e as usize]),
                    |e| probe[e as usize],
                )
                .unwrap();
                let mut split = [0; 5];
                let strategy = modelos_core::engine::policy::join_split(
                    &ids, &resident, &probe, pcie, room, &mut split,
                )
                .unwrap();
                assert_eq!(strategy, Strategy::Probe);
                let mut observed = [false; 5];
                Table::from_policy(strategy, 1, &split)
                    .cpu_mask(&ids, &mut observed)
                    .unwrap();
                assert_eq!(observed, cpu, "share {pcie}, room {room}, warm {probe:?}");
            }
        }
    }
}

/// The whole controller, with actual module entry admission, mapped operands,
/// accepted source Ops and GPU completions. Device arithmetic is not run.
#[test]
fn complete_prompt_prefix_retires_only_after_all_layers_and_mtp_fence() {
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(|| {
            whole_prefix(false, false, false, false);
            whole_prefix(true, false, false, false);
            whole_prefix(true, true, false, false);
            whole_prefix(true, false, true, false);
            whole_prefix(true, false, false, true);
            whole_prefix(true, true, false, true);
            whole_prefix(true, false, true, true);
        })
        .unwrap()
        .join()
        .unwrap();
}
fn whole_prefix(other_bank: bool, resident_join: bool, scan_join: bool, prepublished: bool) {
    prefix_continuation(other_bank, resident_join, scan_join, prepublished, 0)
}
#[test]
fn e9_continuation_records_exact_batches_and_drains_before_commit_or_cancel() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            prefix_continuation(false, false, false, false, 259);
            prefix_continuation(false, false, false, false, 7);
        })
        .unwrap()
        .join()
        .unwrap();
}
fn prefix_continuation(
    other_bank: bool,
    resident_join: bool,
    scan_join: bool,
    prepublished: bool,
    draft_rows: u32,
) {
    prefix_body(
        other_bank,
        resident_join,
        scan_join,
        prepublished,
        draft_rows,
        None,
    )
}
fn prefix_body(
    other_bank: bool,
    resident_join: bool,
    scan_join: bool,
    prepublished: bool,
    draft_rows: u32,
    native_rows: Option<u32>,
) {
    prefix_body_with_tail(
        other_bank,
        resident_join,
        scan_join,
        prepublished,
        draft_rows,
        native_rows,
        None,
        false,
    )
}
#[derive(Clone, Copy)]
struct TailCase {
    known: bool,
    drafts: u32,
    keep: u32,
    mtp: bool,
}
fn prefix_body_with_tail(
    other_bank: bool,
    resident_join: bool,
    scan_join: bool,
    prepublished: bool,
    draft_rows: u32,
    native_rows: Option<u32>,
    tail_case: Option<TailCase>,
    owned: bool,
) {
    prefix_body_configured(
        other_bank,
        resident_join,
        scan_join,
        prepublished,
        draft_rows,
        native_rows,
        tail_case,
        owned,
        true,
        false,
    );
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum SourceCase {
    Default,
    CpuOnly,
    CpuTail,
}
fn prefix_body_configured(
    other_bank: bool,
    resident_join: bool,
    scan_join: bool,
    prepublished: bool,
    draft_rows: u32,
    native_rows: Option<u32>,
    tail_case: Option<TailCase>,
    owned: bool,
    enable_draft: bool,
    banked: bool,
) {
    prefix_body_sources(
        other_bank,
        resident_join,
        scan_join,
        prepublished,
        draft_rows,
        native_rows,
        tail_case,
        owned,
        enable_draft,
        banked,
        SourceCase::Default,
    );
}
fn prefix_body_sources(
    other_bank: bool,
    resident_join: bool,
    scan_join: bool,
    prepublished: bool,
    draft_rows: u32,
    native_rows: Option<u32>,
    tail_case: Option<TailCase>,
    owned: bool,
    enable_draft: bool,
    banked: bool,
    sources: SourceCase,
) {
    let cpu_only = sources == SourceCase::CpuOnly;
    let cpu_tail = sources == SourceCase::CpuTail;
    use modelos_core::gpu::{
        channel::{Aliases, Pending},
        entry::DriverWindows,
        execution::Flight,
        launch::LocalStorage,
    };
    use std::vec::Vec;
    let mut data = super::super::tests::physical_parts().expect("Workspace Flash parts");
    let mut model = Model::parse(&data).unwrap();
    let fallback_rows = model.mtp_group_rows().max(2);
    if native_rows.is_some() {
        model.prompt = crate::flash::Prompt::parse(catalogue::load()).unwrap();
    }
    if native_rows == Some(3) {
        // Exercise native storage/Join/Filler above the logical prompt budget.
        // Only this test descriptor changes; the installed Image is untouched.
        model.prompt = model.prompt.test_with_chunk(1);
    }
    let tail_case = tail_case.map(|mut tail| {
        if owned && !tail.known {
            tail.drafts = model.live().draft.max_drafts;
        }
        tail
    });
    let g = model.prompt().weights().geometry().unwrap();
    let captured_embedding = model.prompt().weights().global(0).unwrap().native;
    use std::string::ToString;
    let declares_mtp = enable_draft && tail_case.is_none_or(|t| t.mtp);
    let declaration = if owned {
        let geometry = serde_json::json!({"heads":g.heads,"kv_heads":g.kv_heads,"head_dim":g.head_dim,
            "rope_dims":g.rope_dims,"idx_heads":g.idx_heads,"idx_dim":g.idx_dim,"idx_top_k":g.idx_top_k,
            "layers":g.layers,"experts":g.experts,"top_k":g.top_k,"hc":g.hc,"n":g.n,"ff":g.ff});
        let blob = (0..g.layers)
            .map(|l| model.experts().format(l).unwrap().bytes)
            .max()
            .unwrap();
        let mut child = std::process::Command::new("python3").arg("-c").arg(
            r#"
import json,sys
from unittest.mock import patch
from tests.support import flash_image
from models.flash.live import native
g=json.loads(sys.argv[1]);blob=int(sys.argv[2]);prompt=sys.stdin.buffer.read();encode=flash_image.directory
def configured(**fields):
 if sys.argv[4]=='1':fields['live']=native(g,['--max-context','8192','--batch','2']+(['--mtp','/model/mtp/rt','--spec','6'] if sys.argv[3]=='1' else []),cache_blob=blob)
 return encode(**fields)
with patch.object(flash_image,'directory',configured):
 sys.stdout.buffer.write(flash_image.registered_footer(g,blob,mtp=sys.argv[3]=='1',prompt=prompt))
"#
        ).arg(geometry.to_string()).arg(blob.to_string()).arg(if declares_mtp {"1"} else {"0"}).arg(if banked {"1"}else{"0"})
        .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap())
        .stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped()).spawn().unwrap();
        {
            use std::io::Write;
            child
                .stdin
                .take()
                .unwrap()
                .write_all(catalogue::relative())
                .unwrap();
        }
        let output = child.wait_with_output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            std::string::String::from_utf8_lossy(&output.stderr)
        );
        Some(output.stdout)
    } else {
        None
    };
    if let Some(suffix) = declaration.as_ref() {
        let chunk = model.prompt().chunk();
        drop(model);
        let payload = u64::from_le_bytes(suffix[..8].try_into().unwrap()) as usize;
        assert!(payload < data.len());
        data.truncate(payload);
        data.extend_from_slice(&suffix[8..]);
        model = Model::parse(&data).unwrap();
        model.prompt = crate::flash::Prompt::parse(
            model
                .image()
                .part(modelos_core::image::Part::Prompt)
                .unwrap()
                .unwrap(),
        )
        .unwrap()
        .test_with_chunk(chunk);
        assert_eq!(model.image().graphs.count(), 0);
        assert_eq!(model.image().program_banks(), 0);
        assert_eq!(model.image().controls().banks(), 0);
        assert!(model
            .image()
            .part(modelos_core::image::Part::State)
            .unwrap()
            .is_none());
        assert!(model.live().is_declaration());
        assert!(model.draft_input().unwrap().is_none());
        assert_eq!(model.composed_draft_declared().unwrap(), declares_mtp);
        assert!(
            model.slot_schema(0).is_err(),
            "no state bank before actual metadata binding"
        );
        assert!(model.live().roles.iter().all(|r| r.va == 0 && r.bytes == 0));
        assert_eq!(
            model.draft_window_cells().unwrap(),
            if declares_mtp { 32768 } else { 0 }
        );
    }
    let mut owner = Owner::new();
    // Owned rounds use freshly declared state Objects. Device payloads
    // remain emulated by completion metadata, as throughout this fixture.
    let fresh_layout =
        owned.then(|| crate::flash::state::allocation::StateLayout::for_model(&model).unwrap());
    let fresh_cpu = fresh_layout.map(|l| unsafe { alloc_zeroed(l.metadata) });
    let fresh_source = fresh_layout.map(|l| {
        let range = Range {
            address: fresh_cpu.unwrap() as u64,
            bytes: l.metadata.size() as u64,
        };
        owner.memory.add_range(Tier::Ram, range).unwrap();
        let object = owner
            .memory
            .import(Kind::Program, Tier::Ram, range)
            .unwrap();
        owner.map_object(object, 0xf100000000)
    });
    let fresh_destination = fresh_layout.map(|l| owner.map(0xf200000000, l.metadata.size() as u64));
    let fresh_kv = fresh_layout.map(|l| {
        let object = owner
            .memory
            .allocate(Kind::KvBlock, Tier::Vram, l.device.size() as u64, 4096)
            .unwrap();
        owner.map_object(object, 0xf300000000)
    });
    if let Some(l) = fresh_layout {
        unsafe {
            let frame = l
                .bind_with_rotary(
                    MappedRange::new(fresh_source.as_ref().unwrap(), 0, l.metadata.size() as u64)
                        .unwrap(),
                    core::slice::from_raw_parts(fresh_cpu.unwrap().cast(), l.metadata.size()),
                    MappedRange::new(
                        fresh_destination.as_ref().unwrap(),
                        0,
                        l.metadata.size() as u64,
                    )
                    .unwrap(),
                    MappedRange::new(fresh_kv.as_ref().unwrap(), 0, l.device.size() as u64)
                        .unwrap(),
                    model.prompt().weights().rotary_table().unwrap_or(&[]),
                )
                .unwrap();
            model.bind_native_state(frame).unwrap();
        }
    }
    let flash_registry::Modules {
        modules,
        code,
        indices,
        mut templates,
        max_local,
    } = if native_rows.is_some() {
        let extra: Vec<_> = (0..model.prompt().kernels())
            .filter(|&i| model.prompt().kernel(i).unwrap().is_some())
            .collect();
        flash_registry::modules_with(&model, &mut owner, &extra)
    } else {
        flash_registry::modules(&model, &mut owner)
    };
    let windows = DriverWindows {
        shared: 0x5000000000,
        local: 0x5800000000,
    };
    let payload_bytes = if owned {
        model
            .image()
            .part(modelos_core::image::Part::Prompt)
            .unwrap()
            .unwrap()
    } else if native_rows.is_some() {
        catalogue::load()
    } else {
        model
            .image()
            .part(modelos_core::image::Part::Prompt)
            .unwrap()
            .unwrap()
    };
    let payload = modelos_core::image::ProgramPayload::new(
        modelos_core::image::FileRange {
            offset: model.image().prompt_offset(),
            bytes: payload_bytes.len() as u64,
        },
        payload_bytes,
    )
    .unwrap();
    let (entries, functions) = flash_registry::register_payload(
        &model,
        &indices,
        &modules,
        &code,
        &mut templates,
        0x4000000000,
        &windows,
        payload,
    );
    let registry = Registry {
        entries: &entries,
        functions: &functions,
    };
    let mut graph_bytes = std::vec![0; crate::flash::arch::GRAPH_BYTES];
    let n = crate::flash::arch::prompt_pass(&model, &mut graph_bytes).unwrap();
    let graph = Graph::parse(&graph_bytes[..n]).unwrap();
    let bank_bytes = registry.largest_constant_bank().unwrap();
    let layout = CompositionLayout::new(&model, &graph, 170, bank_bytes).unwrap();
    let execution_layout = owned.then(|| NativeExecutionLayout::new(&model, layout).unwrap());
    if owned && tail_case.is_some_and(|t| t.known) {
        use modelos_core::model::{Factory as _, Model as _};
        let directory = modelos_core::image::Directory::parse(&data).unwrap();
        let factory = &crate::activation::FACTORY;
        let context_layout = factory.graph_layout(&directory).unwrap();
        let context_cpu = unsafe { alloc_zeroed(context_layout) };
        assert!(!context_cpu.is_null());
        unsafe {
            // The factory initializes this exact concrete graph context in
            // exclusive caller storage. No returned shared view stays live,
            // and no assignment, binding or device has used the context yet.
            let _ = factory
                .bind_graph(
                    &directory,
                    core::slice::from_raw_parts_mut(context_cpu, context_layout.size()),
                )
                .unwrap();
            let context = &mut *context_cpu.cast::<crate::activation::FlashContext<'_>>();
            context.model.image.graphs = model.image.graphs;
            context.model.prompt = crate::flash::Prompt::parse(catalogue::load())
                .unwrap()
                .test_with_chunk(model.prompt().chunk());
            assert!(
                context.initial_content(&[]).is_ok(),
                "fresh residency waits for argument binding"
            );
            let generic = context.execution_layout(registry).unwrap();
            let actual = context.execution_layout_for_device(registry, 170).unwrap();
            let native = execution_layout.unwrap();
            assert_eq!(actual.frame, native.frame);
            assert_eq!(actual.workspace_bytes, native.workspace.size() as u64);
            assert_eq!(actual.staging.kernels, layout.staging.kernels);
            assert_eq!(actual.staging.descriptors, layout.staging.descriptors);
            assert_eq!(actual.staging.push_words, layout.staging.push_words);
            assert_eq!(generic.staging.kernels, actual.staging.kernels);
            core::ptr::drop_in_place(context);
            dealloc(context_cpu, context_layout);
        }
    }
    let argument_layout = execution_layout.map_or(layout.frame, |l| l.frame);
    let arena_bytes = execution_layout.map_or(layout.arena_bytes, |l| l.workspace.size() as u64);
    let allocation =
        Layout::from_size_align(argument_layout.size().next_multiple_of(4096), 2 << 20).unwrap();
    let cpu = unsafe { alloc_zeroed(allocation) };
    assert!(!cpu.is_null());
    let physical = Range {
        address: cpu as u64,
        bytes: allocation.size() as u64,
    };
    owner.memory.add_range(Tier::Ram, physical).unwrap();
    let object = owner
        .memory
        .import(Kind::Program, Tier::Ram, physical)
        .unwrap();
    let host = owner.map_object(object, 0xa400000000);
    let arena = owner.map(0xa800000000, arena_bytes);
    let (composition, native_execution) = if let Some(l) = execution_layout {
        let mut frame = unsafe {
            NativeExecutionArguments::initialize(
                l,
                &model,
                core::slice::from_raw_parts_mut(cpu, l.frame.size()),
            )
        }
        .unwrap();
        unsafe { frame.bind_mapping(MappedRange::new(&host, 0, l.frame.size() as u64).unwrap()) }
            .unwrap();
        let (composition, native) = frame
            .finish(graph, MappedRange::new(&arena, 0, arena_bytes).unwrap())
            .unwrap();
        (composition, Some(native))
    } else {
        let mut frame = unsafe {
            CompositionFrame::initialize(
                layout,
                core::slice::from_raw_parts_mut(cpu, layout.frame.size()),
            )
        }
        .unwrap();
        unsafe {
            frame.bind_mapping(MappedRange::new(&host, 0, layout.frame.size() as u64).unwrap())
        }
        .unwrap();
        (
            frame
                .finish(graph, MappedRange::new(&arena, 0, arena_bytes).unwrap())
                .unwrap(),
            None,
        )
    };

    // Preserve the separate initial source and VRAM destination Objects.
    // Selected banks share a VRAM class Object at their actual bank offsets,
    // as activation permits; payload values are emulated.
    let mut originals = Vec::new();
    let mut aliases = Vec::new();
    let mut placed = Vec::new();
    for (i, class) in [&model.image().tensors, model.image().controls()]
        .into_iter()
        .enumerate()
    {
        if class.banks() == 0 {
            continue;
        }
        let last = class.banks() - 1;
        let bytes =
            modelos_core::image::bank_base(class, last).unwrap() + class.bank(last).unwrap().bytes;
        let whole = owner.map(0xd000000000 + i as u64 * 0x1000000000, bytes);
        let vram = owner.map(0xb000000000 + i as u64 * 0x800000000, bytes);
        for b in 0..class.banks() {
            let bank = class.bank(b).unwrap();
            let offset = modelos_core::image::bank_base(class, b).unwrap();
            let alias_va = |index| {
                let declared = class.alias(index).unwrap().va;
                if declared == 0 {
                    0x200000000000 + u64::from(index) * 0x1000000000
                } else {
                    declared
                }
            };
            if bank.tier == 1 {
                let primary = owner.part(&vram, offset, bank.bytes, alias_va(bank.alias));
                for a in 1..bank.aliases {
                    aliases.push(owner.part(&vram, offset, bank.bytes, alias_va(bank.alias + a)));
                }
                aliases.push(primary);
            } else {
                for a in 0..bank.aliases {
                    aliases.push(owner.part(&whole, offset, bank.bytes, alias_va(bank.alias + a)));
                }
            }
        }
        originals.extend([whole, vram]);
    }
    let tensor_views: Vec<_> = (0..model.image().tensors.maps())
        .map(|i| {
            let declared = model.image().tensors.alias(i).unwrap().va;
            let address = if declared == 0 {
                0x200000000000 + u64::from(i) * 0x1000000000
            } else {
                declared
            };
            aliases
                .iter()
                .find(|m| m.virtual_address() == address)
                .unwrap()
        })
        .collect();
    if owned {
        let weights = model.prompt().weights();
        assert!(weights.is_relative());
        assert!(weights
            .head_tensor(crate::flash::native_head::Tensor::Full)
            .unwrap()
            .has_native());
        assert_eq!(
            weights.global(0).unwrap().native,
            0,
            "no address before binding"
        );
        let binding = unsafe {
            modelos_core::image::TensorBinding::after_residency(
                model.image().tensors,
                &tensor_views,
            )
        }
        .unwrap();
        let first = model
            .image()
            .tensors
            .bank(model.image().tensors.alias(0).unwrap().bank)
            .unwrap();
        assert!(binding.range(0, first.bytes, 1).is_err());
        unsafe { weights.bind(binding) }.unwrap();
        assert_eq!(unsafe { weights.bind(binding) }, Err(Error::State));
        assert_ne!(weights.global(0).unwrap().native, 0);
        assert_ne!(weights.global(0).unwrap().native, captured_embedding);
    }
    for i in 0..model.image().program_aliases() {
        let alias = model.image().alias(i).unwrap();
        placed.push(owner.map(alias.va, model.image().bank(alias.bank).unwrap().bytes));
    }
    let stride = (0..g.layers)
        .map(|layer| model.experts().format(layer).unwrap().bytes)
        .max()
        .unwrap()
        .next_multiple_of(4096);
    let rows = if let Some(rows) = native_rows {
        rows
    } else if draft_rows > 0 {
        draft_rows
    } else {
        fallback_rows
    };
    let members = native_rows.unwrap_or(fallback_rows) * g.top_k;
    if draft_rows > 0 {
        assert!(
            model.prompt().weights().draft_options().is_some(),
            "current E-9 Image data"
        );
    }
    let slots = g.layers * members;
    let offsets: Vec<_> = (0..slots).map(|slot| u64::from(slot) * stride).collect();
    let cache_base = if model.live().is_declaration() {
        0x7600000000
    } else {
        model.live().plan.cache_base
    };
    let cache = owner.map(
        cache_base & !4095,
        (cache_base & 4095) + u64::from(slots) * stride,
    );
    let table: Vec<_> = (0..g.layers * g.experts)
        .map(|_| core::cell::UnsafeCell::new(-1))
        .collect();
    for layer in 0..g.layers {
        for e in 0..members {
            unsafe {
                table[(layer * g.experts + e) as usize]
                    .get()
                    .write((layer * members + e) as i32)
            };
        }
    }
    let (.., local_bytes) = LocalStorage::requirements(max_local, 512).unwrap();
    let local_map = owner.map(0x6000000000, local_bytes);
    let local = LocalStorage {
        address: local_map.virtual_address(),
        bytes: local_map.bytes(),
        bytes_per_thread: max_local,
        tpc_slots: 512,
    };
    let descriptors = layout.staging.descriptors.next_multiple_of(4096);
    let push_bytes = (layout.staging.push_words * 4).next_multiple_of(4096);
    let command_layout = Layout::from_size_align(descriptors + push_bytes + 4096, 4096).unwrap();
    let command_cpu = unsafe { alloc_zeroed(command_layout) };
    assert!(!command_cpu.is_null());
    let physical = Range {
        address: command_cpu as u64,
        bytes: command_layout.size() as u64,
    };
    owner.memory.add_range(Tier::Ram, physical).unwrap();
    let object = owner
        .memory
        .import(Kind::Program, Tier::Ram, physical)
        .unwrap();
    let command = owner.map_object(object, 0x4000000000);
    let signal = unsafe {
        &*command_cpu
            .add(descriptors + push_bytes)
            .cast::<core::cell::UnsafeCell<u32>>()
    };
    let storage = Storage {
        descriptors: MappedRange::new(&command, 0, descriptors as u64).unwrap(),
        descriptor_source: None,
        descriptor_bytes: unsafe { core::slice::from_raw_parts_mut(command_cpu, descriptors) },
        push: MappedRange::new(&command, descriptors as u64, push_bytes as u64).unwrap(),
        push_words: unsafe {
            core::slice::from_raw_parts_mut(command_cpu.add(descriptors).cast(), push_bytes / 4)
        },
        signal: MappedRange::new(&command, (descriptors + push_bytes) as u64, 4).unwrap(),
        signal_cpu: signal,
        value: 91,
        windows,
        local,
        timing: None,
        initialize_context: true,
    };
    let filler = crate::flash::walk::Filler::new();
    let route_expert = |pair: u32| if scan_join && pair >= members.saturating_sub(2) {
        pair + (2 * GROUP as u32).min(g.experts.saturating_sub(members))
    } else {
        pair
    };
    let mixed_native = native_rows.is_some() && prepublished && !resident_join && !scan_join;
    // Five-row coverage leaves whole resident groups between Probe groups;
    // one/three-row coverage keeps the original alternating membership.
    let grouped_probes = native_rows == Some(5);
    let probe_member = |e: u32| mixed_native && if grouped_probes {
        (e as usize / GROUP) % 2 != 0
    } else {
        e % 2 != 0
    };
    let pool = (scan_join || mixed_native).then(|| unsafe { filler.test_source_pool(&model) });
    let pool_mapping = pool.as_ref().map(|pool| {
        owner.memory.add_range(Tier::Ram, pool.range).unwrap();
        let object = owner
            .memory
            .import(Kind::Program, Tier::Ram, pool.range)
            .unwrap();
        let map = owner.map_object(object, 0x7700000000);
        pool.bind_gpu(map.virtual_address());
        map
    });
    let native_layout = native_rows
        .filter(|_| !owned)
        .map(|_| NativeWindowLayout::new(&model, 8).unwrap());
    let native_allocation = native_layout
        .map(|l| Layout::from_size_align(l.host.size().next_multiple_of(4096), 2 << 20).unwrap());
    let native_cpu = native_allocation.map(|l| unsafe { alloc_zeroed(l) });
    let native_host = native_allocation.map(|l| {
        let r = Range {
            address: native_cpu.unwrap() as u64,
            bytes: l.size() as u64,
        };
        owner.memory.add_range(Tier::Ram, r).unwrap();
        let id = owner.memory.import(Kind::Program, Tier::Ram, r).unwrap();
        owner.map_object(id, 0xa600000000)
    });
    let native_device = native_layout.map(|l| owner.map(0xa700000000, l.device.size() as u64));
    let mtp_layout = tail_case
        .filter(|t| t.mtp && !owned)
        .map(|_| NativeMtpLayout::new(&model, 170, 64, 4).unwrap());
    let mtp_allocation = mtp_layout
        .map(|l| Layout::from_size_align(l.host.size().next_multiple_of(4096), 2 << 20).unwrap());
    let mtp_cpu = mtp_allocation.map(|l| unsafe { alloc_zeroed(l) });
    let mtp_host = mtp_allocation.map(|l| {
        let range = Range {
            address: mtp_cpu.unwrap() as u64,
            bytes: l.size() as u64,
        };
        owner.memory.add_range(Tier::Ram, range).unwrap();
        let id = owner
            .memory
            .import(Kind::Program, Tier::Ram, range)
            .unwrap();
        owner.map_object(id, 0xa900000000)
    });
    let mtp_device = mtp_layout.map(|l| owner.map(0xaa00000000, l.device.size() as u64));
    let mut mappings: Vec<_> = originals
        .iter()
        .chain(&aliases)
        .chain(&placed)
        .chain(&code)
        .collect();
    mappings.extend([&host, &arena, &cache, &local_map, &command]);
    mappings.extend(pool_mapping.iter());
    mappings.extend(native_host.iter());
    mappings.extend(native_device.iter());
    mappings.extend(mtp_host.iter());
    mappings.extend(mtp_device.iter());
    mappings.extend(fresh_source.iter());
    mappings.extend(fresh_destination.iter());
    mappings.extend(fresh_kv.iter());
    let cache_entries: Vec<_> = (0..g.layers)
        .flat_map(|layer| (0..members).map(move |expert| layer * g.experts + expert))
        .collect();
    let original_live_tokens = model.live().roles.tok.va;
    if let Some(native) = native_execution.as_ref() {
        let old = *model.live();
        unsafe {
            native.bind_window_ports(
                &model,
                &composition,
                modelos_core::model::Cache {
                    va: cache_base,
                    blob: old.plan.cache_blob,
                    slots,
                },
                slots,
                &cache_entries,
            )
        }
        .unwrap();
        assert!(model.has_native_live());
        let live = model.live();
        let end = host.virtual_address() + argument_layout.size() as u64;
        for role in live.roles.iter().filter(|r| r.bytes != 0) {
            assert!(host.virtual_address() <= role.va && role.va + role.bytes <= end);
        }
        assert_ne!(live.roles.tok.va, old.roles.tok.va);
        assert!(native.port_host(old.roles.tok).is_err());
        assert_eq!(live.plan.cache_base, cache_base);
        assert_eq!(
            live.plan.staging,
            composition
                .device(DeviceBuffer::StreamRing)
                .unwrap()
                .address()
        );
        let table_cpu = native
            .port_host(crate::flash::Role {
                va: live.residency.va,
                bytes: live.residency.bytes,
            })
            .unwrap()
            .unwrap()
            .cast::<i32>();
        assert!(
            table_cpu as usize >= cpu as usize
                && (table_cpu as usize) + live.residency.bytes as usize
                    <= cpu as usize + argument_layout.size()
        );
        for layer in 0..g.layers {
            for expert in 0..g.experts {
                let expected = if expert < members {
                    (layer * members + expert) as i32
                } else {
                    -1
                };
                assert_eq!(
                    unsafe { table_cpu.add((layer * g.experts + expert) as usize).read() },
                    expected
                );
            }
        }
        assert_eq!(
            unsafe {
                native.bind_window_ports(
                    &model,
                    &composition,
                    modelos_core::model::Cache {
                        va: cache_base,
                        blob: old.plan.cache_blob,
                        slots,
                    },
                    slots,
                    &cache_entries,
                )
            },
            Err(Error::State)
        );
    }
    let selected = if other_bank {
        model.live().slots.count as usize - 1
    } else {
        0
    };
    let schema = model.slot_schema(selected as u32).unwrap();
    let bank =
        unsafe { modelos_core::image::BankBinding::after_activation(schema, &mappings) }.unwrap();
    let cache_chunks = [modelos_core::model::CacheChunk {
        first: 0,
        slots,
        offset: 0,
        bytes: u64::from(slots) * stride,
    }];
    let resident = unsafe {
        ResidentSources::after_activation(
            &model,
            &table,
            &offsets,
            slots,
            &cache_chunks,
            &mappings,
        )
    }
    .unwrap();
    let tape = std::fs::read(boot_paths::boot_asset("compiled/plan.bin")).unwrap();
    let contexts = Contexts::parse(&tape).unwrap();
    let copies: std::vec::Vec<_> = (0..contexts.len())
        .map(|i| contexts.get(i).unwrap())
        .filter(|c| c.role() == Role::Copy)
        .collect();
    assert_eq!(copies.len(), 2);
    let mut copy_registers = [CopyRegisters::new(copies[0]), CopyRegisters::new(copies[1])];
    let copy_pool = copy::Pool::new();
    let mut copy_pending = [core::ptr::null_mut(); 2];
    for (i, registers) in copy_registers.iter_mut().enumerate() {
        copy_pending[i] = registers.pending.as_mut_ptr();
        let rm_handle = registers.context.channel();
        // Real Memory pins and the original typed Context handoff; only
        // bootstrap/MMU/coherence/hardware execution are CPU-emulated here.
        let channel = unsafe { registers.inherit() };
        unsafe {
            copy_pool.install(copy::Taken {
                id: 2 + i as u32,
                rm_handle,
                compute: None,
                channel,
            })
        }
        .ok()
        .unwrap();
    }
    let mut copy_port = CopyPort {
        pool: &copy_pool,
        loan: None,
        pending: copy_pending,
    };
    copy_pool.set_table(copy::Table {
        independent: true,
        preferred: Some(2),
    });
    let mut fifo = [0; 8];
    let mut userd = [0; 36];
    let mut bell = [0; 37];
    let mut pending = [Pending::FREE; 7];
    let mut flights = [Flight::FREE; 7];
    let channel = unsafe {
        Channel::inherit_fenced(
            Aliases {
                fifo: fifo.as_mut_ptr(),
                entries: 8,
                userd: userd.as_mut_ptr(),
                userd_bytes: 144,
                doorbell: bell.as_mut_ptr(),
                doorbell_bytes: 148,
                token: 9,
            },
            modelos_core::memory::table::Table::from_raw_parts(pending.as_mut_ptr(), pending.len()),
        )
    }
    .unwrap();
    let device = GpuDevice::new(channel, &[], &mut flights).ok().unwrap();
    let mut held_queue = CpuQueue::<1>::new();
    let (held_device, _) = held_queue.split().unwrap();
    let mut slot = FlashSlot::device_less(73, &model);
    if owned {
        slot.cpu = Some(CpuRings::new(held_device, [const { None }; crate::flash::walk::MAX_HELPERS], &filler, &model));
    }
    slot.device = Some(device);
    slot.storage = Some(storage);
    slot.registry = Some(registry);
    slot.mappings = &mappings;
    slot.filler = Some(&filler);
    slot.bind_composition(&composition);
    slot.bind_resident_sources(resident);
    let before = filler.state();
    assert_eq!(
        Runtime::join_source(&slot, 0, 0).unwrap(),
        modelos_core::model::join::Eligibility {
            resident: true,
            probe: false
        }
    );
    assert_eq!(
        Runtime::join_source(&slot, g.layers - 1, g.experts - 1).unwrap(),
        modelos_core::model::join::Eligibility::default()
    );
    assert_eq!(
        Runtime::join_source(&slot, g.layers, 0),
        Err(Error::Invalid)
    );
    assert_eq!(
        Runtime::join_source(&slot, 0, g.experts),
        Err(Error::Invalid)
    );
    assert_eq!(filler.state().requested, before.requested);
    assert_eq!(filler.state().held, before.held);

    if prepublished {
        unsafe {
            Runtime::join_policy(&slot)
                .unwrap()
                .publish(188, |layer, targets| {
                    use modelos_core::model::join::{Strategy, Target};
                    if scan_join {
                        targets.fill(Target::Probe as u32);
                        return Ok(Strategy::Scan);
                    }
                    targets.fill(Target::Cpu as u32);
                    if cpu_only {
                        return Ok(Strategy::Probe);
                    }
                    for (e, target) in targets.iter_mut().enumerate() {
                        let source = Runtime::join_source(&slot, layer, e as u32)?;
                        *target = if cpu_tail && e + 1 == members as usize {
                            Target::Cpu
                        } else if probe_member(e as u32) && source.resident {
                            Target::Probe
                        } else if source.resident {
                            Target::Resident
                        } else {
                            Target::Cpu
                        } as u32;
                    }
                    Ok(if resident_join {
                        Strategy::Resident
                    } else {
                        Strategy::Probe
                    })
                })
        }
        .unwrap();
    }

    if other_bank {
        slot.join_writer = if prepublished {
            forbidden_late_join
        } else if scan_join {
            published_scan_join
        } else if resident_join {
            published_resident_join
        } else {
            published_probe_join
        };
        JOIN_WRITES.with(|n| n.set(0));
    }
    let second_bank = banked.then(|| {
        unsafe {
            modelos_core::image::BankBinding::after_activation(
                model.slot_schema(1).unwrap(),
                &mappings,
            )
        }
        .unwrap()
    });
    let mut banks = [None; MAX_REQUESTS];
    banks[selected] = Some(&bank);
    if let Some(second) = second_bank.as_ref() {
        banks[1] = Some(second);
    }
    slot.bind_state_banks(banks);
    let start = u32::from(other_bank);
    let prior_bank = other_bank.then_some(selected);
    assert!(model.prompt_bank_supported(&bank).unwrap());
    if owned {
        assert!(!model.mtp_bank_supported(&bank).unwrap());
    }
    let batch = [Work {
        handle: modelos_core::Handle {
            slot: 0,
            generation: 1,
        },
        request: 17,
        position: start,
        // Initial prefill Work keeps the engine's unsampled token value.
        // Native known rows must read the retained Request, not this field.
        token: if owned && tail_case.is_some_and(|t| t.known) {
            0
        } else {
            7
        },
        count: if owned && tail_case.is_some_and(|t| !t.known) {
            1
        } else {
            rows
        },
    }];
    let prompt: Vec<_> = (0..start + rows + 1).map(|i| 7 + i - start).collect();
    slot.reserve(batch[0], &prompt, 3).unwrap();
    if other_bank {
        // The prior bank/frontier and initialized device values are emulated.
        // Their real leases and mappings are retained through this Step.
        let request = slot.requests[0].as_mut().unwrap();
        request.bank = prior_bank;
        request.frontier = start;
        slot.uploaded.set(true);
    }
    if let Some(frame) = native_execution.as_ref() {
        // Host control fixture only: the prior one-input state/fence is
        // emulated just as above; Version uses the real common mechanism.
        if other_bank {
            let record = unsafe { frame.version_record(selected as u32) }.unwrap();
            assert_eq!(
                unsafe { modelos_core::memory::state::initialize(record) },
                0
            );
            let tokens = [prompt[0] as i32];
            let item = modelos_core::memory::state::Commit {
                version: record,
                tokens: tokens.as_ptr(),
                rows: 1,
                keep: 1,
                position: 0,
            };
            assert_eq!(
                unsafe { modelos_core::memory::state::commit_batch(&item, 1) },
                0
            );
            frame.published(selected as u32);
        }
        let capacity = frame.layout().window.capacity;
        slot.bind_native_execution(frame);
        assert_eq!(slot.widest_window().unwrap(), capacity);
        assert!(slot.largest_window().unwrap() >= capacity);
        if tail_case.is_none() {
            slot.plan_round(modelos_core::engine::policy::StepRound::Prefill);
            assert_eq!(slot.composed_rows(), model.prompt().chunk());
            let mut normalized = batch;
            slot.normalize(&mut normalized, model.prompt().chunk())
                .unwrap();
            assert_eq!(normalized, batch);
            assert!(slot.composed_prefix(&batch).unwrap());
        }
    }
    let mut boundary = [Work {
        position: rows,
        count: 3,
        token: 7 + rows,
        ..batch[0]
    }];
    let retained_batch = [Work {
        handle: modelos_core::Handle {
            slot: 3,
            generation: 1,
        },
        request: 34,
        position: 1,
        token: 99,
        count: 1,
    }];
    let mut grouped_batches = [
        [
            Work {
                handle: modelos_core::Handle {
                    slot: 1,
                    generation: 1,
                },
                request: 31,
                position: 0,
                token: 11,
                count: 1,
            },
            Work {
                handle: modelos_core::Handle {
                    slot: 2,
                    generation: 1,
                },
                request: 32,
                position: 0,
                token: 21,
                count: 1,
            },
        ],
        [
            Work {
                handle: modelos_core::Handle {
                    slot: 1,
                    generation: 1,
                },
                request: 31,
                position: 0,
                token: 11,
                count: 1,
            },
            Work {
                handle: modelos_core::Handle {
                    slot: 2,
                    generation: 1,
                },
                request: 32,
                position: 1,
                token: 22,
                count: 1,
            },
        ],
    ];
    if banked {
        if enable_draft {
            grouped_batches[1][1].handle.generation = 3;
            grouped_batches[1][1].request = 35;
        }
        slot.release(batch[0]).unwrap();
        slot.reserve(grouped_batches[0][0], &[11, 12, 13, 14], 3)
            .unwrap();
        slot.reserve(grouped_batches[0][1], &[21, 22], 3).unwrap();
        for request in slot.requests.iter_mut().flatten() {
            request.checkpoints.turn = Some(1);
        }
        slot.plan_round(modelos_core::engine::policy::StepRound::Slots);
        assert_eq!(slot.shape().slots, 2);
        let cancel = if slot.model().composed_draft_declared().unwrap() {
            super::Phase::ConversationSave
        } else {
            super::Phase::NativeCommit
        };
        drive_banked(
            &mut slot,
            &grouped_batches[0],
            201,
            &filler,
            &mut copy_port,
            signal,
            cpu,
            host.virtual_address(),
            Some(cancel),
            false,
        );
        assert!(slot
            .native_execution
            .unwrap()
            .saved_for(0)
            .is_some());
        assert!(slot
            .native_execution
            .unwrap()
            .saved_for(1)
            .is_some());
        drive_banked(
            &mut slot,
            &grouped_batches[0],
            202,
            &filler,
            &mut copy_port,
            signal,
            cpu,
            host.virtual_address(),
            None,
            false,
        );
        assert_eq!(slot.requests[0].as_ref().unwrap().frontier, 1);
        if enable_draft {
            let replacement = slot.requests[1].as_ref().unwrap().work;
            assert_eq!(replacement.request, 33);
            slot.release(replacement).unwrap();
            slot.reserve(grouped_batches[1][1], &[21, 22], 3).unwrap();
        }
        assert_eq!(slot.requests[1].as_ref().unwrap().frontier, 1);
        drive_banked(
            &mut slot,
            &grouped_batches[1],
            203,
            &filler,
            &mut copy_port,
            signal,
            cpu,
            host.virtual_address(),
            None,
            true,
        );
        drive_banked_restore(&mut slot, &retained_batch, signal);
    }
    let mut nodes = [Node {
        device: 0,
        op: Op::Gpu {
            program: 0,
            segment: 0,
            bindings: 0,
        },
        after: &[],
    }; 2];
    let mut cancellations = std::vec![
        Some(super::Phase::Route),
        Some(super::Phase::GroupGpu),
        Some(super::Phase::Mtp),
        None,
    ];
    if scan_join {
        cancellations = std::vec![
            Some(super::Phase::ScanSource),
            Some(super::Phase::ScanStage),
            Some(super::Phase::ScanCompute),
            None
        ];
    }
    if resident_join {
        cancellations.insert(1, Some(super::Phase::JoinRows));
        cancellations.insert(2, Some(super::Phase::ResidentPlan));
    }
    if draft_rows > 0 {
        cancellations = std::vec![Some(super::Phase::Mtp), None];
    }
    if native_rows.is_some() {
        cancellations = std::vec![
            Some(super::Phase::Prelude),
            Some(super::Phase::GroupSource),
            Some(super::Phase::GroupGpu),
            Some(super::Phase::Head),
            None
        ];
        if mixed_native {
            cancellations.insert(1, Some(super::Phase::GroupSource));
            cancellations.insert(2, Some(super::Phase::GroupSource));
        }
        if scan_join {
            cancellations = std::vec![
                Some(super::Phase::ScanStage),
                Some(super::Phase::ScanStage),
                None
            ];
        }
        if resident_join {
            cancellations = std::vec![
                Some(super::Phase::JoinRows), Some(super::Phase::ResidentPlan), None,
            ];
        }
    }
    if let Some(tail) = tail_case {
        cancellations = std::vec![Some(super::Phase::NativeCommit)];
        if tail.mtp {
            cancellations.push(Some(super::Phase::NativeFront));
        }
        if tail.drafts != 0 {
            cancellations.push(Some(super::Phase::NativeDraft));
        }
        cancellations.push(None);
    }
    if owned {
        cancellations = std::vec![
            Some(super::Phase::Prelude),
            Some(super::Phase::NativeSave),
            Some(if tail_case.is_some() {
                super::Phase::NativeCommit
            } else {
                super::Phase::Route
            }),
            Some(super::Phase::NativeRestore),
            Some(if let Some(tail) = tail_case {
                if tail.mtp {
                    super::Phase::NativeFront
                } else {
                    super::Phase::Head
                }
            } else {
                super::Phase::Mtp
            })
        ];
        if !declares_mtp && tail_case.is_none() {
            cancellations.retain(|p| *p != Some(super::Phase::Mtp));
        }
        if tail_case.is_some_and(|t| t.drafts != 0) {
            cancellations.push(Some(super::Phase::NativeDraft));
        }
        cancellations.push(None);
    }
    if cpu_only {
        // Stop before CPU arithmetic: this fixture proves the source/shared
        // frontier and cancellation in both device completion orders.
        cancellations = std::vec![Some(super::Phase::CpuSource); 2];
    } else if cpu_tail {
        cancellations = std::vec![
            Some(super::Phase::GroupGpu),
            Some(super::Phase::GroupGpu),
            None
        ];
    }
    if !owned && tail_case.is_none() && draft_rows == 0 && sources == SourceCase::Default {
        cancellations.insert(cancellations.len() - 1, Some(super::Phase::RoutePlan));
    }
    let mut scenarios: Vec<_> = cancellations.into_iter().map(|p| (tail_case, p)).collect();
    if tail_case.is_some() && !owned {
        // Reuse the same actual bindings/storage for a known prompt catch-up
        // and a no-MTP round after the cancelled/speculative rounds drained.
        scenarios.push((
            Some(TailCase {
                known: true,
                drafts: 0,
                keep: rows,
                mtp: true,
            }),
            None,
        ));
        scenarios.push((
            Some(TailCase {
                known: false,
                drafts: 0,
                keep: 1,
                mtp: false,
            }),
            None,
        ));
    }
    if banked {
        scenarios.clear();
    }
    for (mode, (tail_case, mut cancel_at)) in scenarios.into_iter().enumerate() {
        // Exercise both service-time prefetch and the fenced-source COPY
        // path, including cancellation before its transfer ticket completes.
        let service_copies = !scan_join || mode == 0;
        copy_pool.set_table(copy::Table {
            independent: matches!(
                cancel_at,
                Some(super::Phase::GroupSource | super::Phase::ScanStage)
            ) || mode % 3 != 1,
            preferred: Some(2 + mode % 2),
        });
        if let Some(tail) = tail_case {
            slot.requests[0].as_mut().unwrap().count = if tail.known {
                (start + rows) as usize
            } else {
                start as usize
            };
        }
        if owned && tail_case.is_some_and(|t| !t.known) {
            if mode == 0 {
                // The actual source proposal budget is Image data. Stale MTP
                // or lookup proposals must not become this Step's inputs.
                let budget = model.live().draft.max_drafts as usize;
                let plan = slot.native_window_plan(&batch).unwrap().unwrap();
                assert_eq!(
                    (plan.rows, plan.drafts, plan.lookup),
                    (1, budget as u32, None)
                );
                let request = slot.requests[0].as_mut().unwrap();
                for i in 0..budget {
                    request.drafts[i] = 31 + i as u32;
                }
                request.draft_count = budget;
                request.drafts_at = start;
                let plan = slot.native_window_plan(&batch).unwrap().unwrap();
                assert_eq!(plan.rows, 1 + budget);
                assert_eq!(
                    &plan.tokens[1..plan.rows],
                    &slot.requests[0].as_ref().unwrap().drafts[..budget]
                );
                slot.requests[0].as_mut().unwrap().drafts_at = start + 1;
                assert_eq!(slot.native_window_plan(&batch).unwrap().unwrap().rows, 1);
                slot.requests[0].as_mut().unwrap().draft_count = 0;
            }
            let mut tokens = [0; MAX_WINDOW];
            tokens[..rows as usize - 1]
                .copy_from_slice(&prompt[start as usize + 1..(start + rows) as usize]);
            slot.lookup = Some(super::Lookup {
                request: 0,
                at: start + 1,
                tokens,
                count: rows as usize - 1,
                matched: 4,
            });
            assert_eq!(slot.native_window_plan(&batch).unwrap().unwrap().rows, 1);
            slot.lookup.as_mut().unwrap().at = start;
            let plan = slot.native_window_plan(&batch).unwrap().unwrap();
            assert_eq!((plan.rows, plan.lookup), (rows as usize, Some(4)));
            assert_eq!(
                &plan.tokens[..plan.rows],
                &prompt[start as usize..(start + rows) as usize]
            );
        }
        let serial = 91 + mode as u64;
        let before = JOIN_WRITES.with(|n| n.get());
        let window = native_layout.map(|l| {
            unsafe {
                l.initialize_graphs(&model, core::slice::from_raw_parts_mut(native_cpu.unwrap(), l.host.size())).unwrap();
                NativeWindowFrame::initialize(
                    l,
                    &model,
                    &prompt[start as usize..(start + rows) as usize],
                    start,
                    rows == 1,
                    true,
                    core::slice::from_raw_parts_mut(native_cpu.unwrap(), l.host.size()),
                    MappedRange::new(native_host.as_ref().unwrap(), 0, l.host.size() as u64)
                        .unwrap(),
                    MappedRange::new(native_device.as_ref().unwrap(), 0, l.device.size() as u64)
                        .unwrap(),
                )
            }
            .unwrap()
        });
        // Programs from earlier Steps must survive intervening body passes
        // that reuse the ordinary staging region.
        let cached_mtp: [_; 2] = core::array::from_fn(|pass| {
            slot.mtp_programs[pass].as_ref().map(|program| {
                let key = match program.op() {
                    Op::Gpu { program, segment, bindings } => (program, segment, bindings),
                    _ => unreachable!(),
                };
                (key, program.descriptor_bytes().to_vec())
            })
        });
        let prepared = if owned {
            // Exercise normal serving selection, not the explicit frame API.
            Runtime::prepare(
                &mut slot,
                modelos_core::Phase::Decode,
                &batch,
                serial,
                &mut nodes,
            )
        } else if let (Some(window), Some(tail)) = (window, tail_case) {
            let mtp = mtp_layout.filter(|_| tail.mtp).map(|l| {
                unsafe {
                    l
                        .initialize(
                            &model,
                            core::slice::from_raw_parts_mut(mtp_cpu.unwrap(), l.host.size()),
                        )
                        .unwrap();
                    NativeMtpFrame::bind(
                        l,
                        &model,
                        Work {
                            count: 1,
                            ..batch[0]
                        },
                        0,
                        core::slice::from_raw_parts(mtp_cpu.unwrap().cast(), l.host.size()),
                        MappedRange::new(mtp_host.as_ref().unwrap(), 0, l.host.size() as u64)
                            .unwrap(),
                        MappedRange::new(mtp_device.as_ref().unwrap(), 0, l.device.size() as u64)
                            .unwrap(),
                    )
                }
                .unwrap()
            });
            unsafe {
                slot.prepare_native_window(window, mtp, tail.drafts, &batch, serial, &mut nodes)
            }
        } else if let Some(window) = window {
            unsafe { slot.prepare_native_body(window, &batch, serial, &mut nodes) }
        } else {
            slot.prepare_prompt(&batch, serial, &mut nodes)
        };
        prepared.unwrap_or_else(|error| {
        panic!("prepare prefix: prior={other_bank}, resident={resident_join}, scan={scan_join}, mode={mode}: {error:?}")
    });
        if owned && tail_case.is_some() {
            assert!(slot.native.as_ref().unwrap().owned);
            assert!(slot.round.is_none());
            assert_eq!(slot.native.as_ref().unwrap().rows, rows);
            assert!(slot.lookup.is_none());
        }
        assert_eq!(slot.requests[0].as_ref().unwrap().bank, prior_bank);
        let mut step = Step::<8192>::open(serial, &batch).unwrap();
        step.append(nodes[0]).unwrap();
        let mut queue = CpuQueue::<1>::new();
        let (mut cpu_device, mut worker) = queue.split().unwrap();
        let mut completed = 0;
        let mut current_nodes = 1;
        let (mut scan_stages, mut overlaps, mut shared_sources) = (0, 0, 0);
        let mut copy_stages = 0;
        let (mut routes, mut joins, mut groups, mut tails, mut mtp) = (0, 0, 0, 0, 0);
        let (mut commits, mut catchups, mut drafts) = (0, 0, 0);
        let mut group_recording = None;
        let mut chain_recording = None;
        let mut front_recording = None;
        let mut draft_recording = None;
        let (mut saves, mut restores) = (0, 0);
        let mut output = [0xdeadbeef];
        loop {
            let mut copies = 0;
            let mut cancel_copy = false;
            if let Some(submission) = slot.device.as_ref().unwrap().prepared() {
                let round = slot.native.as_ref().unwrap();
                if round.transfer.is_some() {
                    assert!(
                        !submission.requires_compute(),
                        "the accepted source transfer uses only the copy engine"
                    );
                } else {
                    match round.phase {
                        super::Phase::ScanStage
                        | super::Phase::NativeReset
                        | super::Phase::NativeSave
                        | super::Phase::NativeRestore
                        | super::Phase::ConversationSave => {
                            assert!(
                                !submission.requires_compute(),
                                "the actual controller publishes transfers for either engine role"
                            );
                        }
                        super::Phase::Route
                        | super::Phase::GroupGpu
                        | super::Phase::ScanCompute => {
                            assert!(
                                submission.requires_compute(),
                                "routing and Expert kernels retain their compute requirement"
                            );
                        }
                        _ => {}
                    }
                }
            }
            assert_eq!(
                step.post_ready(&mut [slot.device.as_mut().unwrap(), &mut cpu_device]),
                Ok(current_nodes)
            );
            assert_eq!(slot.requests[0].as_ref().unwrap().frontier, start);
            assert_eq!(slot.requests[0].as_ref().unwrap().bank, prior_bank);
            assert!(!step.is_drained());
            assert!(unsafe { step.retirement() }.is_none());
            assert_eq!(output, [0xdeadbeef]);
            let phase = slot.native.as_ref().unwrap().phase;
            if other_bank && !scan_join && phase == super::Phase::GroupGpu {
                let published = unsafe {
                    slot.composition.unwrap().join_policy(
                        slot.native.as_ref().unwrap().layer,
                        batch[0].count,
                        serial,
                    )
                }
                .unwrap();
                assert_eq!(
                    published.table.version,
                    if prepublished { 188 } else { serial }
                );
                assert_eq!(
                    published.table.target(g.experts - 1),
                    Ok(if prepublished || resident_join {
                        modelos_core::model::join::Target::Cpu
                    } else {
                        // join_split leaves unrouted dictionary entries at
                        // its own default. They grant no resident source.
                        modelos_core::model::join::Target::Resident
                    })
                );
            }
            let cancel_phase = cancel_at == Some(phase)
                && (native_rows != Some(5) || phase != super::Phase::GroupGpu
                    || slot.native.as_ref().unwrap().group != 0)
                && (phase != super::Phase::NativeDraft
                    || slot.native.as_ref().unwrap().native_tail.as_ref().is_some_and(|tail| {
                        tail.generated + 1 >= tail.drafts.min(3)
                    }));
            if cancel_phase {
                step.cancel();
                assert_eq!(step.status(), Status::Draining);
                assert!(unsafe { step.retirement() }.is_none());
            }
            let cpu_first = sources == SourceCase::Default || mode != 1;
            assert_eq!(
                if service_copies { append_prompt_copy(&mut slot, &mut step, &mut cpu_device, &mut copy_port) } else { 0 },
                0,
                "a posted source without its collected ticket cannot publish a copy"
            );
            if cpu_tail && phase == super::Phase::GroupGpu {
                assert_eq!(
                    current_nodes, 2,
                    "CPU fill must post beside the last GPU group"
                );
            }
            if current_nodes == 2 {
                overlaps += 1;
                assert!(matches!(
                    phase,
                    super::Phase::ScanCompute
                        | super::Phase::GroupGpu
                        | super::Phase::GroupSource
                        | super::Phase::CpuSource
                        | super::Phase::ScanSource
                ));
                let round = slot.native.as_ref().unwrap();
                assert!(round.fill.is_none(), "RAM borrow ends at the copy fence");
                assert!(
                    round.source.is_some(),
                    "next source is retained until both nodes drain"
                );
                if cpu_first {
                    assert!(worker.run_one(&mut Source(&filler)));
                    assert_eq!(
                        if service_copies { append_prompt_copy(&mut slot, &mut step, &mut cpu_device, &mut copy_port) } else { 0 },
                        0,
                        "a finished mailbox without its collected Step ticket grants no copy"
                    );
                    step.complete(1, cpu_device.poll().unwrap().unwrap())
                        .unwrap();
                    assert!(!step.is_drained());
                    assert!(slot.device.as_mut().unwrap().poll().unwrap().is_none());
                    assert!(unsafe { step.retirement() }.is_none());
                    assert_eq!(slot.native.as_ref().unwrap().phase, phase);
                    copies +=
                        if service_copies { append_prompt_copy(&mut slot, &mut step, &mut cpu_device, &mut copy_port) } else { 0 };
                    cancel_copy = copies != 0
                        && matches!(
                            cancel_at,
                            Some(super::Phase::GroupSource | super::Phase::ScanStage)
                        );
                    if cancel_copy {
                        step.cancel();
                        assert!(unsafe { step.retirement() }.is_none());
                    }
                    if copies != 0 && copy_port.loan.is_some() && mode % 2 == 0 {
                        let ring = slot.native.as_ref().unwrap().ring;
                        let borrowed = copy_port.loan.as_ref().unwrap().id();
                        copy_pool.set_table(copy::Table {
                            independent: false,
                            preferred: None,
                        });
                        assert_eq!(
                            copy_port.loan.as_ref().unwrap().id(),
                            borrowed,
                            "a table change cannot revoke the accepted native copy"
                        );
                        assert_eq!(slot.device.as_ref().unwrap().in_flight(), 2);
                        copy_port.complete(&mut slot, &mut step);
                        copy_pool.set_table(copy::Table {
                            independent: true,
                            preferred: Some(borrowed as usize),
                        });
                        assert_eq!(slot.device.as_ref().unwrap().in_flight(), 1);
                        let round = slot.native.as_ref().unwrap();
                        assert_eq!(round.ring, ring);
                        assert!(
                            round.staged.is_none(),
                            "copy-first completion cannot publish over a live reader"
                        );
                        assert!(round.fill.is_some());
                        assert!(!step.is_drained());
                        assert!(unsafe { step.retirement() }.is_none());
                    }
                    assert!(
                        filler.state().count > 0,
                        "every accepted source peer must own real Experts"
                    );
                }
            }
            if nodes[0].device == 1 {
                if phase == super::Phase::RoutePlan {
                    let c = slot.composition.unwrap();
                    let task = unsafe { &*c.host_pointer(HostBuffer::MtpBatch).cast::<RoutePlan<'_>>() };
                    assert!(task.policy.is_none(), "posting a route Op must not execute owner grouping");
                } else if phase == super::Phase::ResidentPlan {
                    let c = slot.composition.unwrap();
                    let task = unsafe { &*c.host_pointer(HostBuffer::MtpBatch).cast::<RoutePlan<'_>>() };
                    assert!(task.groups.iter().all(Option::is_none), "JOIN_ROWS completion must not run owner planning");
                }
                assert!(worker.run_one(&mut Source(&filler)));
                assert_eq!(
                    if service_copies { append_prompt_copy(&mut slot, &mut step, &mut cpu_device, &mut copy_port) } else { 0 },
                    0
                );
                step.complete(1, cpu_device.poll().unwrap().unwrap())
                    .unwrap();
                copies += if service_copies { append_prompt_copy(&mut slot, &mut step, &mut cpu_device, &mut copy_port) } else { 0 };
                cancel_copy = copies != 0
                    && matches!(
                        cancel_at,
                        Some(super::Phase::GroupSource | super::Phase::ScanStage)
                    );
                if cancel_copy {
                    step.cancel();
                }
            } else if phase == super::Phase::ScanStage
                && slot.native.as_ref().unwrap().transfer.is_some()
            {
                assert_eq!(phase, super::Phase::ScanStage);
                assert!(!slot.device.as_ref().unwrap().copy_prepared().unwrap().requires_compute());
                assert!(slot.native.as_ref().unwrap().fill.is_some());
                assert!(slot.native.as_ref().unwrap().staged.is_none());
                assert!(slot.device.as_mut().unwrap().poll().unwrap().is_none());
                copy_port.complete(&mut slot, &mut step);
                assert!(slot.native.as_ref().unwrap().fill.is_some());
                assert!(slot.native.as_ref().unwrap().staged.is_none());
                copies += 1;
                scan_stages += 1;
            } else {
                assert!(slot.device.as_mut().unwrap().poll().unwrap().is_none());
                // Only completion/readback metadata is emulated. No residual,
                // Expert result, sampled token or arithmetic is supplied.
                if routes == 0
                    && draft_rows == 0
                    && ((native_rows.is_none() && !owned) || phase == super::Phase::Prelude)
                {
                    let round = slot.native.as_ref().unwrap();
                    assert_eq!(round.reset, !other_bank);
                    if !other_bank {
                        assert!(round.copied > 0);
                    }
                    assert!(
                        slot.program.as_ref().unwrap().recording().copies >= round.copied as u32
                    );
                }
                unsafe {
                    slot.program.as_ref().unwrap().storage.signal_cpu.get().write_volatile(91)
                };
                step.complete(0, slot.device.as_mut().unwrap().poll().unwrap().unwrap())
                    .unwrap();
                match phase {
                    super::Phase::Route => {
                        routes += 1;
                        let c = slot.composition.unwrap();
                        unsafe {
                            let ids = if let Some(window) = slot.native.as_ref().unwrap().window {
                                window
                                    .layer(slot.native.as_ref().unwrap().layer)
                                    .unwrap()
                                    .host_pointer(NativeHost::RouteIds)
                            } else {
                                c.host_pointer(HostBuffer::RouteIds)
                            };
                            for i in 0..batch[0].count * g.top_k {
                                ids.cast::<i32>().add(i as usize).write(route_expert(i) as i32);
                            }
                        }
                    }
                    super::Phase::JoinRows => {
                        joins += 1;
                        assert!(resident_join);
                        assert_eq!(slot.program.as_ref().unwrap().recording().copies, 6);
                        let c = slot.composition.unwrap();
                        // Frozen integer readback for route ids0..20: one row
                        // per owned Expert. No GPU arithmetic/CE is executed.
                        unsafe {
                            let counts = c.host_pointer(HostBuffer::Counts).cast::<u32>();
                            let order = c.host_pointer(HostBuffer::Order).cast::<u32>();
                            let bounds = c.host_pointer(HostBuffer::Bounds).cast::<i32>();
                            for e in 0..g.experts as usize {
                                counts.add(e).write(u32::from(e < members as usize));
                                order.add(e).write(if e < members as usize {
                                    e as u32
                                } else {
                                    g.experts
                                });
                                bounds.add(e).write((e.min(members as usize)) as i32);
                            }
                            bounds.add(g.experts as usize).write(members as i32);
                            for (i, value) in [members, members, members].into_iter().enumerate() {
                                order.add(g.experts as usize + i).write(value);
                            }
                            for pair in 0..members as usize {
                                c.host_pointer(HostBuffer::Slots)
                                    .cast::<i32>()
                                    .add(pair)
                                    .write(pair as i32);
                                c.host_pointer(HostBuffer::Source)
                                    .cast::<i32>()
                                    .add(pair)
                                    .write((pair / g.top_k as usize) as i32);
                            }
                        }
                    }
                    super::Phase::GroupSource
                    | super::Phase::CpuSource
                    | super::Phase::ScanSource => {
                        shared_sources += 1;
                        let round = slot.native.as_ref().unwrap();
                        assert!(round.shared_issued);
                        if current_nodes == 2 {
                            // Service may already have claimed the collected
                            // source and moved it into the actual COPY owner.
                            assert_eq!(nodes[1].device, 1);
                            assert!(matches!(nodes[1].op, Op::Cpu { kernel, .. }
                                if kernel == crate::flash::walk::PROMPT_SOURCE));
                        } else {
                            assert_eq!(phase, super::Phase::GroupSource);
                            assert_eq!(current_nodes, 1);
                            assert!(slot.group_sources(round, round.group).unwrap().is_empty());
                            assert!(round.source.is_none());
                            assert!(round.fill.is_none(), "shared-only work owns no RAM source");
                            assert!(round.transfer.is_none());
                        }
                        assert!(slot.program.as_ref().unwrap().recording().kernels > 0);
                    }
                    super::Phase::ScanCompute | super::Phase::GroupGpu => {
                        let round = slot.native.as_ref().unwrap();
                        if round.window.is_some() {
                            let program = slot.program.as_ref().unwrap();
                            let key = match program.op() {
                                Op::Gpu { program, segment, bindings } => (program, segment, bindings),
                                _ => unreachable!(),
                            };
                            if let Some((layer, previous_key, descriptors, push)) = &group_recording {
                                if *layer == round.layer {
                                    assert_eq!(key, *previous_key);
                                    assert_eq!(program.descriptor_bytes(), descriptors);
                                    assert_eq!(program.push_words(), push);
                                } else {
                                    assert_ne!(key, *previous_key);
                                }
                            }
                            group_recording = Some((round.layer, key,
                                program.descriptor_bytes().to_vec(), program.push_words().to_vec()));
                        }
                        groups += 1;
                    },
                    super::Phase::Tail => tails += 1,
                    super::Phase::Prelude | super::Phase::Ple | super::Phase::Head => {
                        assert!(native_rows.is_some() || owned);
                        if phase == super::Phase::Head {
                            if let Some(tail) = tail_case {
                                // Frozen token-ID metadata only. No head arithmetic
                                // or reference text is provided by this fixture.
                                let window = slot.native.as_ref().unwrap().window.unwrap();
                                let (address, n) = window
                                    .head_places(slot.composition.unwrap())
                                    .live(0, crate::flash::vocabulary::NATIVE_TARGET_IDS)
                                    .unwrap();
                                assert_eq!(n, u64::from(rows) * 4);
                                let (base, va) = if owned {
                                    (cpu, host.virtual_address())
                                } else {
                                    (
                                        native_cpu.unwrap(),
                                        native_host.as_ref().unwrap().virtual_address(),
                                    )
                                };
                                let cells =
                                    unsafe { base.add((address - va) as usize).cast::<i32>() };
                                for row in 0..rows {
                                    unsafe {
                                        cells.add(row as usize).write(
                                            if !tail.known && row + 1 < tail.keep {
                                                (8 + row) as i32
                                            } else {
                                                999
                                            },
                                        )
                                    };
                                }
                                core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
                            }
                        }
                    }
                    super::Phase::NativeSave | super::Phase::NativeRestore => {
                        let recording = slot.program.as_ref().unwrap().recording();
                        assert_eq!(recording.kernels, 0);
                        if phase == super::Phase::NativeSave {
                            saves += 1;
                            assert_eq!(recording.copies, 38);
                        } else {
                            restores += 1;
                            assert_eq!(recording.copies, 50);
                        }
                    }
                    super::Phase::NativeCommit => {
                        commits += 1;
                        assert_eq!(slot.program.as_ref().unwrap().recording().kernels, 86);
                    }
                    super::Phase::NativeFront | super::Phase::NativeDraft => {
                        let r = slot.native.as_ref().unwrap();
                        let tail = r.native_tail.as_ref().unwrap();
                        let frame = tail.frame.as_ref().unwrap();
                        let expected = tail_case.unwrap();
                        let work = frame.work()[0];
                        if phase == super::Phase::NativeFront {
                            if r.banked.is_none() {
                                let program = slot.program.as_ref().unwrap();
                                let key = match program.op() {
                                    Op::Gpu { program, segment, bindings } => (program, segment, bindings),
                                    _ => unreachable!(),
                                };
                                if tail.caught == 0 {
                                    if let Some((original, descriptors)) = &cached_mtp[0] {
                                        assert_eq!(key, *original);
                                        assert_eq!(program.descriptor_bytes(), descriptors);
                                    }
                                }
                                if let Some((original, descriptors)) = &front_recording {
                                    assert_eq!(key, *original);
                                    assert_eq!(program.descriptor_bytes(), descriptors);
                                } else {
                                    front_recording = Some((key, program.descriptor_bytes().to_vec()));
                                }
                            }
                            catchups += 1;
                            assert_eq!(slot.program.as_ref().unwrap().recording().copies, 3);
                            assert_eq!(work.position, start + tail.caught);
                            if expected.known
                                && ((work.position + 1) as usize)
                                    < slot.requests[0].as_ref().unwrap().count
                            {
                                assert_eq!(work.token, prompt[(work.position + 1) as usize]);
                                assert_eq!(
                                    tail.input.unwrap().token.address(),
                                    frame
                                        .seed_input(tail.input.unwrap().residual)
                                        .unwrap()
                                        .token
                                        .address()
                                );
                            }
                        } else {
                            drafts += 1;
                            let program = slot.program.as_ref().unwrap();
                            let key = match program.op() {
                                Op::Gpu {
                                    program, segment, bindings,
                                } => (program, segment, bindings),
                                _ => unreachable!(),
                            };
                            if tail.generated == 0 {
                                if let Some((original, descriptors)) = &cached_mtp[1] {
                                    assert_eq!(key, *original);
                                    assert_eq!(program.descriptor_bytes(), descriptors);
                                }
                                draft_recording = Some((key, program.descriptor_bytes().to_vec()));
                            } else {
                                let (original, descriptors) = draft_recording.as_ref().unwrap();
                                assert_eq!(key, *original);
                                assert_eq!(program.descriptor_bytes(), descriptors);
                            }
                            if tail.generated == 1 {
                                chain_recording = Some((
                                    key,
                                    program.descriptor_bytes().to_vec(),
                                    program.push_words().to_vec(),
                                ));
                            } else if tail.generated >= 2 {
                                let (op, descriptors, push) = chain_recording.as_ref().unwrap();
                                assert_eq!(key, *op);
                                assert_eq!(program.descriptor_bytes(), descriptors);
                                assert_eq!(program.push_words(), push);
                            }
                            assert_eq!(work.position, start + expected.keep - 1 + tail.generated);
                            assert_eq!(slot.program.as_ref().unwrap().recording().copies, 4);
                        }
                    }
                    super::Phase::Mtp => {
                        if draft_rows > 0 {
                            let r = slot.native.as_ref().unwrap();
                            assert!(r.draft.is_some());
                            let capacity = r.draft.as_ref().unwrap().capacity();
                            assert_eq!(capacity, if draft_rows < 64 { 64 } else { 128 });
                            assert_eq!(r.mtp, mtp * capacity);
                            assert_eq!(r.mtp_end, ((mtp + 1) * capacity).min(rows));
                            assert_eq!(slot.program.as_ref().unwrap().recording().copies, 3);
                        }
                        mtp += 1;
                    }
                    _ => panic!("unexpected GPU phase {phase:?}"),
                }
            }
            if current_nodes == 2 && !cpu_first {
                // The GPU Program fenced, but the accepted CPU source
                // still owns the cancelled Step and must actually complete.
                assert!(!step.is_drained());
                assert!(cpu_device.poll().unwrap().is_none());
                assert!(unsafe { step.retirement() }.is_none());
                assert!(worker.run_one(&mut Source(&filler)));
                assert_eq!(
                    if service_copies { append_prompt_copy(&mut slot, &mut step, &mut cpu_device, &mut copy_port) } else { 0 },
                    0
                );
                step.complete(1, cpu_device.poll().unwrap().unwrap())
                    .unwrap();
                copies += if service_copies { append_prompt_copy(&mut slot, &mut step, &mut cpu_device, &mut copy_port) } else { 0 };
                cancel_copy = copies != 0
                    && matches!(
                        cancel_at,
                        Some(super::Phase::GroupSource | super::Phase::ScanStage)
                    );
                if cancel_copy {
                    step.cancel();
                }
            }
            collect_prompt_copy(&mut slot, &mut step, &mut copy_port);
            copy_stages += copies;
            completed += current_nodes + copies;
            if cancel_phase || cancel_copy {
                assert!(step.is_drained());
                break;
            }
            if cpu_tail && phase == super::Phase::GroupGpu {
                let requested = filler.state().requested;
                assert_eq!(
                    slot.continue_round(serial, completed, &mut nodes).err(),
                    Some(Error::Engine)
                );
                // Host builds deliberately do not supply CPU Expert arithmetic.
                // Reaching its existing preparation consumes the completed
                // prefetched source instead of posting it for a second time.
                let round = slot.native.as_ref().unwrap();
                assert!(round.source.is_none());
                let fill = round.fill.unwrap();
                let blob = unsafe { filler.prompt_blob(&model, fill, 0, round.operands) }.unwrap();
                assert_eq!(blob.weights.expert(), members - 1);
                assert_eq!(filler.state().requested, requested);
                step.cancel();
                cancel_at = Some(phase);
                break;
            }
            if tail_case.is_some() && !owned && phase == super::Phase::Prelude {
                // Existing full-body tests cover all48 layers. This scenario
                // enters the suffix at their fenced final-tail boundary.
                let r = slot.native.as_mut().unwrap();
                r.phase = super::Phase::Tail;
                r.layer = g.layers - 1;
            }
            if owned && phase == super::Phase::Route {
                // All-layer body coverage stays in the existing body tests;
                // this test enters the suffix after its saved-state boundary.
                let r = slot.native.as_mut().unwrap();
                r.phase = super::Phase::Tail;
                r.layer = g.layers - 1;
            }
            if draft_rows > 0 && phase == super::Phase::Inputs {
                // This fixture checks the actual E-9 continuation owner from
                // the final-layer fence. It emulates no main-layer arithmetic.
                let r = slot.native.as_mut().unwrap();
                unsafe { filler.finish_prompt_inputs(r.source.take().unwrap()) }.unwrap();
                r.phase = super::Phase::Tail;
                r.layer = g.layers - 1;
            }
            assert!(!step.is_drained());
            let stage = slot.continue_round(serial, completed, &mut nodes).unwrap_or_else(|e| {
            let r=slot.native.as_ref().unwrap();
            panic!("continuation {phase:?} layer{} scan{} nodes{current_nodes}: {e:?}, fill {:?}, claimed {:?} source {:?}",r.layer,r.scan_first,filler.state(),r.fill,r.source);
        });
            if stage.sealed {
                step.seal().unwrap();
                break;
            }
            assert!((1..=2).contains(&stage.nodes));
            current_nodes = stage.nodes;
            for &node in &nodes[..stage.nodes] {
                step.append(node).unwrap();
            }
        }
        assert!(step.is_drained());
        if owned && cancel_at.is_none() {
            let v = unsafe {
                slot.native_execution
                    .unwrap()
                    .version_record(selected as u32)
                    .unwrap()
                    .read()
            };
            let work = slot.requests[0].as_ref().unwrap().work;
            slot.requests[0].as_mut().unwrap().work.request += 1;
            assert_eq!(
                slot.retire(unsafe { step.retirement() }.unwrap(), &mut output),
                Err(Error::Stale)
            );
            assert_eq!(output, [0xdeadbeef]);
            assert_eq!(
                unsafe {
                    slot.native_execution
                        .unwrap()
                        .version_record(selected as u32)
                        .unwrap()
                        .read()
                },
                v
            );
            slot.requests[0].as_mut().unwrap().work = work;
        }
        if cpu_only {
            let round = slot.native.as_ref().unwrap();
            assert_eq!(slot.route_sources(round).unwrap().summary.experts, 0);
            assert_eq!(slot.route_sources(round).unwrap().summary.cpu_rows, rows * g.top_k);
            assert!(round.group_rows.is_none());
            assert!(round.fill.is_none());
            assert!(round.source.is_some());
            assert_eq!(
                (routes, shared_sources, overlaps, groups),
                (1, 1, 1, 0)
            );
            // The layer's whole CPU share is one request, every routed
            // Expert in id order, read together as the walk's step is.
            let share = rows * g.top_k;
            assert_eq!(filler.state().count, share);
            for k in 0..share as usize {
                assert_eq!(filler.test_entry(k), k as u32);
            }
            assert!(
                filler.state().spent_fill > 0,
                "the source Op's wait is the round's fill time"
            );
        }
        if cpu_tail {
            let round = slot.native.as_ref().unwrap();
            assert_eq!(slot.route_sources(round).unwrap().summary.experts, members as usize - 1);
            assert_eq!(slot.route_sources(round).unwrap().summary.cpu_rows, 1);
            assert_eq!(
                (routes, shared_sources, overlaps, groups),
                (1, 1, 2, 1)
            );
            assert_eq!(filler.state().count, 1);
        }
        if cancel_at.is_some() {
            assert_eq!(step.status(), Status::Cancelled);
            slot.retire(unsafe { step.retirement() }.unwrap(), &mut output)
                .unwrap();
            assert_eq!(output, [0xdeadbeef]);
            assert_eq!(slot.requests[0].as_ref().unwrap().frontier, start);
            assert_eq!(slot.requests[0].as_ref().unwrap().bank, prior_bank);
            if owned {
                let f = slot.native_execution.unwrap();
                let v = unsafe { f.version_record(selected as u32).unwrap().read() };
                assert_eq!(v.position, u64::from(start));
                if v.valid != 0 {
                    assert_eq!(
                        v.history,
                        [-1, if start == 0 { -1 } else { prompt[0] as i32 }]
                    );
                }
                if f.saved().is_some() {
                    assert!(f.version(selected as u32).is_none());
                    assert_eq!(slot.native_untracked(), Err(Error::State));
                }
            }
        } else if owned && tail_case.is_none() {
            assert_eq!(
                (routes, tails, mtp, saves),
                (1, 0, u32::from(declares_mtp), 1)
            );
            assert!(restores <= 1);
            assert_eq!(slot.version(batch[0]).unwrap().valid, 0);
            slot.retire(unsafe { step.retirement() }.unwrap(), &mut output)
                .unwrap();
            let v = slot.version(batch[0]).unwrap();
            assert_eq!(v.position, u64::from(start + rows));
            assert_eq!(
                v.history,
                [
                    prompt[(start + rows - 2) as usize] as i32,
                    prompt[(start + rows - 1) as usize] as i32
                ]
            );
            assert_eq!(
                slot.consumed(batch[0]).unwrap(),
                &prompt[..(start + rows) as usize]
            );
            assert_eq!(output, [7 + rows]);
        } else if owned {
            let expected = tail_case.unwrap();
            assert_eq!((routes, tails, commits, saves), (1, 0, 1, 1));
            assert_eq!(
                (catchups, drafts),
                (
                    if !expected.mtp {
                        0
                    } else if expected.drafts == 0 {
                        expected.keep
                    } else {
                        expected.keep - 1
                    },
                    expected.drafts
                )
            );
            assert!(restores <= 1);
            slot.retire(unsafe { step.retirement() }.unwrap(), &mut output)
                .unwrap();
            let v = slot.version(batch[0]).unwrap();
            assert_eq!(v.position, u64::from(start + expected.keep));
            assert_eq!(v.history, if expected.known { [8, 9] } else { [7, 8] });
            assert_eq!(output, [if expected.known { 999 } else { 8 }]);
            assert_eq!(
                slot.requests[0].as_ref().unwrap().frontier,
                start + expected.keep
            );
            assert_eq!(
                slot.requests[0].as_ref().unwrap().draft_count,
                expected.drafts as usize
            );
            assert!(slot.native_execution.unwrap().saved().is_none());
            let consumed = slot.consumed(batch[0]).unwrap();
            assert_eq!(consumed.len(), (start + expected.keep) as usize);
            assert_eq!(
                &consumed[consumed.len() - 2..],
                if expected.known { &[8, 9] } else { &[7, 8] }
            );
            assert_eq!(slot.alone_windows, u64::from(!expected.known));
            if !expected.known {
                let outcome =
                    modelos_core::engine::policy::DraftTable::take_outcome(&mut slot).unwrap();
                assert!(outcome.lookup);
                assert_eq!(
                    (outcome.rows, outcome.accepted, outcome.matched),
                    (rows as usize, expected.keep as usize - 1, 4)
                );
            } else {
                assert!(
                    modelos_core::engine::policy::DraftTable::take_outcome(&mut slot).is_none()
                );
            }
        } else if let Some(expected) = tail_case {
            assert_eq!((routes, tails, commits), (0, 0, 1));
            assert_eq!(
                catchups,
                if expected.mtp {
                    if expected.drafts == 0 {
                        expected.keep
                    } else {
                        expected.keep - 1
                    }
                } else {
                    0
                }
            );
            assert_eq!(drafts, expected.drafts);
            let (_, keep, generated) = slot.native_window_ready().unwrap();
            assert_eq!((keep, generated), (expected.keep, expected.drafts));
            assert_eq!(slot.native_mtp_ready().is_some(), expected.mtp);
            assert_eq!(
                slot.retire(unsafe { step.retirement() }.unwrap(), &mut output),
                Err(Error::State)
            );
            assert_eq!(output, [0xdeadbeef]);
            let done = unsafe { step.retirement() }.unwrap().ok().unwrap();
            slot.retire(Err(done.reject(Error::State)), &mut output)
                .unwrap();
            assert_eq!(slot.requests[0].as_ref().unwrap().frontier, start);
            assert_eq!(slot.requests[0].as_ref().unwrap().bank, prior_bank);
        } else if native_rows.is_some() {
            assert_eq!(shared_sources, if resident_join { 0 } else { g.layers });
            // A composed round's times, as its retirement line prints them:
            // the owner's planning, its GPU stages, and up to layer 0's route.
            let times = filler.state();
            assert!(
                times.spent_plan > 0 && times.spent_gpu > 0 && times.spent_first > 0,
                "{times:?}"
            );
            if !scan_join && !resident_join && mixed_native {
                let sourced_groups = members.div_ceil(GROUP as u32);
                let sourced_groups = if grouped_probes { sourced_groups / 2 } else { sourced_groups };
                assert_eq!(copy_stages, (g.layers * sourced_groups) as usize);
            }
            assert_eq!(routes, g.layers);
            assert_eq!(tails, g.layers);
            assert_eq!(mtp, 0);
            assert!(slot.native_body_ready().is_some());
            assert_eq!(
                slot.retire(unsafe { step.retirement() }.unwrap(), &mut output),
                Err(Error::State)
            );
            assert_eq!(output, [0xdeadbeef]);
            let done = unsafe { step.retirement() }.unwrap().ok().unwrap();
            slot.retire(Err(done.reject(Error::State)), &mut output)
                .unwrap();
            assert_eq!(slot.requests[0].as_ref().unwrap().frontier, start);
            assert_eq!(slot.requests[0].as_ref().unwrap().bank, prior_bank);
        } else {
            if draft_rows > 0 {
                assert_eq!(
                    (routes, joins, groups, tails, mtp),
                    (0, 0, 0, 0, draft_rows.div_ceil(128))
                );
            } else {
                // A layer whose Experts are all resident lowers to one
                // Program (`docs/design.md` §5 R3); a Probe layer keeps one
                // per 16-Expert group until its ring is consolidated.
                assert_eq!(
                    (routes, joins, groups, tails, mtp),
                    (
                        g.layers,
                        if resident_join { g.layers } else { 0 },
                        {
                            // One Program per layer when every routed Expert
                            // is resident and the layer has no CPU share
                            // (`docs/design.md` §5 R3); a Probe or CPU-Share
                            // layer keeps one per 16-Expert group.
                            let single =
                                resident_join || (!scan_join && !mixed_native && !cpu_tail);
                            if single {
                                g.layers
                            } else if scan_join {
                                // Count actual id intervals, including gaps;
                                // Summary.groups is not a Scan schedule.
                                let active = (0..g.experts.div_ceil(GROUP as u32))
                                    .filter(|&interval| (0..members)
                                        .any(|p| route_expert(p) / GROUP as u32 == interval))
                                    .count() as u32;
                                g.layers * active
                            } else {
                                g.layers * members.div_ceil(16)
                            }
                        },
                        g.layers,
                        1
                    )
                );
            }
            if scan_join {
                assert_eq!(scan_stages, if service_copies { 0 } else { copy_stages });
                assert_eq!(copy_stages, (g.layers * g.experts.div_ceil(16)) as usize);
                assert_eq!(
                    overlaps, groups,
                    "next source fills behind every active ring group in this fixture"
                );
            }
            slot.retire(unsafe { step.retirement() }.unwrap(), &mut output)
                .unwrap();
            assert_eq!(output, [7 + rows]);
            assert_eq!(slot.requests[0].as_ref().unwrap().frontier, start + rows);
            assert_eq!(slot.requests[0].as_ref().unwrap().bank, Some(selected));
        }
        if scan_join && mode == 0 {
            let before = filler.state();
            let warm = Runtime::join_source(&slot, 0, 0).unwrap();
            assert!(
                warm.resident && warm.probe,
                "same Expert has owned cache and warm mapped RAM sources"
            );
            assert_eq!(filler.state().requested, before.requested);
            assert_eq!(filler.state().held, before.held);
        }
        if prepublished {
            use modelos_core::model::join::{Strategy, Target};
            let c = slot.composition.unwrap();
            for layer in 0..g.layers {
                let policy = unsafe { c.join_policy(layer, 1, serial) }.unwrap();
                assert_eq!(policy.table.version, 188);
                assert_eq!(
                    policy.table.strategy,
                    if scan_join {
                        Strategy::Scan
                    } else if resident_join {
                        Strategy::Resident
                    } else {
                        Strategy::Probe
                    }
                );
                for e in 0..g.experts {
                    assert_eq!(
                        policy.table.target(e),
                        Ok(if cpu_only {
                            Target::Cpu
                        } else if cpu_tail && e + 1 == members {
                            Target::Cpu
                        } else if scan_join {
                            Target::Probe
                        } else if e < members && probe_member(e) {
                            Target::Probe
                        } else if e < members {
                            Target::Resident
                        } else {
                            Target::Cpu
                        })
                    );
                }
            }
        }
        assert!(slot.is_idle());
        if owned && cancel_at.is_none() {
            let version = slot.version(batch[0]).unwrap();
            let alone = slot.alone_windows;
            assert_eq!(slot.committed_output(batch[0]).unwrap(), Some(output[0]));
            assert_eq!(slot.version(batch[0]).unwrap(), version);
            assert_eq!(slot.alone_windows, alone);
        }
        if other_bank {
            let expected = if owned || tail_case.is_some() || prepublished {
                0
            } else if scan_join && cancel_at.is_some() {
                1
            } else if cancel_at == Some(super::Phase::Route) {
                0
            } else if matches!(
                cancel_at,
                Some(super::Phase::RoutePlan | super::Phase::ResidentPlan | super::Phase::GroupGpu | super::Phase::JoinRows)
            ) {
                1
            } else {
                g.layers as usize
            };
            assert_eq!(JOIN_WRITES.with(|n| n.get()) - before, expected);
        }
    }
    if owned && !declares_mtp && tail_case.is_none() {
        slot.plan_round(modelos_core::engine::policy::StepRound::Window);
        slot.normalize(&mut boundary, 8).unwrap();
        assert_eq!(boundary[0].count, 1, "the final input still owns sampling");
        assert!(!slot.composed_prefix(&boundary).unwrap());
        let plan = slot.native_window_plan(&boundary).unwrap().unwrap();
        assert_eq!((plan.rows, plan.drafts), (1, 0));
    }
    if !other_bank && native_rows.is_none() && !owned {
        // The next engine Work is the deferred input itself. Its head/sampling
        // belongs to the original exact one-row window; the prefix supplies no
        // generated token or arithmetic stand-in for that cell.
        slot.plan_round(modelos_core::engine::policy::StepRound::Window);
        slot.normalize(&mut boundary, 8).unwrap();
        assert_eq!(boundary[0].count, 1);
        assert!(!slot.composed_prefix(&boundary).unwrap());
        let final_index = slot.template_for(1).unwrap();
        let final_window = model.image().graphs.get(final_index).unwrap();
        assert_eq!(
            (final_window.kind(), final_window.rows()),
            (modelos_core::image::TEMPLATE_WINDOW, 1)
        );
        // Record the existing sampled window immediately after the prefix using
        // its same canonical bank and retained operands. The host fixture does
        // not run its arithmetic/CPU walks or claim a sampled token.
        let storage = slot.storage.take().unwrap();
        let window = model
            .compile_template(
                final_index,
                registry,
                storage,
                Key {
                    program: 95,
                    segment: 0,
                    bindings: 73,
                },
                &boundary,
                &mappings,
                &[],
                None,
                None,
                None,
                None,
            )
            .unwrap()
            .with_bank(&bank);
        assert!(window.recording().kernels > 0);
        let op = window.op();
        slot.device
            .as_mut()
            .unwrap()
            .prepare(unsafe { window.owner_submission(&mappings) }.unwrap())
            .unwrap();
        let final_nodes = [Node {
            device: 0,
            op,
            after: &[],
        }];
        let mut final_step = Step::<1>::new(95, &final_nodes, &boundary).unwrap();
        assert_eq!(
            final_step.post_ready(&mut [slot.device.as_mut().unwrap()]),
            Ok(1)
        );
        assert!(slot.device.as_mut().unwrap().poll().unwrap().is_none());
        final_step.cancel();
        assert_eq!(final_step.status(), Status::Draining);
        assert!(slot.device.as_mut().unwrap().clear_prepared().is_err());
        unsafe { signal.get().write_volatile(91) };
        final_step
            .complete(0, slot.device.as_mut().unwrap().poll().unwrap().unwrap())
            .unwrap();
        assert_eq!(final_step.status(), Status::Cancelled);
        slot.device.as_mut().unwrap().clear_prepared().unwrap();
        slot.storage = Some(window.into_storage());
        assert_eq!(slot.requests[0].as_ref().unwrap().frontier, start + rows);
        assert_eq!(slot.requests[0].as_ref().unwrap().bank, Some(selected));
    }
    let composition = slot.composition.take().unwrap();
    let native = slot.native_execution.take();
    drop(slot);
    if let Some(native) = native {
        // Emulate landed residency metadata after the actual Step drained.
        // Cache tensor contents are not executed/asserted by this host fixture.
        let role = model.live().residency;
        let table = native
            .port_host(crate::flash::Role {
                va: role.va,
                bytes: role.bytes,
            })
            .unwrap()
            .unwrap()
            .cast::<i32>();
        unsafe {
            table.write(-1);
            table.add(g.experts as usize - 1).write(0);
        }
        let mut kept = cache_entries.clone();
        unsafe { native.retain_cache_entries(&model, &mut kept) }.unwrap();
        assert_eq!(kept[0], g.experts - 1);
        assert_eq!(&kept[1..], &cache_entries[1..]);
        unsafe {
            model.release_native_live();
            native
                .bind_window_ports(
                    &model,
                    &composition,
                    modelos_core::model::Cache {
                        va: cache_base,
                        blob: model.live().plan.cache_blob,
                        slots,
                    },
                    slots,
                    &kept,
                )
                .unwrap();
        }
        let role = model.live().residency;
        let rebound = native
            .port_host(crate::flash::Role {
                va: role.va,
                bytes: role.bytes,
            })
            .unwrap()
            .unwrap()
            .cast::<i32>();
        assert_eq!(unsafe { rebound.read() }, -1);
        assert_eq!(unsafe { rebound.add(g.experts as usize - 1).read() }, 0);
    }
    drop(second_bank);
    drop(bank);
    drop(mappings);
    let immutable_address = model.prompt().weights().global(0).unwrap().native;
    unsafe {
        model.release_native_live();
        model.release_native_state();
        model.prompt().weights().release();
    }
    if owned {
        let weights = model.prompt().weights();
        assert_eq!(weights.global(0).unwrap().native, 0);
        // A retained wake reborrows the same fenced mappings after park
        // cleared the runtime, without remapping or fabricating addresses.
        let binding = unsafe {
            modelos_core::image::TensorBinding::after_residency(
                model.image().tensors,
                &tensor_views,
            )
        }
        .unwrap();
        unsafe { weights.bind(binding) }.unwrap();
        assert_eq!(weights.global(0).unwrap().native, immutable_address);
        unsafe { weights.release() };
    }
    assert!(!model.has_native_live());
    assert_eq!(model.live().roles.tok.va, original_live_tokens);
    for map in fresh_kv
        .into_iter()
        .chain(fresh_destination)
        .chain(fresh_source)
    {
        owner.retire(map);
    }
    if let Some(l) = fresh_layout {
        unsafe { dealloc(fresh_cpu.unwrap(), l.metadata) }
    }
    if let Some(map) = pool_mapping {
        owner.retire(map);
    }
    drop(pool);
    owner.retire(command);
    owner.retire(local_map);
    owner.retire(cache);
    drop(tensor_views);
    if owned {
        assert_eq!(model.prompt().weights().global(0).unwrap().native, 0);
    }
    for alias in aliases {
        owner.unmap(alias);
    }
    for mapping in placed.into_iter().chain(originals).chain(code) {
        owner.retire(mapping);
    }
    if let Some(map) = mtp_device {
        owner.retire(map);
    }
    if let Some(map) = mtp_host {
        owner.retire(map);
    }
    if let Some(allocation) = mtp_allocation {
        unsafe { dealloc(mtp_cpu.unwrap(), allocation) };
    }
    if let Some(map) = native_device {
        owner.retire(map);
    }
    if let Some(map) = native_host {
        owner.retire(map);
    }
    if let (Some(cpu), Some(layout)) = (native_cpu, native_allocation) {
        unsafe { dealloc(cpu, layout) };
    }
    owner.retire(host);
    owner.retire(arena);
    unsafe {
        dealloc(cpu, allocation);
        dealloc(command_cpu, command_layout);
    }
}

#[path = "../../../../tests/support/flash_catalogue.rs"]
mod catalogue;
#[test]
fn native_body_uses_the_same_step_sources_join_and_drain_controller() {
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(|| {
            prefix_body(false, false, false, false, 0, Some(1));
            prefix_body(false, false, false, false, 0, Some(3));
            // Full and short groups retain the same recorded commands.
            prefix_body(false, false, false, false, 0, Some(5));
            prefix_body(false, true, false, true, 0, Some(3));
            prefix_body(false, false, true, true, 0, Some(1));
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn native_mixed_sources_keep_actual_resident_and_probe_targets() {
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(|| {
            // Single-row decode has only one Expert group; its initial fill
            // must already overlap shared work, without a following group.
            prefix_body(false, false, false, true, 0, Some(1));
            prefix_body(false, false, false, true, 0, Some(3));
            // Source-free intervals between actual fills must not create an
            // empty CPU Op, claim, COPY or extra ownership requirement.
            prefix_body(false, false, false, true, 0, Some(5));
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn native_cpu_only_sources_overlap_shared_work_and_drain_in_either_order() {
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(|| {
            prefix_body_sources(
                false,
                false,
                false,
                true,
                0,
                Some(1),
                None,
                false,
                true,
                false,
                SourceCase::CpuOnly,
            )
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn native_final_group_prefetches_the_first_cpu_expert_without_reposting_its_source() {
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(|| {
            prefix_body_sources(
                false,
                false,
                false,
                true,
                0,
                Some(1),
                None,
                false,
                true,
                false,
                SourceCase::CpuTail,
            )
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn native_window_suffix_uses_one_step_for_commit_catchup_and_draft_chain() {
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(|| {
            prefix_body_with_tail(
                true,
                false,
                false,
                false,
                0,
                Some(3),
                Some(TailCase {
                    known: false,
                    drafts: 4,
                    keep: 2,
                    mtp: true,
                }),
                false,
            );
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn native_owned_state_restores_after_abort_and_publishes_consumed_inputs() {
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(|| {
            prefix_body_with_tail(
                true,
                false,
                false,
                false,
                0,
                Some(3),
                Some(TailCase {
                    known: false,
                    drafts: 2,
                    keep: 2,
                    mtp: true,
                }),
                true,
            );
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn native_owned_prompt_initializes_only_after_reset_and_keeps_known_inputs() {
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(|| {
            prefix_body_with_tail(
                false,
                false,
                false,
                false,
                0,
                Some(3),
                Some(TailCase {
                    known: true,
                    drafts: 0,
                    keep: 3,
                    mtp: true,
                }),
                true,
            );
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn native_owned_without_mtp_commits_known_rows_and_recovers_after_abort() {
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(|| {
            prefix_body_with_tail(
                false,
                false,
                false,
                false,
                0,
                Some(3),
                Some(TailCase {
                    known: true,
                    drafts: 0,
                    keep: 3,
                    mtp: false,
                }),
                true,
            );
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn native_owned_prefix_without_mtp_keeps_running_versions_and_final_sampling_row() {
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(|| {
            prefix_body_configured(
                false, false, false, false, 0, None, None, true, false, false,
            );
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn native_owned_prefix_publishes_lineage_only_after_e9_and_preserves_held_answers() {
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(|| {
            prefix_body_with_tail(false, false, false, false, 0, None, None, true);
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn native_banked_round_restores_all_banks_and_retires_mixed_held_work_after_release() {
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(|| {
            prefix_body_configured(
                false,
                false,
                false,
                false,
                0,
                Some(3),
                Some(TailCase {
                    known: true,
                    drafts: 0,
                    keep: 3,
                    mtp: false,
                }),
                true,
                false,
                true,
            );
        })
        .unwrap()
        .join()
        .unwrap();
}

// Actual queues/Programs/Step continuation; only integer route and head
// readbacks/completions are supplied. No device arithmetic is emulated.
#[allow(clippy::too_many_arguments)]
fn drive_banked<'a>(
    slot: &mut FlashSlot<'a>,
    batch: &'a [Work],
    serial: u64,
    filler: &crate::flash::walk::Filler,
    copy_port: &mut CopyPort<'a>,
    signal: &core::cell::UnsafeCell<u32>,
    cpu: *mut u8,
    host_va: u64,
    cancel: Option<super::Phase>,
    reuse: bool,
) {
    let early_release = serial == 202 && slot.model().composed_draft_declared().unwrap();
    let replacement = Work {
        handle: modelos_core::Handle {
            slot: 2,
            generation: if reuse && slot.model().composed_draft_declared().unwrap() {
                4
            } else {
                2
            },
        },
        request: 33,
        position: 0,
        token: 91,
        count: 1,
    };
    let mut nodes = [Node {
        device: 0,
        op: Op::Gpu {
            program: 0,
            segment: 0,
            bindings: 0,
        },
        after: &[],
    }; 2];
    Runtime::prepare(slot, modelos_core::Phase::Decode, batch, serial, &mut nodes).unwrap();
    let expected_rows = slot.native.as_ref().unwrap().rows;
    assert_eq!(expected_rows, if reuse { 1 } else { 2 });
    let mut step = Step::<8192>::open(serial, batch).unwrap();
    step.append(nodes[0]).unwrap();
    let mut queue = CpuQueue::<1>::new();
    let (mut device, mut worker) = queue.split().unwrap();
    let mut completed = 0;
    let mut count = 1;
    let (mut resets, mut saves, mut restores, mut routes, mut commits) = (0, 0, 0, 0, 0);
    let mut first_write = false;
    let mut fronts = 0;
    let mut checkpoint_copies = 0;
    loop {
        let mut copies = 0;
        assert_eq!(
            step.post_ready(&mut [slot.device.as_mut().unwrap(), &mut device]),
            Ok(count)
        );
        let phase = slot.native.as_ref().unwrap().phase;
        let cancel_now = cancel == Some(phase)
            && (phase != super::Phase::ConversationSave
                || slot.native.as_ref().unwrap().conversation_next == 2);
        if cancel_now {
            step.cancel();
        }
        if count == 2 {
            assert!(worker.run_one(&mut Source(filler)));
            step.complete(1, device.poll().unwrap().unwrap()).unwrap();
            assert!(!step.is_drained());
            assert!(slot.device.as_mut().unwrap().poll().unwrap().is_none());
            copies += append_prompt_copy(slot, &mut step, &mut device, copy_port);
        }
        if nodes[0].device == 1 {
            assert!(worker.run_one(&mut Source(filler)));
            step.complete(1, device.poll().unwrap().unwrap()).unwrap();
            copies += append_prompt_copy(slot, &mut step, &mut device, copy_port);
        } else {
            assert!(slot.device.as_mut().unwrap().poll().unwrap().is_none());
            match phase {
                super::Phase::Prelude => {
                    resets += 1;
                    first_write = true;
                }
                super::Phase::ConversationSave => {
                    checkpoint_copies += 1;
                    assert!(slot.program.as_ref().unwrap().recording().copies >= 38);
                    let r = slot.native.as_ref().unwrap();
                    let keys: std::vec::Vec<_> = r
                        .conversation_saves
                        .iter()
                        .flatten()
                        .map(|s| s.checkpoint())
                        .collect();
                    if checkpoint_copies == 2 {
                        assert_eq!(keys.len(), 2);
                        assert_ne!(keys[0].slot, keys[1].slot);
                    }
                    assert_eq!(
                        slot.conversation.as_ref().unwrap().retained().count(),
                        0,
                        "both cuts remain pending until the whole Step retires"
                    );
                }
                super::Phase::NativeSave => saves += 1,
                super::Phase::NativeRestore => {
                    assert!(!first_write);
                    restores += 1;
                }
                super::Phase::Route => {
                    routes += 1;
                    let c = slot.composition.unwrap();
                    let experts = slot.model().experts().experts() as usize;
                    unsafe {
                        for i in 0..experts {
                            c.host_pointer(HostBuffer::Counts)
                                .cast::<u32>()
                                .add(i)
                                .write(0);
                            c.host_pointer(HostBuffer::Order)
                                .cast::<u32>()
                                .add(i)
                                .write(experts as u32);
                            c.host_pointer(HostBuffer::Bounds)
                                .cast::<i32>()
                                .add(i)
                                .write(0);
                        }
                        c.host_pointer(HostBuffer::Bounds)
                            .cast::<i32>()
                            .add(experts)
                            .write(0);
                        for i in 0..3 {
                            c.host_pointer(HostBuffer::Order)
                                .cast::<u32>()
                                .add(experts + i)
                                .write(0);
                        }
                    }
                }
                super::Phase::Head => {
                    let r = slot.native.as_ref().unwrap();
                    let window = r.window.unwrap();
                    let (address, bytes) = window
                        .head_places(slot.composition.unwrap())
                        .live(0, crate::flash::vocabulary::NATIVE_TARGET_IDS)
                        .unwrap();
                    assert_eq!(bytes, u64::from(expected_rows) * 4);
                    for row in 0..expected_rows {
                        unsafe {
                            cpu.add((address - host_va) as usize)
                                .cast::<i32>()
                                .add(row as usize)
                                .write(777);
                        }
                    }
                }
                super::Phase::NativeFront => {
                    fronts += 1;
                    let r = slot.native.as_ref().unwrap();
                    let p = r.banked.as_ref().unwrap();
                    let g = p.groups[p.cursor].unwrap();
                    assert_eq!(
                        r.native_tail
                            .as_ref()
                            .unwrap()
                            .frame
                            .as_ref()
                            .unwrap()
                            .work()[0]
                            .position,
                        g.work.position + p.front
                    );
                }
                super::Phase::NativeDraft => {
                    panic!("ordinary batch did not request speculative proposals")
                }
                super::Phase::NativeCommit => {
                    commits += 1;
                    assert_eq!(
                        slot.program.as_ref().unwrap().recording().kernels,
                        if reuse { 86 } else { 171 }
                    );
                }
                _ => {}
            }
            if phase == super::Phase::Head && early_release {
                slot.release(batch[1]).unwrap();
                slot.reserve(replacement, &[91, 92, 93], 1).unwrap();
            }
            unsafe {
                slot.program.as_ref().unwrap().storage.signal_cpu.get().write_volatile(91)
            };
            step.complete(0, slot.device.as_mut().unwrap().poll().unwrap().unwrap())
                .unwrap();
        }
        collect_prompt_copy(slot, &mut step, copy_port);
        completed += count + copies;
        if cancel_now {
            assert!(step.is_drained());
            break;
        }
        let stage = slot
            .continue_round(serial, completed, &mut nodes)
            .unwrap_or_else(|e| {
                panic!(
                    "group phase{phase:?} layer{}: {e:?}",
                    slot.native.as_ref().unwrap().layer
                )
            });
        if stage.sealed {
            step.seal().unwrap();
            break;
        }
        count = stage.nodes;
        assert!(count > 0);
        for &node in &nodes[..count] {
            step.append(node).unwrap();
        }
    }
    assert!(step.is_drained());
    if cancel.is_none() {
        assert_eq!(routes, slot.model().experts().layers());
        assert_eq!(commits, 1);
    }
    if cancel.is_none() {
        assert_eq!(
            fronts,
            if slot.model().composed_draft_declared().unwrap() {
                expected_rows
            } else {
                0
            }
        );
    }
    if serial == 202 {
        assert_eq!(checkpoint_copies, 2);
        assert_eq!(restores, 2);
        assert_eq!((resets, saves), (2, 2));
    }
    if reuse {
        slot.release(batch[1]).unwrap();
        slot.reserve(replacement, &[91, 92, 93], 1).unwrap();
    }
    let mut output = [0xdeadbeef; 2];
    slot.retire(unsafe { step.retirement() }.unwrap(), &mut output)
        .unwrap();
    if cancel.is_some() {
        assert_eq!(slot.conversation.as_ref().unwrap().retained().count(), 0);
        if cancel == Some(super::Phase::ConversationSave) {
            assert_eq!(checkpoint_copies, 2);
        }
        assert_eq!(output, [0xdeadbeef; 2]);
        assert!(slot.requests.iter().flatten().all(|r| r.frontier == 0));
    } else {
        assert_eq!(slot.conversation.as_ref().unwrap().retained().count(), 2);
        let key = slot
            .conversation
            .as_ref()
            .unwrap()
            .retained()
            .find(|k| k.bank == 1)
            .unwrap();
        assert_eq!(
            unsafe {
                slot.native_execution
                    .unwrap()
                    .conversation()
                    .tokens(key.slot)
            }
            .unwrap(),
            &[21]
        );
        assert_eq!(output, if reuse { [12, 777] } else { [12, 22] });
        let frame = slot.native_execution.unwrap();
        assert!(frame.saved().is_none());
        assert_eq!(frame.version(0).unwrap().position, 1);
        assert_eq!(
            frame.version(1).unwrap().position,
            if reuse { 2 } else { 1 }
        );
        if reuse || early_release {
            let request = slot.requests[slot.slot(replacement).unwrap()]
                .as_ref()
                .unwrap();
            assert_eq!(request.frontier, 0);
            assert_eq!(request.bank, None);
            assert_eq!(&request.prompt[..3], &[91, 92, 93]);
        }
    }
}

#[test]
fn native_banked_round_catches_each_drafter_up_without_enabling_batch_speculation() {
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(|| {
            prefix_body_configured(
                false,
                false,
                false,
                false,
                0,
                Some(3),
                Some(TailCase {
                    known: true,
                    drafts: 0,
                    keep: 3,
                    mtp: true,
                }),
                true,
                true,
                true,
            );
        })
        .unwrap()
        .join()
        .unwrap();
}

// The bank1 turn checkpoint supplies the actual copy-only prefix on the SAME
// Step. Cancelling and retrying it preserve its key and the other bank.
fn drive_banked_restore<'a>(
    slot: &mut FlashSlot<'a>,
    batch: &'a [Work],
    signal: &core::cell::UnsafeCell<u32>,
) {
    let old: std::vec::Vec<_> = slot.requests.iter().flatten().map(|r| r.work).collect();
    for work in old {
        slot.release(work).unwrap();
    }
    slot.reserve(batch[0], &[21, 99, 100], 1).unwrap();
    assert_eq!(slot.resumed(batch[0]), 1);
    let key = slot.restore_needed.unwrap();
    assert_eq!((key.bank, key.version.position), (1, 1));
    let sibling = slot.native_execution.unwrap().version(0);
    let before = unsafe {
        slot.native_execution
            .unwrap()
            .version_record(1)
            .unwrap()
            .read()
    };
    let mut nodes = [Node {
        device: 0,
        op: Op::Gpu {
            program: 0,
            segment: 0,
            bindings: 0,
        },
        after: &[],
    }; 2];
    for (serial, cancel) in [(205, true), (206, false)] {
        let n = slot
            .prepare(modelos_core::Phase::Decode, batch, serial, &mut nodes)
            .unwrap();
        assert_eq!(n, 1);
        assert_eq!(slot.program.as_ref().unwrap().recording().copies, 50);
        assert!(slot.version(batch[0]).unwrap().valid == 0);
        let mut step = Step::<8>::open(serial, batch).unwrap();
        step.append(nodes[0]).unwrap();
        assert_eq!(
            step.post_ready(&mut [slot.device.as_mut().unwrap()])
                .unwrap(),
            1
        );
        assert!(slot.device.as_mut().unwrap().poll().unwrap().is_none());
        if cancel {
            step.cancel();
        }
        unsafe { signal.get().write_volatile(91) };
        step.complete(0, slot.device.as_mut().unwrap().poll().unwrap().unwrap())
            .unwrap();
        if cancel {
            assert!(step.is_drained());
            slot.retire(unsafe { step.retirement() }.unwrap(), &mut [0]).unwrap();
            assert_eq!(slot.restore_needed, Some(key));
            assert_eq!(
                unsafe {
                    slot.native_execution
                        .unwrap()
                        .version_record(1)
                        .unwrap()
                        .read()
                },
                before
            );
        } else {
            let stage = slot.continue_round(serial, 1, &mut nodes).unwrap();
            assert_eq!((stage.nodes, stage.sealed), (1, false));
            assert_eq!(slot.restore_needed, None);
            let current = slot.native_execution.unwrap().version(1).unwrap();
            assert_eq!(
                (current.position, current.history, current.epoch),
                (1, [-1, 21], before.epoch + 1)
            );
            assert_eq!(slot.native.as_ref().unwrap().phase, super::Phase::Inputs);
            // Stop before the ordinary producer posts any new state writes.
            step.append(nodes[0]).unwrap();
            step.cancel();
            assert!(step.is_drained());
            slot.retire(unsafe { step.retirement() }.unwrap(), &mut [0]).unwrap();
        }
        assert_eq!(slot.native_execution.unwrap().version(0), sibling);
        assert!(slot
            .conversation
            .as_ref()
            .unwrap()
            .retained()
            .any(|k| k == key));
    }
    slot.release(batch[0]).unwrap();
}
