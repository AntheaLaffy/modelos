// SPDX-License-Identifier: MIT
//! Body read, upload and backing ownership with emulated device completions.
use super::*;
extern crate std;

mod paths {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../tests/support/paths.rs"
    ));
    extern crate std;
}
use crate::disk::weights::FRONT;
use crate::image::FileRange;

#[test]
fn activation_returns_its_copy_loan_and_compute_context_only_after_the_final_fence() {
    use crate::gpu::{copy::tests::{pool, Registers, support}, channel::Engine,
        device::mover::Mover, program::CopyOperands};
    use crate::memory::state::transfer::MappedRange;
    use alloc::boxed::Box;
    use core::cell::UnsafeCell;
    let _host = objects::HostPool::new(1 << 20);
    let source = unsafe { MemoryRegion::allocate(crate::memory::Kind::Program, 4096, 4096).unwrap() };
    let pin = Box::leak(Box::new(unsafe { objects::with_memory(|m| m.pin(source.object())).unwrap() }));
    let mut owner = support::Owner::new();
    let mapping = Box::leak(Box::new(owner.map_in(Tier::Ram, 0x10000, 4096)));
    let list = Box::leak(Box::new([CopyOperands { source: 0x20000, destination: 0x30000, bytes: 1024 }]));
    let movement = Box::leak(Box::new(Move::EMPTY.listed(list.as_ptr() as u64, 1)));
    for independent in [true, false] { unsafe {
        let pool = pool();
        pool.set_table(crate::gpu::copy::Table { independent });
        let push = MappedRange::new(mapping, 0, 192);
        let signal = MappedRange::new(mapping, 256, 4);
        let done = Box::leak(Box::new(UnsafeCell::new(0)));
        let mover = Mover::bind(Registers::channel(Engine::Compute, 0),
            (push, Box::leak(Box::new([0; 48]))), (signal, done));
        let mut body = Body::empty(SourceDisk::without_io_fixture(4096), pin, 7, 1, 0);
        body.attach_gpu(mover, pool).ok().unwrap();
        assert_eq!(body.copy.is_some(), independent);
        for last in [false, true] {
            body.step.as_mut().unwrap().step.append(Node { device: 0, op: Op::Move { plan: movement }, after: 0 }).unwrap();
            if last { body.seal_gpu().unwrap(); }
            body.step.as_mut().unwrap().poll(&mut [body.gpu.as_mut().unwrap()]).unwrap();
            assert!(body.take_gpu_step().unwrap().is_none());
            if independent { assert!(pool.take_matching(true, |t| t.id == 2).is_none()); }
            done.get().write_volatile(1);
            body.step.as_mut().unwrap().poll(&mut [body.gpu.as_mut().unwrap()]).unwrap();
            if !last {
                assert!(body.take_gpu_step().unwrap().is_none(), "Upload cannot release an open activation");
                let device = body.gpu.take().unwrap().into_device().ok().unwrap();
                body.gpu = Some(Mover::with_device(device, (push, Box::leak(Box::new([0; 48]))), (signal, done)));
            }
        }
        let (device, step) = body.take_gpu_step().unwrap().unwrap();
        assert_eq!((step.step.id(), device.channel().engine(), device.channel().put()), (7, Engine::Compute, if independent { 0 } else { 2 }));
        let returned = pool.take_matching(true, |t| t.id == 2).unwrap();
        returned.release().ok().unwrap();
    } }
    unsafe { objects::with_memory(|m| m.unpin(core::ptr::read(pin))); source.retire().ok().unwrap(); }
}

#[test]
fn streamed_reads_bound_ram_and_keep_backing_until_its_mapping_pin_leaves() {
    let _pool = objects::HostPool::new(32 << 20);
    unsafe {
        let source = MemoryRegion::allocate(crate::memory::Kind::Program, 4096, 4096).unwrap();
        let lease = objects::with_memory(|m| m.pin(source.object())).unwrap();
        let lease = alloc::boxed::Box::into_raw(alloc::boxed::Box::new(lease));
        let mut body = Body::empty(SourceDisk::without_io_fixture(4096), &*lease, 1, 1, 0);
        body.arenas.resize_with(2, Arena::default);
        let mut reads = alloc::vec::Vec::new();
        for index in 0..3 {
            let buffer = MemoryRegion::allocate(crate::memory::Kind::Program, 4096, 4096).unwrap();
            let mut read = one_read(buffer, 21, 700, 1024);
            MemoryRegion::retire_slot(&mut read.buffer).unwrap();
            read.arena = 1;
            read.destination = BANK_ALIGN + 17 + index * 700;
            reads.push(read);
        }
        body.reads = reads.as_mut_ptr();
        body.count = reads.len();
        body.prepared = reads.len();
        assert!(body.prepare_streamed_read(0).unwrap());
        assert!(body.prepare_streamed_read(1).unwrap());
        assert!(!body.prepare_streamed_read(2).unwrap());
        assert!(body.read_source(0).is_none(), "an unfinished disk read has no upload source");
        let buffer = reads[0].buffer.as_ref().unwrap();
        assert_eq!(buffer.bytes(), BANK_ALIGN);
        ptr::write_bytes(buffer.pointer().add(21), 0x6b, 700);
        let id = buffer.object();
        let mapping_pin = objects::with_memory(|m| m.pin(id)).unwrap();
        reads[0].finished = true; // Emulated disk fence.
        let part = body.read_source(0).unwrap();
        assert_eq!(part.offset(), 21);
        assert_eq!(part.bytes(), &[0x6b; 700]);
        assert_eq!(body.streamed_read(0), Some((1, 17)));
        assert_eq!(body.release_read(0), Err(Error::Engine));
        assert_eq!(reads[0].buffer.as_ref().unwrap().object(), id);
        assert!(!body.prepare_streamed_read(2).unwrap());
        objects::with_memory(|m| m.unpin(mapping_pin)); // Emulated MMU retirement.
        body.release_read(0).unwrap();
        assert!(objects::with_memory(|m| m.get(id)).is_err());
        assert!(body.prepare_streamed_read(2).unwrap());
        for index in 0..3 { body.release_read(index).unwrap(); }
        drop(body);
        objects::with_memory(|m| m.unpin(*alloc::boxed::Box::from_raw(lease)));
        source.retire().ok().unwrap();
    }
}

#[test]
fn retiring_a_graph_body_releases_unuploaded_read_buffers() {
    let _pool = objects::HostPool::new(32 << 20);
    unsafe {
        let source = MemoryRegion::allocate(crate::memory::Kind::Program, 4096, 4096).unwrap();
        let lease = alloc::boxed::Box::into_raw(alloc::boxed::Box::new(
            objects::with_memory(|m| m.pin(source.object())).unwrap()));
        let mut body = Body::empty(SourceDisk::without_io_fixture(4096), &*lease, 1, 1, 0);
        let buffer = MemoryRegion::allocate(crate::memory::Kind::Program, 4096, 4096).unwrap();
        let id = buffer.object();
        let mut read = one_read(buffer, 0, 700, 1024);
        body.reads = &mut read;
        body.count = 1;
        body.prepared = 1;
        // No native directory: a graph read may fail before Upload consumes it.
        assert!(!body.retire().unwrap());
        assert!(read.buffer.is_none());
        assert!(objects::with_memory(|m| m.get(id)).is_err());
        assert!(body.retire().unwrap());
        objects::with_memory(|m| m.unpin(*alloc::boxed::Box::from_raw(lease)));
        source.retire().ok().unwrap();
    }
}

#[test]
fn owned_pieces_and_alias_arenas_drain_only_their_exact_step_and_preserve_payload() {
    use super::*;
    use crate::resources::{Completion, Posted, Ticket};
    let _pool = objects::HostPool::new(12288 * 8);
    struct Disk {
        ticket: Option<Ticket>,
    }
    impl Device for Disk {
        fn post(&mut self, ticket: Ticket, op: &Op<'_>, batch: &[crate::Work]) -> Result<Posted> {
            assert!(batch.is_empty());
            let Op::Move { plan } = op else {
                return Err(Error::Invalid);
            };
            unsafe {
                let (list, count) = plan.list();
                if count == 0 {
                    ptr::copy_nonoverlapping(plan.object().location.address as *const u8,
                        plan.destination().address as *mut u8, plan.object().bytes as usize);
                } else {
                    for copy in core::slice::from_raw_parts(list as *const crate::gpu::program::CopyOperands, count as usize) {
                        ptr::copy_nonoverlapping(copy.source as *const u8, copy.destination as *mut u8, copy.bytes as usize);
                    }
                }
            }
            self.ticket = Some(ticket);
            Ok(Posted::Accepted)
        }
        fn poll(&mut self) -> Result<Option<Completion>> {
            Ok(self.ticket.take().map(|ticket| Completion { ticket, result: Ok(()), busy_ns: 0 }))
        }
    }
    for (leading, logical) in [(0, 512), (0, 1), (21, 700), (511, 1), (511, 700)] {
      for (owned, weight) in [(true, false), (false, false), (true, true), (false, true)] {
        unsafe {
            let source = MemoryRegion::allocate(crate::memory::Kind::Program, 4096, 512).unwrap();
            let target = MemoryRegion::allocate(crate::memory::Kind::Program, 4096, 512).unwrap();
            for i in 0..4096 {
                *source.pointer().add(i) = (i % 251 + 1) as u8;
            }
            ptr::write_bytes(target.pointer(), 0x5a, 4096);
            let transfer = Plan::of(FileRange { offset: leading as u64, bytes: logical }).transfer;
            let mut read = one_read(target, leading, logical as usize, transfer);
            let lease = alloc::boxed::Box::into_raw(alloc::boxed::Box::new(
                objects::with_memory(|m| m.pin(source.object())).unwrap()));
            let mut body = Body::empty(SourceDisk::without_io_fixture(4096), &*lease, 1, 1, 0);
            read.weight = weight;
            read.arena = 1;
            if weight {
                let mut disk = SourceDisk::without_io_fixture(4096);
                body.read_lanes[1] = Some(ReadLanes::new(3, 1));
                disk._pin = Some(objects::with_memory(|m| m.pin(source.object())).unwrap());
                body.weight_disk = Some(disk);
            }
            body.arenas.resize_with(2, Arena::default);
            if !owned {
                body.arenas[1].buffer = read.buffer.take();
                read.destination = 256 + leading as u64;
            }
            let target = read.buffer.as_ref().or(body.arenas[1].buffer.as_ref()).unwrap();
            let payload = if owned { leading } else { 256 + leading };
            source.pointer().add(4092).cast::<u32>().write(0);
            let copies: alloc::vec::Vec<_> = crate::gpu::program::zero_copies(
                source.address() + 4092, target.address() + payload as u64, logical + 13, 4).collect();
            let movement = Move::EMPTY.listed(copies.as_ptr() as u64, copies.len() as u32);
            let zero = Read { buffer: None, arena: 0, destination: 0,
                source: FileRange { offset: 0, bytes: logical + 13 }, plan: Plan::of(FileRange { offset: 0, bytes: logical + 13 }),
                zero: true, weight: false, finished: false };
            let mut reads = [zero, read];
            body.reads = reads.as_mut_ptr();
            body.count = 2;
            body.prepared = 2;
            let read = &mut *body.reads.add(1);
            body.step = Some(StepTicket::new(Step::open(29, &[]), (), None));
            body.append_ready().unwrap();
            assert_eq!(body.step.as_ref().unwrap().step.node_count(), 0, "payload waits for Zero");
            let node = body.step.as_mut().unwrap().step.append(Node { device: 0, op: Op::Move { plan: &*ptr::addr_of!(movement) }, after: 0 }).unwrap();
            let mut disks: [Disk; 4] = core::array::from_fn(|_| Disk { ticket: None });
            let mut ports = disks.each_mut().map(|disk| disk as &mut dyn Device);
            body.step.as_mut().unwrap().poll(&mut ports).unwrap();
            body.finish_fenced(5).unwrap();
            assert_eq!(body.current, 0);
            body.step.as_mut().unwrap().poll(&mut ports).unwrap();
            (*body.reads).finished = body.gpu_node_done(node);
            body.finish_fenced(6).unwrap();
            assert_eq!(body.current, 1);
            body.append_ready().unwrap();
            body.step.as_mut().unwrap().step.post_ready(&mut ports).unwrap();
            assert_eq!(body.step.as_ref().unwrap().step.status(), Status::Running);
            body.finish_fenced(10).unwrap();
            assert_eq!(body.current, 1);
            assert_eq!(body.piece(0, 0).ok().map(|p| p.1.is_some()), owned.then_some(false));
            assert!(body.read_lanes[usize::from(weight)].as_ref().unwrap().busy());
            let target = read.buffer.as_ref().or(body.arenas[1].buffer.as_ref()).unwrap();
            if !owned && leading != 0 {
                assert_ne!(*target.pointer().add(256), 0x5a,
                    "accepted data cannot restore alias neighbours before its fence");
            }
            body.step.as_mut().unwrap().poll(&mut ports).unwrap();
            body.finish_fenced(20).unwrap();
            assert_eq!(body.current, 2);
            assert_eq!(body.piece(0, 0).ok().map(|p| p.1.is_some()), owned.then_some(true));
            assert!(!body.read_lanes[usize::from(weight)].as_ref().unwrap().busy());
            assert_eq!(body.read_bytes, transfer);
            if owned { assert_eq!(body.piece(0, 0).unwrap().0, read.buffer.as_ref().unwrap().object()); assert_eq!(body.read_source(1).unwrap().bytes().len(), logical as usize); }
            body.finish_fenced(30).unwrap();
            assert_eq!(body.read_bytes, transfer, "a completion is consumed exactly once");
            assert_eq!(body.step.as_ref().unwrap().step.status(), Status::Ready);
            assert!(body.take_gpu_step().unwrap().is_none());
            body.seal_gpu().unwrap();
            body.seal_gpu().unwrap();
            assert_eq!(body.step.as_ref().unwrap().step.status(), Status::Complete);
            let target = read.buffer.as_ref().or(body.arenas[1].buffer.as_ref()).unwrap();
            let payload = if owned { leading } else { 256 + leading };
            assert_eq!(
                core::slice::from_raw_parts(target.pointer().add(payload), logical as usize),
                core::slice::from_raw_parts(source.pointer().add(leading), logical as usize)
            );
            if !owned {
                assert!(core::slice::from_raw_parts(target.pointer(), payload)
                    .iter().all(|v| *v == 0x5a));
                let end = payload + logical as usize;
                assert_eq!(core::slice::from_raw_parts(target.pointer().add(end), 13), &[0; 13]);
                assert!(core::slice::from_raw_parts(target.pointer().add(end + 13), 4096 - end - 13)
                    .iter().all(|v| *v == 0x5a));
            }
            body.step = None;
            let id = target.object();
            let extra = objects::with_memory(|m| m.pin(id)).unwrap();
            let slot = if owned { &mut read.buffer } else { &mut body.arenas[1].buffer };
            assert!(MemoryRegion::retire_slot(slot).is_err());
            assert_eq!(slot.as_ref().unwrap().object(), id);
            objects::with_memory(|m| m.unpin(extra));
            MemoryRegion::retire_slot(slot).unwrap();
            assert!(slot.is_none());
            if let Some(disk) = body.weight_disk.as_mut() { disk.retire().unwrap(); }
            drop(body);
            objects::with_memory(|m| m.unpin(*alloc::boxed::Box::from_raw(lease)));
            assert!(source.retire().is_ok());
        }
      }
    }
}


#[test]
fn graph_cache_layout_survives_fragmented_ram_admission_retries() {
    use crate::memory::tier::resident::{CacheChunk, Resident};
    use crate::memory::{Kind, ObjectMemory, Range, Tier};
    const L: u64 = 2 << 20;
    const GAP: u64 = 0xe0000000;
    const FREE: u64 = 0x2a693ad00;
    let mut memory = ObjectMemory::<32, 64>::new(75);
    memory
        .add_range(
            Tier::Ram,
            Range { address: L, bytes: 2 * GAP + L },
        )
        .unwrap();
    let left = memory.allocate(Kind::Program, Tier::Ram, GAP, L).unwrap();
    let barrier = memory.allocate(Kind::Program, Tier::Ram, L, L).unwrap();
    memory.free(left).unwrap();
    memory
        .add_range(
            Tier::Ram,
            Range { address: 32 << 30, bytes: GAP },
        )
        .unwrap();
    memory
        .add_range(
            Tier::Ram,
            Range { address: 48 << 30, bytes: FREE - 3 * GAP },
        )
        .unwrap();
    let arenas = [Arena { bytes: 0x149c00000, ..Arena::default() }];
    let requests = || super::graph_ram_requests(&arenas, &[0], MetadataLayout::new(1083, 0, true).unwrap().layout);
    assert_eq!(
        requests().map(|(bytes, _)| bytes).sum::<u64>(),
        0x149c00000 + MetadataLayout::new(1083, 0, true).unwrap().layout.size() as u64
    );
    assert_eq!(memory.stats(Tier::Ram).free_bytes, FREE);
    assert_eq!(memory.largest_free_aligned(Tier::Ram, L).unwrap(), GAP);
    let mut resident = Resident::new();
    for index in 0..50 {
        resident.push(CacheChunk {
            first: index as u32,
            slots: 1,
            offset: index as u64 * L,
            bytes: L,
        });
    }
    let before = memory.stats(Tier::Ram);
    for _ in 0..3 {
        // The retained cache declaration precedes each RAM admission attempt.
        assert_eq!(resident.wanted_chunks(), 50);
        assert!(memory
            .room_query([Tier::Ram], None, 0, requests().map(|ask| Ok((Tier::Ram, ask.into()))))
            .unwrap().is_some());
        assert_eq!(
            memory.stats(Tier::Ram),
            before,
            "a wait allocates no partial targets"
        );
        for i in 0..50 {
            assert_eq!(resident.target(i), Some((L, i as u64 * L)));
        }
    }
    // Reclaim the original neighbour: coalescing creates the arena's extent.
    memory.free(barrier).unwrap();
    assert!(!memory
        .room_query([Tier::Ram], None, 0, requests().map(|ask| Ok((Tier::Ram, ask.into()))))
        .unwrap().is_some());
    let mut targets = alloc::vec::Vec::new();
    for (bytes, alignment) in requests() {
        if bytes != 0 {
            targets.push(
                memory
                    .allocate(Kind::Program, Tier::Ram, bytes, alignment)
                    .unwrap(),
            );
        }
    }
    assert_eq!(resident.wanted_chunks(), 50);
    for target in targets {
        memory.free(target).unwrap();
    }
    assert_eq!(memory.stats(Tier::Ram).free_bytes, FREE + L);
}

/// Shipped CUBIN bodies follow the prompt table's original payload origin.
#[test]
fn the_shipped_modules_are_elf_bodies_at_the_prompt_origin() {
    extern crate std;
    // The Flash parts disk: `MODELOS_FLASH_PARTS` when set, else where
    // this Workspace's build writes it. A host without the disk cannot
    // run this check, and says so rather than passing quietly.
    let path = paths::flash_parts();
    let Ok(data) = std::fs::read(&path) else {
        std::eprintln!("skipping: no Flash parts disk at {}", path.display());
        return;
    };
    // The graph Image inside the parts container, found through the
    // container's own header rather than a literals pair: a second build
    // puts its directory elsewhere (the r10 G2 build: 790,163,968 B).
    let u64at = |o: usize| u64::from_le_bytes(data[o..o + 8].try_into().unwrap());
    let (at, span) = (u64at(48) as usize, u64at(56) as usize);
    let Some(image) = data.get(at..at + span) else {
        return;
    };
    let Ok(directory) = crate::image::Directory::parse(image) else {
        return;
    };
    // Where this Image's prompt part begins, independently of capture size.
    let base = directory.prompt_offset();
    // No ELF anywhere in the programs part: the container is not code,
    // so `bank index -> module` is not a division.
    let root = crate::image::Directory::directory_range(image, image.len() as u64).unwrap().offset;
    let programs = unsafe { crate::image::record::<u64>(image, root + 48) }.unwrap() as usize;
    assert_eq!(
        image[..programs]
            .windows(4)
            .filter(|w| *w == b"\x7fELF")
            .count(),
        0,
        "the programs container holds no ELF, so a bank is not a module"
    );
    let prompt = directory.part(crate::image::Part::Prompt).unwrap().unwrap();
    let word = |at| u32::from_le_bytes(prompt[at..at + 4].try_into().unwrap());
    let (modules, module_at) = (word(24), word(40));
    let mut end = 0;
    for index in 0..modules {
        let [offset, bytes]: [u64; 2] =
            unsafe { crate::image::record(prompt, module_at as u64 + index as u64 * 16) }
                .unwrap();
        if index != 0 {
            assert_eq!(offset, end, "module {index} follows the preceding body");
        }
        let body = base + offset;
        let rest = image
            .get(body as usize..(body + bytes) as usize)
            .expect("the module's complete body is inside the Image");
        assert!(
            crate::gpu::Cubin::parse(rest).is_ok(),
            "module {index} parses at the prompt part's own origin"
        );
        end = offset + bytes.next_multiple_of(8);
    }
    assert_eq!(
        end,
        prompt.len() as u64,
        "the last module ends the prompt payload"
    );
}
/// One read with its own backing, as a metadata stage stages it: no bank,
/// no arena, one `Move` from the queue's source to this buffer.
unsafe fn one_read(
    buffer: MemoryRegion<CoherentRam>,
    leading: usize,
    logical: usize,
    transfer: u64,
) -> Read {
    Read {
        buffer: Some(buffer),
        arena: PROGRAM,
        destination: 0,
        source: FileRange {
            offset: leading as u64,
            bytes: logical as u64,
        },
        plan: Plan { leading, logical, transfer },
        zero: false,
        weight: false,
        finished: false,
    }
}

mod staging_reservation_tests {
    use super::*;
    #[test]
    fn native_staging_reserves_its_shape_or_returns_every_unposted_piece() {
        unsafe {
            const M: u64 = 1 << 20;
            let _pool = objects::HostPool::new(64 * M as usize);
            let mut a = Some(MemoryRegion::allocate(crate::memory::Kind::Program, 16 * M, 2 * M).unwrap());
            let mut b = Some(MemoryRegion::allocate(crate::memory::Kind::Program, 16 * M, 2 * M).unwrap());
            let mut c = Some(MemoryRegion::allocate(crate::memory::Kind::Program, 16 * M, 2 * M).unwrap());
            let mut d = Some(MemoryRegion::allocate(crate::memory::Kind::Program, 8 * M, 2 * M).unwrap());
            MemoryRegion::retire_slot(&mut a).unwrap();
            MemoryRegion::retire_slot(&mut c).unwrap();
            let before = objects::with_memory(|m| m.stats(Tier::Ram));
            assert!(before.free_bytes >= 40 * M);
            assert!(
                objects::with_memory(|m| m.largest_free_aligned(Tier::Ram, 2 * M)).unwrap()
                    < 24 * M
            );
            let mut reads = [const { MaybeUninit::<Read>::uninit() }; 2];
            let reads = reads.as_mut_ptr().cast::<Read>();
            let mut prepared = 0;
            let mut waiting = None;
            let sources = [16 * M, 24 * M].map(|bytes| (0, FileRange { offset: 0, bytes }));
            assert!(!Body::reserve_pieces(
                reads, &mut prepared, &mut waiting, sources
            )
            .unwrap());
            assert_eq!(prepared, 0);
            assert_eq!(waiting.unwrap().size(), (24 * M) as usize);
            assert_eq!(
                objects::with_memory(|m| m.stats(Tier::Ram)),
                before,
                "the first admitted piece rolls back when the second cannot fit"
            );
            MemoryRegion::retire_slot(&mut b).unwrap();
            assert!(Body::reserve_pieces(
                reads, &mut prepared, &mut waiting, sources
            )
            .unwrap());
            assert!(waiting.is_none());
            assert_eq!(prepared, 2);
            let held = core::slice::from_raw_parts_mut(reads, prepared);
            assert_eq!(held.iter().map(|r| r.buffer.as_ref().unwrap().bytes()).sum::<u64>(), 40 * M);
            assert!(held.iter().all(|r| !r.finished && r.plan.logical as u64 == r.plan.transfer));
            assert!(matches!(
                objects::with_memory(|m| m.allocate(
                    crate::memory::Kind::KvBlock,
                    Tier::Ram,
                    24 * M,
                    2 * M
                )),
                Err(crate::memory::Error::NoSpace)
            ));
            assert!(held.iter().all(|r| objects::with_memory(|m| m.get(r.buffer.as_ref().unwrap().object())).is_ok()));
            // Admission already built the exact ordered transfer targets.
            assert_eq!(held[0].source.bytes, 16 * M);
            assert_eq!(held[1].source.bytes, 24 * M);
            for read in held { MemoryRegion::retire_slot(&mut read.buffer).unwrap(); }
            MemoryRegion::retire_slot(&mut d).unwrap();
        }
    }
}

mod metadata_admission_tests {
    extern crate std;
    use super::*;
    use std::io::{Read as _, Seek, SeekFrom};
    mod paths {
        extern crate std;
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/support/paths.rs"
        ));
    }
    #[test]
    fn a_cold_body_with_no_read_table_record_keeps_its_reader_and_retries_admission() {
        unsafe {
            let _host = objects::HostPool::new(64 << 20);
            let (directory, disk_bytes, _) = paths::image_directory(&paths::native_image("8b"));
            objects::with_memory(|memory| {
                memory.add_range(
                    Tier::Disk,
                    crate::memory::Range {
                        address: 0,
                        bytes: disk_bytes,
                    },
                )
            })
            .unwrap();
            let source_id = objects::with_memory(|memory| {
                memory.allocate(crate::memory::Kind::Tensor, Tier::Disk, disk_bytes, 512)
            })
            .unwrap();
            let pin = objects::with_memory(|memory| memory.pin(source_id)).unwrap();
            let source = alloc::boxed::Box::into_raw(alloc::boxed::Box::new(pin));
            let mut peers = alloc::vec::Vec::new();
            loop {
                match objects::with_memory(|memory| {
                    memory.allocate(crate::memory::Kind::Tensor, Tier::Ram, 4096, 4096)
                }) {
                    Ok(id) => peers.push(id),
                    Err(crate::memory::Error::Capacity) => break,
                    Err(error) => {
                        panic!("expected records, not physical bytes, to run out: {error:?}")
                    }
                }
            }
            let before = objects::with_memory(|m| (m.stats(Tier::Ram), m.occupancy()));
            assert!(before.0.free_bytes > 32 << 20);
            let parts = Parts {
                disk: crate::disk::weights::SourceDisk::without_io_fixture(disk_bytes),
                source: &*source,
                directory,
                segment: ModelSource::Native { image: crate::image::BootSegment { kind: 0, device: 1, physical: 0, sector: 0, bytes: disk_bytes, crc: 0, source_device: 0 } },
                model: None,
                next_step: 0x13c9,
                instance: 2,
            };
            let mut body=match Body::new(parts,10) {
                Ok(body)=>body,
                Err((error,_))=>panic!("read-table Capacity must wait with the original cold Body, not fail it: {error:?}"),
            };
            assert!(body.failed.is_none());
            assert!(body.metadata.is_none() && body.reads.is_null());
            assert_eq!(body.prepared, 0);
            assert!(body.step.is_none());
            assert_eq!(body.source.object(), source_id);
            assert_eq!(body.instance, 2);
            assert!(body.waiting_ram.is_some());
            assert!(!body.reserve_ram().unwrap());
            let asks: alloc::vec::Vec<_> = body.staging_room_asks().unwrap().collect();
            assert_eq!(
                asks.len(),
                body.count + 1,
                "the missing original read table is part of admission"
            );
            assert!(asks
                .iter()
                .all(|(tier, ask)| *tier == Tier::Ram && !ask.pieces));
            assert!(objects::with_memory(
                |m| m.room_query([Tier::Ram], None, 0, asks.iter().copied().map(Ok))
            )
            .unwrap().is_some());
            assert_eq!(
                objects::with_memory(|m| (m.stats(Tier::Ram), m.occupancy())),
                before
            );
            assert_eq!(
                body.poll(121_000_000_000),
                Ok(false),
                "unposted read-table admission does not quarantine device work"
            );
            assert!(body.failed.is_none());
            // Return only the needed original neighbour record, then reserve
            // exactly the original read table. No disk lane can accept I/O.
            let peer = peers.pop().unwrap();
            objects::with_memory(|m| m.free(peer)).unwrap();
            assert!(
                !body.reserve_ram().unwrap(),
                "this small host fixture still cannot stage the real 16GB model"
            );
            let metadata = body.metadata.as_ref().unwrap();
            assert!(!body.reads.is_null());
            let programs = body.programs().unwrap();
            assert_eq!(body.directory().native.unwrap().metadata().key, directory.native.unwrap().metadata().key);
            assert_eq!(programs.len(), directory.native.unwrap().metadata().program_count as usize);
            assert_eq!(programs, directory.native.unwrap().programs().collect::<alloc::vec::Vec<_>>());
            let start = metadata.pointer() as usize;
            let end = start + metadata.bytes() as usize;
            assert!((programs.as_ptr() as usize) >= start + body.count * size_of::<Read>());
            assert!((programs.as_ptr() as usize) + core::mem::size_of_val(programs) <= end);
            assert_eq!(body.retained_ram(), metadata.bytes());
            let cached = core::mem::zeroed::<crate::image::modules::upload::Layout>();
            let table = body.programs.as_mut().unwrap();
            table.requests[0] = crate::memory::Ask::from((4096, 4096));
            table.code = Some((1, cached)); // No module payload is loaded in this fixture.
            let requests = table.requests.as_ptr();
            for _ in 0..2 {
                let (layout, asks, _) = body.code_requests().unwrap();
                assert_eq!((layout, asks.as_ptr(), asks.len()), (cached, requests, 1));
                assert_eq!(asks[0], crate::memory::Ask::from((4096, 4096)));
            }
            assert!(objects::with_memory(|m| m.occupancy().0) == before.1.0,
                "the Program table shares the original read-table record");
            let next = body.next_step_id().unwrap();
            assert!(body.retire().unwrap());
            let (returned, returned_next) = body.into_parts(next);
            assert_eq!(returned_next, next);
            drop(returned);
            for peer in peers {
                objects::with_memory(|m| m.free(peer)).unwrap();
            }
            let source = *alloc::boxed::Box::from_raw(source);
            objects::with_memory(|m| m.unpin(source));
            objects::with_memory(|m| m.free(source_id)).unwrap();
            assert_eq!(objects::with_memory(|m| m.occupancy().0), 0);
        }
    }
}

mod program_tests {
    use super::*;
    #[test]
    fn program_layout_places_modules_and_requests_after_the_programs() {
        let layout = MetadataLayout::new(7, 3, true).unwrap();
        let graph = MetadataLayout::new(7, 3, false).unwrap();
        assert_eq!(graph.modules, graph.programs);
        assert!(graph.modules < layout.modules);
        assert!(layout.programs >= core::mem::size_of::<Read>() * 7);
        assert!(layout.modules >= layout.programs + core::mem::size_of::<crate::image::Program<'_>>() * 3);
        assert!(layout.requests >= layout.modules + core::mem::size_of::<crate::image::modules::upload::ModuleInfo<'_>>() * 3);
        assert_eq!(layout.requests % core::mem::align_of::<crate::memory::Ask>(), 0);
        // One code allocation per Program, four Resources asks and one workspace.
        assert_eq!(layout.request_count, 8);
        assert!(
            layout.layout.size()
                >= layout.requests + core::mem::size_of::<crate::memory::Ask>() * layout.request_count
        );
        assert_eq!(layout.layout.size() % layout.layout.align(), 0);
    }

    #[test]
    fn program_layout_refuses_a_count_that_overflows() {
        assert!(matches!(
            MetadataLayout::new(0, usize::MAX, true),
            Err(Error::Capacity)
        ));
    }
}
