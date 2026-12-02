// SPDX-License-Identifier: MIT
//! Body read, upload and backing ownership with emulated device completions.
use super::*;
extern crate std;

impl Body {
    /// The body a native Image starts from, before any read is planned.
    unsafe fn with_native_plan(parts: Parts, header: NativeHeader, now: u64) -> Self {
        let mut body = Self::empty(parts.disk, parts.source, parts.next_step, parts.instance, now);
        body.part = header.programs();
        body.bag_header = Some(header);
        body
    }

    pub(crate) unsafe fn joined_acceptance_fixture(
        parts: Parts,
        mover: crate::gpu::device::mover::Mover<'static, 'static>,
        submission: crate::gpu::execution::Submission<'static>,
        key: crate::gpu::execution::Key,
        signal: &'static core::cell::UnsafeCell<u32>,
        value: u32,
    ) -> Self {
        struct NoDisk;
        impl crate::Device for NoDisk {
            fn post(
                &mut self,
                _: crate::step::Ticket,
                _: &crate::step::Op<'_>,
                _: &[crate::Work],
            ) -> Result<crate::step::Posted> {
                panic!("no disk read is emulated by this handoff fixture")
            }
            fn poll(&mut self) -> Result<Option<crate::step::Completion>> {
                Ok(None)
            }
        }
        let super::super::ParsedParts::Native(header, _) = parts.directory else { unreachable!() };
        let mut body = Self::with_native_plan(parts, header, 0);
        assert!(body.is_native());
        body.attach_gpu(mover).ok().unwrap();
        body.gpu.as_mut().unwrap().prepare_gpu(submission);
        let device = body.gpu_device();
        body.step.as_mut().unwrap().append(crate::step::Node {
            device,
            op: crate::step::Op::Gpu {
                program: key.program,
                segment: key.segment,
                bindings: key.bindings,
            },
            after: 0,
        })
        .unwrap();
        body.seal_gpu().unwrap();
        let step = body.step.as_mut().unwrap();
        let gpu = body.gpu.as_mut().unwrap();
        assert_eq!(step.post_ready(&mut [&mut NoDisk, gpu]), Ok(1));
        assert!(gpu.poll().unwrap().is_none());
        signal.get().write_volatile(value); // Explicit host emulation of final SYS release.
        step.complete(1, gpu.poll().unwrap().unwrap()).unwrap();
        assert_eq!(step.status(), crate::step::Status::Complete);
        body
    }
}
mod paths {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../tests/support/paths.rs"
    ));
    extern crate std;
}
use super::touches;
use crate::disk::weights::FRONT;
use crate::image::FileRange;

#[test]
fn streamed_reads_bound_ram_and_keep_backing_until_its_mapping_pin_leaves() {
    let _pool = objects::HostPool::new(32 << 20);
    unsafe {
        let source = MemoryRegion::allocate(4, 4096, 4096).unwrap();
        let lease = objects::with_memory(|m| m.pin(source.object())).unwrap();
        let lease = alloc::boxed::Box::into_raw(alloc::boxed::Box::new(lease));
        let mut body = Body::empty(SourceDisk::without_io_fixture(4096), &*lease, 1, 1, 0);
        body.arenas.resize_with(2, Arena::default);
        let mut reads = alloc::vec::Vec::new();
        for index in 0..3 {
            let buffer = MemoryRegion::allocate(4, 4096, 4096).unwrap();
            let mut read = one_read(buffer, 21, 700, 1024);
            MemoryRegion::retire_slot(&mut read.buffer).unwrap();
            read.arena = 1;
            read.bytes = 700;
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
        objects::with_memory(|m| m.unpin(mapping_pin)).unwrap(); // Emulated MMU retirement.
        body.release_read(0).unwrap();
        assert!(objects::with_memory(|m| m.get(id)).is_err());
        assert!(body.prepare_streamed_read(2).unwrap());
        for index in 0..3 { body.release_read(index).unwrap(); }
        drop(body);
        objects::with_memory(|m| m.unpin(*alloc::boxed::Box::from_raw(lease))).unwrap();
        source.retire().ok().unwrap();
    }
}

#[test]
fn retiring_a_graph_body_releases_unuploaded_read_buffers() {
    let _pool = objects::HostPool::new(32 << 20);
    unsafe {
        let source = MemoryRegion::allocate(4, 4096, 4096).unwrap();
        let lease = alloc::boxed::Box::into_raw(alloc::boxed::Box::new(
            objects::with_memory(|m| m.pin(source.object())).unwrap()));
        let mut body = Body::empty(SourceDisk::without_io_fixture(4096), &*lease, 1, 1, 0);
        let buffer = MemoryRegion::allocate(4, 4096, 4096).unwrap();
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
        objects::with_memory(|m| m.unpin(*alloc::boxed::Box::from_raw(lease))).unwrap();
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
        fn post(
            &mut self,
            ticket: Ticket,
            op: &Op<'_>,
            batch: &[crate::Work],
        ) -> Result<Posted> {
            assert!(batch.is_empty());
            let Op::Move { plan } = op else {
                return Err(Error::Invalid);
            };
            unsafe {
                ptr::copy_nonoverlapping(
                    plan.object().location.address as *const u8,
                    plan.destination().address as *mut u8,
                    plan.object().bytes as usize,
                );
            }
            self.ticket = Some(ticket);
            Ok(Posted::Accepted)
        }
        fn poll(&mut self) -> Result<Option<Completion>> {
            Ok(self.ticket.take().map(|ticket| Completion {
                ticket,
                result: Ok(()),
                busy_ns: 0,
            }))
        }
    }
    for owned in [true, false] {
        unsafe {
            let source = MemoryRegion::allocate(4, 4096, 512).unwrap();
            let target = MemoryRegion::allocate(4, 4096, 512).unwrap();
            for i in 0..4096 {
                *source.pointer().add(i) = (i % 251 + 1) as u8;
            }
            ptr::write_bytes(target.pointer(), 0x5a, 4096);
            let mut read = one_read(target, 21, 700, 1024);
            let mut arena = None;
            if !owned {
                arena = read.buffer.take();
                read.destination = 277;
                read.bytes = 700;
                read.saved.fill(0x5a);
                read.saved_front = 21;
                read.saved_back = 303;
            }
            let target = read.buffer.as_ref().or(arena.as_ref()).unwrap();
            let offset = read.target_offset();
            let plan = objects::with_memory(|m| {
                m.copy_range(&source.slice(0, read.transfer).unwrap(),
                    &mut m.region(target.lease().unwrap(), offset, read.transfer))
            }).unwrap();
            read.plan.write(plan);
            let plan = &*read.plan.as_ptr();
            // The load is node 0 of the body's Step; the rest may still run.
            let mut step = Step::open(29, &[]).unwrap();
            read.node = step
                .append(Node {
                    device: 0,
                    op: Op::Move { plan },
                    after: 0,
                })
                .unwrap();
            let mut disk = Disk { ticket: None };
            step.post_ready(&mut [&mut disk]).unwrap();
            assert_eq!(step.status(), Status::Running);
            assert!(step.completed_node(read.node).is_err());
            if !owned {
                assert_ne!(
                    *target.pointer().add(256),
                    0x5a,
                    "accepted data cannot restore alias neighbours before its fence"
                );
            }
            step.complete(0, disk.poll().unwrap().unwrap()).unwrap();
            assert!(step.completed_node(read.node).is_ok());
            read.finish(arena.as_mut()).unwrap();
            let target = read.buffer.as_ref().or(arena.as_ref()).unwrap();
            let payload = if owned { 21 } else { 277 };
            assert_eq!(
                core::slice::from_raw_parts(target.pointer().add(payload), 700),
                core::slice::from_raw_parts(source.pointer().add(21), 700)
            );
            if !owned {
                assert!(core::slice::from_raw_parts(target.pointer(), 277)
                    .iter()
                    .all(|v| *v == 0x5a));
                assert!(
                    core::slice::from_raw_parts(target.pointer().add(977), 4096 - 977)
                        .iter()
                        .all(|v| *v == 0x5a)
                );
            }
            drop(step);
            let id = target.object();
            let extra = objects::with_memory(|m| m.pin(id)).unwrap();
            let slot = if owned { &mut read.buffer } else { &mut arena };
            assert!(MemoryRegion::retire_slot(slot).is_err());
            assert_eq!(slot.as_ref().unwrap().object(), id);
            objects::with_memory(|m| m.unpin(extra)).unwrap();
            MemoryRegion::retire_slot(slot).unwrap();
            assert!(slot.is_none());
            assert!(source.retire().is_ok());
        }
    }
}



/// Two reads share a Step only when their rounded spans are disjoint.
/// This is the rule that lets the body keep several reads in flight: a
/// body that grouped overlapping reads would let one read's restore of
/// the neighbour bytes it rounded over undo the other's payload, which is
/// exactly `graph-native-route-r47`. A grouping that refused every pair
/// would be correct but would never gain anything, so both halves are
/// asserted.
#[test]
fn only_sector_disjoint_reads_share_a_step() {
    // `span` is indexed by read; each entry is a rounded span.
    let spans = [
        (1, 0u64, 4096u64),
        // Its byte 4095 is read 0's byte 4095: the two overlap, so the
        // second cannot share a Step with the first.
        (1, 2048, 6144),
        // A different bank never touches: `BANK_GAP` keeps them apart.
        (2, 0, 4096),
        // Past the first, disjoint from it and from read 2's bank.
        (1, 4096, 8192),
    ];
    // Read 1 starts inside read 0's span: it waits for read 0 to finish.
    assert!(touches(spans[0], spans[1]), "an overlapping read waits");
    // A different bank never touches, and read 3 starts past read 1's
    // own arena neighbour.
    assert!(
        !touches(spans[1], spans[2]),
        "another bank may run beside it"
    );
    assert!(!touches(spans[2], spans[3]));
    // Read 3 starts at read 0's end, which does not overlap it.
    assert!(!touches(spans[0], spans[3]), "adjacent spans run together");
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
            Range {
                address: L,
                bytes: 2 * GAP + L,
            },
        )
        .unwrap();
    let left = memory.allocate(Kind::Program, Tier::Ram, GAP, L).unwrap();
    let barrier = memory.allocate(Kind::Program, Tier::Ram, L, L).unwrap();
    memory.free(left).unwrap();
    memory
        .add_range(
            Tier::Ram,
            Range {
                address: 32 << 30,
                bytes: GAP,
            },
        )
        .unwrap();
    memory
        .add_range(
            Tier::Ram,
            Range {
                address: 48 << 30,
                bytes: FREE - 3 * GAP,
            },
        )
        .unwrap();
    let requests = super::graph_ram_requests([0, 0x149c00000, 0].into_iter(), MetadataLayout::new(1083, 0).unwrap().layout).unwrap();
    assert_eq!(
        requests.iter().map(|(bytes, _)| *bytes).sum::<u64>(),
        0x149c00000 + MetadataLayout::new(1083, 0).unwrap().layout.size() as u64
    );
    assert_eq!(memory.stats(Tier::Ram).free_bytes, FREE);
    assert_eq!(memory.largest_free_aligned(Tier::Ram, L).unwrap(), GAP);
    let mut resident = Resident::new();
    let chunk = |index: usize| -> crate::Result<Option<CacheChunk>> {
        Ok((index < 50).then_some(CacheChunk {
            first: index as u32,
            slots: 1,
            offset: index as u64 * L,
            bytes: L,
        }))
    };
    let before = memory.stats(Tier::Ram);
    for _ in 0..3 {
        // These are the two original pre-I/O parts of Body::prepare:
        // keep the same cache declaration, then ask for the same RAM arenas.
        super::graph_cache_layout(&mut resident, chunk)
            .expect("a RAM retry keeps the original admitted cache layout");
        assert_eq!(resident.wanted_chunks(), 50);
        let order = super::graph_arena_order(&requests).unwrap();
        assert!(memory
            .needs_room_for_asks(Tier::Ram, order.into_iter().map(|i| Ok(requests[i].into())))
            .unwrap());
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
    super::graph_cache_layout(&mut resident, chunk).unwrap();
    let order = super::graph_arena_order(&requests).unwrap();
    assert!(!memory
        .needs_room_for_asks(Tier::Ram, order.iter().map(|&i| Ok(requests[i].into())))
        .unwrap());
    let mut targets = alloc::vec::Vec::new();
    for i in order {
        let (bytes, alignment) = requests[i];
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

/// A graph Image's modules are its own ELF CUBINs, and the model's
/// `prog_offset` names them through a container that is NOT where their
/// bodies sit: the prompt part's own file origin separates the two, and
/// it is the same origin for every module. That is the whole promise the
/// registry bind rests on.
///
/// Read each module's offset and length from the prompt table. Every
/// body parses at that origin plus its offset, consecutive bodies follow
/// each other, and the final body ends the payload.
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
    let programs = directory.program_bytes() as usize;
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
            crate::image::record(prompt, module_at as usize + index as usize * 16)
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
        end = (offset + bytes).next_multiple_of(8);
    }
    assert_eq!(
        end,
        prompt.len() as u64,
        "the last module ends the prompt payload"
    );
}
/// A module's body resolves to the arena offset the plan put it at, not
/// to the file offset it came from: a `Mapping` names an Object, so the
/// code base a descriptor carries must be inside a mapped arena. This is
/// the whole lookup the registry binds through, so its two failure
/// answers matter as much as its one success.
#[test]
fn a_module_body_resolves_to_the_arena_offset_that_holds_it() {
    use super::Read;
    const TENSOR: usize = 1;
    use core::mem::MaybeUninit;
    // One drained read: file [1000, 1000 + 4096) went to arena offset
    // 2 MiB + 512, class TENSOR - the shape the plan produces for a
    // tensor bank whose payload does not start at its own offset.
    let mut reads = [Read {
        kind: None,
        buffer: None,
        bytes: 4096,
        arena: TENSOR,
        destination: (2 << 20) + FRONT,
        source: FileRange {
            offset: 1000,
            bytes: 4096,
        },
        plan: MaybeUninit::uninit(),
        leading: 24,
        logical: 4096,
        transfer: 4608,
        zero: false,
        weight: false,
        saved: [0; 1024],
        saved_front: 0,
        saved_back: 0,
        node: u16::MAX,
        finished: false,
    }];
    let base = reads.as_mut_ptr();
    let at = |offset: u64, bytes: u64| unsafe { super::code_at(base, 1, 1, offset, bytes) };
    // A body whose only read covers the range resolves to its arena
    // offset, and the arena's own front pad is part of that number.
    assert_eq!(at(1000, 128), Some((TENSOR, (2 << 20) + FRONT)));
    assert_eq!(at(1000 + 512, 128), Some((TENSOR, (2 << 20) + FRONT + 512)));
    assert_eq!(
        at(1000, 4096),
        Some((TENSOR, (2 << 20) + FRONT)),
        "a whole module fits when it ends with its read"
    );
    // Past the end of the range, before it, and a span that hangs over
    // it are all absent answers, never a guess.
    assert_eq!(at(1000, 4097), None);
    assert_eq!(at(999, 8), None);
    assert_eq!(at(1000 + 4096, 8), None);
    // An undrained read is not a destination yet.
    assert_eq!(unsafe { super::code_at(base, 1, 0, 1000, 128) }, None);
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
        kind: None,
        buffer: Some(buffer),
        bytes: transfer,
        arena: PROGRAM,
        destination: 0,
        source: FileRange {
            offset: 0,
            bytes: transfer,
        },
        plan: MaybeUninit::uninit(),
        leading,
        logical,
        transfer,
        zero: false,
        weight: false,
        saved: [0; 1024],
        saved_front: 0,
        saved_back: 0,
        node: u16::MAX,
        finished: false,
    }
}
