// SPDX-License-Identifier: MIT
//! Real ObjectMemory/range/pin and canonical Commit lifecycle; device data and
//! fences are simulated. No physical KV, COW sharing, GPU or serving evidence.
use modelos_core::memory::state::KvDemand;
use modelos_core::{
    engine::{CpuKernels, CpuQueue},
    memory::{
        state::{
            abort, commit,
            kv::{KvBacking, KvPool},
            AbortState, CommittedInputs, KeptRows, StepWrites, WriteIntent, WriteKind,
        },
        Error, ObjectMemory, Range, Tier,
    },
    model::program::StepId,
    resources::Handle,
    step::{Device, Node, Op, Producer, Release, Rows, Status, Step},
};
fn memory() -> ObjectMemory<16, 32> {
    let mut m = ObjectMemory::new(71);
    for tier in [Tier::Ram, Tier::Vram] {
        m.add_range(
            tier,
            Range {
                address: 0x100000,
                bytes: 1 << 20,
            },
        )
        .unwrap();
    }
    m
}
fn handle(slot: u32) -> Handle {
    Handle {
        slot,
        generation: 1,
    }
}
#[test]
fn actual_pool_object_private_spans_and_exact_pin_reuse() {
    let mut m = memory();
    let pool_backing = KvBacking::reserve(&mut m, Tier::Vram, 4096, 4096, 64, 16).unwrap();
    let mut pool = KvPool::<8>::from_backing(&m, pool_backing).unwrap();
    let id = pool.object();
    let a = pool.reserve(&mut m, handle(0), KvDemand::new(11, 5, 1).unwrap()).unwrap();
    let b = pool.reserve(&mut m, handle(1), KvDemand::new(12, 1, 1).unwrap()).unwrap();
    assert_eq!(a.capacity(), 6);
    assert_eq!((a.slot(0), b.slot(0)), (Ok(1), Ok(17)));
    assert_eq!(m.free(id), Err(Error::Busy));
    assert_eq!(m.begin_move(id, Tier::Ram, 4096).err(), Some(Error::Busy));
    let mut out = [999; 5];
    assert!(a.write_slots(&mut out).is_err());
    assert_eq!(out, [999; 5]);
    let mut out = [0; 6];
    a.write_slots(&mut out).unwrap();
    assert_eq!(out, [1, 2, 3, 4, 5, 6]);
    assert_eq!(pool.token_stats().allocated_bytes, 32);
    assert_eq!(pool.token_stats().allocations, 2);
    pool.release(&mut m, a).ok().unwrap();
    let c = pool
        .reserve(
            &mut m,
            Handle {
                generation: 2,
                ..handle(0)
            },
            KvDemand::new(13, 3, 1).unwrap(),
        )
        .unwrap();
    assert_eq!(c.slot(0), Ok(1));
    assert_eq!(c.handle().generation, 2);
    pool.release(&mut m, c).ok().unwrap();
    pool.release(&mut m, b).ok().unwrap();
    assert_eq!(pool.token_stats().allocated_bytes, 0);
    pool.retire(&mut m).ok().unwrap();
    assert!(m.get(id).is_err());
    let pool_backing = KvBacking::reserve(&mut m, Tier::Vram, 4096, 4096, 64, 16).unwrap();
    let reused = KvPool::<8>::from_backing(&m, pool_backing).unwrap();
    assert_ne!(reused.object().generation, id.generation);
    reused.retire(&mut m).ok().unwrap();
}
#[test]
fn version_publication_waits_for_explicit_step_completion_and_uses_consumed_inputs() {
    struct Kernel;
    impl CpuKernels for Kernel {
        fn run(&mut self, _: u64, _: u64, _: Rows) -> core::task::Poll<modelos_core::Result<()>> {
            core::task::Poll::Ready(Ok(()))
        }
    }
    let mut m = memory();
    let pool_backing = KvBacking::reserve(&mut m, Tier::Vram, 4096, 4096, 32, 1).unwrap();
    let mut pool = KvPool::<4>::from_backing(&m, pool_backing).unwrap();
    let r = pool.reserve(&mut m, handle(0), KvDemand::new(7, 4, 3).unwrap()).unwrap();
    assert_eq!(r.version().valid, 0);
    assert!(r.begin_write(1, 0, 3).is_err());
    // EMULATED initial data/MMU fence. This is no physical initialization proof.
    unsafe { r.initialize_after_fence() }.unwrap();
    let initial = r.version();
    let nodes = [Node {
        device: 0,
        op: Op::Cpu {
            kernel: 1,
            args: 0,
            rows: Rows { first: 0, count: 1 },
            producer: Producer::NONE,
            release: Release::NONE,
        },
        after: &[],
    }];
    let work = [modelos_core::Work {
        handle: r.handle(),
        request: r.request(),
        position: 0,
        count: 3,
        token: 0,
    }];
    let id = StepId::reserve_after(0).unwrap();
    let serial = id.get();
    let consumed = [10, 11, 12];
    let intents = [WriteIntent {
        work: work[0],
        lease: &r,
        tokens: &consumed,
        kind: WriteKind::Private,
    }];
    let invalid = [WriteIntent {
        work: work[0],
        lease: &r,
        tokens: &[10, -1, 12],
        kind: WriteKind::Private,
    }];
    assert!(matches!(StepWrites::begin(&id, &invalid), Err(Error::Invalid)));
    let mut writes = StepWrites::begin(&id, &intents).unwrap();
    assert_eq!(r.begin_write(serial + 1, 0, 3), Err(Error::Busy));
    let mut step = Step::<1>::new(serial, &nodes, &work).unwrap();
    let mut queue = CpuQueue::<1>::new();
    let (mut device, mut worker) = queue.split().unwrap();
    assert_eq!(step.post_ready(&mut [&mut device]), Ok(1));
    assert!(unsafe { step.retirement() }.is_none());
    assert_eq!(r.version(), initial);
    assert_eq!(r.writer(), Some(serial));
    assert!(worker.run_one(&mut Kernel));
    step.complete(0, device.poll().unwrap().unwrap()).unwrap();
    let Some(Ok(done)) = (unsafe { step.retirement() }) else {
        panic!("the original worker must return the completion");
    };
    let foreign_id = StepId::reserve_after(serial).unwrap();
    let (foreign, _) = support::complete_step(foreign_id.get(), &work);
    let Some(Ok(foreign_done)) = (unsafe { foreign.retirement() }) else {
        panic!("the separate modeled Step must complete");
    };
    assert!(matches!(
        commit(
            &foreign_done,
            &mut writes,
            &[KeptRows { handle: r.handle(), count: 3 }],
        ),
        Err(Error::Stale)
    ));
    assert_eq!(r.version(), initial);
    let committed = commit(
        &done,
        &mut writes,
        &[KeptRows {
            handle: r.handle(),
            count: 2,
        }],
    )
    .unwrap();
    let previous = CommittedInputs::from_predecessor(&done, &committed)
        .unwrap()
        .input_for_work(r.handle(), r.request())
        .unwrap();
    assert_eq!(previous.version, r.version());
    assert_eq!(previous.token, None);
    assert_eq!((r.version().position, r.version().history), (2, [10, 11]));

    let keep_zero = StepId::reserve_after(0).unwrap().get();
    assert_eq!(r.begin_write(keep_zero, 3, 1), Err(Error::Stale));
    let before = r.version();
    support::publish_kv(&r, 2, &[12], 0);
    assert_eq!(
        (r.version().position, r.version().history),
        (before.position, before.history)
    );
    assert!(r.version().epoch > before.epoch);
    let before = r.version();
    let cancel_work = [modelos_core::Work {
        position: 2,
        count: 2,
        ..work[0]
    }];
    let cancel_id = StepId::reserve_after(0).unwrap();
    let cancel_serial = cancel_id.get();
    let cancel_intents = [WriteIntent {
        work: cancel_work[0],
        lease: &r,
        tokens: &[12, 13],
        kind: WriteKind::Private,
    }];
    let mut cancel_writes = StepWrites::begin(&cancel_id, &cancel_intents).unwrap();
    let mut step = Step::<1>::new(cancel_serial, &nodes, &cancel_work).unwrap();
    assert_eq!(step.post_ready(&mut [&mut device]), Ok(1));
    step.cancel();
    assert!(unsafe { step.retirement() }.is_none());
    assert_eq!(r.version(), before);
    assert_eq!(r.writer(), Some(cancel_serial));
    assert!(worker.run_one(&mut Kernel));
    step.complete(0, device.poll().unwrap().unwrap()).unwrap();
    let Some(Err(drained)) = (unsafe { step.retirement() }) else {
        panic!("the cancelled worker must drain without a publication proof");
    };
    assert_eq!(drained.status(), Status::Cancelled);
    assert_eq!(abort(&drained, &mut cancel_writes), Ok(AbortState::Unchanged));
    assert_eq!(r.version(), before);
    assert_eq!(r.writer(), None);
    pool.release(&mut m, r).ok().unwrap();
    pool.retire(&mut m).ok().unwrap();
}
#[test]
fn foreign_release_and_capacity_failure_retain_exact_object_owners() {
    let mut m = memory();
    let pool_backing = KvBacking::reserve(&mut m, Tier::Vram, 4096, 4096, 16, 16).unwrap();
    let mut a = KvPool::<1>::from_backing(&m, pool_backing).unwrap();
    let pool_backing = KvBacking::reserve(&mut m, Tier::Vram, 4096, 4096, 16, 16).unwrap();
    let mut b = KvPool::<1>::from_backing(&m, pool_backing).unwrap();
    let r = a.reserve(&mut m, handle(0), KvDemand::new(1, 5, 1).unwrap()).unwrap();
    let (error, r) = b.release(&mut m, r).err().unwrap();
    assert_eq!(error, Error::Stale);
    assert!(a.reserve(&mut m, handle(1), KvDemand::new(2, 1, 1).unwrap()).is_err());
    assert_eq!(a.token_stats().allocations, 1);
    let (error, a) = a.retire(&mut m).err().unwrap();
    assert_eq!(error, Error::Busy);
    let mut a = a;
    a.release(&mut m, r).ok().unwrap();
    a.retire(&mut m).ok().unwrap();
    b.retire(&mut m).ok().unwrap();
    let pool_backing = KvBacking::reserve(&mut m, Tier::Vram, 4096, 4096, 16, 16).unwrap();
    let mut a = KvPool::<1>::from_backing(&m, pool_backing).unwrap();
    let id = a.object();
    m.free(id).unwrap();
    assert_eq!(
        a.reserve(&mut m, handle(0), KvDemand::new(1, 1, 1).unwrap()).err(),
        Some(Error::Stale)
    );
    assert_eq!(a.token_stats().allocations, 0);
}
#[test]
fn dynamic_257_real_request_pins_use_the_existing_broker_capacity() {
    let mut m = memory();
    let pool_backing = KvBacking::reserve(&mut m, Tier::Vram, 4096, 4096, 1024, 1).unwrap();
    let mut pool = KvPool::<257>::from_backing(&m, pool_backing).unwrap();
    let requests: Vec<_> = (0..257)
        .map(|i| pool.reserve(&mut m, handle(i), KvDemand::new(i + 1, 1, 1).unwrap()).unwrap())
        .collect();
    assert_eq!(pool.token_stats().allocations, 257);
    assert_eq!(m.objects().count(), 1); // One physical KV Object, not 257 allocators/Objects.
    assert_eq!(pool.token_stats().allocated_bytes, 514);
    assert_eq!(requests[256].slot(0), Ok(513));
    assert!(pool.reserve(&mut m, handle(257), KvDemand::new(258, 1, 1).unwrap()).is_err());
    for r in requests {
        pool.release(&mut m, r).ok().unwrap();
    }
    pool.retire(&mut m).ok().unwrap();
}

#[path = "support/gpu_program.rs"]
mod support;
/// The KV's whole Mapping as the one range a model binds.
fn whole(
    m: &modelos_core::gpu::page_tables::Mapping,
) -> modelos_core::memory::state::transfer::MappedRange<'_> {
    modelos_core::memory::state::transfer::MappedRange::new(m, 0, m.bytes()).unwrap()
}
#[test]
fn model_borrows_real_memory_reservation_and_rejects_pending_or_stale_position() {
    use modelos_core::Work;
    use modelos_models::qwen3::native::metadata::{KvAssignment, Layout, Metadata};
    let mut owner = support::Owner::new();
    let pool_backing =
        KvBacking::reserve(&mut owner.memory, Tier::Vram, 4096, 4096, 32, 16).unwrap();
    let mut pool = KvPool::<4>::from_backing(&owner.memory, pool_backing).unwrap();
    let mapping = owner.map_object(pool.object(), 0x100000000);
    let r = pool
        .reserve(&mut owner.memory, handle(0), KvDemand::new(17, 4, 2).unwrap())
        .unwrap();
    let mut slots = vec![0; r.capacity() as usize];
    r.write_slots(&mut slots).unwrap();
    assert!(KvAssignment::from_memory(&r, &slots, whole(&mapping)).is_err()); // No initialized Version yet.
    unsafe { r.initialize_after_fence() }.unwrap(); // Simulated data/init fence only.
    let mut bad = slots.clone();
    bad.swap(0, 1);
    assert!(KvAssignment::from_memory(&r, &bad, whole(&mapping)).is_err());
    let assignments = [KvAssignment::from_memory(&r, &slots, whole(&mapping)).unwrap()];
    let w = [Work {
        handle: handle(0),
        request: 17,
        position: 0,
        count: 4,
        token: 0,
    }];
    let prompt = [9, 10, 11, 12, 0, 0];
    let metadata = Metadata {
        work: &w,
        decode_rows: 0,
        vocabulary: 100,
        context: 6,
        kv_slots: 33,
        prompt_words: &prompt,
        prompt_stride: 6,
        assignments: &assignments,
    };
    let layout = Layout::for_work(&w, 0).unwrap();
    let mut out = vec![0xa5; layout.bytes as usize];
    metadata.write(&mut out).unwrap();
    assert_eq!(
        u64::from_le_bytes(
            out[layout.ids as usize..layout.ids as usize + 8]
                .try_into()
                .unwrap()
        ),
        9
    );
    assert_eq!(
        owner
            .memory
            .begin_move(pool.object(), Tier::Ram, 4096)
            .err(),
        Some(Error::Busy)
    );
    let id = StepId::reserve_after(0).unwrap();
    let intents = [WriteIntent {
        work: w[0],
        lease: &r,
        tokens: &[9, 10, 11, 12],
        kind: WriteKind::Private,
    }];
    let mut writes = StepWrites::begin(&id, &intents).unwrap();
    out.fill(0xa5);
    assert!(metadata.write(&mut out).is_err());
    assert!(out.iter().all(|&v| v == 0xa5));
    // The actual CPU state publication uses the SAME canonical Commit. The
    // physical KV/Step completion here is emulated, not a hardware receipt.
    let (step, _) = support::complete_step(id.get(), &w);
    let Some(Ok(done)) = (unsafe { step.retirement() }) else {
        panic!("the modeled KV writer must complete");
    };
    commit(&done, &mut writes, &[KeptRows { handle: r.handle(), count: 4 }]).unwrap();
    assert_eq!(r.version().position, 4);
    assert!(metadata.write(&mut out).is_err());
    assert!(out.iter().all(|&v| v == 0xa5));
    drop(metadata);
    drop(assignments);
    pool.release(&mut owner.memory, r).ok().unwrap();
    let (error, pool) = pool.retire(&mut owner.memory).err().unwrap();
    assert_eq!(error, Error::Busy); // Mapping lease still owns Object.
    owner.unmap(mapping);
    pool.retire(&mut owner.memory).ok().unwrap();
}

#[test]
fn failed_geometry_and_request_admission_allocate_no_hidden_backing() {
    let mut m = memory();
    let initial = m.stats(Tier::Vram);
    for (tokens, granule, bytes) in [
        (0, 1, 4096),
        (33, 16, 4096),
        (32, 0, 4096),
        (32, 3, 4096),
        (32, 1, 16),
    ] {
        assert!(KvBacking::reserve(&mut m, Tier::Vram, bytes, 4096, tokens, granule).is_err());
        assert_eq!(m.stats(Tier::Vram), initial);
        assert_eq!(m.objects().count(), 0);
    }
    let pool_backing = KvBacking::reserve(&mut m, Tier::Vram, 4096, 4096, 32, 16).unwrap();
    let mut pool = KvPool::<4>::from_backing(&m, pool_backing).unwrap();
    let before = pool.token_stats();
    for (h, prompt, output) in [
        (
            Handle {
                slot: 0,
                generation: 0,
            },
            1,
            1,
        ),
        (handle(0), u32::MAX, 1),
        (handle(0), 32, 1),
    ] {
        let reservation = KvDemand::new(1, prompt, output)
            .and_then(|demand| pool.reserve(&mut m, h, demand));
        assert!(reservation.is_err());
        assert_eq!(pool.token_stats(), before);
    }
    let r = pool.reserve(&mut m, handle(0), KvDemand::new(1, 1, 1).unwrap()).unwrap();
    let mut foreign = ObjectMemory::<16, 32>::new(72);
    let (error, r) = pool.release(&mut foreign, r).err().unwrap();
    assert_eq!(error, Error::Stale);
    assert_eq!(pool.token_stats().allocations, 1);
    pool.release(&mut m, r).ok().unwrap();
    pool.retire(&mut m).ok().unwrap();
    assert_eq!(m.stats(Tier::Vram), initial);
}

#[test]
fn growth_backing_is_charged_before_old_users_drain_and_becomes_the_same_pool() {
    use modelos_core::memory::KvBacking;
    let mut m = memory();
    let pool_backing = KvBacking::reserve(&mut m, Tier::Vram, 4096, 4096, 64, 1).unwrap();
    let mut old = KvPool::<8>::from_backing(&m, pool_backing).unwrap();
    let old_id = old.object();
    let live = old.reserve(&mut m, handle(0), KvDemand::new(7, 32, 32).unwrap()).unwrap();
    let before = m.stats(Tier::Vram).allocated_bytes;
    let backing = KvBacking::reserve(&mut m, Tier::Vram, 8192, 4096, 128, 1).unwrap();
    let new_id = backing.object();
    assert_ne!(old_id, new_id);
    assert_eq!(m.stats(Tier::Vram).allocated_bytes, before + 8192);
    let pressure = old.reserve(&mut m, handle(1), KvDemand::new(8, 1, 1).unwrap()).err().unwrap();
    assert_eq!(pressure, Error::NoSpace);
    old.release(&mut m, live).ok().unwrap();
    old.retire(&mut m).ok().unwrap();
    let charge = m.stats(Tier::Vram).allocated_bytes;
    let mut grown = KvPool::<8>::from_backing(&m, backing).ok().unwrap();
    assert_eq!(grown.object(), new_id);
    assert_eq!(grown.tokens(), 128);
    assert_eq!(
        m.stats(Tier::Vram).allocated_bytes,
        charge,
        "handoff does not allocate again"
    );
    let live = grown.reserve(&mut m, handle(0), KvDemand::new(9, 64, 64).unwrap()).unwrap();
    grown.release(&mut m, live).ok().unwrap();
    grown.retire(&mut m).ok().unwrap();
    assert_eq!(m.stats(Tier::Vram).allocated_bytes, 0);
}

#[test]
fn an_unaffordable_growth_leaves_old_pool_and_other_backing_untouched() {
    use modelos_core::memory::{state::kv::KvBacking, Kind};
    let mut m = memory();
    let other = m.allocate(Kind::Tensor, Tier::Vram, 1 << 19, 4096).unwrap();
    let pool_backing = KvBacking::reserve(&mut m, Tier::Vram, 4096, 4096, 64, 1).unwrap();
    let mut pool = KvPool::<8>::from_backing(&m, pool_backing).unwrap();
    let before = m.stats(Tier::Vram).allocated_bytes;
    assert!(matches!(
        KvBacking::reserve(&mut m, Tier::Vram, 1 << 20, 4096, 128, 1),
        Err(Error::NoSpace)
    ));
    assert_eq!(m.stats(Tier::Vram).allocated_bytes, before);
    assert!(m.get(other).is_ok());
    let live = pool.reserve(&mut m, handle(0), KvDemand::new(7, 32, 32).unwrap()).unwrap();
    pool.release(&mut m, live).ok().unwrap();
    pool.retire(&mut m).ok().unwrap();
    m.free(other).unwrap();
}

#[test]
fn failed_backing_handoff_returns_its_exact_owner_and_no_initialization_claim() {
    use modelos_core::memory::KvBacking;
    let mut m = memory();
    let backing = KvBacking::reserve(&mut m, Tier::Vram, 4096, 4096, 64, 1).unwrap();
    let id = backing.object();
    let pin = m.pin(id).unwrap();
    let (error, backing) = backing.retire(&mut m).err().unwrap();
    assert_eq!(error, Error::Busy);
    assert_eq!(backing.object(), id);
    m.try_unpin(pin).ok().unwrap();
    let foreign = ObjectMemory::<16, 32>::new(72);
    let (error, backing) = KvPool::<8>::from_backing(&foreign, backing).err().unwrap();
    assert_eq!(error, Error::Stale);
    assert_eq!(backing.object(), id);
    backing.retire(&mut m).ok().unwrap();
}

/// A 6 MiB KV pool in three 2 MiB extents, none physically after the one
/// before it: VRAM is left free only as three 2 MiB holes, so the pool takes
/// pieces (`KvBacking::reserve`); then the rest of VRAM is free again.
fn split_pool(owner: &mut support::Owner) -> KvPool<4> {
    use modelos_core::memory::Kind;
    let mut holes = Vec::new();
    for _ in 0..3 {
        holes.push(
            owner
                .memory
                .allocate(Kind::Tensor, Tier::Vram, 2 << 20, 2 << 20)
                .unwrap(),
        );
        owner
            .memory
            .allocate(Kind::Tensor, Tier::Vram, 2 << 20, 2 << 20)
            .unwrap();
    }
    let mut fill = Vec::new();
    loop {
        let free = owner.memory.stats(Tier::Vram).largest_free;
        if free == 0 {
            break;
        }
        fill.push(
            owner
                .memory
                .allocate(Kind::Tensor, Tier::Vram, free, 4096)
                .unwrap(),
        );
    }
    for hole in holes {
        owner.memory.free(hole).unwrap();
    }
    let pool_backing =
        KvBacking::reserve(&mut owner.memory, Tier::Vram, 6 << 20, 2 << 20, 64, 16).unwrap();
    let pool = KvPool::<4>::from_backing(&owner.memory, pool_backing).unwrap();
    for f in fill {
        owner.memory.free(f).unwrap();
    }
    pool
}

#[test]
fn a_qwen3_kv_in_extents_apart_initializes_assigns_and_binds_over_every_extent() {
    use modelos_core::{memory::state::transfer::MappedRange, Work};
    use modelos_models::qwen3::{
        execution::NativeInputs,
        native::metadata::{KvAssignment, Layout, Metadata},
    };
    let mut owner = support::Owner::new();
    let mut pool = split_pool(&mut owner);
    let r = pool
        .reserve(&mut owner.memory, handle(0), KvDemand::new(17, 4, 2).unwrap())
        .unwrap();
    let extents: Vec<_> = r.extents().collect();
    assert_eq!(extents.len(), 3);
    let physical: Vec<u64> = extents
        .iter()
        .map(|&id| owner.memory.get(id).unwrap().location.address)
        .collect();
    assert!(
        physical.windows(2).all(|p| p[1] != p[0] + (2 << 20)),
        "no extent follows the one before it"
    );
    // Mapped back to back in VA, where Space::reserve_run places them.
    let base = 0x100000000u64;
    let maps: Vec<_> = extents
        .iter()
        .enumerate()
        .map(|(k, &id)| owner.map_object(id, base + k as u64 * (2 << 20)))
        .collect();
    let mut slots = vec![0; r.capacity() as usize];
    r.write_slots(&mut slots).unwrap();
    unsafe { r.initialize_after_fence() }.unwrap(); // Simulated data/init fence only.
    let w = [Work {
        handle: handle(0),
        request: 17,
        position: 0,
        count: 4,
        token: 0,
    }];
    let layout = Layout::for_work(&w, 0).unwrap();
    let input = owner.map_in(Tier::Ram, 0x300000000, layout.bytes);
    {
        // As Resources hands the KV to the model: the first extent's Mapping
        // and the Mappings after it, one VA range.
        let more = [&maps[1], &maps[2]];
        let kv = MappedRange::over(&maps[0], &more, 0, 6 << 20).unwrap();
        // Its first extent alone, or the KV short of its last extent, is not
        // this reservation's pool.
        let first = MappedRange::new(&maps[0], 0, 2 << 20).unwrap();
        assert!(KvAssignment::from_memory(&r, &slots, first).is_err());
        let short = [&maps[1]];
        let short = MappedRange::over(&maps[0], &short, 0, 4 << 20).unwrap();
        assert!(KvAssignment::from_memory(&r, &slots, short).is_err());
        let assignments = [KvAssignment::from_memory(&r, &slots, kv).unwrap()];
        // A layer's K or V plane across a seam binds through both extents.
        let seam = base + (2 << 20);
        let plane = assignments[0].contains(seam - 4096, 8192).unwrap();
        assert_eq!(
            (plane.address(), plane.bytes(), plane.more().len()),
            (seam - 4096, 8192, 1)
        );
        assert!(core::ptr::eq(plane.mapping(), &maps[0]));
        assert!(core::ptr::eq(plane.more()[0], &maps[1]));
        let last = assignments[0].contains(base + (4 << 20), 2 << 20).unwrap();
        assert!(core::ptr::eq(last.mapping(), &maps[2]) && last.more().is_empty());
        assert!(assignments[0].contains(base + (6 << 20) - 4, 8).is_err());
        assert!(assignments[0].contains(base - 4096, 4096).is_err());
        // The native metadata port initializes over the same KV range.
        let cells: Vec<_> = (0..layout.bytes)
            .map(|_| std::cell::UnsafeCell::new(0u8))
            .collect();
        let source = MappedRange::new(&input, 0, layout.bytes).unwrap();
        unsafe { NativeInputs::after_mapping(source, &cells, source, kv) }.unwrap();
        let prompt = [9, 10, 11, 12, 0, 0];
        let metadata = Metadata {
            work: &w,
            decode_rows: 0,
            vocabulary: 100,
            context: 6,
            kv_slots: 65,
            prompt_words: &prompt,
            prompt_stride: 6,
            assignments: &assignments,
        };
        let mut out = vec![0; layout.bytes as usize];
        metadata.write(&mut out).unwrap();
        let at = layout.slots as usize;
        assert_eq!(
            u64::from_le_bytes(out[at..at + 8].try_into().unwrap()),
            u64::from(slots[0])
        );
    }
    owner.retire(input);
    pool.release(&mut owner.memory, r).ok().unwrap();
    for m in maps {
        owner.unmap(m);
    }
    pool.retire(&mut owner.memory).ok().unwrap();
}
