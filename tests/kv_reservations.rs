// SPDX-License-Identifier: MIT
//! Real ObjectMemory/range/pin and canonical Commit lifecycle; device data and
//! fences are simulated. No physical KV, COW sharing, GPU or serving evidence.
use modelos_core::{
    engine::{CpuKernels, CpuQueue},
    memory::{state::kv::KvPool, Error, ObjectMemory, Range, Tier},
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
    let mut pool = KvPool::<8>::allocate(&mut m, Tier::Vram, 4096, 4096, 64, 16).unwrap();
    let id = pool.object();
    let a = pool.reserve(&mut m, handle(0), 11, 5, 1).unwrap();
    let b = pool.reserve(&mut m, handle(1), 12, 1, 1).unwrap();
    assert_eq!((a.capacity(), a.reserved_tokens()), (6, 16));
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
            13,
            3,
            1,
        )
        .unwrap();
    assert_eq!(c.slot(0), Ok(1));
    assert_eq!(c.handle().generation, 2);
    pool.release(&mut m, c).ok().unwrap();
    pool.release(&mut m, b).ok().unwrap();
    assert_eq!(pool.token_stats().allocated_bytes, 0);
    pool.retire(&mut m).ok().unwrap();
    assert!(m.get(id).is_err());
    let reused = KvPool::<8>::allocate(&mut m, Tier::Vram, 4096, 4096, 64, 16).unwrap();
    assert_ne!(reused.object().generation, id.generation);
    reused.retire(&mut m).ok().unwrap();
}
#[test]
fn version_publication_waits_for_explicit_step_completion_and_uses_consumed_inputs() {
    struct Kernel;
    impl CpuKernels for Kernel {
        fn run(&mut self, _: u64, _: u64, _: Rows) -> modelos_core::Result<()> {
            Ok(())
        }
    }
    let mut m = memory();
    let mut pool = KvPool::<4>::allocate(&mut m, Tier::Vram, 4096, 4096, 32, 1).unwrap();
    let r = pool.reserve(&mut m, handle(0), 7, 4, 3).unwrap();
    assert_eq!(r.version().valid, 0);
    assert!(r.begin_write(1, 0, 3).is_err());
    // EMULATED initial data/MMU fence. This is no physical initialization proof.
    unsafe { r.initialize_after_fence() }.unwrap();
    let initial = r.version();
    r.begin_write(81, 0, 3).unwrap();
    assert_eq!(r.version(), initial);
    assert_eq!(r.begin_write(82, 0, 3), Err(Error::Busy));
    let (error, r) = pool.release(&mut m, r).err().unwrap();
    assert_eq!(error, Error::Busy);
    assert_eq!(r.writer(), Some(81));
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
    let mut step = Step::<1>::new(81, &nodes, &work).unwrap();
    let mut queue = CpuQueue::<1>::new();
    let (mut device, mut worker) = queue.split().unwrap();
    assert_eq!(step.post_ready(&mut [&mut device]), Ok(1));
    assert_eq!(step.status(), Status::Running);
    assert_eq!(r.version(), initial);
    assert_eq!(
        unsafe {
            modelos_models::qwen3::execution::commit_kv_for_step(&step, &r, &[10, 11, 12], 2)
        },
        Err(modelos_core::Error::State)
    );
    assert_eq!(r.version(), initial);
    assert_eq!(r.writer(), Some(81));
    assert!(worker.run_one(&mut Kernel));
    step.complete(0, device.poll().unwrap().unwrap()).unwrap();
    assert_eq!(step.status(), Status::Complete);
    assert_eq!(
        unsafe { r.commit_after_fence(999, &[10, 11, 12], 3) },
        Err(Error::Stale)
    );
    assert_eq!(r.version(), initial);
    assert_eq!(
        unsafe { r.commit_after_fence(81, &[10, -1, 12], 3) },
        Err(Error::Invalid)
    );
    assert_eq!(r.version(), initial);
    assert_eq!(r.writer(), Some(81));
    unsafe { modelos_models::qwen3::execution::commit_kv_for_step(&step, &r, &[10, 11, 12], 2) }
        .unwrap();
    assert_eq!((r.version().position, r.version().history), (2, [10, 11]));
    assert_eq!(r.begin_write(82, 3, 1), Err(Error::Stale));
    r.begin_write(82, 2, 1).unwrap();
    let before = r.version();
    unsafe { r.commit_after_fence(82, &[12], 0) }.unwrap();
    assert_eq!(
        (r.version().position, r.version().history),
        (before.position, before.history)
    );
    assert!(r.version().epoch > before.epoch);
    r.begin_write(83, 2, 2).unwrap();
    let before = r.version();
    let cancel_work = [modelos_core::Work {
        position: 2,
        count: 2,
        ..work[0]
    }];
    let mut cancelled = Step::<1>::new(83, &nodes, &cancel_work).unwrap();
    assert_eq!(cancelled.post_ready(&mut [&mut device]), Ok(1));
    cancelled.cancel();
    assert_eq!(
        unsafe { modelos_models::qwen3::execution::abort_kv_for_step(&cancelled, &r) },
        Err(modelos_core::Error::State)
    );
    assert_eq!(r.version(), before);
    assert_eq!(r.writer(), Some(83));
    assert!(worker.run_one(&mut Kernel));
    cancelled
        .complete(0, device.poll().unwrap().unwrap())
        .unwrap();
    assert_eq!(cancelled.status(), Status::Cancelled);
    assert_eq!(
        unsafe {
            modelos_models::qwen3::execution::commit_kv_for_step(&cancelled, &r, &[12, 13], 2)
        },
        Err(modelos_core::Error::State)
    );
    unsafe { modelos_models::qwen3::execution::abort_kv_for_step(&cancelled, &r) }.unwrap();
    assert_eq!(r.version(), before);
    assert_eq!(unsafe { r.abort_after_fence(83) }, Err(Error::Stale));
    pool.release(&mut m, r).ok().unwrap();
    pool.retire(&mut m).ok().unwrap();
}
#[test]
fn foreign_release_and_capacity_failure_retain_exact_object_owners() {
    let mut m = memory();
    let mut a = KvPool::<1>::allocate(&mut m, Tier::Vram, 4096, 4096, 16, 16).unwrap();
    let mut b = KvPool::<1>::allocate(&mut m, Tier::Vram, 4096, 4096, 16, 16).unwrap();
    let r = a.reserve(&mut m, handle(0), 1, 5, 1).unwrap();
    let (error, r) = b.release(&mut m, r).err().unwrap();
    assert_eq!(error, Error::Stale);
    assert!(a.reserve(&mut m, handle(1), 2, 1, 1).is_err());
    assert_eq!(a.token_stats().allocations, 1);
    let (error, a) = a.retire(&mut m).err().unwrap();
    assert_eq!(error, Error::Busy);
    let mut a = a;
    a.release(&mut m, r).ok().unwrap();
    a.retire(&mut m).ok().unwrap();
    b.retire(&mut m).ok().unwrap();
    let mut a = KvPool::<1>::allocate(&mut m, Tier::Vram, 4096, 4096, 16, 16).unwrap();
    let id = a.object();
    m.free(id).unwrap();
    assert_eq!(
        a.reserve(&mut m, handle(0), 1, 1, 1).err(),
        Some(Error::Stale)
    );
    assert_eq!(a.token_stats().allocations, 0);
}
#[test]
fn dynamic_257_real_request_pins_use_the_existing_broker_capacity() {
    let mut m = memory();
    let mut pool = KvPool::<257>::allocate(&mut m, Tier::Vram, 4096, 4096, 1024, 1).unwrap();
    let requests: Vec<_> = (0..257)
        .map(|i| pool.reserve(&mut m, handle(i), i + 1, 1, 1).unwrap())
        .collect();
    assert_eq!(pool.token_stats().allocations, 257);
    assert_eq!(m.objects().count(), 1); // One physical KV Object, not 257 allocators/Objects.
    assert_eq!(pool.token_stats().allocated_bytes, 514);
    assert_eq!(requests[256].slot(0), Ok(513));
    assert!(pool.reserve(&mut m, handle(257), 258, 1, 1).is_err());
    for r in requests {
        pool.release(&mut m, r).ok().unwrap();
    }
    pool.retire(&mut m).ok().unwrap();
}

#[path = "support/gpu_program.rs"]
mod support;
#[test]
fn model_borrows_real_memory_reservation_and_rejects_pending_or_stale_position() {
    use modelos_core::Work;
    use modelos_models::qwen3::native::metadata::{KvAssignment, Layout, Metadata};
    let mut owner = support::Owner::new();
    let mut pool =
        KvPool::<4>::allocate(&mut owner.memory, Tier::Vram, 4096, 4096, 32, 16).unwrap();
    let mapping = owner.map_object(pool.object(), 0x100000000);
    let r = pool
        .reserve(&mut owner.memory, handle(0), 17, 4, 2)
        .unwrap();
    let mut slots = vec![0; r.capacity() as usize];
    r.write_slots(&mut slots).unwrap();
    assert!(KvAssignment::from_memory(&r, &slots, &mapping).is_err()); // No initialized Version yet.
    unsafe { r.initialize_after_fence() }.unwrap(); // Simulated data/init fence only.
    let mut bad = slots.clone();
    bad.swap(0, 1);
    assert!(KvAssignment::from_memory(&r, &bad, &mapping).is_err());
    let assignments = [KvAssignment::from_memory(&r, &slots, &mapping).unwrap()];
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
    r.begin_write(101, 0, 4).unwrap();
    out.fill(0xa5);
    assert!(metadata.write(&mut out).is_err());
    assert!(out.iter().all(|&v| v == 0xa5));
    // The actual CPU state publication uses the SAME canonical Commit. The
    // physical KV/Step completion here is emulated, not a hardware receipt.
    unsafe { r.commit_after_fence(101, &[9, 10, 11, 12], 4) }.unwrap();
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
        assert!(KvPool::<4>::allocate(&mut m, Tier::Vram, bytes, 4096, tokens, granule).is_err());
        assert_eq!(m.stats(Tier::Vram), initial);
        assert_eq!(m.objects().count(), 0);
    }
    let mut pool = KvPool::<4>::allocate(&mut m, Tier::Vram, 4096, 4096, 32, 16).unwrap();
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
        assert!(pool.reserve(&mut m, h, 1, prompt, output).is_err());
        assert_eq!(pool.token_stats(), before);
    }
    let r = pool.reserve(&mut m, handle(0), 1, 1, 1).unwrap();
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
    let mut old = KvPool::<8>::allocate(&mut m, Tier::Vram, 4096, 4096, 64, 1).unwrap();
    let old_id = old.object();
    let live = old.reserve(&mut m, handle(0), 7, 32, 32).unwrap();
    let before = m.stats(Tier::Vram).allocated_bytes;
    let backing = KvBacking::reserve(&mut m, Tier::Vram, 8192, 4096, 128, 1).unwrap();
    let new_id = backing.object();
    assert_ne!(old_id, new_id);
    assert_eq!(m.stats(Tier::Vram).allocated_bytes, before + 8192);
    let pressure = old.reserve(&mut m, handle(1), 8, 1, 1).err().unwrap();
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
    let live = grown.reserve(&mut m, handle(0), 9, 64, 64).unwrap();
    grown.release(&mut m, live).ok().unwrap();
    grown.retire(&mut m).ok().unwrap();
    assert_eq!(m.stats(Tier::Vram).allocated_bytes, 0);
}

#[test]
fn an_unaffordable_growth_leaves_old_pool_and_other_backing_untouched() {
    use modelos_core::memory::{state::kv::KvBacking, Kind};
    let mut m = memory();
    let other = m.allocate(Kind::Tensor, Tier::Vram, 1 << 19, 4096).unwrap();
    let mut pool = KvPool::<8>::allocate(&mut m, Tier::Vram, 4096, 4096, 64, 1).unwrap();
    let before = m.stats(Tier::Vram).allocated_bytes;
    assert!(matches!(
        KvBacking::reserve(&mut m, Tier::Vram, 1 << 20, 4096, 128, 1),
        Err(Error::NoSpace)
    ));
    assert_eq!(m.stats(Tier::Vram).allocated_bytes, before);
    assert!(m.get(other).is_ok());
    let live = pool.reserve(&mut m, handle(0), 7, 32, 32).unwrap();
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
