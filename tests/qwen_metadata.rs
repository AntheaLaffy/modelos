// SPDX-License-Identifier: MIT
//! Original native causal payload over actual Memory/Mapping owners. No GPU
//! arithmetic, payload initialization or physical MMU evidence. KV reservations
//! and parent Object pins are the actual sole Memory implementation.
use modelos_core::memory::state::KvDemand;
use modelos_core::{
    memory::{
        self,
        state::kv::{KvPool, KvReservation},
    },
    Handle, Work,
};
use modelos_models::qwen3::native::metadata::{KvAssignment, Layout, Metadata};
#[path = "support/gpu_program.rs"]
mod support;
/// The KV's whole Mapping as the one range a model binds.
fn whole(
    m: &modelos_core::gpu::page_tables::Mapping,
) -> modelos_core::memory::state::transfer::MappedRange<'_> {
    modelos_core::memory::state::transfer::MappedRange::new(m, 0, m.bytes()).unwrap()
}
fn work(slot: u32, request: u32, position: u32, count: u32) -> Work {
    Work {
        handle: Handle {
            slot,
            generation: 3,
        },
        request,
        position,
        count,
        token: 41,
    }
}
fn wide(out: &[u8], at: u64) -> u64 {
    u64::from_le_bytes(out[at as usize..at as usize + 8].try_into().unwrap())
}
fn word(out: &[u8], at: u64) -> u32 {
    u32::from_le_bytes(out[at as usize..at as usize + 4].try_into().unwrap())
}
fn pool<const R: usize>(owner: &mut support::Owner) -> KvPool<R> {
    let pool_backing = memory::KvBacking::reserve(
        &mut owner.memory,
        memory::Tier::Vram,
        4096,
        4096,
        1024,
        1,
    )
    .unwrap();
    KvPool::from_backing(&owner.memory, pool_backing).unwrap()
}
fn advance(r: &KvReservation, n: u32) {
    // Only simulated initialization/producer visibility. The real reservation
    // and canonical publication are CPU work, not physical GPU state evidence.
    unsafe { r.initialize_after_fence() }.unwrap();
    if n != 0 {
        r.begin_write(33, 0, n).unwrap();
        unsafe { r.commit_after_fence(33, &vec![2; n as usize], n) }.unwrap();
    }
}
fn ids(r: &KvReservation) -> Vec<u32> {
    let mut s = vec![0; r.capacity() as usize];
    r.write_slots(&mut s).unwrap();
    s
}
#[test]
fn mixed_decode_extend_payload_uses_known_prompt_and_original_indptr_gap() {
    let mut owner = support::Owner::new();
    let mut broker = pool::<257>(&mut owner);
    let pool = owner.map_object(broker.object(), 0x100000000);
    let w = [work(3, 19, 2, 1), work(1, 27, 1, 3)];
    let a = broker
        .reserve(&mut owner.memory, w[0].handle, KvDemand::new(w[0].request, 2, 1).unwrap())
        .unwrap();
    let b = broker
        .reserve(&mut owner.memory, w[1].handle, KvDemand::new(w[1].request, 4, 1).unwrap())
        .unwrap();
    advance(&a, 2);
    advance(&b, 1);
    let slots = [ids(&a), ids(&b)];
    let assignments = [
        KvAssignment::from_memory(&a, &slots[0], whole(&pool)).unwrap(),
        KvAssignment::from_memory(&b, &slots[1], whole(&pool)).unwrap(),
    ];
    let mut prompts = vec![0; 32];
    prompts[8..16].copy_from_slice(&[10, 11, 12, 13, 14, 15, 16, 17]);
    let m = Metadata {
        work: &w,
        decode_rows: 1,
        vocabulary: 50,
        context: 8,
        kv_slots: 16,
        prompt_words: &prompts,
        prompt_stride: 8,
        assignments: &assignments,
    };
    let l = Layout::for_work(&w, 1).unwrap();
    let mut out = vec![0xa5; l.bytes as usize + 8];
    assert_eq!(m.write(&mut out), Ok(l));
    assert_eq!((l.rows, l.index_count, l.indptr_count), (4, 4, 4));
    assert_eq!(
        (0..4)
            .map(|i| wide(&out, l.ids + i * 8))
            .collect::<Vec<_>>(),
        [41, 11, 12, 13]
    );
    assert_eq!(
        (0..4)
            .map(|i| wide(&out, l.positions + i * 8))
            .collect::<Vec<_>>(),
        [2, 1, 2, 3]
    );
    assert_eq!(
        (0..4)
            .map(|i| wide(&out, l.slots + i * 8))
            .collect::<Vec<_>>(),
        [3, 5, 6, 7]
    );
    assert_eq!(
        (0..4)
            .map(|i| wide(&out, l.indices + i * 8))
            .collect::<Vec<_>>(),
        [1, 2, 3, 4]
    );
    assert_eq!(
        (0..4)
            .map(|i| word(&out, l.indptr + i * 4))
            .collect::<Vec<_>>(),
        [0, 3, 3, 4]
    );
    assert_eq!((wide(&out, l.qo), wide(&out, l.qo + 8)), (0, 3));
    assert!(out[l.counter_zero as usize..l.counter_zero as usize + 4096]
        .iter()
        .all(|&v| v == 0));
    assert_eq!(&out[l.bytes as usize..], &[0xa5; 8]);
    assert_eq!(
        owner.memory.free(pool.object()),
        Err(modelos_core::memory::Error::Busy)
    );
    assert!(assignments[0]
        .contains(pool.virtual_address() + 4092, 8)
        .is_err());
    drop(m);
    drop(assignments);
    broker.release(&mut owner.memory, a).ok().unwrap();
    broker.release(&mut owner.memory, b).ok().unwrap();
    owner.unmap(pool);
    broker.retire(&mut owner.memory).ok().unwrap();
}
#[test]
fn late_stale_alias_token_and_extent_errors_never_change_private_payload() {
    let mut owner = support::Owner::new();
    let mut broker = pool::<257>(&mut owner);
    let pool = owner.map_object(broker.object(), 0x100000000);
    let alias = owner.alias(&pool, 0x200000000);
    let w = [work(0, 19, 2, 1), work(1, 27, 1, 3)];
    let a = broker
        .reserve(&mut owner.memory, w[0].handle, KvDemand::new(w[0].request, 2, 1).unwrap())
        .unwrap();
    let b = broker
        .reserve(&mut owner.memory, w[1].handle, KvDemand::new(w[1].request, 4, 1).unwrap())
        .unwrap();
    let slots = [ids(&a), ids(&b)];
    assert!(KvAssignment::from_memory(&a, &slots[0], whole(&pool)).is_err()); // uninitialized
    advance(&a, 2);
    advance(&b, 1);
    let mut permuted = slots[0].clone();
    permuted.swap(0, 1);
    assert!(KvAssignment::from_memory(&a, &permuted, whole(&pool)).is_err());
    assert!(KvAssignment::from_memory(&a, &[0, 2, 3], whole(&pool)).is_err());
    let foreign = owner.map(0x300000000, 4096);
    assert!(KvAssignment::from_memory(&a, &slots[0], whole(&foreign)).is_err());
    let mut prompts = vec![2; 16];
    let mut out = vec![0xa5; 8192];
    let assignments = [
        KvAssignment::from_memory(&a, &slots[0], whole(&pool)).unwrap(),
        KvAssignment::from_memory(&b, &slots[1], whole(&alias)).unwrap(),
    ];
    let metadata = Metadata {
        work: &w,
        decode_rows: 1,
        vocabulary: 50,
        context: 8,
        kv_slots: 16,
        prompt_words: &prompts,
        prompt_stride: 8,
        assignments: &assignments,
    };
    a.begin_write(34, 2, 1).unwrap();
    assert!(metadata.write(&mut out).is_err());
    assert!(out.iter().all(|&b| b == 0xa5));
    unsafe { a.release_writer_after_fence(34) }.unwrap();
    drop(metadata);
    prompts[11] = 50; // Last prefill token, after an otherwise valid decode.
    let metadata = Metadata {
        work: &w,
        decode_rows: 1,
        vocabulary: 50,
        context: 8,
        kv_slots: 16,
        prompt_words: &prompts,
        prompt_stride: 8,
        assignments: &assignments,
    };
    assert!(metadata.write(&mut out).is_err());
    assert!(out.iter().all(|&b| b == 0xa5));
    let mut stale = w;
    stale[1].handle.generation += 1;
    let metadata = Metadata {
        work: &stale,
        prompt_words: &[2; 16],
        ..metadata
    };
    assert!(metadata.write(&mut out).is_err());
    assert!(out.iter().all(|&b| b == 0xa5));
    let metadata = Metadata {
        work: &w,
        prompt_words: &[2; 16],
        kv_slots: 7,
        ..metadata
    };
    assert!(metadata.write(&mut out).is_err());
    assert!(out.iter().all(|&b| b == 0xa5));
    drop(metadata);
    drop(assignments);
    owner.unmap(alias);
    owner.retire(foreign);
    broker.release(&mut owner.memory, a).ok().unwrap();
    broker.release(&mut owner.memory, b).ok().unwrap();
    owner.unmap(pool);
    broker.retire(&mut owner.memory).ok().unwrap();
}
#[test]
fn metadata_sizes_257_requests_without_a_fixed_table() {
    let mut owner = support::Owner::new();
    let mut broker = pool::<257>(&mut owner);
    let pool = owner.map_object(broker.object(), 0x100000000);
    let w: Vec<_> = (0..257).map(|i| work(i, i + 1, 0, 1)).collect();
    let reservations: Vec<_> = w
        .iter()
        .map(|w| {
            let r = broker
                .reserve(&mut owner.memory, w.handle, KvDemand::new(w.request, 1, 1).unwrap())
                .unwrap();
            advance(&r, 0);
            r
        })
        .collect();
    let slots: Vec<_> = reservations.iter().map(ids).collect();
    let assignments: Vec<_> = reservations
        .iter()
        .zip(&slots)
        .map(|(r, s)| KvAssignment::from_memory(r, s, whole(&pool)).unwrap())
        .collect();
    let metadata = Metadata {
        work: &w,
        decode_rows: 257,
        vocabulary: 50,
        context: 8,
        kv_slots: 1025,
        prompt_words: &[],
        prompt_stride: 8,
        assignments: &assignments,
    };
    let l = Layout::for_work(&w, 257).unwrap();
    let mut out = vec![0xa5; l.bytes as usize];
    assert_eq!(metadata.write(&mut out), Ok(l));
    assert_eq!((l.rows, l.indptr_count, l.index_count), (257, 258, 257));
    assert_eq!(word(&out, l.indptr + 257 * 4), 257);
    assert_eq!(wide(&out, l.slots + 256 * 8), 513);
    println!(
        "257-request CPU metadata exact bytes{}; not an arbitrary-shape GPU claim",
        l.bytes
    );
    drop(metadata);
    drop(assignments);
    for r in reservations {
        broker.release(&mut owner.memory, r).ok().unwrap();
    }
    owner.unmap(pool);
    broker.retire(&mut owner.memory).ok().unwrap();
}

#[test]
fn one_private_request_capacity_holds_prefill_then_decode_payload() {
    let mut owner = support::Owner::new();
    let mut broker = pool::<2>(&mut owner);
    let mapped = owner.map_object(broker.object(), 0x100000000);
    let prefill = [work(0, 17, 0, 128)];
    let reservation = broker
        .reserve(&mut owner.memory, prefill[0].handle, KvDemand::new(17, 128, 2).unwrap())
        .unwrap();
    advance(&reservation, 0); // Pool initialization/visibility is simulated.
    let slots = ids(&reservation);
    let assignments = [KvAssignment::from_memory(&reservation, &slots, whole(&mapped)).unwrap()];
    let prompt: Vec<_> = (0..256).map(|i| i % 50).collect();
    let bytes = Layout::capacity(128, 1, broker.tokens()).unwrap() as usize;
    let mut output = vec![0xa5; bytes + 16];
    let metadata = Metadata {
        work: &prefill,
        decode_rows: 0,
        vocabulary: 50,
        context: 256,
        kv_slots: 1025,
        prompt_words: &prompt,
        prompt_stride: 256,
        assignments: &assignments,
    };
    let layout = metadata.write(&mut output[..bytes]).unwrap();
    assert_eq!((layout.rows, layout.index_count), (128, 0));
    assert_eq!(
        (
            wide(&output, layout.ids),
            wide(&output, layout.ids + 127 * 8)
        ),
        (0, 27)
    );
    assert!(output[bytes..].iter().all(|&b| b == 0xa5));
    drop(metadata);
    drop(assignments);
    reservation.begin_write(33, 0, 128).unwrap();
    unsafe {
        reservation.commit_after_fence(
            33,
            &prompt[..128].iter().map(|&t| t as i32).collect::<Vec<_>>(),
            128,
        )
    }
    .unwrap();
    assert_eq!(reservation.version().position, 128);
    let decode = [work(0, 17, 128, 1)];
    let assignments = [KvAssignment::from_memory(&reservation, &slots, whole(&mapped)).unwrap()];
    let metadata = Metadata {
        work: &decode,
        decode_rows: 1,
        vocabulary: 50,
        context: 256,
        kv_slots: 1025,
        prompt_words: &prompt,
        prompt_stride: 256,
        assignments: &assignments,
    };
    let layout = metadata.write(&mut output[..bytes]).unwrap();
    assert_eq!((layout.rows, layout.index_count), (1, 129));
    assert_eq!(
        (wide(&output, layout.ids), wide(&output, layout.positions)),
        (41, 128)
    );
    assert!(layout.bytes as usize <= bytes);
    assert!(output[bytes..].iter().all(|&b| b == 0xa5));
    drop(metadata);
    drop(assignments);
    broker.release(&mut owner.memory, reservation).ok().unwrap();
    owner.unmap(mapped);
    broker.retire(&mut owner.memory).ok().unwrap();
}

#[test]
fn decode_operand_addresses_stay_fixed_while_causal_indices_grow() {
    let first = Layout::for_work(&[work(0, 7, 1, 1), work(1, 8, 6, 1)], 2).unwrap();
    for position in [2, 3, 32, 4095] {
        let next =
            Layout::for_work(&[work(0, 7, position, 1), work(1, 8, position + 5, 1)], 2).unwrap();
        assert_eq!(
            (
                next.ids,
                next.positions,
                next.slots,
                next.lengths,
                next.indptr,
                next.qo,
                next.counter_zero,
                next.indices
            ),
            (
                first.ids,
                first.positions,
                first.slots,
                first.lengths,
                first.indptr,
                first.qo,
                first.counter_zero,
                first.indices
            )
        );
        assert_eq!(next.index_count, 2 * position + 7);
        assert_eq!(next.bytes, next.indices + u64::from(next.index_count) * 8);
        assert!(next.indices >= next.counter_zero + 4096);
        assert!(next.bytes > first.bytes);
    }
}
