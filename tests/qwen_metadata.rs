// SPDX-License-Identifier: MIT
//! Original native causal payload over actual Memory/Mapping owners. No GPU
//! arithmetic, real reservation policy, payload initialization or MMU evidence.
use modelos_core::{
    models::qwen3::native::metadata::{KvAssignment, Layout, Metadata},
    Handle, Work,
};
#[path = "support/gpu_program.rs"]
mod support;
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
#[test]
fn mixed_decode_extend_payload_uses_known_prompt_and_original_indptr_gap() {
    let mut owner = support::Owner::new();
    let pool = owner.map(0x100000000, 4096);
    let w = [work(3, 19, 2, 1), work(1, 27, 1, 3)];
    let slots = [vec![9, 3, 6], vec![4, 8, 1, 7]];
    let assignments: Vec<_> = w
        .iter()
        .zip(&slots)
        .map(|(w, s)| {
            unsafe { KvAssignment::after_reservation(w.handle, w.request, s, &pool) }.unwrap()
        })
        .collect();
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
        [6, 8, 1, 7]
    );
    assert_eq!(
        (0..4)
            .map(|i| wide(&out, l.indices + i * 8))
            .collect::<Vec<_>>(),
        [9, 3, 6, 4]
    );
    assert_eq!(
        (0..4)
            .map(|i| word(&out, l.indptr + i * 4))
            .collect::<Vec<_>>(),
        [0, 3, 3, 4]
    );
    assert_eq!((wide(&out, l.qo), wide(&out, l.qo + 8)), (0, 3));
    assert!(out[l.counter_zero as usize..l.bytes as usize]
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
    owner.retire(pool);
}
#[test]
fn late_stale_alias_token_and_extent_errors_never_change_private_payload() {
    let mut owner = support::Owner::new();
    let pool = owner.map(0x100000000, 4096);
    let alias = owner.alias(&pool, 0x200000000);
    let w = [work(0, 19, 2, 1), work(1, 27, 1, 3)];
    let slots = [vec![9, 3, 6], vec![6, 8, 1, 7]];
    let mut prompts = vec![2; 16];
    let mut out = vec![0xa5; 8192];
    let a = unsafe { KvAssignment::after_reservation(w[0].handle, w[0].request, &slots[0], &pool) }
        .unwrap();
    let b =
        unsafe { KvAssignment::after_reservation(w[1].handle, w[1].request, &slots[1], &alias) }
            .unwrap();
    let assignments = [a, b];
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
    // New decode slot6 aliases the other Request's PRIOR context, through a
    // different VA of the same exact Object generation.
    assert!(metadata.write(&mut out).is_err());
    assert!(out.iter().all(|&b| b == 0xa5));
    drop(metadata);
    drop(assignments);
    let valid = [vec![9, 3, 6], vec![4, 8, 1, 7]];
    let assignments: Vec<_> = w
        .iter()
        .zip(&valid)
        .map(|(w, s)| {
            unsafe { KvAssignment::after_reservation(w.handle, w.request, s, &pool) }.unwrap()
        })
        .collect();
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
        kv_slots: 8,
        ..metadata
    };
    assert!(metadata.write(&mut out).is_err());
    assert!(out.iter().all(|&b| b == 0xa5));
    assert!(unsafe { KvAssignment::after_reservation(w[0].handle, 19, &[1, 1], &pool) }.is_err());
    assert!(unsafe { KvAssignment::after_reservation(w[0].handle, 19, &[0], &pool) }.is_err());
    drop(metadata);
    drop(assignments);
    owner.unmap(alias);
    owner.retire(pool);
}
#[test]
fn metadata_sizes_257_requests_without_a_fixed_table() {
    let mut owner = support::Owner::new();
    let pool = owner.map(0x100000000, 4096);
    let w: Vec<_> = (0..257).map(|i| work(i, i + 1, 0, 1)).collect();
    let slots: Vec<_> = (1..=257).map(|i| vec![i]).collect();
    let assignments: Vec<_> = w
        .iter()
        .zip(&slots)
        .map(|(w, s)| {
            unsafe { KvAssignment::after_reservation(w.handle, w.request, s, &pool) }.unwrap()
        })
        .collect();
    let metadata = Metadata {
        work: &w,
        decode_rows: 257,
        vocabulary: 50,
        context: 8,
        kv_slots: 300,
        prompt_words: &[],
        prompt_stride: 8,
        assignments: &assignments,
    };
    let l = Layout::for_work(&w, 257).unwrap();
    let mut out = vec![0xa5; l.bytes as usize];
    assert_eq!(metadata.write(&mut out), Ok(l));
    assert_eq!((l.rows, l.indptr_count, l.index_count), (257, 258, 257));
    assert_eq!(word(&out, l.indptr + 257 * 4), 257);
    assert_eq!(wide(&out, l.slots + 256 * 8), 257);
    println!(
        "257-request CPU metadata exact bytes{}; not an arbitrary-shape GPU claim",
        l.bytes
    );
    drop(metadata);
    drop(assignments);
    owner.retire(pool);
}
