// SPDX-License-Identifier: MIT
//! Actual Memory reservation/generation/Version and MMU, emulated data fences.
use modelos_core::memory::state::KvDemand;
use modelos_core::{
    image::NativeHeader,
    memory::state::transfer::MappedRange,
    memory::{state::kv::{KvBacking, KvPool}, Tier},
    Handle, Work,
};
use modelos_models::{
    qwen3::native::metadata::{KvAssignment, Metadata},
    qwen3_5::{
        image::Schema,
        metadata::{Layout, Round},
        state,
    },
};
#[path = "support/gpu_program.rs"]
mod support;
/// The KV's whole Mapping as the one range a model binds.
fn whole(
    m: &modelos_core::gpu::page_tables::Mapping,
) -> modelos_core::memory::state::transfer::MappedRange<'_> {
    modelos_core::memory::state::transfer::MappedRange::new(m, 0, m.bytes()).unwrap()
}
fn input() -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let p = std::path::PathBuf::from(
        std::env::var_os("MODELOS_HYBRID_PREVIEW").expect("original Image metadata"),
    );
    (
        std::fs::read(p.join("header.bin")).unwrap(),
        std::fs::read(p.join("directory.bin")).unwrap(),
        std::fs::read(p.join("schema.bin")).unwrap(),
    )
}
#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW"]
fn sixteen_actual_reservations_stage_cold_then_mixed_known_input_waves() {
    let (p, d, s) = input();
    let bytes = u64::from_le_bytes(p[16..24].try_into().unwrap());
    let h = NativeHeader::parse(&p, bytes).unwrap();
    let schema = Schema::parse(&s, h.bind(&d).unwrap()).unwrap();
    let state = state::Layout::for_tokens(&schema, 256).unwrap();
    let layout = Layout::for_model(&schema, 256).unwrap();
    let mut owner = support::Owner::new();
    let pool_backing =
        KvBacking::reserve(&mut owner.memory, Tier::Vram, state.bytes(), 4096, 256, 1).unwrap();
    let mut pool = KvPool::<32>::from_backing(&owner.memory, pool_backing).unwrap();
    let map = owner.map_object(pool.object(), 0x400000000);
    let mut work = Vec::new();
    let mut reservations = Vec::new();
    let mut prompts = vec![0; 16 * schema.facts().sequence as usize];
    let stride = schema.facts().sequence as usize;
    for i in 0..16 {
        let w = Work {
            handle: Handle {
                slot: i,
                generation: 1,
            },
            request: i + 1,
            position: 0,
            count: 1,
            token: 999,
        };
        let r = pool
            .reserve(
                &mut owner.memory,
                w.handle,
                KvDemand::new(
                    w.request,
                    if i < 8 { 2 } else { 3 },
                    if i < 8 { 5 } else { 4 },
                )
                .unwrap(),
            )
            .unwrap();
        unsafe { r.initialize_after_fence() }.unwrap();
        prompts[i as usize * stride..i as usize * stride + 3].copy_from_slice(&[
            101 + i,
            201 + i,
            301 + i,
        ]);
        work.push(w);
        reservations.push(r);
    }
    let slots: Vec<Vec<u32>> = reservations
        .iter()
        .map(|r| {
            let mut v = vec![0; r.capacity() as usize];
            r.write_slots(&mut v).unwrap();
            v
        })
        .collect();
    let assignments: Vec<_> = reservations
        .iter()
        .zip(&slots)
        .map(|(r, s)| KvAssignment::from_memory(r, s, whole(&map)).unwrap())
        .collect();
    let destination = owner.map(0x800000000, layout.bytes());
    let mut out = vec![0xa5; layout.bytes() as usize];
    let round = |work, decode_rows| Round {
        common: Metadata {
            work,
            decode_rows,
            vocabulary: schema.facts().vocab,
            context: schema.facts().sequence,
            kv_slots: 257,
            prompt_words: &prompts,
            prompt_stride: schema.facts().sequence,
            assignments: &assignments,
        },
        kv: whole(&map),
        chunk: None,
    };
    let written = round(&work, 0).write(&layout, &mut out).unwrap();
    assert_eq!(
        (
            written.summary.rows,
            written.summary.indices,
            written.summary.blocks,
            written.initial_count
        ),
        (16, 16, 16, 16)
    );
    let dest = MappedRange::new(&destination, 0, layout.bytes()).unwrap();
    let bound = unsafe { written.bind(&layout, &out, dest) }.unwrap();
    assert_eq!(bound.initial_slots, (0..16).collect::<Vec<_>>());
    let word = |range: MappedRange<'_>, i: usize| {
        let at = (range.address() - dest.address()) as usize + i * 4;
        u32::from_le_bytes(out[at..at + 4].try_into().unwrap())
    };
    let wide = |range: MappedRange<'_>, i: usize| {
        let at = (range.address() - dest.address()) as usize + i * 8;
        u64::from_le_bytes(out[at..at + 8].try_into().unwrap())
    };
    for i in 0..16 {
        assert_eq!(wide(bound.inputs.ids, i), 101 + i as u64);
        assert_eq!(
            word(bound.inputs.gdn_indices, i),
            i as u32 + u32::from(state.has_mtp())
        );
        assert_eq!(wide(bound.inputs.store_indices, i), slots[i][0] as u64);
        assert_eq!(word(bound.inputs.tables.indices, i), slots[i][0]);
    }
    assert_eq!(word(bound.inputs.expert_mask, 0), 128);
    let zero = (bound.zeros.address() - dest.address()) as usize;
    assert!(out[zero..zero + 4096].iter().all(|b| *b == 0));
    drop(bound);
    // Explicit EMULATED first-two-token data fences, canonical Memory Commit.
    let mut warm = work.clone();
    for (i, r) in reservations.iter().enumerate() {
        r.begin_write(10 + i as u64, 0, 2).unwrap();
        unsafe { r.commit_after_fence(10 + i as u64, &[101 + i as i32, 201 + i as i32], 2) }
            .unwrap();
        warm[i].position = 2;
        warm[i].token = 901 + i as u32;
    }
    let work = warm;
    let written = round(&work, 8).write(&layout, &mut out).unwrap();
    assert_eq!(
        (
            written.summary.indices,
            written.summary.blocks,
            written.summary.partial_rows,
            written.initial_count
        ),
        (48, 16, 16, 0)
    );
    let bound = unsafe { written.bind(&layout, &out, dest) }.unwrap();
    let wide = |range: MappedRange<'_>, i: usize| {
        let at = (range.address() - dest.address()) as usize + i * 8;
        u64::from_le_bytes(out[at..at + 8].try_into().unwrap())
    };
    for i in 0..16 {
        assert_eq!(
            wide(bound.inputs.ids, i),
            if i < 8 {
                901 + i as u64
            } else {
                301 + i as u64
            }
        );
        for axis in 0..3 {
            assert_eq!(wide(bound.inputs.positions, axis * 128 + i), 2);
        }
    }
    drop(bound);
    let old = out.clone();
    let mut bad = work.clone();
    bad[15].handle.generation += 1;
    assert!(round(&bad, 8).write(&layout, &mut out).is_err());
    assert_eq!(out, old);
    reservations[15].begin_write(500, 2, 1).unwrap();
    assert!(round(&work, 8).write(&layout, &mut out).is_err());
    assert_eq!(out, old);
    unsafe { reservations[15].release_writer_after_fence(500) }.unwrap();
    let mut short = vec![0x77; layout.bytes() as usize - 1];
    assert!(round(&work, 8).write(&layout, &mut short).is_err());
    assert!(short.iter().all(|b| *b == 0x77));
    // Real Mapping identities and serializer; CPU alias/data visibility are
    // EMULATED, as in the existing common native metadata-port fixture.
    let source = owner.map_in(Tier::Ram, 0xc00000000, layout.bytes());
    let cells: Vec<_> = (0..layout.bytes())
        .map(|_| std::cell::UnsafeCell::new(0u8))
        .collect();
    let port = unsafe {
        modelos_models::qwen3_5::metadata::Port::after_mapping(
            layout,
            MappedRange::new(&source, 0, layout.bytes()).unwrap(),
            &cells,
            dest,
            whole(&map),
        )
    }
    .unwrap();
    let prepared = unsafe { port.prepare(round(&work, 8).common, None) }.unwrap();
    let modelos_models::qwen3_5::commands::Command::Copy {
        source: src,
        destination: dst,
        bytes: n,
    } = prepared.publication.unwrap()
    else {
        panic!("Distinct destination requires the same Program's CE publication")
    };
    assert_eq!(
        (src, dst, n as u64),
        (source.virtual_address(), dest.address(), prepared.bytes)
    );
    assert!(prepared.bound.initial_slots.is_empty());
    assert_eq!(
        prepared.bound.inputs.ids.mapping().object(),
        destination.object()
    );
    println!("real_requests=16 cold_indices=16 warm_indices=48 blocks=16 metadata_capacity={} known_prompt/decode/MRoPE/GDN_slots agree; EMULATED data fences, no GPU",layout.bytes());
}

#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW; original negative-state/sink semantics, EMULATED data"]
fn partial_prefill_and_decode_keep_only_live_reservations_and_state_slots() {
    let (p, d, s) = input();
    let bytes = u64::from_le_bytes(p[16..24].try_into().unwrap());
    let h = NativeHeader::parse(&p, bytes).unwrap();
    let schema = Schema::parse(&s, h.bind(&d).unwrap()).unwrap();
    let geometry = state::Layout::for_tokens(&schema, 4).unwrap();
    let layout = Layout::for_model(&schema, 4).unwrap();
    let mut owner = support::Owner::new();
    let pool_backing =
        KvBacking::reserve(&mut owner.memory, Tier::Vram, geometry.bytes(), 2 << 20, 4, 1).unwrap();
    let mut pool = KvPool::<32>::from_backing(&owner.memory, pool_backing).unwrap();
    let map = owner.map_object(pool.object(), 0x400000000);
    let mut work: Vec<_> = [2, 15]
        .into_iter()
        .enumerate()
        .map(|(i, slot)| Work {
            handle: Handle {
                slot,
                generation: 1,
            },
            request: i as u32 + 11,
            position: 0,
            count: 1,
            token: 999,
        })
        .collect();
    let reservations: Vec<_> = work
        .iter()
        .map(|w| {
            let r = pool
                .reserve(&mut owner.memory, w.handle, KvDemand::new(w.request, 1, 1).unwrap())
                .unwrap();
            unsafe { r.initialize_after_fence() }.unwrap();
            r
        })
        .collect();
    let slots: Vec<Vec<u32>> = reservations
        .iter()
        .map(|r| {
            let mut p = vec![0; r.capacity() as usize];
            r.write_slots(&mut p).unwrap();
            p
        })
        .collect();
    let assignments: Vec<_> = reservations
        .iter()
        .zip(&slots)
        .map(|(r, p)| KvAssignment::from_memory(r, p, whole(&map)).unwrap())
        .collect();
    let mut prompts = vec![0; 16 * schema.facts().sequence as usize];
    for (i, w) in work.iter().enumerate() {
        prompts[w.handle.slot as usize * schema.facts().sequence as usize] = 101 + i as u32;
    }
    // All four real KV cells are already reserved. Padding may consume none.
    assert!(pool
        .reserve(
            &mut owner.memory,
            Handle {
                slot: 7,
                generation: 1
            },
            KvDemand::new(99, 1, 1).unwrap(),
        )
        .is_err());
    let mut out = vec![0xa5; layout.bytes() as usize];
    let destination = owner.map(0x800000000, layout.bytes());
    let dest = MappedRange::new(&destination, 0, layout.bytes()).unwrap();
    let written = Round {
        common: Metadata {
            work: &work,
            decode_rows: 0,
            vocabulary: schema.facts().vocab,
            context: schema.facts().sequence,
            kv_slots: 5,
            prompt_words: &prompts,
            prompt_stride: schema.facts().sequence,
            assignments: &assignments,
        },
        kv: whole(&map),
        chunk: None,
    }
    .write(&layout, &mut out)
    .unwrap();
    assert_eq!(
        (
            written.summary.rows,
            written.summary.indices,
            written.summary.blocks,
            written.initial_count
        ),
        (2, 2, 2, 2)
    );
    assert_eq!(written.physical_rows, 128);
    let bound = unsafe { written.bind(&layout, &out, dest) }.unwrap();
    assert_eq!(bound.initial_slots, &[2, 15]);
    let word = |range: MappedRange<'_>, i: usize| {
        let at = (range.address() - dest.address()) as usize + i * 4;
        u32::from_le_bytes(out[at..at + 4].try_into().unwrap())
    };
    let wide = |range: MappedRange<'_>, i: usize| {
        let at = (range.address() - dest.address()) as usize + i * 8;
        u64::from_le_bytes(out[at..at + 8].try_into().unwrap())
    };
    for i in 0..128 {
        assert_eq!(
            wide(bound.inputs.ids, i),
            if i < 2 { 101 + i as u64 } else { 0 }
        );
        assert_eq!(
            wide(bound.inputs.store_indices, i),
            if i < 2 { slots[i][0] as u64 } else { 0 }
        );
        for axis in 0..3 {
            assert_eq!(wide(bound.inputs.positions, axis * 128 + i), 0);
        }
    }
    let prompt = bound.prompt.as_ref().unwrap();
    assert_eq!(prompt.plan.shape().sequences, 2);
    for i in 0..2 {
        assert_eq!(
            word(prompt.tables.indices, i),
            work[i].handle.slot + u32::from(geometry.has_mtp())
        );
        assert_eq!(word(bound.inputs.tables.indices, i), slots[i][0]);
    }
    assert_eq!(word(bound.inputs.expert_mask, 0), 128);
    assert_eq!(assignments.len(), 2);
    for r in &reservations {
        assert_eq!(r.version().position, 0);
        assert!(r.writer().is_none());
    }
    drop(bound);
    // Emulate completion of the one known input, then stage REAL decode:
    // its fourteen padded rows use immutable KV0 and negative GDN indices.
    for (i, r) in reservations.iter().enumerate() {
        r.begin_write(80 + i as u64, 0, 1).unwrap();
        unsafe { r.commit_after_fence(80 + i as u64, &[101 + i as i32], 1) }.unwrap();
        work[i].position = 1;
        work[i].token = 777 + i as u32;
    }
    let written = Round {
        common: Metadata {
            work: &work,
            decode_rows: 2,
            vocabulary: schema.facts().vocab,
            context: schema.facts().sequence,
            kv_slots: 5,
            prompt_words: &prompts,
            prompt_stride: schema.facts().sequence,
            assignments: &assignments,
        },
        kv: whole(&map),
        chunk: Some(2),
    }
    .write(&layout, &mut out)
    .unwrap();
    assert_eq!(written.physical_rows, 16);
    assert_eq!(written.summary.rows, 16);
    assert_eq!(written.initial_count, 0);
    let bound = unsafe { written.bind(&layout, &out, dest) }.unwrap();
    assert!(bound.prompt.is_none());
    let word = |range: MappedRange<'_>, i: usize| {
        let at = (range.address() - dest.address()) as usize + i * 4;
        u32::from_le_bytes(out[at..at + 4].try_into().unwrap())
    };
    let wide = |range: MappedRange<'_>, i: usize| {
        let at = (range.address() - dest.address()) as usize + i * 8;
        u64::from_le_bytes(out[at..at + 8].try_into().unwrap())
    };
    for i in 0..16 {
        assert_eq!(
            wide(bound.inputs.ids, i),
            if i < 2 { 777 + i as u64 } else { 0 }
        );
        assert_eq!(
            wide(bound.inputs.store_indices, i),
            if i < 2 { slots[i][1] as u64 } else { 0 }
        );
        assert_eq!(
            word(bound.inputs.gdn_indices, i),
            if i < 2 {
                work[i].handle.slot + u32::from(geometry.has_mtp())
            } else {
                u32::MAX
            }
        );
    }
    assert_eq!(assignments.len(), 2);
    assert!(pool
        .reserve(
            &mut owner.memory,
            Handle {
                slot: 7,
                generation: 1
            },
            KvDemand::new(99, 1, 1).unwrap(),
        )
        .is_err());
    println!("live_requests=2 prefill_physical128/decode_physical16 real_KV_capacity4/full, no dummy pins/Versions; EMULATED data fences");
    drop(bound);
    drop(assignments);
    for r in reservations {
        pool.release(&mut owner.memory, r).ok().unwrap();
    }
    owner.unmap(map);
    pool.retire(&mut owner.memory).ok().unwrap();
    owner.retire(destination);
}

#[test]
#[ignore = "published original Image; actual Memory reservations, EMULATED metadata/data fences"]
fn parallel_prompt_metadata_uses_exact_reservations_ragged_chunks_and_physical_padding() {
    let (p, d, s) = input();
    let bytes = u64::from_le_bytes(p[16..24].try_into().unwrap());
    let h = NativeHeader::parse(&p, bytes).unwrap();
    let schema = Schema::parse(&s, h.bind(&d).unwrap()).unwrap();
    for full in [false, true] {
        let geometry = state::Layout::for_tokens(&schema, 4096).unwrap();
        let layout = Layout::for_model(&schema, 4096).unwrap();
        let mut owner = support::Owner::new();
        let pool_backing = KvBacking::reserve(
            &mut owner.memory,
            Tier::Vram,
            geometry.bytes(),
            2 << 20,
            4096,
            1,
        )
        .unwrap();
        let mut pool = KvPool::<32>::from_backing(&owner.memory, pool_backing).unwrap();
        let map = owner.map_object(pool.object(), 0x400000000);
        let work: Vec<_> = if full {
            (0..16)
                .map(|slot| Work {
                    handle: Handle {
                        slot,
                        generation: 1,
                    },
                    request: slot + 1,
                    position: 0,
                    count: 128,
                    token: 999,
                })
                .collect()
        } else {
            [(15, 1, 1), (2, 3, 65), (3, 0, 127)]
                .into_iter()
                .map(|(slot, position, count)| Work {
                    handle: Handle {
                        slot,
                        generation: 1,
                    },
                    request: slot + 1,
                    position,
                    count,
                    token: 9001,
                })
                .collect()
        };
        let leading = if full { 0 } else { 1 };
        let stride = schema.facts().sequence as usize;
        let mut prompts = vec![0; 16 * stride];
        let mut reservations = Vec::new();
        for (i, w) in work.iter().enumerate() {
            let end = w.position + w.count;
            let begin = w.handle.slot as usize * stride;
            for n in 0..end {
                prompts[begin + n as usize] = 100 + w.handle.slot * 100 + n;
            }
            let r = pool
                .reserve(
                    &mut owner.memory,
                    w.handle,
                    KvDemand::new(
                        w.request,
                        if i < leading { w.position } else { end },
                        if i < leading { 2 } else { 1 },
                    )
                    .unwrap(),
                )
                .unwrap();
            unsafe { r.initialize_after_fence() }.unwrap();
            if w.position != 0 {
                r.begin_write(100 + i as u64, 0, w.position).unwrap();
                let prefix: Vec<_> = prompts[begin..begin + w.position as usize]
                    .iter()
                    .map(|&t| t as i32)
                    .collect();
                unsafe { r.commit_after_fence(100 + i as u64, &prefix, w.position) }.unwrap();
            }
            reservations.push(r);
        }
        let slots: Vec<Vec<u32>> = reservations
            .iter()
            .map(|r| {
                let mut p = vec![0; r.capacity() as usize];
                r.write_slots(&mut p).unwrap();
                p
            })
            .collect();
        let assignments: Vec<_> = reservations
            .iter()
            .zip(&slots)
            .map(|(r, p)| KvAssignment::from_memory(r, p, whole(&map)).unwrap())
            .collect();
        let destination = owner.map(0x800000000, layout.bytes());
        let dest = MappedRange::new(&destination, 0, layout.bytes()).unwrap();
        let mut out = vec![0xa5; layout.bytes() as usize];
        let common = |work| Metadata {
            work,
            decode_rows: leading as u32,
            vocabulary: schema.facts().vocab,
            context: schema.facts().sequence,
            kv_slots: 4097,
            prompt_words: &prompts,
            prompt_stride: schema.facts().sequence,
            assignments: &assignments,
        };
        let written = Round {
            common: common(&work),
            kv: whole(&map),
            chunk: None,
        }
        .write(&layout, &mut out)
        .unwrap();
        let bound = unsafe { written.bind(&layout, &out, dest) }.unwrap();
        let prompt = bound.prompt.as_ref().unwrap();
        let tokens = work.iter().map(|w| w.count).sum::<u32>();
        assert_eq!(written.physical_rows, 2048);
        assert_eq!(
            (
                written.summary.rows,
                prompt.plan.shape().tokens,
                prompt.plan.shape().sequences
            ),
            (tokens, tokens, work.len() as u32)
        );
        assert_eq!(written.summary.blocks, if full { 192 } else { 20 });
        assert!(!written.summary.partition);
        assert_eq!(prompt.plan.shape().chunks, if full { 32 } else { 5 });
        assert_eq!(
            bound.initial_slots,
            work.iter()
                .filter(|w| w.position == 0)
                .map(|w| w.handle.slot)
                .collect::<Vec<_>>()
        );
        let wide = |r: MappedRange<'_>, i: usize| {
            let at = (r.address() - dest.address()) as usize + i * 8;
            u64::from_le_bytes(out[at..at + 8].try_into().unwrap())
        };
        let word = |r: MappedRange<'_>, i: usize| {
            let at = (r.address() - dest.address()) as usize + i * 4;
            u32::from_le_bytes(out[at..at + 4].try_into().unwrap())
        };
        let mut row = 0;
        let mut chunks = 0;
        let mut page = 0;
        for (i, w) in work.iter().enumerate() {
            assert_eq!(
                word(prompt.tables.indices, i),
                w.handle.slot + u32::from(schema.mtp().unwrap().is_some())
            );
            let at = (prompt.tables.has_initial.address() - dest.address()) as usize + i;
            assert_eq!(out[at], u8::from(w.position != 0));
            assert_eq!(word(prompt.tables.indptr, i), row);
            assert_eq!(word(bound.inputs.tables.query_indptr, i), row);
            assert_eq!(wide(prompt.tables.chunk_offsets, i), chunks as u64);
            for j in 0..w.count.div_ceil(64) {
                assert_eq!(word(prompt.tables.chunk_indices, chunks * 2), i as u32);
                assert_eq!(word(prompt.tables.chunk_indices, chunks * 2 + 1), j);
                chunks += 1;
            }
            for p in w.position..w.position + w.count {
                assert_eq!(
                    wide(bound.inputs.ids, row as usize),
                    if i < leading {
                        w.token as u64
                    } else {
                        prompts[w.handle.slot as usize * stride + p as usize] as u64
                    }
                );
                assert_eq!(
                    wide(bound.inputs.store_indices, row as usize),
                    slots[i][p as usize] as u64
                );
                for axis in 0..3 {
                    assert_eq!(
                        wide(bound.inputs.positions, axis * 2048 + row as usize),
                        p as u64
                    );
                }
                row += 1;
            }
            assert_eq!(prompt.plan.last_row(i as u32).unwrap(), row - 1);
            for &slot in &slots[i][..(w.position + w.count) as usize] {
                assert_eq!(word(bound.inputs.tables.indices, page), slot);
                page += 1;
            }
        }
        assert_eq!(word(prompt.tables.indptr, work.len()), tokens);
        assert_eq!(wide(prompt.tables.chunk_offsets, work.len()), chunks as u64);
        assert_eq!(written.summary.indices, page as u32);
        for row in tokens as usize..2048 {
            assert_eq!(wide(bound.inputs.ids, row), 0);
            assert_eq!(wide(bound.inputs.store_indices, row), 0);
            for axis in 0..3 {
                assert_eq!(wide(bound.inputs.positions, axis * 2048 + row), 0);
            }
        }
        assert_eq!(word(bound.inputs.expert_mask, 0), 2048);
        for (r, w) in reservations.iter().zip(&work) {
            assert_eq!(r.version().position, w.position as u64);
            assert!(r.writer().is_none());
        }
        println!("live_requests={} logical_tokens={tokens} physical_rows=2048 chunks={chunks} real_context_indices={page} blocks={} metadata_bytes={}; canonical Memory ownership, data/fences EMULATED",work.len(),written.summary.blocks,layout.bytes());
        drop(bound);
        let before = out.clone();
        let mut wrong = work.clone();
        wrong.last_mut().unwrap().handle.generation += 1;
        assert!(Round {
            common: common(&wrong),
            kv: whole(&map),
            chunk: None
        }
        .write(&layout, &mut out)
        .is_err());
        assert_eq!(out, before);
        reservations[0]
            .begin_write(999, work[0].position, work[0].count)
            .unwrap();
        assert!(Round {
            common: common(&work),
            kv: whole(&map),
            chunk: None
        }
        .write(&layout, &mut out)
        .is_err());
        assert_eq!(out, before);
        unsafe { reservations[0].release_writer_after_fence(999) }.unwrap();
        assert!(Round {
            common: common(&work),
            kv: whole(&map),
            chunk: Some(64)
        }
        .write(&layout, &mut out)
        .is_err());
        assert_eq!(out, before);
        drop(assignments);
        for r in reservations {
            pool.release(&mut owner.memory, r).ok().unwrap();
        }
        owner.unmap(map);
        pool.retire(&mut owner.memory).ok().unwrap();
        owner.retire(destination);
    }
}

#[test]
#[ignore = "actual Image/Memory ownership; phase and bytes checked, GPU fences EMULATED"]
fn one_prompt_token_keeps_extend_tables_while_a_real_decode_uses_decode_tables() {
    let (p, d, s) = input();
    let h = NativeHeader::parse(&p, u64::from_le_bytes(p[16..24].try_into().unwrap())).unwrap();
    let schema = Schema::parse(&s, h.bind(&d).unwrap()).unwrap();
    for (position, decode) in [(0, false), (124, false), (125, true)] {
        let geometry = state::Layout::for_tokens(&schema, 4096).unwrap();
        let layout = Layout::for_model(&schema, 4096).unwrap();
        let mut owner = support::Owner::new();
        let pool_backing = KvBacking::reserve(
            &mut owner.memory,
            Tier::Vram,
            geometry.bytes(),
            2 << 20,
            4096,
            1,
        )
        .unwrap();
        let mut pool = KvPool::<32>::from_backing(&owner.memory, pool_backing).unwrap();
        let map = owner.map_object(pool.object(), 0x400000000);
        let handle = Handle {
            slot: 2,
            generation: 1,
        };
        let reservation = pool
            .reserve(&mut owner.memory, handle, KvDemand::new(17, 125, 2).unwrap())
            .unwrap();
        unsafe { reservation.initialize_after_fence() }.unwrap();
        let stride = schema.facts().sequence as usize;
        let mut words = vec![0; 16 * stride];
        for n in 0..125 {
            words[2 * stride + n] = 101 + n as u32;
        }
        if position != 0 {
            reservation.begin_write(90, 0, position).unwrap();
            let prefix: Vec<_> = words[2 * stride..2 * stride + position as usize]
                .iter()
                .map(|&x| x as i32)
                .collect();
            unsafe { reservation.commit_after_fence(90, &prefix, position) }.unwrap();
        }
        let mut slots = vec![0; reservation.capacity() as usize];
        reservation.write_slots(&mut slots).unwrap();
        let assignments = [KvAssignment::from_memory(&reservation, &slots, whole(&map)).unwrap()];
        let work = [Work {
            handle,
            request: 17,
            position,
            count: 1,
            token: 901,
        }];
        let destination = owner.map(0x800000000, layout.bytes());
        let dest = MappedRange::new(&destination, 0, layout.bytes()).unwrap();
        let mut out = vec![0xa5; layout.bytes() as usize];
        let common = Metadata {
            work: &work,
            decode_rows: u32::from(decode),
            vocabulary: schema.facts().vocab,
            context: schema.facts().sequence,
            kv_slots: 4097,
            prompt_words: &words,
            prompt_stride: schema.facts().sequence,
            assignments: &assignments,
        };
        let written = Round {
            common,
            kv: whole(&map),
            chunk: None,
        }
        .write(&layout, &mut out)
        .unwrap();
        let bound = unsafe { written.bind(&layout, &out, dest) }.unwrap();
        assert_eq!(
            bound.prompt.is_some(),
            !decode,
            "position={position} decode_rows={} cannot be replaced by count>1",
            u32::from(decode)
        );
        assert_eq!(written.physical_rows, if decode { 1 } else { 128 });
        assert_eq!(written.summary.rows, 1);
        let at = (bound.inputs.ids.address() - dest.address()) as usize;
        assert_eq!(
            u64::from_le_bytes(out[at..at + 8].try_into().unwrap()),
            u64::from(if decode {
                901
            } else {
                words[2 * stride + position as usize]
            })
        );
        if let Some(prompt) = bound.prompt.as_ref() {
            assert_eq!(
                (
                    prompt.plan.shape().tokens,
                    prompt.plan.shape().sequences,
                    prompt.plan.shape().chunks
                ),
                (1, 1, 1)
            );
            let at = (prompt.tables.has_initial.address() - dest.address()) as usize;
            assert_eq!(out[at], u8::from(position != 0));
        }
        assert_eq!(reservation.version().position, u64::from(position));
        assert!(reservation.writer().is_none());
        drop(bound);
        drop(assignments);
        pool.release(&mut owner.memory, reservation).ok().unwrap();
        owner.unmap(map);
        pool.retire(&mut owner.memory).ok().unwrap();
        owner.retire(destination);
    }
}

#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW to the MTP Image metadata"]
fn verification_packs_candidate_rows_and_keeps_state_columns_with_the_lease() {
    use modelos_models::qwen3_5::metadata::Verification;
    let (p, d, s) = input();
    let h = NativeHeader::parse(&p, u64::from_le_bytes(p[16..24].try_into().unwrap())).unwrap();
    let schema = Schema::parse(&s, h.bind(&d).unwrap()).unwrap();
    let geometry = state::Layout::for_tokens(&schema, 256).unwrap();
    let layout = Layout::for_model(&schema, 256).unwrap();
    assert!(geometry.mtp_columns() >= 3);
    let mut owner = support::Owner::new();
    let pool_backing =
        KvBacking::reserve(&mut owner.memory, Tier::Vram, geometry.bytes(), 4096, 256, 1).unwrap();
    let mut pool = KvPool::<32>::from_backing(&owner.memory, pool_backing).unwrap();
    let map = owner.map_object(pool.object(), 0x400000000);
    // Deliberately reverse lease order, with different previous acceptances.
    let work = [
        Work {
            handle: Handle {
                slot: 2,
                generation: 1,
            },
            request: 17,
            position: 4,
            count: 3,
            token: 101,
        },
        Work {
            handle: Handle {
                slot: 0,
                generation: 1,
            },
            request: 19,
            position: 4,
            count: 2,
            token: 201,
        },
    ];
    let reservations: Vec<_> = work
        .iter()
        .map(|w| {
            let r = pool
                .reserve(&mut owner.memory, w.handle, KvDemand::new(w.request, 4, 8).unwrap())
                .unwrap();
            unsafe { r.initialize_after_fence() }.unwrap();
            r.begin_write(90, 0, 4).unwrap();
            unsafe { r.commit_after_fence(90, &[1, 2, 3, 4], 4) }.unwrap();
            r
        })
        .collect();
    let slots: Vec<_> = reservations
        .iter()
        .map(|r| {
            let mut slots = vec![0; r.capacity() as usize];
            r.write_slots(&mut slots).unwrap();
            slots
        })
        .collect();
    let assignments: Vec<_> = reservations
        .iter()
        .zip(&slots)
        .map(|(r, s)| KvAssignment::from_memory(r, s, whole(&map)).unwrap())
        .collect();
    let destination = owner.map(0x800000000, layout.bytes());
    let dest = MappedRange::new(&destination, 0, layout.bytes()).unwrap();
    let mut out = vec![0xa5; layout.bytes() as usize];
    let mut round = Round {
        common: Metadata {
            work: &work,
            decode_rows: 0,
            vocabulary: schema.facts().vocab,
            context: schema.facts().sequence,
            kv_slots: 257,
            // Verification IDs must come from candidates, never prompt storage.
            prompt_words: &[],
            prompt_stride: schema.facts().sequence,
            assignments: &assignments,
        },
        kv: whole(&map),
        chunk: None,
    };
    let candidates = [101, 102, 103, 201, 202];
    let written = round
        .write_verification(
            &layout,
            &mut out,
            Verification {
                tokens: &candidates,
                previous: &[Some(2), None],
            },
        )
        .unwrap();
    let bound = unsafe { written.bind(&layout, &out, dest) }.unwrap();
    assert!(bound.prompt.is_none());
    assert_eq!((written.physical_rows, written.summary.rows), (16, 5));
    assert!(!written.summary.partition);
    let read32 = |v: MappedRange<'_>, n: usize| {
        let at = (v.address() - dest.address()) as usize + n * 4;
        u32::from_le_bytes(out[at..at + 4].try_into().unwrap())
    };
    let read64 = |v: MappedRange<'_>, n: usize| {
        let at = (v.address() - dest.address()) as usize + n * 8;
        u64::from_le_bytes(out[at..at + 8].try_into().unwrap())
    };
    for (row, &token) in candidates.iter().enumerate() {
        assert_eq!(read64(bound.inputs.ids, row), u64::from(token));
        assert_eq!(
            read64(bound.inputs.store_indices, row),
            u64::from(slots[usize::from(row >= 3)][4 + if row >= 3 { row - 3 } else { row }])
        );
        for axis in 0..3 {
            assert_eq!(
                read64(bound.inputs.positions, axis * 16 + row),
                4 + if row >= 3 { row - 3 } else { row } as u64
            );
        }
    }
    let verify = bound.inputs.verification.unwrap();
    assert_eq!((verify.requests[0].slot, verify.requests[1].slot), (3, 1));
    assert_eq!(
        (verify.requests[0].previous, verify.requests[1].previous),
        (2, 0)
    );
    assert_eq!(
        (0..3)
            .map(|i| read32(verify.cu_seqlens, i))
            .collect::<Vec<_>>(),
        [0, 3, 5]
    );
    assert_eq!(
        (read32(verify.accepted, 0), read32(verify.accepted, 1)),
        (2, 1)
    );
    assert_eq!(
        (0..3)
            .map(|i| read32(bound.inputs.tables.query_indptr, i))
            .collect::<Vec<_>>(),
        [0, 3, 5]
    );
    assert_eq!(
        (0..3)
            .map(|i| read32(bound.inputs.tables.kv_indptr, i))
            .collect::<Vec<_>>(),
        [0, 7, 13]
    );
    for (i, w) in work.iter().enumerate() {
        for column in 0..geometry.mtp_columns() {
            assert_eq!(
                read32(
                    verify.state_indices,
                    i * geometry.mtp_columns() as usize + column as usize
                ),
                geometry.recurrent_slot(w.handle.slot, column).unwrap()
            );
        }
    }
    assert_eq!(reservations[0].version().position, 4);
    assert!(reservations[0].writer().is_none());
    drop(bound);
    round.chunk = Some(2);
    let split = round
        .write_verification(
            &layout,
            &mut out,
            Verification {
                tokens: &candidates,
                previous: &[Some(2), None],
            },
        )
        .unwrap();
    round.chunk = None;
    assert!(split.summary.partition);
    assert!(split.summary.partial_rows > split.summary.rows);
    let bound = unsafe { split.bind(&layout, &out, dest) }.unwrap();
    let read = |v: MappedRange<'_>, n: usize| {
        let at = (v.address() - dest.address()) as usize + n * 4;
        u32::from_le_bytes(out[at..at + 4].try_into().unwrap())
    };
    assert!(bound.inputs.causal);
    assert_eq!(read(bound.inputs.tables.chunk_size, 0), 2);
    assert_eq!(read(bound.inputs.tables.query_indptr, 2), 5);
    assert_eq!(
        read(bound.inputs.tables.merge_indptr, 5),
        split.summary.partial_rows
    );
    assert_eq!(read(bound.inputs.verification.unwrap().accepted, 0), 2);
    drop(bound);
    let before = out.clone();
    for previous in [[Some(0), None], [Some(geometry.mtp_columns() + 1), None]] {
        assert!(round
            .write_verification(
                &layout,
                &mut out,
                Verification {
                    tokens: &candidates,
                    previous: &previous
                }
            )
            .is_err());
        assert_eq!(out, before);
    }
    let bad_tokens = [999, 102, 103, 201, 202];
    assert!(round
        .write_verification(
            &layout,
            &mut out,
            Verification {
                tokens: &bad_tokens,
                previous: &[None, None]
            }
        )
        .is_err());
    assert_eq!(out, before);
    drop(assignments);
    for r in reservations {
        pool.release(&mut owner.memory, r).ok().unwrap();
    }
    owner.unmap(map);
    pool.retire(&mut owner.memory).ok().unwrap();
    owner.retire(destination);
}

#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW to the MTP Image metadata"]
fn shifted_draft_ids_keep_target_positions_and_the_same_parent_writer() {
    use modelos_models::qwen3_5::metadata::Draft;
    let (p, d, s) = input();
    let h = NativeHeader::parse(&p, u64::from_le_bytes(p[16..24].try_into().unwrap())).unwrap();
    let schema = Schema::parse(&s, h.bind(&d).unwrap()).unwrap();
    let geometry = state::Layout::for_tokens(&schema, 256).unwrap();
    let layout = Layout::for_model(&schema, 256).unwrap();
    let mut owner = support::Owner::new();
    let pool_backing =
        KvBacking::reserve(&mut owner.memory, Tier::Vram, geometry.bytes(), 4096, 256, 1).unwrap();
    let mut pool = KvPool::<32>::from_backing(&owner.memory, pool_backing).unwrap();
    let map = owner.map_object(pool.object(), 0x400000000);
    let handle = Handle {
        slot: 2,
        generation: 1,
    };
    let reservation = pool
        .reserve(&mut owner.memory, handle, KvDemand::new(17, 3, 4).unwrap())
        .unwrap();
    unsafe { reservation.initialize_after_fence() }.unwrap();
    let mut slots = vec![0; reservation.capacity() as usize];
    reservation.write_slots(&mut slots).unwrap();
    let assignments = [KvAssignment::from_memory(&reservation, &slots, whole(&map)).unwrap()];
    reservation.begin_write(77, 0, 3).unwrap();
    let destination = owner.map(0x800000000, layout.bytes());
    let dest = MappedRange::new(&destination, 0, layout.bytes()).unwrap();
    let mut out = vec![0xa5; layout.bytes() as usize];
    let work = [Work {
        handle,
        request: 17,
        position: 0,
        count: 3,
        token: 101,
    }];
    let round = Round {
        common: Metadata {
            work: &work,
            decode_rows: 0,
            vocabulary: schema.facts().vocab,
            context: schema.facts().sequence,
            kv_slots: 257,
            prompt_words: &[],
            prompt_stride: schema.facts().sequence,
            assignments: &assignments,
        },
        kv: whole(&map),
        chunk: None,
    };
    let shifted_ids = [102, 103, 201];
    let before = out.clone();
    assert!(round.write(&layout, &mut out).is_err());
    assert_eq!(out, before);
    assert!(round
        .write_draft(
            &layout,
            &mut out,
            Draft {
                tokens: &shifted_ids,
                step: 78
            }
        )
        .is_err());
    assert_eq!(out, before);
    let written = round
        .write_draft(
            &layout,
            &mut out,
            Draft {
                tokens: &shifted_ids,
                step: 77,
            },
        )
        .unwrap();
    let bound = unsafe { written.bind(&layout, &out, dest) }.unwrap();
    assert_eq!((written.summary.rows, written.physical_rows), (3, 16));
    assert!(bound.inputs.causal);
    assert!(bound.inputs.verification.is_none());
    assert!(bound.prompt.is_none());
    assert!(
        bound.initial_slots.is_empty(),
        "a drafter must not clear the target GDN state"
    );
    let read64 = |v: MappedRange<'_>, n: usize| {
        let at = (v.address() - dest.address()) as usize + n * 8;
        u64::from_le_bytes(out[at..at + 8].try_into().unwrap())
    };
    for row in 0..3 {
        let at = (bound.draft_ids.address() - dest.address()) as usize + row * 4;
        assert_eq!(
            u32::from_le_bytes(out[at..at + 4].try_into().unwrap()),
            shifted_ids[row]
        );
        assert_eq!(read64(bound.inputs.ids, row), u64::from(shifted_ids[row]));
        assert_eq!(read64(bound.inputs.positions, row), row as u64);
        assert_eq!(
            read64(bound.inputs.store_indices, row),
            u64::from(slots[row])
        );
    }
    assert_eq!(reservation.writer(), Some(77));
    assert_eq!(reservation.version().position, 0);
    drop(bound);
    let next_work = [Work {
        position: 3,
        count: 1,
        ..work[0]
    }];
    let round = Round {
        common: Metadata {
            work: &next_work,
            ..round.common
        },
        ..round
    };
    let next = round
        .write_draft(
            &layout,
            &mut out,
            Draft {
                tokens: &[202],
                step: 77,
            },
        )
        .unwrap();
    assert_eq!((next.summary.rows, next.physical_rows), (1, 1));
    assert_eq!(reservation.writer(), Some(77));
    unsafe { reservation.release_writer_after_fence(77) }.unwrap();
    drop(assignments);
    pool.release(&mut owner.memory, reservation).ok().unwrap();
    owner.unmap(map);
    pool.retire(&mut owner.memory).ok().unwrap();
    owner.retire(destination);
}

#[test]
#[ignore = "full-context MTP descriptor via MODELOS_HYBRID_PREVIEW; emulated payload fences"]
fn full_context_last_verifier_keeps_all_attention_indices_and_original_fp8_planes() {
    use modelos_models::qwen3_5::{metadata::Verification, plan, workspace};
    let (p, d, s) = input();
    let h = NativeHeader::parse(&p, u64::from_le_bytes(p[16..24].try_into().unwrap())).unwrap();
    let schema = Schema::parse(&s, h.bind(&d).unwrap()).unwrap();
    let f = schema.facts();
    assert_eq!((f.sequence, f.kv_slots, f.rows), (262144, 262145, 8192));
    let geometry = state::Layout::for_image(&schema).unwrap();
    assert!(geometry.has_mtp());
    assert_eq!(geometry.kv_row_bytes(), 1024);
    assert_eq!(geometry.kv_plane_bytes(), 262145 * 1024);
    assert_eq!(geometry.layer_counts(), [48, 16]);
    let layout = Layout::for_model(&schema, 262144).unwrap();
    let scratch = workspace::Layout::maximum(&schema).unwrap();
    assert_eq!(scratch.rows(), 2048);
    let mut owner = support::Owner::new();
    owner
        .memory
        .add_range(
            Tier::Ram,
            modelos_core::memory::Range {
                address: 0x1000000000,
                bytes: 20 << 30,
            },
        )
        .unwrap();
    let pool_backing = KvBacking::reserve(
        &mut owner.memory,
        Tier::Ram,
        geometry.bytes(),
        4096,
        262144,
        1,
    )
    .unwrap();
    let mut pool = KvPool::<32>::from_backing(&owner.memory, pool_backing).unwrap();
    assert_eq!(
        owner.memory.get(pool.object()).unwrap().location.tier,
        Tier::Ram
    );
    let map = owner.map_object(pool.object(), 0x400000000);
    let handle = Handle {
        slot: 0,
        generation: 1,
    };
    let reservation = pool
        .reserve(&mut owner.memory, handle, KvDemand::new(1, 262141, 3).unwrap())
        .unwrap();
    unsafe { reservation.initialize_after_fence() }.unwrap();
    let prefix = vec![101; 262141];
    reservation.begin_write(77, 0, 262141).unwrap();
    unsafe { reservation.commit_after_fence(77, &prefix, 262141) }.unwrap();
    let mut slots = vec![0; reservation.capacity() as usize];
    reservation.write_slots(&mut slots).unwrap();
    let assignments = [KvAssignment::from_memory(&reservation, &slots, whole(&map)).unwrap()];
    let work = [Work {
        handle,
        request: 1,
        position: 262141,
        count: 3,
        token: 101,
    }];
    let round = Round {
        common: Metadata {
            work: &work,
            decode_rows: 0,
            vocabulary: f.vocab,
            context: f.sequence,
            kv_slots: f.kv_slots as u64,
            prompt_words: &[],
            prompt_stride: f.sequence,
            assignments: &assignments,
        },
        kv: whole(&map),
        chunk: Some(
            plan::decode_chunk_size(
                core::iter::once(262144),
                f.query_heads,
                f.kv_heads,
                schema.compiled().unwrap().attention(true).unwrap().1,
                170,
            )
            .unwrap(),
        ),
    };
    let destination = owner.map(0x1000000000, layout.bytes());
    let dest = MappedRange::new(&destination, 0, layout.bytes()).unwrap();
    let mut out = vec![0xa5; layout.bytes() as usize];
    let written = round
        .write_verification(
            &layout,
            &mut out,
            Verification {
                tokens: &[101, 102, 103],
                previous: &[Some(3)],
            },
        )
        .unwrap();
    assert_eq!((written.summary.rows, written.physical_rows), (3, 16));
    assert_eq!(written.summary.indices, 262144);
    let bound = unsafe { written.bind(&layout, &out, dest) }.unwrap();
    let wide = |range: MappedRange<'_>, i: usize| {
        let at = (range.address() - dest.address()) as usize + i * 8;
        u64::from_le_bytes(out[at..at + 8].try_into().unwrap())
    };
    let word = |range: MappedRange<'_>, i: usize| {
        let at = (range.address() - dest.address()) as usize + i * 4;
        u32::from_le_bytes(out[at..at + 4].try_into().unwrap())
    };
    assert!(bound.inputs.causal);
    for row in 0..3 {
        assert_eq!(wide(bound.inputs.positions, row), 262141 + row as u64);
        assert_eq!(
            wide(bound.inputs.store_indices, row),
            u64::from(slots[262141 + row])
        );
    }
    assert_eq!(word(bound.inputs.tables.indices, 0), slots[0]);
    assert_eq!(word(bound.inputs.tables.indices, 262143), slots[262143]);
    assert_eq!(word(bound.inputs.tables.kv_indptr, 1), 262144);
    assert_eq!(reservation.writer(), None);
    drop(bound);
    // At long context the original two-CTA-per-SM planner can exceed the
    // former64-split envelope even for a single ordinary query. A one-row
    // target/tail must fit its own scratch, not just the padded verifier.
    let ordinary_work = [Work {
        count: 1,
        ..work[0]
    }];
    let chunk = plan::decode_chunk_size(
        core::iter::once(262142),
        f.query_heads,
        f.kv_heads,
        schema.compiled().unwrap().attention(false).unwrap().1,
        170,
    )
    .unwrap();
    let ordinary = Round {
        common: Metadata {
            work: &ordinary_work,
            decode_rows: 1,
            vocabulary: f.vocab,
            context: f.sequence,
            kv_slots: f.kv_slots as u64,
            prompt_words: &[],
            prompt_stride: f.sequence,
            assignments: &assignments,
        },
        kv: whole(&map),
        chunk: Some(chunk),
    }
    .write(&layout, &mut out)
    .unwrap();
    assert_eq!((ordinary.summary.rows, ordinary.physical_rows), (1, 1));
    assert!(ordinary.summary.partial_rows > 64);
    assert!(ordinary.summary.partial_rows <= f.attention_maximum);
    reservation.begin_write(78, 262141, 3).unwrap();
    unsafe { reservation.release_writer_after_fence(78) }.unwrap();
    drop(assignments);
    pool.release(&mut owner.memory, reservation).ok().unwrap();
    owner.unmap(map);
    pool.retire(&mut owner.memory).ok().unwrap();
    owner.retire(destination);
}
