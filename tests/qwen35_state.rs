// SPDX-License-Identifier: MIT
//! Real Memory reservations/Versions and MMU mappings; hardware is emulated.
use modelos_core::memory::state::KvDemand;
use modelos_core::{
    image::NativeHeader,
    memory::state::transfer::{CopyPlan, Direction, MappedRange},
    memory::{state::kv::{KvBacking, KvPool}, Tier},
    memory::state::{commit, KeptRows, StepWrites, WriteIntent, WriteKind},
    model::program::StepId,
    resources::Handle,
    Work,
};
use modelos_models::{
    qwen3::native::metadata::KvAssignment,
    qwen3_5::{image::Schema, state::Layout},
};
#[path = "support/hybrid_input.rs"]
mod hybrid_input;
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
        std::env::var_os("MODELOS_HYBRID_PREVIEW").expect("original source Image preview"),
    );
    (
        std::fs::read(p.join("header.bin")).unwrap(),
        std::fs::read(p.join("directory.bin")).unwrap(),
        std::fs::read(p.join("schema.bin")).unwrap(),
    )
}

#[test]
#[ignore = "reads the sole published hybrid Image metadata; no GPU or payload copy"]
fn published_hybrid_geometry_covers_recorded_agent_growth() {
    let (page, directory, data) = hybrid_input::input();
    let header =
        NativeHeader::parse(&page, u64::from_le_bytes(page[16..24].try_into().unwrap())).unwrap();
    let schema = Schema::parse(&data, header.bind(&directory).unwrap()).unwrap();
    let initial = Layout::for_tokens(&schema, 8192).unwrap();
    // R12's original recorded prompt plus output reservation, before admission.
    let grown = Layout::for_tokens(&schema, 34793).unwrap();
    let metadata = modelos_models::qwen3_5::metadata::Layout::for_model(&schema, 34793).unwrap();
    assert!(grown.has_mtp());
    assert_eq!(grown.kv_tokens(), 34793);
    assert!(grown.kv_tokens() <= schema.facts().sequence);
    assert_eq!(initial.gdn_prefix_bytes(), grown.gdn_prefix_bytes());
    assert!(grown.bytes() > initial.bytes());
    println!(
        "recorded_growth_tokens={} initial_state_bytes={} grown_state_bytes={} metadata_bytes={}; geometry only, no allocation or GPU readiness",
        grown.kv_tokens(), initial.bytes(), grown.bytes(), metadata.bytes()
    );
}
#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW; run with --include-ignored"]
fn sixteen_contexts_and_fixed_gdn_prefix_use_all_original_layer_kinds() {
    let (p, d, s) = input();
    let bytes = u64::from_le_bytes(p[16..24].try_into().unwrap());
    let h = NativeHeader::parse(&p, bytes).unwrap();
    let schema = Schema::parse(&s, h.bind(&d).unwrap()).unwrap();
    let full = Layout::for_image(&schema).unwrap();
    assert_eq!(full.layer_counts(), [48, 16]);
    assert_eq!(full.state_slots(), 19);
    assert_eq!(full.kv_tokens(), 16 * 8192);
    assert_eq!(full.cell_bytes(), [61440, 3145728]);
    assert_eq!(full.gdn_prefix_bytes(), 2924937216);
    assert_eq!(full.kv_row_bytes(), 1024);
    assert_eq!(full.kv_plane_bytes(), 131073 * 1024);
    assert_eq!(full.bytes(), 7219937280);
    let small = Layout::for_tokens(&schema, 16).unwrap();
    let grown = Layout::for_tokens(&schema, 32).unwrap();
    assert_eq!(small.gdn_prefix_bytes(), grown.gdn_prefix_bytes());
    let mut owner = support::Owner::new();
    let map = owner.map(0x400000000, grown.bytes());
    let range = MappedRange::new(&map, 0, grown.bytes()).unwrap();
    for layer in [0, 1, 62] {
        let a = small.gdn(&schema, layer, range).unwrap();
        let b = grown.gdn(&schema, layer, range).unwrap();
        assert_eq!(
            (a.0.address(), a.1.address()),
            (b.0.address(), b.1.address())
        );
    }
    assert!(grown.kv(&schema, 0, range).is_err());
    assert!(grown.gdn(&schema, 3, range).is_err());
    let (key, value) = grown.kv(&schema, 3, range).unwrap();
    assert_eq!(key.address(), range.address() + grown.gdn_prefix_bytes());
    assert_eq!(value.address() - key.address(), grown.kv_plane_bytes());
    assert!(Layout::for_tokens(&schema, schema.facts().kv_slots).is_err());
}
#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW; run with --include-ignored"]
fn checkpoint_uses_only_the_same_memory_committed_prefix_and_row_cell() {
    let (p, d, s) = input();
    let bytes = u64::from_le_bytes(p[16..24].try_into().unwrap());
    let h = NativeHeader::parse(&p, bytes).unwrap();
    let schema = Schema::parse(&s, h.bind(&d).unwrap()).unwrap();
    let layout = Layout::for_tokens(&schema, 16).unwrap();
    let mut owner = support::Owner::new();
    let pool_backing =
        KvBacking::reserve(&mut owner.memory, Tier::Vram, layout.bytes(), 4096, 16, 16).unwrap();
    let mut pool = KvPool::<4>::from_backing(&owner.memory, pool_backing).unwrap();
    let map = owner.map_object(pool.object(), 0x400000000);
    let r = pool
        .reserve(
            &mut owner.memory,
            Handle {
                slot: 0,
                generation: 1,
            },
            KvDemand::new(7, 3, 1).unwrap(),
        )
        .unwrap();
    // EMULATED initialization/data fences only; no hardware readiness claim.
    unsafe { r.initialize_after_fence() }.unwrap();
    support::publish_kv(&r, 0, &[10, 11, 12], 3);
    let mut slots = vec![0; r.capacity() as usize];
    r.write_slots(&mut slots).unwrap();
    let assignment = KvAssignment::from_memory(&r, &slots, whole(&map)).unwrap();
    let empty = modelos_core::memory::Region {
        address: 99,
        ..Default::default()
    };
    let mut regions = vec![empty; 128];
    let (count, payload) = layout
        .checkpoint_regions(&schema, 1, &assignment, &mut regions)
        .unwrap();
    assert_eq!((count, payload), (128, 154042368));
    let [conv, ssm] = layout.cell_bytes();
    assert_eq!(regions[0].address, map.virtual_address() + conv);
    assert_eq!(regions[0].bytes, conv);
    assert_eq!(regions[1].bytes, ssm);
    let mut offset = 0;
    for region in &regions {
        assert_eq!(region.offset, offset);
        offset += region.bytes;
        if region.role >= 2 {
            assert_eq!(region.bytes, 3 * 1024);
        }
    }
    assert_eq!(offset, payload);
    let snapshot = owner.map(0x800000000, payload);
    let signal = owner.map(0x900000000, 4096);
    let live = [&map];
    let copy = CopyPlan::new(
        &regions,
        &live,
        MappedRange::new(&snapshot, 0, payload).unwrap(),
        Direction::Save,
    )
    .unwrap();
    assert_eq!(copy.payload_bytes(), payload);
    assert_eq!(copy.transfer_bytes(), payload);
    let mut copies: Vec<_> = (0..copy.copy_count())
        .map(|_| modelos_core::gpu::dma::DmaCopy {
            source: 0,
            destination: 0,
            release: 0,
            bytes: 0,
            value: 0,
        })
        .collect();
    let mut commands = vec![0; copy.word_count()];
    let words = copy
        .encode(
            &mut copies,
            &mut commands,
            MappedRange::new(&signal, 0, 4).unwrap(),
            42,
        )
        .unwrap();
    assert_eq!(words, commands.len());
    let mut short = vec![empty; 127];
    assert!(layout
        .checkpoint_regions(&schema, 1, &assignment, &mut short)
        .is_err());
    assert!(short.iter().all(|r| r.address == 99));
    let id = StepId::reserve_after(0).unwrap();
    let work = [Work {
        handle: r.handle(),
        request: r.request(),
        position: 3,
        count: 1,
        token: 13,
    }];
    let intents = [WriteIntent {
        work: work[0],
        lease: &r,
        tokens: &[13],
        kind: WriteKind::Private,
    }];
    let mut writes = StepWrites::begin(&id, &intents).unwrap();
    let mut unchanged = vec![empty; 128];
    assert!(layout
        .checkpoint_regions(&schema, 1, &assignment, &mut unchanged)
        .is_err());
    assert!(unchanged.iter().all(|r| r.address == 99));
    let (step, _) = support::complete_step(id.get(), &work);
    let Some(done) = (unsafe { step.retirement() }) else {
        panic!("the modeled KV writer must complete");
    };
    assert!(done.succeeded());
    commit(&done, &mut writes, &[KeptRows { handle: r.handle(), count: 0 }]).unwrap();
    assert_eq!(r.version().position, 3);
}

#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW; run with --include-ignored"]
fn gdn_initialization_coalesces_only_fresh_rows_and_doubles_known_zero_prefixes() {
    use modelos_models::qwen3_5::{commands::Command, image::Layer};
    let (p, d, s) = input();
    let bytes = u64::from_le_bytes(p[16..24].try_into().unwrap());
    let h = NativeHeader::parse(&p, bytes).unwrap();
    let schema = Schema::parse(&s, h.bind(&d).unwrap()).unwrap();
    let layout = Layout::for_tokens(&schema, 64).unwrap();
    let mut owner = support::Owner::new();
    let state = owner.map(0x400000000, layout.bytes());
    let zero = owner.map(0x800000000, 4096);
    let state = MappedRange::new(&state, 0, layout.bytes()).unwrap();
    let zeros = MappedRange::new(&zero, 0, 4096).unwrap();
    for rows in [vec![0], (0..16).collect(), vec![0, 2, 3, 18]] {
        let mut expected = Vec::new();
        for layer in 0..schema.layers().unwrap() {
            if schema.layer(layer).unwrap() == Layer::GatedDelta {
                let (conv, recurrent) = layout.gdn(&schema, layer, state).unwrap();
                for (bank, cell) in [
                    (conv, layout.cell_bytes()[0]),
                    (recurrent, layout.cell_bytes()[1]),
                ] {
                    for &row in &rows {
                        expected.push((
                            bank.address() + row as u64 * cell,
                            bank.address() + (row as u64 + 1) * cell,
                        ));
                    }
                }
            }
        }
        expected.sort();
        let mut merged: Vec<(u64, u64)> = Vec::new();
        for (a, b) in expected {
            if let Some(last) = merged.last_mut() {
                if last.1 == a {
                    last.1 = b;
                    continue;
                }
            }
            merged.push((a, b));
        }
        let mut known = vec![(zeros.address(), zeros.address() + zeros.bytes())];
        let mut bytes = 0;
        let mut copies = 0;
        layout
            .initialize_rows(&schema, &rows, state, zeros, |command| {
                let Command::Copy {
                    source,
                    destination,
                    bytes: n,
                } = command
                else {
                    panic!("Only existing CE copies initialize state")
                };
                assert!(
                    known
                        .iter()
                        .any(|&(a, b)| a <= source && source + n as u64 <= b),
                    "Every source is already initialized zero"
                );
                assert!(
                    merged
                        .iter()
                        .any(|&(a, b)| a <= destination && destination + n as u64 <= b),
                    "No other GDN row or FP8 KV plane is written"
                );
                assert!(source + n as u64 <= destination || destination + n as u64 <= source);
                bytes += n as u64;
                copies += 1;
                known.push((destination, destination + n as u64));
                known.sort();
                let mut union: Vec<(u64, u64)> = Vec::new();
                for (a, b) in known.drain(..) {
                    if let Some(last) = union.last_mut() {
                        if a <= last.1 {
                            last.1 = last.1.max(b);
                            continue;
                        }
                    }
                    union.push((a, b));
                }
                known = union;
                Ok(())
            })
            .unwrap();
        assert_eq!(bytes, rows.len() as u64 * 48 * (61440 + 3145728));
        for &(a, b) in &merged {
            assert!(known.iter().any(|&(x, y)| x <= a && b <= y));
        }
        println!("fresh_gdn_rows={} zero_bytes={bytes} ordered_copies={copies}; source coverage only, EMULATED data/no DMA",rows.len());
    }
    let mut calls = 0;
    assert!(layout
        .initialize_rows(&schema, &[0, 0], state, zeros, |_| {
            calls += 1;
            Ok(())
        })
        .is_err());
    assert_eq!(calls, 0);
    assert!(layout
        .initialize_rows(&schema, &[19], state, zeros, |_| {
            calls += 1;
            Ok(())
        })
        .is_err());
    assert_eq!(calls, 0);
}

#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW to MTP; real MMU geometry, emulated fences"]
fn mtp_state_charges_candidate_banks_and_initializes_only_positive_canonical_rows() {
    use modelos_models::qwen3_5::{commands::Command, image::Layer, state::MtpField};
    let (p, d, s) = input();
    let h = NativeHeader::parse(&p, u64::from_le_bytes(p[16..24].try_into().unwrap())).unwrap();
    let schema = Schema::parse(&s, h.bind(&d).unwrap()).unwrap();
    let small = Layout::for_tokens(&schema, 64).unwrap();
    let grown = Layout::for_tokens(&schema, 128).unwrap();
    assert!(small.has_mtp());
    assert_eq!(
        (
            small.state_slots(),
            small.recurrent_slots(),
            small.mtp_columns()
        ),
        (19, 51, 3)
    );
    let mut indices = std::collections::BTreeSet::new();
    for lease in 0..16 {
        for c in 0..3 {
            let slot = small.recurrent_slot(lease, c).unwrap();
            assert!(slot > 0);
            assert!(indices.insert(slot));
        }
    }
    assert_eq!(indices.len(), 48);
    assert_eq!(small.recurrent_slot(15, 2).unwrap(), 50);
    assert!(small.canonical_slot(16).is_err());
    assert_eq!(small.gdn_prefix_bytes(), grown.gdn_prefix_bytes());
    let mut owner = support::Owner::new();
    let map = owner.map(0x400000000, grown.bytes());
    let range = MappedRange::new(&map, 0, grown.bytes()).unwrap();
    let mut spans = Vec::new();
    let mut canonical = Vec::new();
    for layer in 0..64 {
        match schema.layer(layer).unwrap() {
            Layer::GatedDelta => {
                let (c, r) = small.gdn(&schema, layer, range).unwrap();
                let histories = small.convolution_histories(&schema, layer, range).unwrap();
                assert_eq!(
                    (c.bytes(), r.bytes(), histories.bytes()),
                    (19 * 61440, 51 * 3145728, 19 * 3 * 61440)
                );
                let (c2, r2) = grown.gdn(&schema, layer, range).unwrap();
                assert_eq!((c.address(), r.address()), (c2.address(), r2.address()));
                for v in [c, r, histories] {
                    spans.push((v.address(), v.address() + v.bytes()));
                }
                for slot in [1, 16] {
                    canonical.push((c.address() + slot * 61440, c.address() + (slot + 1) * 61440));
                    canonical.push((
                        r.address() + slot * 3145728,
                        r.address() + (slot + 1) * 3145728,
                    ));
                }
            }
            Layer::Attention => {
                let (k, v) = small.kv(&schema, layer, range).unwrap();
                for r in [k, v] {
                    spans.push((r.address(), r.address() + r.bytes()));
                }
            }
        }
    }
    let (k, v) = small.mtp_kv(&schema, range).unwrap();
    for r in [k, v] {
        spans.push((r.address(), r.address() + r.bytes()));
    }
    for slot in 0..16 {
        for column in 0..3 {
            for field in [
                MtpField::TargetHidden,
                MtpField::DraftHidden,
                MtpField::Proposal,
            ] {
                let r = small.mtp_row(&schema, range, slot, column, field).unwrap();
                let g = grown.mtp_row(&schema, range, slot, column, field).unwrap();
                assert_eq!(r.address(), g.address());
                spans.push((r.address(), r.address() + r.bytes()));
            }
        }
    }
    spans.sort();
    for pair in spans.windows(2) {
        assert!(
            pair[0].1 <= pair[1].0,
            "every charged mutable operand is disjoint"
        );
    }
    let zero_map = owner.map(0x4000000000, 4096);
    let zeros = MappedRange::new(&zero_map, 0, 4096).unwrap();
    let mut known = vec![(zeros.address(), zeros.address() + 4096)];
    let mut bytes = 0;
    small
        .initialize_rows(&schema, &[0, 15], range, zeros, |c| {
            let Command::Copy {
                source,
                destination,
                bytes: n,
            } = c
            else {
                panic!("existing copy protocol only")
            };
            assert!(canonical
                .iter()
                .any(|&(a, b)| a <= destination && destination + n as u64 <= b));
            assert!(known
                .iter()
                .any(|&(a, b)| a <= source && source + n as u64 <= b));
            known.push((destination, destination + n as u64));
            known.sort();
            let mut union: Vec<(u64, u64)> = Vec::new();
            for (a, b) in known.drain(..) {
                if let Some(last) = union.last_mut() {
                    if a <= last.1 {
                        last.1 = last.1.max(b);
                        continue;
                    }
                }
                union.push((a, b));
            }
            known = union;
            bytes += n as u64;
            Ok(())
        })
        .unwrap();
    assert_eq!(bytes, 2 * 48 * (61440 + 3145728));
    println!("MTP State recurrent_slots=51 positive_leases=16 distinct_temporal_cells=48 fixed_prefix_bytes={} canonical_zero_bytes={bytes}; MMU/commands only, no GPU",small.gdn_prefix_bytes());
}

#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW to the MTP Image metadata"]
fn accepted_mtp_columns_promote_recurrence_convolution_and_true_hidden_together() {
    use modelos_models::qwen3_5::{commands::Command, state::MtpField};
    let (p, d, s) = input();
    let h = NativeHeader::parse(&p, u64::from_le_bytes(p[16..24].try_into().unwrap())).unwrap();
    let schema = Schema::parse(&s, h.bind(&d).unwrap()).unwrap();
    let layout = Layout::for_tokens(&schema, 16).unwrap();
    let mut owner = support::Owner::new();
    let map = owner.map(0x400000000, layout.bytes());
    let state = MappedRange::new(&map, 0, layout.bytes()).unwrap();
    let mut copies = Vec::new();
    layout
        .promote_mtp(&schema, state, &[(2, 3), (0, 1)], |c| {
            let Command::Copy {
                source,
                destination,
                bytes,
            } = c
            else {
                panic!("promotion uses copies")
            };
            copies.push((source, destination, bytes));
            Ok(())
        })
        .unwrap();
    let [gdn, _] = layout.layer_counts();
    assert_eq!(copies.len(), 2 * gdn as usize + 1);
    let [conv_bytes, recurrent_bytes] = layout.cell_bytes();
    let slot = layout.canonical_slot(2).unwrap();
    let mut index = 0;
    for layer in 0..schema.layers().unwrap() {
        if schema.layer(layer).unwrap() != modelos_models::qwen3_5::image::Layer::GatedDelta {
            continue;
        }
        let (conv, recurrence) = layout.gdn(&schema, layer, state).unwrap();
        let history = layout.convolution_histories(&schema, layer, state).unwrap();
        assert_eq!(
            copies[index],
            (
                history.address()
                    + (u64::from(slot) * u64::from(layout.mtp_columns()) + 2) * conv_bytes,
                conv.address() + u64::from(slot) * conv_bytes,
                conv_bytes as u32,
            )
        );
        assert_eq!(
            copies[index + 1],
            (
                recurrence.address()
                    + u64::from(layout.recurrent_slot(2, 2).unwrap()) * recurrent_bytes,
                recurrence.address() + u64::from(slot) * recurrent_bytes,
                recurrent_bytes as u32,
            )
        );
        index += 2;
    }
    assert_eq!(
        copies[index],
        (
            layout
                .mtp_row(&schema, state, 2, 2, MtpField::TargetHidden)
                .unwrap()
                .address(),
            layout
                .mtp_row(&schema, state, 2, 0, MtpField::TargetHidden)
                .unwrap()
                .address(),
            layout.hidden_row_bytes() as u32,
        )
    );
    for keeps in [
        [(2, 3), (0, 0)],
        [(2, 3), (2, 1)],
        [(2, 3), (0, layout.mtp_columns() + 1)],
    ] {
        let mut emitted = 0;
        assert!(layout
            .promote_mtp(&schema, state, &keeps, |_| {
                emitted += 1;
                Ok(())
            })
            .is_err());
        assert_eq!(emitted, 0);
    }
    owner.retire(map);
}

#[test]
#[ignore = "reads the sole published hybrid Image metadata; no GPU or payload copy"]
fn a_hybrid_kv_in_extents_apart_initializes_and_binds_over_every_extent() {
    use modelos_core::{
        memory::{Kind, Region},
        Work,
    };
    use modelos_models::{qwen3::native::metadata::Metadata, qwen3_5::metadata as hybrid};
    let (page, directory, data) = hybrid_input::input();
    let header =
        NativeHeader::parse(&page, u64::from_le_bytes(page[16..24].try_into().unwrap())).unwrap();
    let schema = Schema::parse(&data, header.bind(&directory).unwrap()).unwrap();
    let state = Layout::for_tokens(&schema, 16).unwrap();
    let layout = hybrid::Layout::for_model(&schema, 16).unwrap();
    let mut owner = support::Owner::new();
    // VRAM free only as three holes of a third of the state each, apart:
    // the pool takes three pieces (`KvBacking::reserve`).
    let third = state.bytes().div_ceil(3).next_multiple_of(2 << 20);
    let mut holes = Vec::new();
    for _ in 0..3 {
        holes.push(
            owner
                .memory
                .allocate(Kind::Tensor, Tier::Vram, third, 2 << 20)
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
        KvBacking::reserve(&mut owner.memory, Tier::Vram, state.bytes(), 2 << 20, 16, 16).unwrap();
    let mut pool = KvPool::<4>::from_backing(&owner.memory, pool_backing).unwrap();
    for f in fill {
        owner.memory.free(f).unwrap();
    }
    let handle = Handle {
        slot: 0,
        generation: 1,
    };
    let r = pool.reserve(&mut owner.memory, handle, KvDemand::new(7, 3, 1).unwrap()).unwrap();
    // EMULATED initialization/data fences only; no hardware readiness claim.
    unsafe { r.initialize_after_fence() }.unwrap();
    support::publish_kv(&r, 0, &[10, 11, 12], 3);
    let extents: Vec<_> = r.extents().collect();
    assert_eq!(extents.len(), 3);
    // Mapped back to back in VA, where Space::reserve_run places them.
    let mut maps = Vec::new();
    let mut va = 0x400000000u64;
    for &id in &extents {
        let m = owner.map_object(id, va);
        va += m.bytes();
        maps.push(m);
    }
    let mut slots = vec![0; r.capacity() as usize];
    r.write_slots(&mut slots).unwrap();
    let destination = owner.map(0x800000000, layout.bytes());
    let source = owner.map_in(Tier::Ram, 0xc00000000, layout.bytes());
    {
        let more = [&maps[1], &maps[2]];
        let kv = MappedRange::over(&maps[0], &more, 0, state.bytes()).unwrap();
        let first = MappedRange::new(&maps[0], 0, maps[0].bytes()).unwrap();
        assert!(KvAssignment::from_memory(&r, &slots, first).is_err());
        let assignments = [KvAssignment::from_memory(&r, &slots, kv).unwrap()];
        // The hybrid state's planes bind over every extent: a GDN plane runs
        // across a seam and the attention planes lie past the first extent.
        let (mut across, mut later) = (0, 0);
        for layer in 0..256 {
            if let Ok((conv, recurrent)) = state.gdn(&schema, layer, kv) {
                across += usize::from(!conv.more().is_empty());
                across += usize::from(!recurrent.more().is_empty());
            }
            if let Ok((key, value)) = state.kv(&schema, layer, kv) {
                later += usize::from(!core::ptr::eq(key.mapping(), &maps[0]));
                later += usize::from(!core::ptr::eq(value.mapping(), &maps[0]));
            }
        }
        assert!(across > 0 && later > 0, "across={across} later={later}");
        // The metadata port initializes over the KV; a decode round binds the
        // Request's assignment to it. The first extent alone is refused.
        let cells: Vec<_> = (0..layout.bytes())
            .map(|_| std::cell::UnsafeCell::new(0u8))
            .collect();
        let dest = MappedRange::new(&destination, 0, layout.bytes()).unwrap();
        let input = MappedRange::new(&source, 0, layout.bytes()).unwrap();
        assert!(
            unsafe { hybrid::Port::after_mapping(layout, input, &cells, dest, first) }.is_err()
        );
        let port = unsafe { hybrid::Port::after_mapping(layout, input, &cells, dest, kv) }.unwrap();
        let work = [Work {
            handle,
            request: 7,
            position: 3,
            count: 1,
            token: 5,
        }];
        let prompts = vec![0; schema.facts().sequence as usize];
        let common = || Metadata {
            work: &work,
            decode_rows: 1,
            vocabulary: schema.facts().vocab,
            context: schema.facts().sequence,
            kv_slots: 17,
            prompt_words: &prompts,
            prompt_stride: schema.facts().sequence,
            assignments: &assignments,
        };
        let mut out = vec![0; layout.bytes() as usize];
        let round = |kv| hybrid::Round {
            common: common(),
            kv,
            chunk: None,
        };
        assert!(round(first).write(&layout, &mut out).is_err());
        round(kv).write(&layout, &mut out).unwrap();
        let bound = unsafe { port.prepare(common(), None) }.unwrap();
        assert_eq!(bound.inputs.requests.len(), work.len());
        // The Request's checkpoint resolves through every extent.
        let mut regions = vec![Region::default(); 1024];
        let (count, payload) = state
            .checkpoint_regions(&schema, 1, &assignments[0], &mut regions)
            .unwrap();
        let snapshot = owner.map_in(Tier::Ram, 0x900000000, payload);
        let live = [&maps[0], &maps[1], &maps[2]];
        let copy = CopyPlan::new(
            &regions[..count],
            &live,
            MappedRange::new(&snapshot, 0, payload).unwrap(),
            Direction::Save,
        )
        .unwrap();
        assert_eq!(copy.payload_bytes(), payload);
        assert!(CopyPlan::new(
            &regions[..count],
            &live[..1],
            MappedRange::new(&snapshot, 0, payload).unwrap(),
            Direction::Save,
        )
        .is_err());
        drop(copy);
        owner.retire(snapshot);
    }
    owner.retire(destination);
    owner.retire(source);
    pool.release(&mut owner.memory, r).ok().unwrap();
    for m in maps {
        owner.unmap(m);
    }
    pool.retire(&mut owner.memory).ok().unwrap();
}
