// SPDX-License-Identifier: MIT
//! Original hybrid metadata and Memory reservations; no GPU execution.
use crate::qwen;
extern crate std;
use super::*;
use crate::qwen3_5::forward::Round;
use self::std::{vec, vec::Vec};
use modelos_core::{
    image::{MappedPart, NativeBinding},
    memory::{state::{kv::{KvBacking, KvPool}, KvDemand}, Tier},
};
#[path = "../../../../tests/support/gpu_program.rs"]
mod support;
mod paths {
    extern crate std;
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/support/paths.rs"));
}

fn whole(map: &modelos_core::gpu::page_tables::Mapping) -> MappedRange<'_> {
    MappedRange::new(map, 0, map.bytes())
}

#[test]
#[ignore = "actual sole 27B Image; real metadata and Memory with emulated MMU"]
fn recorded_drafts_replay_accepted_prefixes_and_shift_known_prompt_tokens() {
    let image = paths::root("model_disks").join("qwen3.8-27b-nvfp4-recipe-r3/image.bin");
    let (header, directory, _) = support::current(image.to_str().unwrap());
    let directory = header.bind(&directory).unwrap();
    let mut owner = support::Owner::new();
    let weights = owner.map(0x100000000, header.weights().bytes);
    let rotary = owner.map(0x1000000000, header.rotary().bytes);
    let parts = [
        MappedPart { more: &[], source: header.weights(), mapping: &weights },
        MappedPart { more: &[], source: header.rotary(), mapping: &rotary },
    ];
    let schema = directory.tensor_inline_named(b"modelos.qwen3_5").unwrap().unwrap();
    let model = qwen::binding::Model::bind_hybrid(NativeBinding::new(directory, &parts), schema).unwrap();
    let layers: Vec<_> = (0..model.schema().facts().layers).map(|i| model.layer(i).unwrap()).collect();
    let state_layout = qwen3_5::state::Layout::for_tokens(model.schema(), 512).unwrap();
    let backing = KvBacking::reserve(&mut owner.memory, Tier::Vram, state_layout.bytes(), 4096, 512, 1).unwrap();
    let mut pool = KvPool::<32>::from_backing(backing).unwrap();
    let state = owner.map_object(pool.object(), 0x4000000000);
    let lease = pool.reserve(
        &mut owner.memory,
        modelos_core::Handle { slot: 0 },
        KvDemand::new(1, 128, 128).unwrap(),
    ).unwrap();
    unsafe { lease.initialize_after_fence() };
    let mut slots = vec![0; lease.capacity() as usize];
    lease.write_slots(&mut slots).unwrap();
    let assignments = [KvAssignment::from_memory(&lease, &slots, whole(&state))];
    let metadata_layout = qwen3_5::metadata::Layout::for_model(model.schema(), 512).unwrap();
    let metadata_map = owner.map_in(Tier::Ram, 0x5000000000, metadata_layout.bytes());
    let cpu: Vec<_> = (0..metadata_layout.bytes() + 64).map(|_| UnsafeCell::new(0xa5u8)).collect();
    let metadata = qwen3_5::metadata::Port::new(metadata_layout, whole(&metadata_map), whole(&state));
    let workspace = owner.map(0x6000000000, qwen3_5::workspace::Layout::maximum(model.schema()).unwrap().bytes());
    let output = owner.map_in(Tier::Ram, 0x7000000000, u64::from(Flight::readback_cells(metadata_layout.bytes()).unwrap()) * 8);
    let rounds = unsafe { Rounds::after_mapping(
        &model, &layers, whole(&workspace), whole(&state), &metadata, 513,
        qwen3_5::sampling::Device { compute_units: 132, max_threads_per_sm: 2048 },
    ) }.unwrap();
    let mut scratch_layout = |rows, prompt| qwen3_5::workspace::Layout::for_shape(model.schema(), rows, prompt);
    let work = Work { handle: lease.handle(), request: 1, position: 4, count: 3, token: 100 };
    let batch = [work];
    let known: Vec<_> = (100..228).map(UnsafeCell::new).collect();
    let mut r = MtpRound {
        batch: &batch, work: [EMPTY; ROWS], phase: Phase::Decode, verify: true, sampled: true, passes: 3,
        keep: [0; ROWS], answers: [0; ROWS], next: [0; ROWS], states: [Speculation::EMPTY; ROWS],
        prompt: [0; ROWS], capacity: [0; ROWS], known: [&[]; ROWS], assignments: &assignments,
        first_draft: 0,
    };
    r.work[0] = work;
    r.keep[0] = 3;
    r.prompt[0] = 2;
    r.capacity[0] = lease.capacity();
    r.known[0] = &known;
    r.states[0] = Speculation { drafts_at: 4, draft_input: 100, drafts: [101, 102], draft_count: 2, ..Speculation::EMPTY };
    let word = |view: MappedRange<'_>, row: usize, width: usize| {
        let at = (view.address() - metadata_map.virtual_address()) as usize + row * width;
        let mut value = [0u8; 8];
        for i in 0..width {
            value[i] = unsafe { *cpu[at + i].get() };
        }
        u64::from_le_bytes(value)
    };
    // Record the full shape before any target sample is available.
    let (recorded, input) = unsafe { r.draft(rounds, 0, true, whole(&output), &cpu, r.work[0].count, &mut scratch_layout) }.unwrap();
    assert_eq!((input.position, input.count, input.token), (4, 3, 101));
    assert_eq!(recorded.scratch.rows(), 16);
    let retained_hidden = recorded.scratch.get(Buffer::Hidden).unwrap().address();
    drop(recorded);
    for (samples, keep, next) in [([999, 102, 103], 1, 999), ([101, 999, 103], 2, 999), ([101, 102, 103], 3, 103)] {
        r.states[0] = Speculation { drafts_at: 4, draft_input: 100, drafts: [101, 102], draft_count: 2, ..Speculation::EMPTY };
        let mut target = [0; ROWS];
        target[..3].copy_from_slice(&samples);
        r.keep[0] = keep;
        r.accept(&target);
        let (draft, input) = unsafe { r.draft(rounds, 0, true, whole(&output), &cpu, r.work[0].count, &mut scratch_layout) }.unwrap();
        assert_eq!((input.position, input.count), (4, keep));
        assert_eq!(draft.scratch.rows(), 16);
        assert_eq!(draft.inputs.summary.rows, 16);
        let zero = draft.scratch.get(Buffer::Zeros).unwrap();
        assert!((0..4096).all(|i| word(zero, i, 1) == 0));
        assert!(cpu[metadata_layout.bytes() as usize..].iter()
            .all(|cell| unsafe { *cell.get() == 0xa5 }));
        assert_eq!(word(draft.inputs.tables.query_indptr, 1, 4), u64::from(keep));
        for row in keep as usize..16 { assert_eq!(word(draft.inputs.store_indices, row, 8), 0); }
        assert_eq!(draft.scratch.get(Buffer::Hidden).unwrap().address(), retained_hidden);
        let Round::Draft { ids, .. } = draft.round else { panic!("draft") };
        for row in 0..keep as usize {
            assert_eq!(word(ids, row, 4), u64::from(if row + 1 < keep as usize { 101 + row as u32 } else { next }));
        }
        for axis in 0..3 {
            for row in 0..16 {
                assert_eq!(word(draft.inputs.positions, axis * 16 + row, 8),
                    if row < keep as usize { 4 + row as u64 } else { 0 });
            }
        }
        assert_eq!(draft.scratch.get(Buffer::Tokens).unwrap().address(), output.virtual_address() + (ROWS * 8) as u64);
        drop(draft);
        // The production selector stores only this prefix. Its shared zero
        // page and page list stay byte-identical for every accepted length.
        let full: Vec<_> = cpu.iter().map(|cell| unsafe { cell.get().read() }).collect();
        let (sparse, _) = unsafe { r.draft(rounds, 0, true, whole(&output),
            &cpu[..metadata_layout.draft_bytes()], r.work[0].count, &mut scratch_layout) }.unwrap();
        drop(sparse);
        assert!(cpu.iter().zip(&full).all(|(cell, value)| unsafe { cell.get().read() == *value }));
        r.first_draft = 777;
        let (second, input) = unsafe { r.draft(rounds, 0, false, whole(&output), &cpu, 1, &mut scratch_layout) }.unwrap();
        assert_eq!((input.position, input.count, input.token), (4 + keep, 1, 777));
        let Round::Draft { ids, .. } = second.round else { panic!("draft") };
        assert_eq!(word(ids, 0, 4), 777);
        assert_eq!(second.scratch.get(Buffer::Tokens).unwrap().address(), output.virtual_address() + (SECOND_BANK * ROWS * 8) as u64);
    }
    // A short live prefix retains its recorded prompt shape and tail sampler.
    r.work[0] = Work { position: 0, count: 128, ..work };
    r.keep[0] = 125;
    r.next[0] = 555;
    let (draft, input) = unsafe { r.draft(rounds, 0, true, whole(&output), &cpu, r.work[0].count, &mut scratch_layout) }.unwrap();
    assert_eq!((input.count, draft.scratch.rows(), draft.scratch.layout().sample_rows()), (125, 128, 1));
    let Round::Draft { ids, .. } = draft.round else { panic!("draft") };
    assert_eq!(word(ids, 0, 4), 101);
    assert_eq!(word(ids, 123, 4), 224);
    assert_eq!(word(ids, 124, 4), 555);
    drop(draft);
    // Drive the actual Step payload's metadata/index selection. No device
    // completion is synthesized.
    let target = unsafe { rounds.prepare(&batch, &[], &assignments, 1, whole(&output).head((ROWS * 8) as u64).unwrap(), Some(qwen3_5::metadata::Verification { tokens: &[100, 101, 102], previous: &[None] }), None, &cpu, &mut scratch_layout) }.unwrap();
    assert_ne!(target.scratch.get(Buffer::MtpTarget).unwrap().address(), target.scratch.get(Buffer::Hidden).unwrap().address());
    drop(target);
    let output_cells: Vec<_> = (0..Flight::readback_cells(metadata_layout.bytes()).unwrap()).map(|_| UnsafeCell::new(0i64)).collect();
    for (samples, keep) in [([999, 102, 103], 1), ([101, 999, 103], 2), ([101, 102, 103], 3)] {
        r.work[0] = work;
        r.phase = Phase::Decode;
        r.keep[0] = 3;
        r.states[0] = Speculation { drafts_at: 4, draft_input: 100, drafts: [101, 102], draft_count: 2, ..Speculation::EMPTY };
        for (cell, token) in output_cells.iter().zip(samples) {
            unsafe { *cell.get() = i64::from(token) };
        }
        let mut flight = Flight {
            round: r, rounds, output: &output_cells, timing: None,
        };
        unsafe { output_cells[COLUMN_BANK * ROWS].get().write(i64::from(keep - 1)); }
        flight.collect().unwrap();
        assert_eq!(flight.round.keep[0], keep);
        r = flight.round;
    }
    // Malformed device columns are rejected before publishing owner state.
    for column in [-1, 3, i64::MAX] {
        unsafe { output_cells[COLUMN_BANK * ROWS].get().write(column); }
        let mut flight = Flight { round: r, rounds, output: &output_cells, timing: None };
        assert_eq!(flight.collect(), Err(Error::Engine));
        r = flight.round;
    }
    // All draft outputs remain distinct until the enclosing Step retires.
    // These cells stand in for device returns; no completion is invented.
    let two = [work, Work { handle: modelos_core::Handle { slot: 1 }, request: 2, ..work }];
    let mut both = MtpRound { batch: &two, passes: 0xf, ..r };
    both.work[..2].copy_from_slice(&two);
    both.keep[..2].copy_from_slice(&[3, 3]);
    both.prompt[..2].copy_from_slice(&[2, 2]);
    both.capacity[..2].copy_from_slice(&[32, 32]);
    both.states[..2].fill(Speculation { drafts_at: 4, draft_input: 100, drafts: [101, 102], draft_count: 2, ..Speculation::EMPTY });
    for (cell, token) in output_cells.iter().zip([101, 102, 103, 101, 999, 103]) {
        unsafe { cell.get().write(token); }
    }
    for (bank, values) in [(PRIME_BANK, &[111, 112, 113][..]), (PRIME_BANK + 1, &[222, 223][..]),
        (SECOND_BANK, &[333][..]), (SECOND_BANK + 1, &[444][..])] {
        for (cell, &token) in output_cells[bank * ROWS..].iter().zip(values) { unsafe { cell.get().write(token); } }
    }
    let mut flight = Flight { round: both, rounds, output: &output_cells, timing: None };
    unsafe { output_cells[COLUMN_BANK * ROWS].get().write(2); output_cells[COLUMN_BANK * ROWS+1].get().write(1); }
    flight.collect().unwrap();
    assert_eq!(&flight.round.keep[..2], &[3, 2]);
    assert_eq!(flight.round.states[0].proposals(7, 103), &[113, 333]);
    assert_eq!(flight.round.states[1].proposals(6, 999), &[223, 444]);
    flight.round.passes = 0b0101; // C4 selected each prime, neither second.
    for i in 0..2 { unsafe { output_cells[(SECOND_BANK + i) * ROWS].get().write(-99); } }
    flight.collect().unwrap();
    assert_eq!(flight.round.states[0].proposals(7, 103), &[113]);
    assert_eq!(flight.round.states[1].proposals(6, 999), &[223]);
    flight.round.passes = 0;
    for i in 0..2 { unsafe { output_cells[(PRIME_BANK + i) * ROWS].get().write(-99); } }
    flight.collect().unwrap();
    assert_eq!(flight.round.states[0].draft_count, 0);
    assert_eq!(flight.round.states[1].draft_count, 0);
    drop(flight);
    drop(assignments);
    pool.release(&mut owner.memory, lease).ok().unwrap();
    owner.retire(output);
    owner.retire(workspace);
    owner.retire(metadata_map);
    owner.unmap(state);
    pool.retire(&mut owner.memory).ok().unwrap();
    owner.retire(rotary);
    owner.retire(weights);
}
