// SPDX-License-Identifier: MIT
//! Actual MTP Program recording and slot rebinding. GPU upload, aliases and
//! completions are emulated; no GPU arithmetic or performance is asserted.
use crate::qwen;
extern crate std;
use super::*;
use self::std::{vec, vec::Vec};
use modelos_core::{
    engine::policy::{batch::*, StepRound},
    gpu::{channel::{Aliases, Channel, Pending}, entry::DriverWindows,
        launch::LocalStorage},
    image::{MappedPart, NativeBinding, ProgramPayload, modules::{Entry, Registry}},
    memory::{self, state::kv::{KvBacking, KvPool}, Tier},
    model::{program::next_id, Runtime as _},
};
#[path = "../../../../tests/support/gpu_program.rs"]
mod support;
#[path = "../../../../tests/support/preparation.rs"]
mod preparation;
mod paths {
    extern crate std;
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/support/paths.rs"));
}
pub(super) fn current_image() -> (u64, [modelos_core::image::FileRange; 3], Vec<u8>, Vec<u8>) {
    let (mut bytes, mut ranges, mut directory, payload) = support::current(paths::root("model_disks").join("qwen3.8-27b-nvfp4-recipe-r3/image.bin").to_str().unwrap());
    if let Some(root) = std::env::var_os("MODELOS_HYBRID_PREVIEW") {
        let root = std::path::PathBuf::from(root);
        let page = std::fs::read(root.join("header.bin")).unwrap();
        bytes = u64::from_le_bytes(page[16..24].try_into().unwrap());
        let header = support::source_input::InputHeader::parse(&page, bytes).unwrap();
        ranges = [header.weights(), header.rotary(), header.programs()];
        let suffix = std::fs::read(root.join("directory.bin")).unwrap();
        let graph = modelos_core::image::Directory::from_suffix(&suffix, bytes).unwrap();
        directory = graph.part(modelos_core::image::Part::Live).unwrap().unwrap().to_vec();
    }
    (bytes, ranges, directory, payload)
}
fn module_storage(owner: &mut support::Owner, sources: &[modelos_core::image::Program<'_>], payload: ProgramPayload<'_>)
    -> (Vec<gpu::page_tables::Mapping>, Vec<Vec<u8>>, gpu::page_tables::Mapping, gpu::page_tables::Mapping, LocalStorage) {
    let (mut code, mut templates) = (Vec::new(), Vec::new());
    let mut max_local = 16;
    let mut address = 0x8000000000;
    for source in sources {
        let module = gpu::Cubin::parse(payload.module(*source)).unwrap();
        let resources = gpu::entry::requirements(module, module.kernel(core::str::from_utf8(source.entry).unwrap()).unwrap(), module.image_bytes().unwrap()).unwrap();
        max_local = max_local.max(resources.local_bytes.div_ceil(16) * 16);
        templates.push(vec![0; resources.constant0_bytes]);
        let map = owner.map(address, module.image_bytes().unwrap() as u64);
        address += map.bytes().next_multiple_of(2 << 20);
        code.push(map);
    }
    let frame = owner.map_in(Tier::Ram, 0x4000000000, 4 << 20);
    let local_map = owner.map(0x6000000000, LocalStorage::requirements(max_local, 512).unwrap().1);
    let local = LocalStorage { address: local_map.virtual_address(), bytes: local_map.bytes(), bytes_per_thread: max_local, tpc_slots: 512 };
    (code, templates, frame, local_map, local)
}
fn whole(map: &gpu::page_tables::Mapping) -> MappedRange<'_> { MappedRange::new(map, 0, map.bytes()) }
#[test]
fn bound_index_width_retains_prefill_tables_and_repairs_decode_sinks() {
    for width in [4, 8] {
        let mut owner = support::Owner::new();
        let mut pool = KvPool::from_backing(KvBacking::reserve(&mut owner.memory, Tier::Vram, 4096, 4096, 64, 1).unwrap()).unwrap();
        let layout = super::super::InputsLayout::new(16, 9, width).unwrap();
        let map = owner.map_in(Tier::Ram, 0xc000000000, layout.bytes as u64);
        let mut cpu = vec![0u64; layout.bytes.div_ceil(8)];
        let base = cpu.as_ptr().cast::<u8>();
        let mut inputs = unsafe { super::super::Inputs::after_mapping(whole(&map), &mut cpu, layout,
            &mut pool, &mut *owner.memory) };
        let source = Work { handle: modelos_core::Handle { slot: 0 }, request: 0, position: 0, count: 2, token: 7 };
        inputs.reserve(source, &[7, 8], 4).unwrap(); assert_eq!(inputs.sampling(source), modelos_core::engine::Sampling::GREEDY);
        let sampling = modelos_core::engine::Sampling { temperature: 0.8, top_p: 0.9, seed: 17 }; inputs.set_sampling(source, sampling).unwrap(); assert_eq!(inputs.set_sampling(source, modelos_core::engine::Sampling { top_p: 0.0, ..sampling }), Err(modelos_core::Error::Invalid)); assert_eq!(inputs.sampling(source), sampling); support::publish_kv(inputs.reservation(source), 0, &[7, 8], 2);
        let prefix = inputs.reservation(source).prefix(2, &[7, 8]);
        inputs.release(source).unwrap(); assert_eq!(inputs.sampling(source), modelos_core::engine::Sampling::GREEDY); assert_eq!(inputs.set_sampling(source, sampling), Err(modelos_core::Error::State));
        for (size, position) in [(1, 1), (1, 2), (2, 1), (8, 2), (1, 1)] {
            let batch: Vec<_> = (1..=size).map(|slot| Work { handle: modelos_core::Handle { slot }, request: slot, ..source }).collect();
            for &w in &batch {
                inputs.reserve(w, &[7, 8], 4).unwrap();
                if width == 8 { unsafe { inputs.reservation(w).borrow_prefix(prefix.clone()); } inputs.write_indices(w); }
                let bank = unsafe { base.add(layout.ids + inputs.bank(w) * width as usize) };
                let expected: Vec<_> = (0..6).flat_map(|p| u64::from(inputs.reservation(w).slot(p)).to_le_bytes().into_iter().take(width as usize)).collect();
                assert_eq!(unsafe { core::slice::from_raw_parts(bank, 6 * width as usize) }, expected);
            }
            let copies: Vec<_> = inputs.index_copies(&batch, 0x800000000, batch.iter().map(|_| 2)).collect();
            assert_eq!((copies.len(), inputs.index_copies(&batch, 0x800000000, batch.iter().map(|_| 0)).count()), (size as usize, usize::from(size == 1)));
            for (i, copy) in copies.iter().enumerate() {
                assert_eq!((copy.source, copy.destination, copy.bytes),
                    (map.virtual_address() + layout.ids as u64 + inputs.bank(batch[i]) as u64 * u64::from(width), 0x800000000 + i as u64 * 2 * u64::from(width), if size == 1 { 6 * width } else { 2 * width }));
            }
            inputs.retain_indices(&batch, 0x800000000);
            for &w in &batch { unsafe { base.add(layout.ids + (inputs.bank(w) + 5) * width as usize).cast_mut().write_bytes(0xff, width as usize); } }
            let next: Vec<_> = batch.iter().map(|w| Work { position, count: 1, ..*w }).collect();
            let delta: Vec<_> = inputs.index_copies(&next, 0x800000000, next.iter().map(|_| position + 1)).collect();
            assert_eq!(delta.len(), if size == 1 && (width == 8 || position == 1) { 0 } else { size as usize });
            for (i, copy) in delta.iter().enumerate() {
                let start = if size == 1 { u64::from(position * width) } else { 0 };
                assert_eq!((copy.source, copy.destination, copy.bytes), (copies[i].source + start, 0x800000000 + i as u64 * u64::from((position + 1) * width) + start, if size == 1 { width } else { (position + 1) * width }));
            }
            for &w in &batch { assert_eq!(unsafe { *base.add(layout.ids + (inputs.bank(w) + 5) * width as usize) }, 0xff); inputs.release(w).unwrap(); }
        }
    }
}
fn kernel_parameters<'b>(bytes: &'b [u8], push: &[u32], descriptor_base: u64, frames: bool) -> Vec<&'b [u8]> {
    let root = gpu::launch::pushbuffer(0);
    let mut parameters = Vec::new();
    for packet in push.windows(4).filter(|p| p[0] == root[6] && p[2..] == root[8..]) {
        let mut address = u64::from(packet[1]) << 8;
        for _ in 0..bytes.len() / 384 {
            let at = (address - descriptor_base) as usize;
            let qmd = &bytes[at..at + 384];
            let word = |i: usize| u32::from_le_bytes(qmd[4*i..4*i+4].try_into().unwrap());
            let bank = (u64::from(word(42)) << 6) | (u64::from(word(43) & 0x7ffff) << 38);
            let bank = (bank - descriptor_base) as usize;
            let pointer = |offset| u64::from_le_bytes(bytes[bank+offset..bank+offset+8].try_into().unwrap());
            let begin = (pointer(0x348) - descriptor_base) as usize;
            let end = (pointer(0x350) - descriptor_base) as usize;
            if frames { parameters.push(qmd); }
            parameters.push(&bytes[if frames { bank } else { begin }..end]);
            if word(10) & (1 << 16) == 0 { address = 0; break; }
            address = u64::from(word(12)) << 8;
        }
        assert_eq!(address, 0, "the submitted QMD chain terminates");
    }
    assert!(!parameters.is_empty());
    parameters
}
#[test]
#[ignore = "sole 27B Image; original CUBIN and production recorder, GPU/MMU emulated"]
fn gpu_accept_drafts_and_runtime_policy_reuse_both_step_slots() {
    let (bytes, ranges, directory, payload_bytes) = current_image();
    let directory = modelos_core::image::NativeDirectory::embedded(&directory, bytes).unwrap();
    let mut owner = support::Owner::new();
    let weights = owner.map(0x100000000, ranges[0].bytes);
    let rotary = owner.map(0x1000000000, ranges[1].bytes);
    let parts = [MappedPart { more: &[], source: ranges[0], mapping: &weights },
        MappedPart { more: &[], source: ranges[1], mapping: &rotary }];
    let model = qwen::binding::Model::bind_hybrid(NativeBinding::new(directory, &parts), directory.tensor_inline_named(b"modelos.qwen3_5").unwrap().unwrap()).unwrap();
    let payload = ProgramPayload::new(ranges[2], &payload_bytes);
    let sources: Vec<_> = directory.programs()
        .filter(|p| !p.function_only).collect();
    let windows = DriverWindows { shared: 0x5000000000, local: 0x5800000000 };
    let (code, mut templates, frame, local_map, local) = module_storage(&mut owner, &sources, payload);
    let entries: Vec<_> = sources.iter().zip(&code).zip(&mut templates).map(|((&source, code), template)| unsafe {
        Entry::after_module_upload(&support::module_info(source, payload), code, template, frame.virtual_address(), &windows).unwrap()
    }).collect();
    let registry = Registry { entries: &entries };
    let geometry = qwen3_5::state::Layout::for_tokens(model.schema(), 256);
    let backing = KvBacking::reserve(&mut owner.memory, Tier::Vram, geometry.bytes(), 4096, 256, 1).unwrap();
    let mut pool = KvPool::<{ modelos_core::platform::objects::RANGES }>::from_backing(backing).unwrap();
    let state = owner.map_object(pool.object(), 0x2000000000);
    let metadata_layout = qwen3_5::metadata::Layout::for_model(model.schema(), 256).unwrap();
    let metadata_map = owner.map_in(Tier::Ram, 0x3000000000, metadata_layout.bytes());
    let metadata = qwen3_5::metadata::Port::new(metadata_layout, whole(&metadata_map), whole(&state), whole(&state).sub(0, 4096));
    let workspace = owner.map(0x7000000000, qwen3_5::workspace::Layout::maximum(model.schema(), &model.architecture()).unwrap().bytes());
    let layers: Vec<_> = model.layers().collect();
    let rounds = unsafe { Rounds::after_mapping(&model, &layers, whole(&workspace), whole(&state), &metadata,
        257, qwen3_5::sampling::Device { compute_units: 132, max_threads_per_sm: 2048 }) };
    let input_layout = super::super::InputsLayout::new(model.schema().facts().sequence, model.schema().facts().batch as usize, 4).unwrap();
    let input_map = owner.map_in(Tier::Ram, 0xc000000000, input_layout.bytes as u64);
    let mut input_cpu = vec![0u64; input_layout.bytes.div_ceil(8)];
    let input_base = input_cpu.as_ptr().cast::<u8>();
    let mut inputs = unsafe { super::super::Inputs::after_mapping(whole(&input_map), &mut input_cpu,
        input_layout, &mut pool, &mut *owner.memory) };
    let work = Work { handle: modelos_core::Handle { slot: 0 }, request: 1, position: 2, count: 1, token: 100 };
    inputs.reserve(Work { position: 0, count: 2, ..work }, &[1, 2], 16).unwrap();
    let sibling = Work { handle: modelos_core::Handle { slot: 1 }, request: 2, ..work };
    inputs.reserve(Work { position: 0, count: 2, ..sibling }, &[1, 2], 16).unwrap();
    for w in [work, sibling] { inputs.set_speculation(w, Speculation { drafts_at: 2, draft_input: 100, drafts: [101, 102], draft_count: 2, ..Speculation::EMPTY }); }
    let state_layout = model.state_layout(256).unwrap();
    let layout = model.preparation_layout(
        model.architecture().shape_class(qwen::arch::HYBRID_DECODE_CLASS).unwrap(), state_layout,
        registry.entries.iter().map(|entry| entry.resources().constant0_bytes).max().unwrap()).unwrap();
    let preparation_map = owner.map_in(Tier::Ram, 0xf100000000, preparation::capacity(layout));
    let alignment = preparation::alignment(layout);
    let mut preparation_cpu = vec![0u8; preparation_map.bytes() as usize + alignment];
    let base = (preparation_cpu.as_mut_ptr() as usize + alignment - 1) & !(alignment - 1);
    let (handoff, _, _, _) = unsafe { preparation::handoff(layout, &preparation_map, &mut preparation_cpu) };
    let preparation = handoff;
    let mut mappings: Vec<_> = code.iter().collect();
    mappings.extend([&weights, &rotary, &frame, &local_map, &state, &metadata_map, &workspace, &input_map, &preparation_map]);
    let (mut fifo, mut userd, mut bell, mut pending) = ([0u64; 4], [0u32; 36], [0u32; 37], [Pending::FREE; 4]);
    let channel = unsafe { Channel::inherit_engine(Aliases { fifo: fifo.as_mut_ptr(), entries: 4,
        userd: userd.as_mut_ptr(), userd_bytes: 144, doorbell: bell.as_mut_ptr(), doorbell_bytes: 148, token: 9 },
        core::slice::from_raw_parts_mut(pending.as_mut_ptr(), 4), modelos_core::gpu::channel::Engine::Compute) }.unwrap();
    let mut native = unsafe { super::super::Binding::after_model_activation(channel, 37, super::super::Source::Hybrid(rounds),
        registry, windows, local, &mappings, inputs, &preparation) };
    let batches = [[work], [sibling]];
    let ready = [ReadyRequest { work, ready_tokens: 1, proposals: 0, ..Default::default() }];
    let limits = [0, 1, 2].map(|pass| PassLimit { pass, physical_rows: 128, query_work: u64::MAX, per_request_rows: 128 });
    let mut planner = Planner::new(16, 3).unwrap();
    let mut programs = Vec::new();
    let mut previous_readback: Option<u64> = None;
    for (previous, requested_slot, target_rows, request_slot) in [(0,0,3,0),(1,1,2,1),(2,0,1,1),(3,1,2,0),(0,1,3,0)] {
        let batch = &batches[request_slot];
        let work = batch[0];
        let ready = [ReadyRequest { work, ..ready[0] }];
        let demands = [0, 1, 2].map(|pass| PassDemand { request: work.handle, pass,
            target_rows: if pass == 2 { 1 } else { target_rows }, target_query_work: u64::from(target_rows) });
        let mut speculation = native.inputs.speculation(work);
        speculation.previous = previous as u32;
        native.inputs.set_speculation(work, speculation);
        let held = (requested_slot == 1).then(|| preparation.slots.reserve().unwrap());
        let mut slot = preparation.slots.reserve().unwrap();
        let areas = slot.storage();
        let intent = planner.plan_next(&ReadySnapshot { ready_requests: &ready, pass_demands: &demands },
            TokenBudget { round: StepRound::Slots, useful_tokens: 1, passes: &mut limits.clone(), batch_slots: 16 }).unwrap();
        native.prepare_hybrid_program(rounds, Phase::Decode, batch, intent, &mut slot).unwrap();
        let hidden = geometry.mtp_hidden(whole(&state), work.handle.slot, 0);
        let (saved, copy_count): (Vec<_>, _) = (slot.program.as_ref().unwrap().1.iter().filter(|c| c.destination == hidden.address()).map(|c| c.bytes).collect(), slot.program.as_ref().unwrap().1.len());
        assert_eq!(saved, [target_rows * geometry.hidden_row_bytes() as u32]);
        let mut step = native.seal_hybrid_program(modelos_core::step::Step::open(next_id(9001).unwrap(), batch), slot).unwrap();
        let extra = (base + (areas.extra.unwrap().address() - preparation_map.virtual_address()) as usize) as *const u8;
        let Some(RetainedRound::Mtp(flight)) = native.retained.as_ref() else { panic!("flight"); };
        let copies = unsafe { core::slice::from_raw_parts(extra.add(Flight::layout().bytes).cast::<CopyOperands>(),
            Flight::copy_ports(&geometry, batch.len())) };
        let uploads: Vec<_> = copies.iter().filter(|c| c.source >= areas.rows.address() && c.source - areas.rows.address() < areas.rows.bytes()).collect();
        assert!(uploads.iter().map(|c| u64::from(c.bytes)).sum::<u64>() < metadata_layout.bytes());
        let index_source = input_map.virtual_address() + (input_layout.ids + request_slot * model.schema().facts().sequence as usize * 4) as u64;
        let pages = copies.iter().find(|c| c.source == index_source).unwrap();
        assert_eq!(pages.bytes, native.inputs.reservation(work).capacity() * 4);
        let at = (index_source - input_map.virtual_address()) as usize;
        let staged = unsafe { core::slice::from_raw_parts(input_base.add(at).cast::<u32>(), pages.bytes as usize / 4) };
        assert_eq!(staged, &(0..pages.bytes / 4).map(|p| flight.round.assignments[0].slot(p)).collect::<Vec<_>>());
        let next = [Work { position: work.position + 1, ..work }];
        let delta = native.inputs.index_copies(&next, pages.destination, core::iter::once(work.position + 2)).next().unwrap();
        assert_eq!((delta.source, delta.destination, delta.bytes), (index_source + u64::from(next[0].position) * 4, pages.destination + u64::from(next[0].position) * 4, 4));
        let bytes = unsafe { core::slice::from_raw_parts((base + (areas.descriptor_source.unwrap().address() - preparation_map.virtual_address()) as usize) as *const u8,
            areas.descriptor_source.unwrap().bytes() as usize) };
        let mut key = flight.round.template_key(&[model.schema().recipe.physical_rows(b"sample", target_rows).unwrap(); ROWS], 1, false, copy_count);
        key.dimensions[ROWS + 2] |= u64::from(geometry.kv_tokens()) << 32;
        let installed = (unsafe { preparation.template.cached(&key, None, None, &[]) }).unwrap().0.unwrap();
        std::println!("hybrid target_rows={target_rows} previous={previous} recording={:?}", installed.recording);
        let bytes = &bytes[..installed.descriptors.len()];
        let push = unsafe { core::slice::from_raw_parts(
            (base + (areas.push.address() - preparation_map.virtual_address()) as usize) as *const u32,
            areas.push.bytes() as usize / 4) };
        let parameters = kernel_parameters(bytes, &push[..installed.push_words.len()],
            areas.descriptors.address(), false);
        let attention: Vec<_> = parameters.iter().filter(|p| p.len() == 384).map(|p| (p[380], u32::from_le_bytes(p[376..380].try_into().unwrap()))).collect();
        let draft_blocks = [model.schema().recipe.physical_rows(b"sample", target_rows).unwrap(), 1].map(|rows| (rows * (model.schema().facts().query_heads / model.schema().facts().kv_heads)).div_ceil(model.schema().program.fact(3)) * model.schema().facts().attention_maximum);
        assert_eq!(attention, [vec![(0, 1); geometry.layer_counts()[1] as usize], draft_blocks.map(|blocks| (1, blocks)).to_vec()].concat());
        assert_eq!(parameters.iter().filter(|p| p.windows(8).any(|b| b == index_source.to_le_bytes())).count(), 2);
        assert_eq!(parameters.iter().filter(|p| p.len() == 1064).map(|p| u32::from_le_bytes(p[32..36].try_into().unwrap())).collect::<Vec<_>>(), [model.schema().recipe.physical_rows(b"sample", target_rows).unwrap(), 1, 1]);
        for offset in [0, PRIME_BANK * ROWS * 8, SECOND_BANK * ROWS * 8, COLUMN_BANK * ROWS * 8,
            RECURRENT_BANK * ROWS * 8, NEXT_BANK * ROWS * 8, IDENTITY * 8, RECURRENT_TABLE * 8, ACCEPTANCE * 8, METADATA * 8] {
            let address = areas.readback.address() + offset as u64;
            assert!(parameters.iter().any(|p| p.windows(8).any(|b| b == address.to_le_bytes())), "slot {requested_slot} address {address:x}");
            if let Some(previous) = previous_readback.filter(|&address| address != areas.readback.address()) {
                let stale = previous + offset as u64;
                assert!(!parameters.iter().any(|p| p.windows(8).any(|b| b == stale.to_le_bytes())),
                    "previous slot address {stale:x}; current slot {requested_slot}, target {target_rows}");
            }
        }
        let first = (0..model.schema().facts().layers).find(|&layer|
            model.schema().layer(layer) == qwen3_5::image::Layer::GatedDelta).unwrap();
        let (conv, recurrent) = geometry.gdn(layers[first as usize].state_rank, whole(&state));
        let histories = geometry.convolution_histories(layers[first as usize].state_rank, whole(&state));
        let slot = u64::from(geometry.canonical_slot(work.handle.slot));
        for address in [conv.address() + slot * geometry.cell_bytes()[0],
            recurrent.address() + slot * geometry.cell_bytes()[1],
            histories.address() + slot * u64::from(geometry.mtp_columns()) * geometry.cell_bytes()[0],
            geometry.mtp_hidden(whole(&state), work.handle.slot, 0).address()] {
            assert!(bytes.windows(8).any(|b| b == address.to_le_bytes()), "bound Request state {address:x}");
        }
        let push = &push[..installed.push_words.len()];
        assert_eq!(push.windows(4).filter(|w| *w == [(pages.source >> 32) as u32, pages.source as u32,
            (pages.destination >> 32) as u32, pages.destination as u32]).count(), 1,
            "single-Request drafts reuse the target publication without another index COPY");
        for layer in 0..model.schema().facts().layers {
            if model.schema().layer(layer) != qwen3_5::image::Layer::GatedDelta { continue; }
            let (conv, _) = geometry.gdn(layers[layer as usize].state_rank, whole(&state));
            let history = geometry.convolution_histories(layers[layer as usize].state_rank, whole(&state));
            let cell = geometry.cell_bytes()[0];
            let destination = conv.address() + u64::from(geometry.canonical_slot(work.handle.slot)) * cell;
            let source = if previous == 0 { destination } else {
                history.address() + (u64::from(geometry.canonical_slot(work.handle.slot) * geometry.mtp_columns()) + previous as u64 - 1) * cell
            };
            assert_eq!(push.windows(4).any(|w| w == [(source>>32) as u32, source as u32, (destination>>32) as u32, destination as u32]), previous != 0);
        }
        if let Some(mut successor) = preparation.slots.reserve().filter(|_| target_rows > 1) {
            let before = (native.inputs.assigned.as_ptr(), native.inputs.reservation(work).writer(), bytes.to_vec());
            assert_eq!((native.drafts(Work { position: work.position + 1, ..work }).mtp_len, native.speculation(Work { position: work.position + 1, ..work }).previous), (2, 0));
            native.prepare_hybrid_program(rounds, Phase::Decode, &[Work { position: work.position + 1, ..work }], intent, &mut successor).unwrap();
            let next = successor.program.as_ref().unwrap().0.recording;
            assert_eq!((next.kernels, next.copies, next.roots), (installed.recording.kernels, installed.recording.copies - u32::from(previous != 0) * geometry.layer_counts()[0], installed.recording.roots - u32::from(previous != 0) * geometry.layer_counts()[0]));
            assert_eq!((native.inputs.assigned.as_ptr(), native.inputs.reservation(work).writer(), bytes), (before.0, before.1, before.2.as_slice()));
        }
        step.cancel();
        unsafe { step.poll(&mut []) }.unwrap();
        assert_eq!(native.retire(unsafe { step.retirement() }.unwrap(), &mut [0]), Err(Error::State));
        let bound = step.retire().ok().unwrap();
        if let Some((_, program)) = programs.iter().find(|(shape, _)| *shape == (target_rows, previous != 0)) {
            assert_eq!(*program,(installed.descriptors.as_ptr_range(), installed.push_words.as_ptr_range()),"MTP shape {target_rows} was re-recorded");
        } else {
            programs.push(((target_rows, previous != 0),(installed.descriptors.as_ptr_range(), installed.push_words.as_ptr_range())));
        }
        previous_readback = Some(areas.readback.address());
        drop(bound);
        drop(held);
    }
    for w in [work, sibling] { native.inputs.release(w).unwrap(); }
    let prefill = Work { request: 2, position: 0, count: 8, token: 1, ..work };
    let fresh = [prefill,
        Work { handle: modelos_core::Handle { slot: 1 }, request: 3, ..prefill },
        Work { handle: modelos_core::Handle { slot: 5 }, request: 4, ..prefill }];
    for w in fresh { native.inputs.reserve(w, &[1, 2, 3, 4, 5, 6, 7, 8], 12).unwrap(); }
    let batches = [[fresh[0], fresh[1]], [fresh[2], fresh[0]]]
        .map(|batch| core::array::from_fn::<_, 2, _>(|i| Work { count: 4, position: u32::from(batch[i].handle.slot % 2 == 0), ..batch[i] }));
    let ready = |batch: &[Work; 2]| batch.map(|w| ReadyRequest {
        work: w, ready_tokens: 4, proposals: 0, ..Default::default() });
    let demands = |ready: &[ReadyRequest; 2]| ready.iter().flat_map(|r| [0, 1].map(|pass|
        PassDemand { request: r.work.handle, pass, target_rows: 4, target_query_work: 4 })).collect::<Vec<_>>();
    let mut planner = Planner::new(16, 6).unwrap();
    let mut program_id = None;
    for (requested_slot, group) in [(0,0), (1,1), (0,1), (1,0)] {
        let batch = &batches[group];
        let ready = ready(batch);
        let demands = demands(&ready);
        let held = (requested_slot == 1).then(|| preparation.slots.reserve().unwrap());
        let mut slot = preparation.slots.reserve().unwrap();
        let areas = slot.storage();
        let intent = planner.plan_next(&ReadySnapshot { ready_requests: &ready, pass_demands: &demands },
            TokenBudget { round: StepRound::Slots, useful_tokens: 8, passes: &mut limits.clone(), batch_slots: 16 }).unwrap();
        native.prepare_hybrid_program(rounds, Phase::Prefill, batch, intent, &mut slot).unwrap();
        assert!(slot.program.as_ref().unwrap().1.iter().all(|c| c.source != c.destination));
        let mut step = native.seal_hybrid_program(modelos_core::step::Step::open(next_id(9001).unwrap(), batch), slot).unwrap();
        let Some(RetainedRound::Mtp(flight)) = native.retained.as_ref() else { panic!("flight"); };
        assert!(!flight.round.sampled);
        let bytes = unsafe { core::slice::from_raw_parts((base + (areas.descriptor_source.unwrap().address() - preparation_map.virtual_address()) as usize) as *const u8,
            areas.descriptor_source.unwrap().bytes() as usize) };
        for offset in [IDENTITY * 8, METADATA * 8] {
            let address = areas.readback.address() + offset as u64;
            assert!(bytes.windows(8).any(|b| b == address.to_le_bytes()), "hidden-only slot {requested_slot} address {address:x}");
        }
        let push = unsafe { core::slice::from_raw_parts(
            (base + (areas.push.address() - preparation_map.virtual_address()) as usize) as *const u32,
            areas.push.bytes() as usize / 4) };
        let slots: Vec<_> = batch.iter().filter(|w| w.position == 0).map(|w| w.handle.slot).collect();
        let zeros = metadata.zeros;
        let mut cleared = 0;
        geometry.initialize_rows(&slots, true, whole(&state), zeros, |command| {
            let gpu::program::CopyOperands { source, destination, bytes } = command;
            assert!(push.windows(6).any(|w| w[..4] == [(source >> 32) as u32, source as u32,
                (destination >> 32) as u32, destination as u32] && w[5] == bytes),
                "missing fresh clear {source:x} -> {destination:x} ({bytes})");
            cleared += u64::from(bytes);
            Ok(())
        }).unwrap();
        assert_eq!(cleared, slots.len() as u64 * u64::from(geometry.layer_counts()[0]) * geometry.cell_bytes()[1]);
        step.cancel();
        unsafe { step.poll(&mut []) }.unwrap();
        assert_eq!(native.retire(unsafe { step.retirement() }.unwrap(), &mut [0, 0]), Err(Error::State));
        let bound = step.retire().ok().unwrap();
        assert_eq!(*program_id.get_or_insert(unsafe { &*preparation.template.cache.get() }.len()), unsafe { &*preparation.template.cache.get() }.len(),
            "adjacent and separated fresh Request slots share the original shape");
        drop(bound);
        drop(held);
    }
    let batch = &batches[0];
    let ready = ready(batch);
    let demands = ready.map(|r| PassDemand { request: r.work.handle, pass: 0, target_rows: 4, target_query_work: 4 });
    let mut slot = preparation.slots.reserve().unwrap();
    let intent = planner.plan_next(&ReadySnapshot { ready_requests: &ready, pass_demands: &demands },
        TokenBudget { round: StepRound::Slots, useful_tokens: 8, passes: &mut limits.clone(), batch_slots: 16 }).unwrap();
    native.prepare_hybrid_program(rounds, Phase::Prefill, batch, intent, &mut slot).unwrap();
        let mut step = native.seal_hybrid_program(modelos_core::step::Step::open(next_id(9001).unwrap(), batch), slot).unwrap();
    let Some(RetainedRound::Mtp(flight)) = native.retained.as_ref() else { panic!("flight"); };
    assert_eq!(flight.round.passes, 0);
    step.cancel();
    unsafe { step.poll(&mut []) }.unwrap();
    assert_eq!(native.retire(unsafe { step.retirement() }.unwrap(), &mut [0]), Err(Error::State));
    let bound = step.retire().ok().unwrap();
    drop(bound);
    for w in fresh { native.inputs.release(w).unwrap(); }
    native.inputs.reserve(Work { position: 0, count: 2, ..work }, &[1, 2], 32).unwrap();
    let mut runtime = native;
    assert_eq!(runtime.program_capacity(), (9, 3));
    let chunk = rounds.metadata.layout.gdn_chunk;
    for (position, maximum, expected) in [
        (0, 2 * chunk - 4, Some(chunk)),
        (chunk, chunk - 4, None),
        (0, chunk - 1, None),
        (0, 2 * chunk - 1, Some(chunk)),
        (1, 2 * chunk - 4, Some(chunk - 1)),
        (0, 32 * chunk - 1, Some(31 * chunk)),
        (0, 3 * chunk - 1, Some(2 * chunk)),
    ] {
        assert_eq!(runtime.preferred_prefix_tokens(position, maximum), Ok(expected));
    }
    let ready = [ReadyRequest { work, ready_tokens: 1, proposals: 2, ..Default::default() }];
    let mut planner = Planner::new(16, 16 * runtime.program_capacity().1).unwrap();
    for (suggestion, target_budget, expected) in [(2, 3, 3), (2, 2, 2), (2, 1, 1), (1, 3, 2), (0, 3, 1)] {
        let state = Speculation { drafts_at: 2, draft_input: 100, drafts: [101, 102], draft_count: suggestion, ..Speculation::EMPTY };
        runtime.inputs.set_speculation(work, state);
        let draft = runtime.drafts(work);
        assert_eq!(draft.mtp_len, suggestion);
        assert_eq!(&draft.mtp[..suggestion as usize], &state.drafts[..suggestion as usize]);
        let mut ready = [ReadyRequest { proposals: suggestion, ..ready[0] }];
        let mut demands = [PassDemand::default(); 9];
        let mut limits = [PassLimit::default(); 9];
        let (count, budget) = runtime.program_facts(Phase::Decode, &mut ready, &mut demands, &mut limits).unwrap();
        let graph = runtime.model.architecture();
        let shape = graph.shape_class(qwen::arch::HYBRID_DECODE_CLASS).unwrap();
        let target_rows = shape.passes().next().unwrap().rows;
        assert_eq!(budget.batch_slots, target_rows);
        for (pass, limit) in shape.passes().zip(budget.passes.iter()) {
            assert_eq!(limit.pass, pass.id);
            assert_eq!(limit.per_request_rows, pass.rows);
            assert_eq!(limit.physical_rows, pass.rows.max(target_rows));
            assert_eq!(limit.query_work, u64::from(limit.physical_rows) * u64::from(runtime.model.facts().sequence));
        }
        assert_eq!(count, 3 * (1 + suggestion as usize));
        assert_eq!(demands[0].target_rows, 1);
        assert_eq!(demands[3..count].iter().filter(|d| d.pass == 0).map(|d| d.target_rows).collect::<Vec<_>>(),
            (2..=1 + suggestion).rev().collect::<Vec<_>>());
        let mut limits = budget.passes.to_vec();
        limits[0].physical_rows = target_budget;
        let intent = planner.plan_next(&ReadySnapshot { ready_requests: &ready, pass_demands: &demands[..count] },
            TokenBudget { passes: &mut limits.clone(), ..budget }).unwrap();
        assert_eq!(intent.entries.len(), 1);
        assert_eq!(intent.entries[0].useful_tokens, 1);
        assert_eq!(intent.request_passes().next().unwrap()[0].target_rows, expected);
        assert_eq!(runtime.inputs.speculation(work), state);
        for cap in 0..=suggestion {
            ready[0].proposals = cap;
            let intent = planner.plan_next(&ReadySnapshot { ready_requests: &ready, pass_demands: &demands[..count] },
                TokenBudget { passes: &mut limits.clone(), ..budget }).unwrap();
            assert_eq!(intent.request_passes().next().unwrap()[0].target_rows, expected.min(1 + cap));
            assert_eq!(runtime.inputs.speculation(work), state);
        }
    }
    for (phase, request_count) in [(Phase::Prefill, 1), (Phase::Decode, 16), (Phase::Prefill, 16)] {
        let work = Work { position: 0, count: 2, ..work };
        let mut ready = vec![ReadyRequest { work, ready_tokens: u32::MAX, proposals: 0, ..ready[0] }; request_count];
        let mut demands = vec![PassDemand::default(); request_count * 9];
        let mut limits = [PassLimit::default(); 3];
        let (count, budget) = runtime.program_facts(phase, &mut ready, &mut demands, &mut limits).unwrap();
        let graph = runtime.model.architecture();
        let shape = graph.shape_class(modelos_core::model::graph::ShapeClassId(if phase == Phase::Prefill { if request_count == 1 { 3 } else { 4 } } else { 2 })).unwrap();
        assert_eq!((budget.passes.len(), count), (shape.passes().len(), request_count * shape.passes().len()));
        assert_eq!(ready.iter().map(|r| r.ready_tokens).collect::<Vec<_>>(), vec![shape.passes().next().unwrap().rows.min(2); request_count]);
        assert_eq!(budget.useful_tokens, u64::from(shape.passes().next().unwrap().rows.min(runtime.model.facts().rows)));
        assert!(demands[..count].chunks(shape.passes().len()).zip(&ready).all(|(passes, r)|
            passes.iter().all(|d| d.target_rows == r.ready_tokens.min(if d.pass == 2 { 1 } else { 2 }))));
    }
    let prompt = Work { position: 0, count: 128, ..sibling };
    runtime.inputs.reserve(prompt, &[1; 128], 1).unwrap();
    let mut mixed = [ready[0], ReadyRequest { work: prompt, ready_tokens: 128, ..ready[0] }];
    let mut demands = [PassDemand::default(); 18];
    let mut limits = [PassLimit::default(); 3];
    let (count, budget) = runtime.program_facts(Phase::Prefill, &mut mixed, &mut demands, &mut limits).unwrap();
    demands[0].target_rows = budget.passes[0].physical_rows + 1;
    let intent = planner.plan_next(&ReadySnapshot { ready_requests: &mixed, pass_demands: &demands[..count] }, TokenBudget { passes: &mut *budget.passes, ..budget }).unwrap();
    assert_eq!(intent.entries.iter().map(|e| (e.request, e.useful_tokens)).collect::<Vec<_>>(), [(prompt.handle, budget.passes[0].per_request_rows.min(prompt.count))]);
    runtime.inputs.release(prompt).unwrap();
    runtime.inputs.set_speculation(work, Speculation {
        drafts_at: work.position, draft_input: work.token, drafts: [101, 102], draft_count: 2,
        ..Speculation::EMPTY
    });
    runtime.inputs.outcome(work).set(modelos_core::engine::policy::DraftOutcome {
        rows: 1, accepted: 0, ms: 1.0, ..Default::default()
    });
    let mut gpu = modelos_core::engine::Gpu::new();
    let mut owner_batch = [work; 16];
    unsafe { gpu.bind_batch_storage(owner_batch.as_mut_ptr(), owner_batch.len()); }
    gpu.bind_model(&mut runtime).ok().unwrap();
    let areas = preparation.slots.reserve().unwrap().storage();
    let readback = (base + (areas.readback.address() - preparation_map.virtual_address()) as usize) as *mut i64;
    let signal = (base + (areas.signal.address() - preparation_map.virtual_address()) as usize) as *mut u32;
    let timing = (base + (areas.extra.unwrap().address() - preparation_map.virtual_address()) as usize) as *mut u64;
    let mut policy = modelos_core::engine::policy::loaded::Policy::new(modelos_core::engine::policy::loaded::DEFAULT).unwrap();
    let mut batch = [work];
    let mut out = [u32::MAX];
    for (expected, answer, elapsed_ms) in [(3, 101, 40), (1, 123, 1)] {
        let mut ready = [ReadyRequest { work: batch[0], ..ready[0] }];
        unsafe { signal.write_volatile(0); }
        gpu.prepare_step(gpu.native.as_ref().unwrap().program_slots().reserve().unwrap(), modelos_core::engine::policy::batch::RowPolicy {
            cursor: 0, policy: modelos_core::engine::objects::Policy::RoundRobin as u32,
            last_phase: 2, mixed: true, max_batch: 16,
            budget: modelos_core::engine::objects::StepBudget { prefill_tokens: 128, prefill_batch: 16, decode_batch: 16 },
        }, &mut batch, &mut ready, &mut policy,
            &modelos_core::engine::policy::loaded::Inputs::default()).unwrap();
        assert_eq!(gpu.submit_batch(&mut batch, &mut policy, &modelos_core::engine::policy::loaded::Inputs::default()), Ok(Some((Phase::Decode, work.handle.slot as usize))));
        assert_eq!(ready[0].proposals, expected - 1);
        assert_eq!(ready[0].ready_tokens, 1, "logical progress excludes proposals");
        assert_eq!(unsafe { readback.add((1 + 2 * qwen::arch::MTP_TARGET_ROWS as usize) * qwen::arch::MTP_TARGET_ROWS as usize).read_volatile() }, i64::from(expected - 1));
        assert_eq!(gpu.poll_batch(&mut out), Ok(false));
        unsafe {
            readback.write_volatile(i64::from(answer));
            readback.add((1 + 2 * qwen::arch::MTP_TARGET_ROWS as usize) * qwen::arch::MTP_TARGET_ROWS as usize).write_volatile(0);
            timing.add(1).write_volatile(1_000_000);
            timing.add(3).write_volatile(1_000_000 + elapsed_ms * 1_000_000);
            signal.write_volatile(1);
        }
        assert_eq!(gpu.poll_batch(&mut out), Ok(true));
        assert_eq!(out, [answer]);
        batch[0].position += 1;
        batch[0].token = answer;
    }
    gpu.native.as_mut().unwrap().release(batch[0]).unwrap();
}
#[test]
fn verification_row_distributions_and_wake_mappings_share_the_recording() {
    for ((phase, prompt, a, b), sampled) in [(Phase::Decode, 2, [1, 1], [1, 1]), (Phase::Decode, 2, [2, 3], [3, 2]), (Phase::Decode, 2, [2, 1], [2, 1]), (Phase::Decode, 127, [1, 1], [1, 1]), (Phase::Decode, 127, [2, 3], [3, 2]), (Phase::Decode, 128, [1, 1], [1, 1]),
        (Phase::Prefill, 8, [2, 3], [3, 2]), (Phase::Prefill, 8, [2, 5], [3, 4]),
        (Phase::Prefill, 32, [17, 18], [18, 17]), (Phase::Prefill, 1025, [1023, 1025], [1025, 1023])].into_iter().flat_map(|case| (0..4).map(move |sampled| (case, sampled))) {
        let cases = [(0, a), (1, b), (2, b), (3, a)];
        let replayed = row_distributions(&cases, phase, prompt, sampled);
        assert_eq!(replayed.iter().map(|r| r.0).collect::<Vec<_>>(), if sampled == 1 || sampled == 2 { vec![1, 1, 2, 2] } else { vec![1; 4] }, "{phase:?}, {a:?}/{b:?}, sampling {sampled}");
        for (case, replay) in cases.into_iter().zip(replayed) {
            let fresh = row_distributions(&[case], phase, prompt, sampled).pop().unwrap();
            assert!(replay.1 == fresh.1 && replay.2 == fresh.2, "{phase:?}, {case:?}, sampling {sampled}: descriptor difference {:?}, command difference {:?}", replay.1.iter().zip(&fresh.1).position(|(a, b)| a != b), replay.2.iter().zip(&fresh.2).position(|(a, b)| a != b));
        }
    }
}
fn row_distributions(cases: &[(usize, [u32; 2])], phase: Phase, prompt: u32, sampled: u32) -> Vec<(usize, Vec<u8>, Vec<u32>)> {
    let (bytes, ranges, directory, payload_bytes) = current_image(); let directory = modelos_core::image::NativeDirectory::embedded(&directory, bytes).unwrap();
    let mut owner = support::Owner::new();
    let weights = owner.map(0x100000000, ranges[0].bytes);
    let rotary = owner.map(0x1000000000, ranges[1].bytes);
    let parts = [MappedPart { more: &[], source: ranges[0], mapping: &weights },
        MappedPart { more: &[], source: ranges[1], mapping: &rotary }];
    let model = qwen::binding::Model::bind_hybrid(NativeBinding::new(directory, &parts), directory.tensor_inline_named(b"modelos.qwen3_5").unwrap().unwrap()).unwrap(); let payload = ProgramPayload::new(ranges[2], &payload_bytes);
    let sources: Vec<_> = directory.programs()
        .filter(|p| !p.function_only).collect();
    let windows = DriverWindows { shared: 0x5000000000, local: 0x5800000000 }; let (code, mut templates, frame, local_map, local) = module_storage(&mut owner, &sources, payload);
    let entries: Vec<_> = sources.iter().zip(&code).zip(&mut templates).map(|((&source, code), template)| unsafe {
        Entry::after_module_upload(&support::module_info(source, payload), code, template, frame.virtual_address(), &windows).unwrap()
    }).collect();
    let registry = Registry { entries: &entries }; let tokens = 256.max(2 * (prompt + 64)); let geometry = qwen3_5::state::Layout::for_tokens(model.schema(), tokens);
    let backing = KvBacking::reserve(&mut owner.memory, Tier::Vram, geometry.bytes(), 4096, tokens, 1).unwrap(); let mut pool = KvPool::<{ modelos_core::platform::objects::RANGES }>::from_backing(backing).unwrap();
    let state = owner.map_object(pool.object(), 0x2000000000); let metadata_layout = qwen3_5::metadata::Layout::for_model(model.schema(), tokens).unwrap();
    let metadata_map = owner.map_in(Tier::Ram, 0x3000000000, metadata_layout.bytes()); let metadata = qwen3_5::metadata::Port::new(metadata_layout, whole(&metadata_map), whole(&state), whole(&state).sub(0, 4096));
    let workspace = owner.map(0x7000000000, qwen3_5::workspace::Layout::maximum(model.schema(), &model.architecture()).unwrap().bytes());
    let layers: Vec<_> = model.layers().collect();
    let rounds = unsafe { Rounds::after_mapping(&model, &layers, whole(&workspace), whole(&state), &metadata,
        tokens + 1, qwen3_5::sampling::Device { compute_units: 132, max_threads_per_sm: 2048 }) };
    let input_layout = super::super::InputsLayout::new(model.schema().facts().sequence, model.schema().facts().batch as usize, 4).unwrap();
    let input_map = owner.map_in(Tier::Ram, 0xc000000000, input_layout.bytes as u64);
    let mut input_cpu = vec![0u64; input_layout.bytes.div_ceil(8)];
    let mut inputs = unsafe { super::super::Inputs::after_mapping(whole(&input_map), &mut input_cpu,
        input_layout, &mut pool, &mut *owner.memory) };
    let work = Work { handle: modelos_core::Handle { slot: 0 }, request: 1, position: prompt, count: 1, token: 100 };
    let words = (1..=prompt).collect::<Vec<_>>();
    inputs.reserve(Work { position: 0, count: prompt, ..work }, &words, 64).unwrap();
    let sibling = Work { handle: modelos_core::Handle { slot: 5 }, request: 2, ..work };
    inputs.reserve(Work { position: 0, count: prompt, ..sibling }, &words, 64).unwrap();
    for w in [work, sibling] { inputs.set_speculation(w, Speculation { drafts_at: prompt, draft_input: 100, drafts: [101, 102], draft_count: 2, ..Speculation::EMPTY }); }
    for (i, w) in [work, sibling].into_iter().enumerate() { if sampled >> i & 1 != 0 { inputs.set_sampling(w, modelos_core::engine::Sampling { temperature: 0.8, top_p: 0.9, seed: 17 }).unwrap(); } }
    let state_layout = model.state_layout(tokens).unwrap();
    let layout = model.preparation_layout(
        model.architecture().shape_class(qwen::arch::HYBRID_DECODE_CLASS).unwrap(), state_layout,
        registry.entries.iter().map(|entry| entry.resources().constant0_bytes).max().unwrap()).unwrap();
    let preparation_map = owner.map_in(Tier::Ram, 0xf100000000, preparation::capacity(layout));
    let alignment = preparation::alignment(layout);
    let mut preparation_cpu = vec![0u8; preparation_map.bytes() as usize + alignment];
    let base = (preparation_cpu.as_mut_ptr() as usize + alignment - 1) & !(alignment - 1);
    let (handoff, _, _, _) = unsafe { preparation::handoff(layout, &preparation_map, &mut preparation_cpu) };
    let preparation = handoff;
    let (wake_weights, wake_rotary) = (owner.map_object(weights.object(), 0x100000000000), owner.map_object(rotary.object(), 0x200000000000));
    let wake_parts = [MappedPart { more: &[], source: ranges[0], mapping: &wake_weights }, MappedPart { more: &[], source: ranges[1], mapping: &wake_rotary }];
    let wake_state = owner.map_object(pool.object(), 0x300000000000);
    let wake_metadata_map = owner.map_object(metadata_map.object(), 0x400000000000);
    let wake_metadata = qwen3_5::metadata::Port::new(metadata_layout, whole(&wake_metadata_map), whole(&wake_state), whole(&wake_state).sub(0, 4096));
    let wake_workspace = owner.map_object(workspace.object(), 0x500000000000);
    let wake_rounds = unsafe { Rounds::after_mapping(&model, &layers, whole(&wake_workspace), whole(&wake_state), &wake_metadata, tokens + 1, qwen3_5::sampling::Device { compute_units: 132, max_threads_per_sm: 2048 }) };
    let mut mappings: Vec<_> = code.iter().collect();
    mappings.extend([&weights, &rotary, &frame, &local_map, &state, &metadata_map, &workspace, &input_map, &preparation_map, &wake_weights, &wake_rotary, &wake_state, &wake_metadata_map, &wake_workspace]);
    let (mut fifo, mut userd, mut bell, mut pending) = ([0u64; 4], [0u32; 36], [0u32; 37], [Pending::FREE; 4]);
    let channel = unsafe { Channel::inherit_engine(Aliases { fifo: fifo.as_mut_ptr(), entries: 4,
        userd: userd.as_mut_ptr(), userd_bytes: 144, doorbell: bell.as_mut_ptr(), doorbell_bytes: 148, token: 9 },
        core::slice::from_raw_parts_mut(pending.as_mut_ptr(), 4), modelos_core::gpu::channel::Engine::Compute) }.unwrap();
    let mut native = unsafe { super::super::Binding::after_model_activation(channel, 37, super::super::Source::Hybrid(rounds),
        registry, windows, local, &mappings, inputs, &preparation) };
    if prompt > 128 {
        for id in [3, 4] { assert_eq!(model.architecture().shape_class(modelos_core::model::graph::ShapeClassId(id)).unwrap().passes().map(|p| p.rows).take(2).collect::<Vec<_>>(), vec![2048; if id == 3 { 2 } else { 1 }]); }
    }
    let (original, mut result) = ([work, sibling], Vec::new());
    let limits = [0, 1, 2].map(|pass| PassLimit { pass, physical_rows: 2048, query_work: u64::MAX, per_request_rows: 2048 });
    let mut planner = Planner::new(16, 6).unwrap();
    let batches = cases.iter().map(|(requested_slot, counts)| core::array::from_fn::<_, 2, _>(|i| Work {
        position: if phase == Phase::Prefill { prompt - counts[i] } else { prompt }, ..original[(i + (requested_slot >> 1)) % 2] })).collect::<Vec<_>>();
    for (&(requested_slot, counts), batch) in cases.iter().zip(&batches) {
        unsafe { model.binding.attach(if requested_slot & 2 == 0 { &parts } else { &wake_parts }); }
        let rounds = if requested_slot & 2 == 0 { rounds } else { wake_rounds };
        let ready = batch.map(|w| ReadyRequest { work: w,
            ready_tokens: 1, proposals: 2, ..Default::default() });
        let demands = ready.iter().zip(counts).flat_map(|(r, count)| [0, 1, 2].map(|pass|
            PassDemand { request: r.work.handle, pass, target_rows: if pass == 2 { 1 } else { count }, target_query_work: u64::from(count) })).collect::<Vec<_>>();
        let held = (requested_slot & 1 != 0).then(|| preparation.slots.reserve().unwrap());
        let mut slot = preparation.slots.reserve().unwrap();
        let areas = slot.storage();
        let intent = planner.plan_next(&ReadySnapshot { ready_requests: &ready, pass_demands: &demands },
            TokenBudget { round: StepRound::Slots, useful_tokens: 2, passes: &mut limits.clone(), batch_slots: 16 }).unwrap();
        assert_eq!(intent.request_passes().map(|p| p[0].target_rows).collect::<Vec<_>>(), counts);
        native.prepare_hybrid_program(rounds, phase, batch, intent, &mut slot).unwrap();
        assert_eq!((slot.program.as_ref().unwrap().1.iter().filter(|c| c.source == areas.rows.address()).count(), slot.program.as_ref().unwrap().1.iter().filter(|c| c.source >= input_map.virtual_address() && c.source - input_map.virtual_address() < input_map.bytes()).count()), (1, batch.len()));
        let logits = areas.readback.address() + u64::from(Flight::readback_cells(metadata_layout.draft_bytes()).unwrap()) * 8; let row_bytes = model.schema().facts().vocab * 4; let source_logits = native.hybrid_layouts[0].view(rounds.workspace, Buffer::LogitsFloat).address();
        let program = slot.program.as_ref().unwrap().0; let copies: Vec<_> = slot.program.as_ref().unwrap().1.iter().filter(|c| c.destination >= logits && c.destination < logits + 2 * u64::from(row_bytes)).collect();
        let verify = phase == Phase::Decode && counts.iter().any(|&n| n > 1); let selected: Vec<_> = (0..2).filter(|i| sampled >> ((i + (requested_slot >> 1)) % 2) & 1 != 0).collect();
        assert_eq!(copies.len(), selected.len() - usize::from(selected.len() == 2 && (!verify || counts[1] == 1)));
        for (copy, &i) in copies.iter().zip(&selected) { assert_eq!(copy.source, source_logits + u64::from(if verify { counts[..=i].iter().sum::<u32>() - 1 } else { i as u32 }) * u64::from(row_bytes)); assert_eq!(copy.destination, logits + i as u64 * u64::from(row_bytes)); assert_eq!(copy.bytes, row_bytes * if copies.len() == 1 && selected.len() == 2 { 2 } else { 1 }); }
        let mut step = native.seal_hybrid_program(modelos_core::step::Step::open(next_id(9001).unwrap(), batch), slot).unwrap();
        let descriptors = unsafe { core::slice::from_raw_parts(
            (base + (areas.descriptor_source.unwrap().address() - preparation_map.virtual_address()) as usize) as *const u8,
            program.descriptors.len()) }.to_vec();
        let push = unsafe { core::slice::from_raw_parts(
            (base + (areas.push.address() - preparation_map.virtual_address()) as usize) as *const u32,
            program.push_words.len()) }.to_vec();
        let parameters = kernel_parameters(&descriptors, &push, areas.descriptors.address(), false);
        let partition = u8::from(phase == Phase::Decode && prompt + counts.iter().max().unwrap() > 128);
        assert!(parameters.iter().filter(|p| p.len() == 384).take(geometry.layer_counts()[1] as usize).all(|p| p[380] == partition));
        for i in 0..batch.len() {
            let indices = input_map.virtual_address() + (input_layout.ids + native.inputs.bank(batch[i]) * 4) as u64;
            assert_eq!(parameters.iter().filter(|p| p.windows(8).any(|b| b == indices.to_le_bytes())).count(), if sampled >> ((i + (requested_slot >> 1)) % 2) & 1 == 0 { 2 } else { 0 });
            let next = (areas.readback.address() + ((NEXT_BANK * ROWS + i) * 8) as u64).to_le_bytes();
            assert_eq!(parameters.iter().filter(|p| p.get(..8) == Some(next.as_slice())).count(), usize::from(phase == Phase::Decode && counts.iter().any(|&n| n > 1)));
        }
        step.cancel();
        unsafe { step.poll(&mut []) }.unwrap();
        assert_eq!(native.retire(unsafe { step.retirement() }.unwrap(), &mut [0, 0]), Err(Error::State));
        let bound = step.retire().ok().unwrap();
        result.push((unsafe { &*preparation.template.cache.get() }.len(), kernel_parameters(&descriptors, &push, areas.descriptors.address(), true).into_iter().flatten().copied().collect(), push));
        drop(bound);
        drop(held);
    }
    result
}
