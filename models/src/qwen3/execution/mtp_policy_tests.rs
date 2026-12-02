// SPDX-License-Identifier: MIT
//! C8 facts from the actual 27B Image through the public Runtime and C4 planner.
use crate::qwen;
extern crate std;
use super::*;
use crate::{qwen3::execution::preparation::Geometry,
    qwen3_5::{self, rounds::Rounds, speculation::Speculation}};
use core::cell::UnsafeCell;
use self::std::{vec, vec::Vec};
use modelos_core::{
    engine::policy::{batch::*, StepRound},
    gpu::{self, channel::{Aliases, Channel, Pending}, entry::DriverWindows, execution,
        launch::LocalStorage},
    image::{MappedPart, NativeBinding, ProgramPayload, modules::{Entry, Registry}},
    memory::{self, state::{kv::{KvBacking, KvPool}, transfer::MappedRange}, Tier},
};
#[path = "../../../../tests/support/gpu_program.rs"]
mod support;
#[path = "../../../../tests/support/preparation.rs"]
mod preparation;
mod paths {
    extern crate std;
    include!(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/support/paths.rs"));
}
fn whole(map: &gpu::page_tables::Mapping) -> MappedRange<'_> { MappedRange::new(map, 0, map.bytes()) }

#[test]
#[ignore = "sole 27B Image; real Runtime facts and planner, GPU/MMU emulated"]
fn request_advice_reaches_the_planner_without_model_side_allocation() {
    let image = paths::root("model_disks").join("qwen3.8-27b-nvfp4-recipe-r3/image.bin");
    let (header, directory, payload_bytes) = support::current(image.to_str().unwrap());
    let directory = header.bind(&directory).unwrap();
    let mut owner = support::Owner::new();
    let weights = owner.map(0x100000000, header.weights().bytes);
    let rotary = owner.map(0x1000000000, header.rotary().bytes);
    let parts = [MappedPart { more: &[], source: header.weights(), mapping: &weights },
        MappedPart { more: &[], source: header.rotary(), mapping: &rotary }];
    let model = qwen::binding::Model::bind_hybrid_inline(NativeBinding::new(directory, &parts)).unwrap();
    let payload = ProgramPayload::new(header.programs(), &payload_bytes).unwrap();
    let sources: Vec<_> = directory.programs().map(core::result::Result::unwrap)
        .filter(|p| !p.function_only).collect();
    let windows = DriverWindows { shared: 0x5000000000, local: 0x5800000000 };
    let mut code = Vec::new();
    let mut templates = Vec::new();
    let mut max_local = 16;
    let mut address = 0x8000000000;
    for source in &sources {
        let module = gpu::Cubin::parse(payload.module(*source).unwrap()).unwrap();
        let resources = gpu::entry::requirements(module, core::str::from_utf8(source.entry).unwrap()).unwrap();
        max_local = max_local.max(resources.local_bytes.div_ceil(16) * 16);
        templates.push(vec![0; resources.constant0_bytes]);
        let map = owner.map(address, module.image_bytes().unwrap() as u64);
        address += map.bytes().next_multiple_of(2 << 20);
        code.push(map);
    }
    let frame = owner.map_in(Tier::Ram, 0x4000000000, 4 << 20);
    let entries: Vec<_> = sources.iter().zip(&code).zip(&mut templates).map(|((&source, code), template)| unsafe {
        Entry::after_module_upload(source, payload, code, template, frame.virtual_address(), &windows).unwrap()
    }).collect();
    let registry = Registry { entries: &entries, functions: &[] };
    let local_map = owner.map(0x6000000000, LocalStorage::requirements(max_local, 512).unwrap().1);
    let local = LocalStorage { address: local_map.virtual_address(), bytes: local_map.bytes(), bytes_per_thread: max_local, tpc_slots: 512 };
    let geometry = qwen3_5::state::Layout::for_tokens(model.schema(), 64).unwrap();
    let backing = KvBacking::reserve(&mut owner.memory, Tier::Vram, geometry.bytes(), 4096, 64, 1).unwrap();
    let mut pool = KvPool::<{ modelos_core::platform::objects::RANGES }>::from_backing(backing).unwrap();
    let state = owner.map_object(pool.object(), 0x2000000000);
    let metadata_layout = qwen3_5::metadata::Layout::for_model(model.schema(), 64).unwrap();
    let metadata_map = owner.map_in(Tier::Ram, 0x3000000000, metadata_layout.bytes());
    let metadata_cpu: Vec<_> = (0..metadata_layout.bytes()).map(|_| UnsafeCell::new(0)).collect();
    let metadata = unsafe { qwen3_5::metadata::Port::after_mapping(metadata_layout, whole(&metadata_map), &metadata_cpu, whole(&metadata_map), whole(&state)) };
    let workspace = owner.map(0x7000000000, qwen3_5::workspace::Layout::maximum(model.schema()).unwrap().bytes());
    let layers: Vec<_> = (0..model.schema().facts().layers).map(|i| model.layer(i).unwrap()).collect();
    let rounds = unsafe { Rounds::after_mapping(&model, &layers, whole(&workspace), whole(&state), &metadata,
        65, qwen3_5::sampling::Device { compute_units: 132, max_threads_per_sm: 2048 }) }.unwrap();
    let input_layout = super::super::InputsLayout::new(model.schema().facts().sequence, model.schema().facts().batch as usize).unwrap();
    let input_map = owner.map_in(Tier::Ram, 0xc000000000, input_layout.bytes as u64);
    let mut input_cpu = vec![0u64; input_layout.bytes.div_ceil(8)];
    let mut source = unsafe { memory::PoolSource::after_pool_init(&mut owner.memory, &mut pool) };
    let mut inputs = unsafe { super::super::Inputs::after_mapping(whole(&input_map), &mut input_cpu,
        model.schema().facts().sequence, model.schema().facts().batch as usize, &mut source) }.unwrap();
    let work = Work { handle: modelos_core::Handle { slot: 0 }, request: 1, position: 2, count: 1, token: 100 };
    inputs.reserve(Work { position: 0, count: 2, ..work }, &[1, 2], 32).unwrap();
    inputs.set_speculation(work, Speculation { drafts_at: 2, draft_input: 100, drafts: [101, 102], draft_count: 2, ..Speculation::EMPTY });
    let state_layout = model.state_layout(64).unwrap();
    let layout = model.preparation_layout(qwen::arch::HYBRID_DECODE_CLASS, state_layout,
        registry.largest_constant_bank().unwrap()).unwrap().unwrap();
    assert_eq!(layout.worker_copy_max, 0);
    let preparation_map = owner.map_in(Tier::Ram, 0xf100000000, preparation::capacity(layout));
    let alignment = preparation::alignment(layout);
    let mut preparation_cpu = vec![0u8; preparation_map.bytes() as usize + alignment];
    let base = (preparation_cpu.as_mut_ptr() as usize + alignment - 1) & !(alignment - 1);
    let (handoff, _, _, _) = unsafe { preparation::handoff(layout, &preparation_map, &mut preparation_cpu) };
    let preparation = crate::activation::preparation::Preparation::<Geometry>::new(preparation_map.object(), handoff).unwrap();
    let mut mappings: Vec<_> = code.iter().collect();
    mappings.extend([&weights, &rotary, &frame, &local_map, &state, &metadata_map, &workspace, &input_map, &preparation_map]);
    let mut fifo = [0u64; 4];
    let mut userd = [0u32; 36];
    let mut bell = [0u32; 37];
    let mut pending = [Pending::FREE; 4];
    let mut flights = [execution::Flight::FREE; 4];
    let channel = unsafe { Channel::inherit_engine(Aliases { fifo: fifo.as_mut_ptr(), entries: 4,
        userd: userd.as_mut_ptr(), userd_bytes: 144, doorbell: bell.as_mut_ptr(), doorbell_bytes: 148, token: 9 },
        memory::table::Table::from_raw_parts(pending.as_mut_ptr(), 4), modelos_core::gpu::channel::Engine::Compute) }.unwrap();
    let binding = unsafe { super::super::Binding::after_hybrid_activation(channel, 37, &mut flights, &model,
        rounds, registry, windows, local, &mappings, inputs, &preparation) };
    let mut runtime = binding;
    assert_eq!(runtime.program_pass_count(), 9);
    let ready = [ReadyRequest { key: RequestKey { session: 1, request: work.request, handle: work.handle }, ready_tokens: 1, proposals: 2 }];
    let mut planner = Planner::new(16, 16 * runtime.program_pass_count()).unwrap();
    for (suggestion, target_budget, expected) in [(2, 3, 3), (2, 2, 2), (2, 1, 1), (1, 3, 2), (0, 3, 1)] {
        let mut state = runtime.compiler.inputs.speculation(work);
        state.draft_count = suggestion;
        runtime.compiler.inputs.set_speculation(work, state);
        let draft = runtime.drafts(work);
        assert_eq!(draft.mtp_len, suggestion);
        assert_eq!(&draft.mtp[..suggestion as usize], &state.drafts[..suggestion as usize]);
        let mut ready = ready;
        let mut demands = [PassDemand::default(); 9];
        let mut limits = [PassLimit::default(); 9];
        let (count, budget) = runtime.program_facts(Phase::Decode, &[work], &mut ready, &mut demands, &mut limits).unwrap();
        assert_eq!(count, 3 * (1 + suggestion as usize));
        assert_eq!(demands[0].target_rows, 1);
        // Changing the planner ceiling does not change the model's advice.
        assert_eq!(demands[3..count].iter().filter(|d| d.pass == 0).map(|d| d.target_rows).collect::<Vec<_>>(),
            (2..=1 + suggestion).rev().collect::<Vec<_>>());
        let mut limits = budget.passes.to_vec();
        limits[0].physical_rows = target_budget;
        let intent = planner.plan_next(&ReadySnapshot { ready_requests: &ready, pass_demands: &demands[..count] },
            TokenBudget { passes: &limits, ..budget }).unwrap();
        assert_eq!(intent.entries.len(), 1);
        assert_eq!(intent.entries[0].useful_tokens, 1);
        assert_eq!(intent.target_rows(work.handle, work.request), Ok(expected));
        assert_eq!(runtime.compiler.inputs.speculation(work), state);
        for cap in 0..=suggestion {
            ready[0].proposals = cap;
            let intent = planner.plan_next(&ReadySnapshot { ready_requests: &ready, pass_demands: &demands[..count] },
                TokenBudget { passes: &limits, ..budget }).unwrap();
            assert_eq!(intent.target_rows(work.handle, work.request), Ok(expected.min(1 + cap)));
            assert_eq!(runtime.compiler.inputs.speculation(work), state);
        }
    }
    // Drive the actual owner, loaded default policy, C4 and retained Program.
    // Only MMU, GPU samples/timestamps and the final device release are emulated.
    runtime.compiler.inputs.set_speculation(work, Speculation {
        drafts_at: work.position, draft_input: work.token, drafts: [101, 102], draft_count: 2,
        ..Speculation::EMPTY
    });
    runtime.compiler.inputs.outcome(work).set(modelos_core::engine::policy::DraftOutcome {
        rows: 1, accepted: 0, ms: 1.0, ..Default::default()
    });
    let image = modelos_core::Image::declared(&model.binding.directory().envelope(), header.weights().bytes, true).unwrap();
    let mut gpu = modelos_core::engine::Gpu::new();
    gpu.load(&image).unwrap();
    gpu.bind_model(runtime.binding(), &image).ok().unwrap();
    let mut owner_batch = [work; 16];
    unsafe { gpu.bind_batch_storage(owner_batch.as_mut_ptr(), owner_batch.len()); }
    let areas = preparation.slots().reserve().unwrap().storage();
    let readback = unsafe { (base + (areas.readback.address() - preparation_map.virtual_address()) as usize) as *mut i64 };
    let signal = unsafe { (base + (areas.signal.address() - preparation_map.virtual_address()) as usize) as *mut u32 };
    let timing = unsafe { (base + (areas.extra.unwrap().address() - preparation_map.virtual_address()) as usize) as *mut u64 };
    let mut policy = modelos_core::engine::policy::loaded::Policy::new(modelos_core::engine::policy::loaded::DEFAULT).unwrap();
    let mut batch = [work];
    let mut out = [u32::MAX];
    for (expected, answer, elapsed_ms) in [(3, 101, 40), (1, 123, 1)] {
        let mut ready = ready;
        unsafe { signal.write_volatile(0); }
        assert_eq!(gpu.submit_batch(1, Phase::Decode, &mut batch, &mut ready, &mut policy,
            &modelos_core::engine::policy::loaded::Inputs::default()), Ok((1, false)));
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
    gpu.release(batch[0]).unwrap();

}
