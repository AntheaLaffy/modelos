// SPDX-License-Identifier: MIT
//! The actual charged prelude and its CPU/GPU dependency, without GPU math.
extern crate std;
use super::*;
use modelos_core::{
    gpu::{entry::DriverWindows, launch::LocalStorage, program::Sequence},
    memory::{state::transfer::MappedRange, Kind, Range, Tier},
    model::graph::Graph,
    step::{Completion, Device, Posted, Rows, Status, Step, Ticket},
};
use std::alloc::{alloc, dealloc, Layout};
#[path = "../../../../tests/support/gpu_program.rs"]
mod support;
#[path = "../../../../tests/support/preparation.rs"]
mod preparation_support;
#[path = "../../../../tests/support/flash_registry.rs"]
mod registry;
use crate::flash;
use support::Owner;
#[path = "../../../../tests/support/flash_catalogue.rs"]
mod catalogue;
#[test]
fn native_mtp_preparation_binds_fixed_copies_without_prefill_patch_values() {
    std::thread::Builder::new().stack_size(32 << 20).spawn(|| {
        use modelos_core::{
            engine::{CpuQueue, policy::{batch::*, StepRound}},
            gpu::{channel::{Aliases, Channel, Engine, Pending}, copy::{Pool, Taken},
                execution::GpuDevice},
        };
        let data = crate::flash::runtime::tests::physical_parts().unwrap();
        let model = Model::parse(&data).unwrap();
        let (_weight_owner, weight_maps) = crate::flash::runtime::tests::mapped_weights(&model);
        let weight_refs: std::vec::Vec<_> = weight_maps.iter().collect();
        unsafe { model.prompt().weights().bind(&weight_refs) };
        let graph = Graph::parse(model.architecture(0).unwrap()).unwrap();
        let composition = CompositionLayout::new(&model, &graph, 170, 512, crate::flash::state::allocation::StateLayout::for_model(&model).unwrap().demand_tail(&model).as_ref()).unwrap();
        let layout = NativeExecutionLayout::new(&model, composition).unwrap();
        let allocation = Layout::from_size_align(layout.frame.size().next_multiple_of(4096), 4096).unwrap();
        let cpu = unsafe { alloc(allocation) };
        assert!(!cpu.is_null());
        let mut owner = Owner::new();
        owner.memory.add_range(Tier::Vram, Range { address: 1 << 40, bytes: 1 << 40 }).unwrap();
        let physical = Range { address: cpu as u64, bytes: allocation.size() as u64 };
        owner.memory.add_range(Tier::Ram, physical).unwrap();
        let object = owner.memory.import(Kind::Program, Tier::Ram, physical).unwrap();
        let host = owner.map_object(object, 0xb300000000);
        let workspace = owner.map(0xb400000000, layout.workspace.size() as u64);
        let roles = model.live().roles;
        let mut control_pages = std::vec::Vec::new();
        let aliases: std::vec::Vec<_> = (0..model.image().tensors.maps()).map(|i| {
            let alias = model.image().tensors.alias(i);
            let bytes = model.image().tensors.bank(alias.bank).bytes;
            if [roles.seq, roles.flag, roles.flag_a, roles.flag_b].iter()
                .any(|role| role.va >= alias.va && role.va - alias.va < bytes) {
                let page = Layout::from_size_align(bytes.next_multiple_of(4096) as usize, 4096).unwrap();
                let pointer = unsafe { std::alloc::alloc_zeroed(page) };
                assert!(!pointer.is_null());
                let physical = Range { address: pointer as u64, bytes: page.size() as u64 };
                owner.memory.add_range(Tier::Ram, physical).unwrap();
                let object = owner.memory.import(Kind::Program, Tier::Ram, physical).unwrap();
                control_pages.push((pointer, page));
                owner.map_object(object, alias.va)
            } else { owner.map(alias.va, bytes) }
        }).collect();
        let registry::Modules { modules, code, indices, mut templates, max_local } =
            registry::modules(&model, &mut owner);
        let local = owner.map(0xb500000000, LocalStorage::requirements(max_local, 512).unwrap().1);
        let windows = DriverWindows { shared: 0x5000000000, local: 0x5800000000 };
        let entries = registry::register(&model, &indices, &modules, &code,
            &mut templates, host.virtual_address(), &windows);
        let mut fifo = [[0u64; 4]; 2];
        let mut userd = [[0u32; 36]; 2];
        let mut doorbell = [[0u32; 37]; 2];
        let mut pending = [[Pending::FREE; 3]; 2];
        let mut channels = std::vec::Vec::new();
        for (i, (((fifo, userd), doorbell), pending)) in fifo.iter_mut().zip(&mut userd)
            .zip(&mut doorbell).zip(&mut pending).enumerate() {
            channels.push(unsafe { Channel::inherit_engine(Aliases {
                fifo: fifo.as_mut_ptr(), entries: 4,
                userd: userd.as_mut_ptr(), userd_bytes: 144,
                doorbell: doorbell.as_mut_ptr(), doorbell_bytes: 148, token: 1,
            }, core::slice::from_raw_parts_mut(pending.as_mut_ptr(), 3),
                if i == 0 { Engine::Compute } else { Engine::Copy }) }.unwrap());
        }
        let pool = Pool::new(modelos_core::gpu::copy::Table { independent: true });
        unsafe { pool.install(Taken { id: 7, rm_handle: 71, compute: None,
            channel: channels.pop().unwrap() }) };
        let filler = crate::flash::walk::Filler::new();
        #[cfg(not(feature = "kernel"))]
        let _sources = unsafe { filler.test_source_pool(4096, 1, 16) };
        let mut queues: [_; 1 + crate::flash::walk::MAX_HELPERS] =
            core::array::from_fn(|_| CpuQueue::<1>::new());
        let work = Work { position: 157, token: 17, count: 1,
            handle: modelos_core::Handle { slot: 0 }, request: 1 };
        let batches = [157, 158, 159].map(|position| [Work { position, ..work }]);
        let prefill = [Work { position: 0, count: 157, ..work }];
        let mut maps: std::vec::Vec<_> = aliases.iter().chain(&code).chain(&weight_maps).collect();
        maps.extend([&host, &workspace, &local]);
        let [bank, other_bank] = [0, 1].map(|i| unsafe { modelos_core::image::BankBinding::after_activation(
            model.slot_schema(i), &maps, None) });
        let mut preparation_layout = NativeExecutionLayout::preparation_layout(layout.composition.staging).unwrap();
        preparation_layout.template_descriptors = Layout::from_size_align(2 * preparation_layout.template_descriptors.size(), preparation_layout.template_descriptors.align()).unwrap();
        let preparation_map = owner.map(0xc000000000, preparation_support::capacity(preparation_layout));
        let mut preparation_cpu = std::vec![0; preparation_map.bytes() as usize + preparation_support::alignment(preparation_layout)];
        let (handoff, _, _, _) = unsafe { preparation_support::handoff(preparation_layout, &preparation_map, &mut preparation_cpu) };
        let preparation = handoff;
        let mut arguments = unsafe { NativeExecutionArguments::initialize(&layout, &model,
            core::slice::from_raw_parts_mut(cpu, layout.frame.size())) }.unwrap();
        arguments.host = Some(MappedRange::new(&host, 0, layout.frame.size() as u64));
        let (composition, native) = arguments.finish(graph,
            MappedRange::new(&workspace, 0, layout.workspace.size() as u64), &preparation).unwrap();
        let native_owner = std::boxed::Box::into_raw(std::boxed::Box::new(native));
        let native = unsafe { &*native_owner };
        unsafe { composition.publish_mappings(&maps, &[]) };
        let plan = model.live().plan;
        unsafe { modelos_core::platform::objects::with_memory(|memory|
            core::mem::swap(memory, &mut owner.memory)) };
        unsafe { native.bind_window_ports(&model, &composition, &maps,
            modelos_core::model::Cache { va: plan.cache_base, blob: plan.cache_blob, slots: 0 },
            0, &[]) }.unwrap();
        for flag in native.flags.get() {
            assert!((cpu as usize..cpu as usize + layout.frame.size()).contains(&(flag as usize)) || control_pages.iter().any(|&(page, layout)|
                (flag as usize) >= page as usize && (flag as usize) < page as usize + layout.size()));
        }
        let mut slot = FlashSlot::device_less(&model, &composition, native, &filler);
        let residency: std::vec::Vec<_> = (0..model.experts().layers() * model.experts().experts())
            .map(|_| core::cell::UnsafeCell::new(-1)).collect();
        let resident = unsafe { ResidentSources::after_activation(0, model.experts().experts(), &residency, &[], 0) };
        let mut walk = crate::flash::walk::Walk::bind(&model, &maps, resident, &filler,
            core::ptr::null_mut(), &composition, native).unwrap();
        unsafe { modelos_core::platform::objects::with_memory(|memory|
            core::mem::swap(memory, &mut owner.memory)) };
        composition.prelude_copies(|_| Ok(0)).unwrap();
        filler.fills.source.failed.store(1, core::sync::atomic::Ordering::Release);
        for (kernel, args) in [(crate::flash::walk::ROUND, u64::MAX - 3),
            (crate::flash::walk::PROMPT, unsafe { composition.host_pointer(HostBuffer::MtpBatch) } as u64)] {
            for flag in native.flags.get() { unsafe { &*flag }.store(0, core::sync::atomic::Ordering::Release); }
            filler.open_round(false, false);
            assert_eq!(walk.run(kernel, args,
                Rows { first: model.experts().layers(), count: 1 }), core::task::Poll::Ready(Err(Error::Engine)));
            assert!(native.flags.get()[1..].iter().all(|&flag|
                unsafe { &*flag }.load(core::sync::atomic::Ordering::Acquire) == model.experts().layers()));
            assert_eq!(walk.run(crate::flash::walk::ASSIST,
                u64::MAX - 3, Rows { first: 0, count: 1 }), core::task::Poll::Ready(Ok(())));
        }
        filler.fills.source.failed.store(0, core::sync::atomic::Ordering::Release);
        assert_eq!(walk.run(crate::flash::walk::ROUND, u64::MAX - 2, Rows { first: 0, count: 1 }), core::task::Poll::Ready(Ok(())));
        assert_eq!(filler.fills.completed.load(core::sync::atomic::Ordering::Acquire), u64::MAX - 2);
        let g = model.prompt().weights().geometry();
        let held: Vec<_> = (0..g.experts).map(|_| core::cell::UnsafeCell::new(0)).collect();
        unsafe { PromptBody::bind(&model, &composition, ResidentSources::after_activation(0x100000, g.experts, &held, &[0], 1));
            composition.join_bank().publish(&std::vec![0; g.layers as usize], &std::vec![0; (g.layers * g.experts) as usize], 0, 0).unwrap();
            for (pair, id) in core::slice::from_raw_parts_mut(composition.host_pointer(HostBuffer::RouteIds).cast::<i32>(), 17 * g.top_k as usize).iter_mut().enumerate() { *id = (pair % g.top_k as usize) as i32; } }
        slot.prompt_body(17, &mut Step::open(41, &[]), g.layers as usize, unsafe { &*native.flags.get()[1] }, &mut || panic!("resident groups need no COPY")).unwrap();
        let body = unsafe { &*composition.host_pointer(HostBuffer::MtpBatch).cast::<PromptBody<'_>>() };
        assert!(unsafe { body.step(&mut walk, 0, 17) }.unwrap());
        assert_eq!(unsafe { composition.host_pointer(HostBuffer::GroupCounts).cast::<u32>().read() }, g.top_k);
        assert_eq!(unsafe { core::slice::from_raw_parts(composition.host_pointer(HostBuffer::GroupStarts).cast::<u32>(), g.top_k as usize + 1) }, &(0..=g.top_k).map(|e| e * 17).collect::<Vec<_>>());
        unsafe { PromptBody::bind(&model, &composition, resident); }
        slot.state_banks[0] = Some(&bank);
        slot.registry = crate::flash::program::Registry { entries: &entries };
        slot.windows = windows;
        slot.local = LocalStorage { address: local.virtual_address(), bytes: local.bytes(),
            bytes_per_thread: max_local, tpc_slots: 512 };
        let template_key = |round: &PromptRound<'_>| {
            let draft = round.native_tail.as_ref().map_or_else(|| round.draft.as_ref().map_or((0, 0), |d| (d.capacity, d.rows)), |t| (t.generated, 0));
            let mut key = modelos_core::model::graph::TemplateKey { shape: if round.window.is_none() { crate::flash::arch::PREFILL_CLASS } else { crate::flash::arch::EXECUTION_CLASS }, mask: u32::MAX, dimensions: [0; 20] };
            key.dimensions[..5].copy_from_slice(&[u64::from(round.inputs.rows()), u64::from(draft.0) | (u64::from(draft.1) << 32),
                round.captured.map_or(0, |e| u64::from(e.0) + 1),
                (u64::from(round.inputs.rows() > 1 && round.native_tail.as_ref().is_some_and(|tail| tail.known)) << 4) | (u64::from(round.resident) << 5),
                if round.window.is_none() { u64::from(((round.inputs.position() + round.inputs.rows()) / model.state.shape.index_block + 1).next_power_of_two()) } else { 0 }]);
            key
        };
        let mut previous = None;
        for (position, rows, generated, resident) in [(155, 5, 0, false), (157, 1, 0, false), (158, 1, 4, false), (159, 5, 4, false), (170, 5, 4, false), (171, 5, 4, true), (172, 5, 4, true)] {
            let tokens: std::vec::Vec<_> = (0..rows).map(|row| 17 + row).collect();
            let mut window = native.window;
            window.inputs = unsafe { native.window.inputs.stage(&tokens, layout.window.capacity, position..position + rows) };
            window.self_commit = rows == 1;
            let mut fronts = [const { None }; MAX_WINDOW];
            let residual = window.inputs.residual().unwrap();
            let stride = residual.bytes() / u64::from(rows);
            for row in 0..rows - u32::from(generated != 0) {
                let input = NativeMtpInput { residual: residual.sub(u64::from(row) * stride, stride),
                    token: window.target_host.sub(u64::from(row) * 4, 4) };
                let frame = unsafe { native.mtp(Work { position: position + row, token: 17, count: 1,
                    handle: modelos_core::Handle { slot: 0 }, request: 1 }, row, 0) }.unwrap();
                let input = frame.seed_input(input.residual);
                fronts[row as usize] = Some((frame, input, &bank, None));
            }
            let mut parts = [const { None }; MAX_WINDOW];
            for draft in 0..generated {
                parts[draft as usize] = unsafe { native.mtp(Work {
                    position: position + draft, token: 17, count: 1,
                    handle: modelos_core::Handle { slot: 0 }, request: 1 }, rows + draft, draft) };
            }
            let lease = native.preparation.slots.reserve().unwrap();
            let mut round = PromptRound {
                captured: None,
                groups: native_batch::tests::groups(&lease, &[BankGroup {
                    work: Work { position, count: rows, ..work }, bank: &bank,
                    first: 0, rows, known: generated == 0, answer: None, reset: position == 155 || position == 158,
                }]),
                resident, device_plan: resident,
                operands: &maps, inputs: window.inputs, window: Some(window),
                native_tail: Some(window::NativeTail { parts, keep: rows, generated,
                    known: generated == 0, lookup: None, started: 0 }),
                draft: None, fronts,
            };
            let selected = template_key(&round);
            assert_eq!(slot.prepare_prompt_program(&mut round, lease, selected).err(), Some(Error::State),
                "position={position} rows={rows} drafts={generated}");
            let prelude = unsafe { &*composition.host_pointer(HostBuffer::Prelude).cast::<PreludeCopies>() };
            let copies = unsafe { core::slice::from_raw_parts(prelude.list.get().cast::<CopyOperands>(), prelude.declared.list().1 as usize) };
            let resets = if round.groups[0].reset { model.native_state().unwrap().reset(0).collect::<Result<Vec<_>>>().unwrap() } else { Vec::new() };
            assert_eq!((&copies[..resets.len()], copies.len()), (&resets[..], resets.len() + usize::from(round.native_tail.as_ref().unwrap().parts[0].is_some())));
            if let Some(frame) = round.native_tail.as_ref().and_then(|tail| tail.parts[0].as_ref()) {
                let copy = *copies.last().unwrap();
                let mut offsets = [0; modelos_core::model::graph::MAX_BUFFERS];
                frame.graph.layout(1, &mut offsets, &mut [0; modelos_core::model::graph::MAX_BUFFERS]).unwrap();
                let counter = model.native_mtp_graph.unwrap().fact(4);
                assert_eq!((copy.bytes, copy.destination), (4, frame.arena().address() + offsets[counter as usize]));
                assert_eq!(unsafe { cpu.add((copy.source - host.virtual_address()) as usize).cast::<u32>().read() }, 0);
            }
            let key = template_key(&round);
            if generated == 0 && rows > 1 { assert_eq!(window.accepted_keep(), Ok(rows)); }
            round.groups[0].bank = &other_bank;
            assert_eq!(template_key(&round), key,
                "bank selection is binding data, not command geometry");
            round.groups[0].bank = &bank;
            let installed = unsafe { native.preparation.template.cached(&key, None, None, &[]) }.unwrap().0.unwrap() as *const _;
            if position == 170 || position == 172 { assert_eq!(previous, Some(installed), "reuse the installed five-row Program"); }
            previous = Some(installed);
        }
        let sequence: std::vec::Vec<_> = (0..5000).collect();
        slot.reserve(work, &sequence, 128).unwrap();
        let mut prompt_installed = None;
        for position in [17, 33, 49, 260, 276, 4096, 4112] {
            let rows = 260;
            let inputs = unsafe { composition.inputs.stage(&sequence[position as usize..(position + rows) as usize], composition.layout().capacity, position..position + rows) };
            let work = Work { position, count: rows, token: sequence[position as usize],
                handle: modelos_core::Handle { slot: 0 }, request: 1 };
            let draft = unsafe { composition.draft_round(&model, work, u64::from(position + 1)) }.unwrap().unwrap();
            let expected: std::vec::Vec<_> = draft.batches.clone()
                .flat_map(|batch| unsafe { draft.prepare(batch, &sequence[batch.position as usize + 1..=(batch.position + batch.rows) as usize]) }).collect();
            unsafe { core::slice::from_raw_parts_mut(
                composition.host_pointer(HostBuffer::MtpCopies).cast::<CopyOperands>(),
                composition.layout().capacity.div_ceil(64) as usize * 2)
                .fill(CopyOperands { source: 0, destination: 0, bytes: 0 }); }
            let lease = native.preparation.slots.reserve().unwrap();
            let mut round = PromptRound {
                captured: None,
                groups: native_batch::tests::groups(&lease, &[BankGroup {
                    work, bank: &bank, first: 0, rows,
                    known: true, answer: None, reset: false,
                }]),
                resident: position >= 49, device_plan: false,
                operands: &maps, inputs, window: None,
                native_tail: None,
                draft: Some(draft), fronts: [const { None }; MAX_WINDOW],
            };
            let selected = template_key(&round);
            assert_eq!(slot.prepare_prompt_program(&mut round, lease, selected).err(), Some(Error::State), "position={position}");
            assert_eq!(unsafe { core::slice::from_raw_parts(
                composition.host_pointer(HostBuffer::MtpCopies).cast::<CopyOperands>(), expected.len()) }, expected);
            let key = template_key(&round);
            let installed = unsafe { native.preparation.template.cached(&key, None, None, &[]) }.unwrap().0.unwrap() as *const _;
            if let Some(previous) = prompt_installed { if position == 49 || position == 260 || position == 4096 { assert_ne!(previous, installed); } else { assert_eq!(previous, installed); } }
            prompt_installed = Some(installed);
        }
        slot.release(work).unwrap();
        #[cfg(not(feature = "kernel"))]
        {
        let mut rings = [const { None }; 1 + crate::flash::walk::MAX_HELPERS];
        for (ring, queue) in rings.iter_mut().zip(&mut queues) {
            *ring = Some(queue.split().unwrap().0);
        }
        slot.cpu = Some(CpuRings { rings, poll: 0, filler: &filler, model: &model });
        slot.mappings = &maps;
        slot.device = Some(GpuDevice::new(channels.pop().unwrap()));
        let mut planner = Planner::new(1, 2).unwrap();
        slot.reserve(work, &std::vec![17; 158], 128).unwrap();
        super::super::tests::restore_version(slot.requests[0].as_ref().unwrap(), Version { valid: 1, ..Version::default() });
        unsafe { modelos_core::platform::objects::with_memory(|memory|
            core::mem::swap(memory, &mut owner.memory)) };
        let key = work.handle;
        let ready = [ReadyRequest { work, ready_tokens: 157, proposals: 0, ..Default::default() }];
        let costs = [PassDemand { request: key, pass: 0, target_rows: 157, target_query_work: 0 }];
        let limits = [PassLimit { pass: 0, physical_rows: 157, query_work: 0, per_request_rows: 157 }];
        super::super::tests::restore_version(slot.requests[0].as_ref().unwrap(), Version::default());
        filler.set_placement(modelos_core::engine::policy::abi::Placement {
            pcie_num: 1, ..modelos_core::engine::policy::abi::Placement::NONE });
        let intent = planner.plan_next(&ReadySnapshot { ready_requests: &ready, pass_demands: &costs },
            TokenBudget { round: StepRound::Prefill, useful_tokens: 157, passes: &mut limits.clone(), batch_slots: 1 }).unwrap();
        let bank = composition.join_bank();
        let publish = |strategy| unsafe { bank.publish(&std::vec![strategy; bank.layers() as usize],
            &std::vec![strategy; (bank.layers() * bank.entries()) as usize], 256, 32) }.unwrap();
        publish(1);
        let mut step = Step::open(u64::MAX - 1, &prefill);
        let mut lease = native.preparation.slots.reserve().unwrap();
        slot.prepare_program_step(Phase::Prefill, &prefill, intent, &mut lease).unwrap();
        let bound = slot.seal_round(&mut step, lease, &mut || unsafe { pool.take(false) }).unwrap();
        let round = slot.native.as_ref().unwrap();
        assert!(round.window.is_none() && round.native_tail.is_none());
        let prompt_inputs = round.inputs;
        assert_eq!(prompt_inputs.tokens(), &std::vec![17; 157]);
        let shared_tokens = prompt_inputs.live(crate::flash::vocabulary::PROMPT_TOKENS).unwrap().unwrap();
        let shared_positions = prompt_inputs.live(crate::flash::vocabulary::PROMPT_POSITIONS).unwrap().unwrap();
        let layers = model.experts().layers() as usize;
        let body = unsafe { &*composition.host_pointer(HostBuffer::MtpBatch).cast::<PromptBody<'_>>() };
        let nodes = completed_nodes(&mut step);
        let helpers = slot.cpu.as_ref().unwrap().rings[1..].iter().take_while(|r| r.is_some()).count();
        assert!(matches!(nodes[1], Node { device: 1,
            op: Op::Cpu { kernel: crate::flash::walk::PROMPT, producer: Producer::NONE, rows, .. }, .. } if rows.first == layers as u32));
        assert_eq!(nodes.len(), 2 + helpers);
        assert!(nodes[2..].iter().enumerate().all(|(j, node)| matches!(node,
            Node { device: 1, op: Op::Cpu { kernel: crate::flash::walk::ASSIST, args, rows, .. }, .. }
                if *args == u64::MAX - 1 && rows.first == j as u32)));
        assert!(slot.devices_mut().2.is_none(), "only the worker can access the leased device");
        filler.fills.walked.store(layers as u32, core::sync::atomic::Ordering::Release);
        slot.release_copy().unwrap();
        let round = slot.native.take().unwrap();
        composition.prelude_copies(|_| Ok(0)).unwrap();
        let mut step = Step::open(u64::MAX, &prefill);
        let (layers, flag) = slot.prompt_program(&mut step, &mut || unsafe { pool.take(false) }).unwrap();
        slot.prompt_body(round.inputs.rows(), &mut step, layers, flag, &mut || unsafe { pool.take(false) }).unwrap();
        assert_eq!((filler.fills.walked.load(core::sync::atomic::Ordering::Acquire), body.ticket.get().step), (0, u64::MAX));
        let nodes = completed_nodes(&mut step);
        assert_eq!(nodes.len(), 2 + helpers);
        slot.device.as_mut().unwrap().clear_prepared();
        drop(bound);
        unsafe { filler.finish_prompt_inputs() }.unwrap();
        slot.release_copy().unwrap();
        filler.set_placement(modelos_core::engine::policy::abi::Placement::NONE);
        super::super::tests::restore_version(slot.requests[0].as_ref().unwrap(), Version { valid: 1, ..Version::default() });
        filler.resident.set(model.experts().layers() * model.experts().experts());
        for (i, (position, rows, drafts)) in [(157, 1, 0), (158, 1, 2), (159, 5, 4)].into_iter().enumerate() {
            let batch = &batches[i];
            let key = batch[0].handle;
            let ready = [ReadyRequest { work: batch[0], ready_tokens: 1, proposals: 0, ..Default::default() }];
            let costs = [PassDemand { request: key, pass: 0, target_rows: rows, target_query_work: 0 },
                PassDemand { request: key, pass: 1, target_rows: rows + drafts, target_query_work: 0 }];
            let limits = [PassLimit { pass: 0, physical_rows: rows, query_work: 0, per_request_rows: rows },
                PassLimit { pass: 1, physical_rows: rows + drafts, query_work: 0, per_request_rows: rows + drafts }];
            let intent = planner.plan_next(&ReadySnapshot { ready_requests: &ready, pass_demands: &costs },
                TokenBudget { round: StepRound::Window, useful_tokens: 1, passes: &mut limits.clone(), batch_slots: 1 }).unwrap();
            let step = Step::open(100 + i as u64, batch);
            let mut lease = native.preparation.slots.reserve().unwrap();
            publish(0);
            slot.prepare_program_step(Phase::Decode, batch, intent, &mut lease).unwrap();
            let selected = unsafe { &*lease.aliases().extra.as_ptr().cast::<u8>().add(crate::activation::preparation::StepStorage::new::<PreparedRound<'_>>().frame).cast::<PreparedRound<'_>>() };
            let key = selected.key;
            publish(1);
            let mut prepared = slot.seal_program_step(modelos_core::Phase::Decode, step,
                (intent, lease),
                &mut || { assert_ne!(drafts, 0, "compute-only windows do not borrow COPY"); unsafe { pool.take(false) } }).unwrap();
            let round = slot.native.as_ref().unwrap();
            assert!(round.window.is_some() && round.inputs.rows() == rows && !round.groups[0].reset && template_key(round) == key);
            assert_eq!((round.inputs.live(crate::flash::vocabulary::NATIVE_WINDOW_TOKENS).unwrap().unwrap().address(), round.inputs.live(crate::flash::vocabulary::NATIVE_WINDOW_POSITIONS).unwrap().unwrap().address()), (shared_tokens.address(), shared_positions.address()));
            assert!(!round.device_plan, "seal reads the newly published Probe table");
            assert_eq!((round.native_tail.as_ref().unwrap().generated, slot.copy_lease.is_some()), (drafts, drafts != 0), "position={position}; only declared Moves retain COPY");
            let mut successor = native.preparation.slots.reserve().unwrap();
            let before = (round.inputs.tokens().to_vec(), round.groups[0].work.position);
            let future = [Work { position: position + 1, count: 1, ..batch[0] }];
            slot.prepare_program_step(Phase::Decode, &future, intent, &mut successor).unwrap();
            assert_eq!((slot.native.as_ref().unwrap().inputs.tokens().to_vec(), slot.native.as_ref().unwrap().groups[0].work.position), before);
            assert!(native.preparation.slots.reserve().is_none(), "the Step and its successor own both binding slots");
            assert!(matches!(slot.device.as_mut().unwrap().post(Ticket { step: 100 + i as u64, op: 0 }, &Op::Gpu, batch), Ok(Posted::Accepted)));
            unsafe { pending[0][0].release.write(pending[0][0].value) };
            assert_eq!(slot.device.as_mut().unwrap().poll().unwrap().unwrap().ticket, Ticket { step: 100 + i as u64, op: 0 });
            let (mut gpu, mut cpu, mut copy) = (Queue(Vec::new()), Queue(Vec::new()), Queue(Vec::new()));
            unsafe { while prepared.retirement().is_none() { prepared.poll(&mut [&mut gpu, &mut cpu, &mut copy]).unwrap(); } assert!(prepared.retirement().unwrap().succeeded());
                let window = slot.native.as_ref().unwrap().window.unwrap();
                for row in 0..rows as usize { window.targets[row].get().write(0); window.targets[window.layout.capacity as usize + row].get().write(0x7fffffff); }
                assert_eq!(slot.retire(prepared.retirement().unwrap(), &mut [0]), Err(Error::Invalid));
            }
            drop(prepared);
            assert!(native.preparation.slots.reserve().is_some(), "a drained ticket returns its slot");
            assert!(slot.native.is_none() && !slot.requests[0].as_ref().unwrap().reservation.writer());
            super::super::tests::restore_version(slot.requests[0].as_ref().unwrap(), Version { valid: 1, ..Version::default() });
        }
        slot.release(work).unwrap();
        unsafe { modelos_core::platform::objects::with_memory(|memory|
            core::mem::swap(memory, &mut owner.memory)) };
        }
        drop(slot);
        unsafe { drop(std::boxed::Box::from_raw(native_owner)) };
        drop(maps);
        for mapping in aliases.into_iter().chain(code).chain([local, workspace, host]) { owner.retire(mapping); }
        for (pointer, page) in control_pages { unsafe { dealloc(pointer, page) }; }
        unsafe { dealloc(cpu, allocation) };
    }).unwrap().join().unwrap();
}
struct Queue(Vec<Ticket>);
impl Device for Queue {
    fn post(&mut self, ticket: Ticket, _: &Op<'_>, _: &[Work]) -> Result<Posted> {
        self.0.push(ticket);
        Ok(Posted::Accepted)
    }
    fn poll(&mut self) -> Result<Option<Completion>> {
        Ok(self.0.pop().map(|ticket| Completion { ticket, result: Ok(()), busy_ns: 0 }))
    }
}
fn completed_nodes<'a>(step: &mut Step<'a>) -> Vec<Node<'a>> {
    let (mut gpu, mut cpu, mut copy) = (Queue(Vec::new()), Queue(Vec::new()), Queue(Vec::new()));
    let mut devices: [&mut dyn Device; 3] = [&mut gpu, &mut cpu, &mut copy];
    step.seal();
    while step.post_ready(&mut devices).unwrap() != 0 {
        for device in devices.iter_mut() {
            while let Some(done) = device.poll().unwrap() { step.complete(done).unwrap(); }
        }
    }
    assert!(step.is_drained());
    (0..step.node_count()).map(|i| step.completed_node(i as u16).unwrap()).collect()
}
#[test]
fn empty_and_nonempty_preludes_bind_and_reuse_the_same_copy_dependency() {
    std::thread::Builder::new().stack_size(16 << 20).spawn(|| {
        let data = crate::flash::runtime::tests::physical_parts().unwrap();
        let model = Model::parse(&data).unwrap();
        let graph = Graph::parse(model.architecture(0).unwrap()).unwrap();
        let composition = CompositionLayout::new(&model, &graph, 170, 2048, crate::flash::state::allocation::StateLayout::for_model(&model).unwrap().demand_tail(&model).as_ref()).unwrap();
        let layout = NativeExecutionLayout::new(&model, composition).unwrap();
        let allocation = Layout::from_size_align(layout.frame.size().next_multiple_of(4096), 4096).unwrap();
        let cpu = unsafe { alloc(allocation) };
        assert!(!cpu.is_null());
        let mut owner = support::Owner::new();
        let physical = Range { address: cpu as u64, bytes: allocation.size() as u64 };
        owner.memory.add_range(Tier::Ram, physical).unwrap();
        let object = owner.memory.import(Kind::Program, Tier::Ram, physical).unwrap();
        let host = owner.map_object(object, 0xb300000000);
        let workspace = owner.map(0xb400000000, layout.workspace.size() as u64);
        use modelos_core::gpu::{channel::{Aliases, Channel, Engine, Pending}, copy::{Pool, Taken}};
        let mut fifo = [0; 4];
        let mut userd = [0; 36];
        let mut doorbell = [0; 37];
        let mut pending = [Pending::FREE; 3];
        let channel = unsafe { Channel::inherit_engine(Aliases {
            fifo: fifo.as_mut_ptr(), entries: 4,
            userd: userd.as_mut_ptr(), userd_bytes: 144,
            doorbell: doorbell.as_mut_ptr(), doorbell_bytes: 148, token: 1,
        }, core::slice::from_raw_parts_mut(pending.as_mut_ptr(), 3), Engine::Copy) }.unwrap();
        let pool = Pool::new(modelos_core::gpu::copy::Table { independent: true });
        unsafe { pool.install(Taken { id: 7, rm_handle: 71, compute: None, channel }) };
        let preparation_layout = NativeExecutionLayout::preparation_layout(layout.composition.staging).unwrap();
        let preparation_map = owner.map(0xc000000000, preparation_support::capacity(preparation_layout));
        let mut preparation_cpu = std::vec![0; preparation_map.bytes() as usize + preparation_support::alignment(preparation_layout)];
        let (handoff, _, _, _) = unsafe { preparation_support::handoff(preparation_layout, &preparation_map, &mut preparation_cpu) };
        let preparation = handoff;
        let mut frame = unsafe { NativeExecutionArguments::initialize(&layout, &model,
            core::slice::from_raw_parts_mut(cpu, layout.frame.size())) }.unwrap();
        frame.host = Some(MappedRange::new(&host, 0, layout.frame.size() as u64));
        {
            let (composition, native) = frame.finish(graph, MappedRange::new(&workspace, 0, layout.workspace.size() as u64), &preparation).unwrap();
            let native_owner = std::boxed::Box::into_raw(std::boxed::Box::new(native));
            let native = unsafe { &*native_owner };
            let filler = crate::flash::walk::Filler::new();
            let mut slot = FlashSlot::device_less(&model, &composition, native, &filler);
            slot.borrow_copy(&mut || unsafe { pool.take(false) }).unwrap();
            assert!(unsafe { pool.take(false) }.is_none());
            composition.prelude_copies(|_| Ok(0)).unwrap();
            let prelude = unsafe { &*composition.host_pointer(HostBuffer::Prelude).cast::<PreludeCopies>() };
            let nodes = [Node { device: 0, op: Op::Move { plan: &prelude.declared }, after: 0 }];
            let mut step = Step::new(92, &nodes, &[]);
            assert_eq!(step.post_ready(&mut [unsafe { &mut *composition.host_pointer(HostBuffer::MtpBatch).cast::<PromptBody<'_>>() }.copy.get_mut().as_mut().unwrap()]), Ok(1));
            assert_eq!(slot.release_copy(), Err(Error::State));
            step.complete(unsafe { &mut *composition.host_pointer(HostBuffer::MtpBatch).cast::<PromptBody<'_>>() }.copy.get_mut().as_mut().unwrap().poll().unwrap().unwrap()).unwrap();
            let proof = unsafe { step.retirement() }.unwrap();
            assert_eq!(slot.retire(proof, &mut []), Err(Error::State));
            assert!(unsafe { &mut *composition.host_pointer(HostBuffer::MtpBatch).cast::<PromptBody<'_>>() }.copy.get_mut().is_none());
            assert!(slot.copy_lease.is_none());
            let copies: [_; MAX_COPIES] = core::array::from_fn(|i| CopyOperands {
                source: 0x100000 + i as u64 * 4096,
                destination: 0x200000 + i as u64 * 4096,
                bytes: (1 + i as u32 % 4) * 256,
            });
            let preparation = native.preparation;
            let slots = &preparation.slots;
            let lease = slots.reserve().unwrap();
            let _successor = slots.reserve().unwrap();
            assert!(slots.reserve().is_none(), "the owner and successor hold both charged slots");
            let (mut storage, relocations) = unsafe { lease.recording_storage(DriverWindows { shared: 0x5000000000, local: 0x5800000000 },
                LocalStorage { address: 0, bytes: 0, bytes_per_thread: 0, tpc_slots: 0 }) };
            let flag_range = composition.host(HostBuffer::Prelude)
                .sub(core::mem::offset_of!(PreludeCopies, done) as u64, 4);
            let workers = unsafe { native.program_workers(0, [Ok(CoherentFlag::after_prepare(flag_range, 0))], 0) }.unwrap();
            let fixed = &workers[0] as *const _;
            let extended = unsafe { native.program_workers(1,
                [Ok(CoherentFlag::after_prepare(flag_range, 7))], 0) }.unwrap();
            assert_eq!(&extended[0] as *const _, fixed);
            assert_eq!(extended.len(), 2);
            let mut recording = storage.record(relocations, workers);
            recording.wait_external(0).unwrap();
            recording.copy(host.virtual_address(), workspace.virtual_address(), 4, None, Some(0)).unwrap();
            let patch = CopyOperands { source: host.virtual_address(), destination: workspace.virtual_address(), bytes: 4 };
            let recorded = recording.finish_template().unwrap();
            let acquire = modelos_core::gpu::launch::acquire_words(flag_range.address(), 0, true);
            let acquire_at = recorded.push_words.windows(acquire.len()).position(|words| words == acquire).unwrap();
            assert!(acquire_at > 0, "C7 descriptor upload precedes the worker acquire");
            assert_eq!(&recorded.push_words[acquire_at..acquire_at + 6],
                modelos_core::gpu::launch::acquire_words(flag_range.address(), 0, true));
            let key = modelos_core::model::graph::TemplateKey {
                shape: crate::flash::arch::EXECUTION_CLASS,
                mask: u32::MAX, dimensions: [0; 20],
            };
            let installed = unsafe { preparation.template.install(&recorded, key) }.unwrap();
            drop(lease);
            for value in [0, 1, 0] {
                let workers = unsafe { native.program_workers(0, [Ok(CoherentFlag::after_prepare(flag_range, value))], 0) }.unwrap();
                let lease = preparation.slots.reserve().unwrap();
                let (storage, _) = unsafe { lease.recording_storage(DriverWindows { shared: 0x5000000000, local: 0x5800000000 },
                    LocalStorage { address: 0, bytes: 0, bytes_per_thread: 0, tpc_slots: 0 }) };
                let push = storage.push_words.as_ptr();
                let bound = unsafe { modelos_core::model::program::bind(installed, lease, storage, (&[patch], &|port| [][port]), workers) }.unwrap();
                assert_eq!(unsafe { core::slice::from_raw_parts(push.add(acquire_at), 6) },
                    modelos_core::gpu::launch::acquire_words(flag_range.address(), value, true));
                drop(bound);
            }
            let workers = unsafe { native.program_workers(0, [Ok(CoherentFlag::after_prepare(flag_range, 0))], 0) }.unwrap();
            let lease = preparation.slots.reserve().unwrap();
            let (storage, _) = unsafe { lease.recording_storage(DriverWindows { shared: 0x5000000000, local: 0x5800000000 },
                LocalStorage { address: 0, bytes: 0, bytes_per_thread: 0, tpc_slots: 0 }) };
            let bound = unsafe { modelos_core::model::program::bind(installed, lease, storage, (&[patch], &|port| [][port]), workers) }.unwrap();
            let mut flags = core::array::from_fn::<_, 4, _>(|_| core::sync::atomic::AtomicU32::new(1));
            native.flags.set(flags.each_mut().map(|flag| flag as *mut _));
            composition.prelude_copies(|_| Ok(0)).unwrap();
            let mut step = Step::open(95, &[]);
            slot.prompt_program(&mut step, &mut || panic!("an empty prelude does not borrow COPY")).unwrap();
            let nodes = completed_nodes(&mut step);
            assert_eq!(nodes.len(), 1);
            assert!(matches!(nodes[0].op, Op::Gpu));
            drop(bound);
            assert!(slots.reserve().is_some(), "drain returns the same slot to the owner");
            for (turn, count) in [0, 1, MAX_COPIES, 0, 1].into_iter().enumerate() {
                let flag = composition.prelude_copies(|out| { out[..count].copy_from_slice(&copies[..count]); Ok(count) }).unwrap();
                let list = unsafe { core::slice::from_raw_parts(prelude.list.get().cast::<CopyOperands>(), count) };
                assert_eq!((prelude.declared.list().1 as usize, list), (count, &copies[..count]));
                assert_eq!(prelude.done.load(core::sync::atomic::Ordering::Acquire), 0);
                let mut descriptors = [];
                let mut push = [0; 6];
                let windows = DriverWindows { shared: 0x5000000000, local: 0x5800000000 };
                let local = LocalStorage { address: 0, bytes: 0, bytes_per_thread: 0, tpc_slots: 0 };
                {
                    let workers = core::slice::from_ref(&flag);
                    let mut relocation_slots = [core::mem::MaybeUninit::uninit(); 32];
                    let mut sequence = Sequence::new(
                        &mut descriptors, 0, &mut push,
                        &windows, &local, 0, 1, false,
                        &mut relocation_slots, workers, None, None,
                    );
                    sequence.wait_external(0).unwrap();
                }
                assert_eq!(push, modelos_core::gpu::launch::acquire_words(
                    flag.range().address(), u32::from(count != 0), true));
                if count != 0 {
                    let mut step = Step::open(91, &[]);
                    let (layers, flag) = slot.prompt_program(&mut step, &mut || unsafe { pool.take(false) }).unwrap();
                    slot.prompt_body(0, &mut step, layers, flag, &mut || unsafe { pool.take(false) }).unwrap();
                    let (mut gpu, mut cpu) = (Queue(Vec::new()), Queue(Vec::new()));
                    step.seal();
                    let copy = unsafe { &mut *composition.host_pointer(HostBuffer::MtpBatch).cast::<PromptBody<'_>>() }.copy.get_mut().as_mut().unwrap();
                    assert_eq!(step.post_ready(&mut [&mut gpu, &mut cpu, copy]), Ok(3));
                    assert!(copy.poll().unwrap().is_none());
                    let signal = unsafe { composition.host_pointer(HostBuffer::CopyCommands)
                        .add(composition.host(HostBuffer::CopyCommands).bytes() as usize - 4) };
                    unsafe { core::ptr::write_volatile(signal.cast::<u32>(), 1); }
                    let mut done = copy.poll().unwrap().unwrap();
                    if turn == 4 { done.result = Err(Error::Engine); }
                    assert_eq!(prelude.done.load(core::sync::atomic::Ordering::Acquire), 0);
                    step.complete(done).unwrap();
                    assert!(!step.is_drained(), "the accepted GPU and CPU still own their operands");
                    for device in [&mut gpu, &mut cpu] {
                        while let Some(done) = device.poll().unwrap() { step.complete(done).unwrap(); }
                    }
                    assert!(step.is_drained());
                    assert_eq!(step.status(), if turn == 4 { Status::Failed(Error::Engine) } else { Status::Complete });
                    assert_eq!(prelude.done.load(core::sync::atomic::Ordering::Acquire), 1);
                    let body = unsafe { &*composition.host_pointer(HostBuffer::MtpBatch).cast::<PromptBody<'_>>() };
                    assert!(!unsafe { body.copy(&prelude.declared).unwrap() });
                    assert_eq!(slot.release_copy(), Err(Error::State));
                    assert!(!unsafe { body.copy(&prelude.declared).unwrap() });
                    unsafe { core::ptr::write_volatile(signal.cast::<u32>(), 1); }
                    assert!(unsafe { body.copy(&prelude.declared).unwrap() });
                    slot.release_copy().unwrap();
                }
            }
            drop(slot);
            let mut next = FlashSlot::device_less(&model, &composition, native, &filler);
            next.borrow_copy(&mut || unsafe { pool.take(false) }).unwrap();
            next.release_copy().unwrap();
            let lease = unsafe { pool.take(false) }.unwrap();
            assert_eq!(lease.id(), 7);
            unsafe { lease.release() }.ok().unwrap();
            drop(next);
            unsafe { drop(std::boxed::Box::from_raw(native_owner)) };
        }
        owner.retire(workspace);
        owner.retire(host);
        unsafe { dealloc(cpu, allocation); }
    }).unwrap().join().unwrap();
}
