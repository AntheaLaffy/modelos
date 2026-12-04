// SPDX-License-Identifier: MIT
//! Actual charged frame and mappings -> E-9 sub-batch row tables/ports. No tensor
//! arithmetic, GPU submission or claim of a complete registered E-9 Image.
extern crate std;
use super::*;
use core::cell::RefCell;
use modelos_core::{
    memory::{Kind, Range, Tier},
    model::graph::{self, Resolved},
    Handle,
};
use std::{
    alloc::{alloc_zeroed, dealloc, Layout},
    vec,
    vec::Vec,
};
#[path = "../../../../tests/support/gpu_program.rs"]
mod support;
use crate::flash;
use support::Owner;
#[path = "../../../../tests/support/flash_registry.rs"]
mod registry;

#[derive(Default)]
struct Walk(RefCell<Vec<(u32, Vec<Resolved>)>>);
impl Walk {
    fn emit(&self, op: &str, _: u32, rows: u32, operands: &[Resolved]) -> Result<()> {
        if op == "mtp_hc" {
            self.0.borrow_mut().push((rows, operands.to_vec()));
        }
        Ok(())
    }
}
#[test]
fn charged_e9_rows_skip_exact_cells_and_keep_a_three_row_tail() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = crate::flash::runtime::tests::physical_parts().unwrap();
            let model = Model::parse(&data).unwrap();
            let (_weight_owner, weight_maps) = crate::flash::runtime::tests::mapped_weights(&model);
            let weight_refs: std::vec::Vec<_> = weight_maps.iter().collect();
            unsafe { model.prompt().weights().bind(&weight_refs) }.unwrap();
            let graph = Graph::parse(model.architecture(0).unwrap()).unwrap();
            let layout = CompositionLayout::new(&model, &graph, 170, 512).unwrap();
            let allocation =
                Layout::from_size_align(layout.frame.size().next_multiple_of(4096), 2 << 20)
                    .unwrap();
            let cpu = unsafe { alloc_zeroed(allocation) };
            assert!(!cpu.is_null());
            let mut owner = support::Owner::new();
            let physical = Range {
                address: cpu as u64,
                bytes: allocation.size() as u64,
            };
            owner.memory.add_range(Tier::Ram, physical).unwrap();
            let object = owner
                .memory
                .import(Kind::Program, Tier::Ram, physical)
                .unwrap();
            let host = owner.map_object(object, 0xa400000000);
            let arena = owner.map(0xa800000000, layout.arena_bytes);
            let weights = model.prompt().weights();
            let start = weights.draft_tensor(mtp::tensor::EMBEDDING).unwrap().native;
            let end = weights.draft_tensor(mtp::tensor::HIDDEN_NORM).unwrap().data
                + u64::from(model.prompt().weights().geometry().n) * u64::from(model.prompt().weights().geometry().hc) * 4;
            let tensor_mapping = owner.map(start, end - start);
            let mappings = [&host, &arena, &tensor_mapping];
            {
                let frame = unsafe {
                    CompositionFrame::initialize(
                        layout,
                        &model,
                        core::slice::from_raw_parts_mut(cpu, layout.frame.size()),
                    )
                }
                .unwrap();
                let c = unsafe {
                    frame.finish(
                        graph,
                        MappedRange::new(&host, 0, layout.frame.size() as u64),
                        MappedRange::new(&arena, 0, layout.arena_bytes),
                    )
                };
                let sequence: Vec<_> = (0..300).collect();
                let original = Work {
                    handle: Handle { slot: 0 },
                    request: 7,
                    position: 17,
                    token: 17,
                    count: 260,
                };
                unsafe { c.inputs.stage(&sequence[original.position as usize..(original.position + original.count) as usize], layout.capacity, original.position..original.position + original.count) };
                let g = model.prompt().weights().geometry();
                let mut offset = 0;
                for heads in [g.heads, g.kv_heads, g.idx_heads] {
                    let positions = unsafe { core::slice::from_raw_parts(
                        cpu.add((c.inputs.live(crate::flash::vocabulary::PROMPT_POSITIONS).unwrap().unwrap().address() - host.virtual_address()) as usize).cast::<i32>().add(offset),
                        original.count as usize * heads as usize,
                    ) };
                    for (row, positions) in positions.chunks_exact(heads as usize).enumerate() {
                        assert!(positions.iter().all(|&position| position == 17 + row as i32));
                    }
                    offset += layout.capacity as usize * heads as usize;
                }
                let options = model.prompt().weights().draft_options().unwrap();
                let mut draft =
                    unsafe { c.draft_round(&model, original, 18) }
                        .unwrap()
                        .unwrap();
                assert_eq!(draft.capacity, 128);
                let facts = arch::draft_facts(&model, draft.capacity, layout.units).unwrap();
                let worker = unsafe { c.host_pointer(HostBuffer::MtpBatch) };
                let worker_bytes = core::mem::size_of::<crate::flash::runtime::PromptBody<'_>>();
                unsafe { core::ptr::write_bytes(worker, 0x73, worker_bytes) };
                let graph = arch::draft_graph(&model, options, true, &facts).unwrap();
                let mut retained = Vec::new();
                for (first, rows, setup) in [(1, 128, true), (129, 128, false), (257, 3, false)] {
                    let batch = draft.batches.next().unwrap();
                    assert_eq!(
                        batch,
                        mtp::Batch {
                            first,
                            rows,
                            position: 17 + first
                        }
                    );
                    // The real Image tensor records resolve against retained
                    // mappings; the fixture executes no tensor arithmetic.
                    // Rebinding row data needs no tensor discovery on replay.
                    let copies = unsafe { draft.prepare(batch, &sequence[batch.position as usize + 1..=(batch.position + batch.rows) as usize]) };
                    let prepared = draft.record(batch, &model, &mappings);
                    assert_eq!(prepared.rows, rows);
                    let slot = layout.host(HostBuffer::MtpBatch);
                    let binding = ((first - 1) / draft.capacity) as usize;
                    let bounds_at = slot.offset as usize + worker_bytes + binding * 16;
                    assert_eq!(prepared.live(0, vocabulary::MTP_BOUNDS).unwrap(),
                        (host.virtual_address() + bounds_at as u64, 16));
                    let bounds = unsafe {
                        core::slice::from_raw_parts(
                            cpu.add(bounds_at)
                                .cast::<i32>(),
                            4,
                        )
                    };
                    assert_eq!(bounds, [0, rows as i32, 0, (rows * 4) as i32]);
                    let (tokens, bytes) = prepared.live(0, vocabulary::MTP_NEXT_TOKENS).unwrap();
                    assert_eq!(
                        tokens,
                        c.host(HostBuffer::MtpRows).address() + u64::from(first - 1) * u64::from(g.kv_heads + 5) * 4
                    );
                    assert_eq!(bytes, u64::from(rows) * 4);
                    let heads = model.prompt().weights().geometry().kv_heads as usize;
                    let record_offset = (first - 1) as usize * (heads + 5) * 4;
                    let records = unsafe { core::slice::from_raw_parts(
                        c.host_pointer(HostBuffer::MtpRows).add(record_offset).cast::<i32>(), rows as usize * (heads + 5),
                    ) };
                    let record_base = c.host(HostBuffer::MtpRows).address() + record_offset as u64;
                    assert_eq!(prepared.live(0, vocabulary::NATIVE_WINDOW_STEPS).unwrap(),
                        (record_base + u64::from(rows) * 4, u64::from(rows) * 16));
                    assert_eq!(prepared.live(0, vocabulary::NATIVE_WINDOW_POSITIONS).unwrap(),
                        (record_base + u64::from(rows) * 20, u64::from(rows) * heads as u64 * 4));
                    for row in 0..rows as usize {
                        assert_eq!(records[row], (18 + first) as i32 + row as i32);
                        assert_eq!(records[rows as usize + row * 4], batch.position as i32 + row as i32);
                        assert!(records[rows as usize * 5 + row * heads..][..heads]
                            .iter().all(|&position| position == batch.position as i32 + row as i32));
                    }
                    let (raw, bytes) = prepared.live(0, vocabulary::MTP_RESIDUAL).unwrap();
                    let residual = c.arena.head(c.graph.buffer_bytes(arch::buffer::RESIDUAL, 260).unwrap());
                    assert_eq!(raw, residual.address() + u64::from(first) * 40960);
                    assert_eq!(bytes, u64::from(rows) * 40960);
                    assert_eq!(
                        prepared.live(0, vocabulary::MTP_MMQ_FIXUP).unwrap().0,
                        c.device(DeviceBuffer::Fixup).address()
                    );
                    assert_eq!(prepared.arena.address(), c.device(DeviceBuffer::StreamRing).address());
                    let mut offsets = [0; MAX_BUFFERS];
                    graph.layout(draft.capacity, &mut offsets).unwrap();
                    for (i, buffer) in [arch::draft_buffer::TOKENS, arch::draft_buffer::HIDDEN].into_iter().enumerate() {
                        assert_eq!(copies[i].destination, prepared.arena.address() + offsets[buffer as usize]);
                        assert_eq!((copies[i].source, u64::from(copies[i].bytes)),
                            prepared.live(0, [vocabulary::MTP_NEXT_TOKENS, vocabulary::MTP_RESIDUAL][i]).unwrap());
                    }
                    assert_eq!(copies.map(|copy| copy.bytes), [rows * 4, rows * 40960]);
                    assert!(unsafe { core::slice::from_raw_parts(worker, worker_bytes) }.iter().all(|&byte| byte == 0x73));
                    graph.layout(rows, &mut offsets).unwrap();
                    let probe = Walk::default();
                    assert_eq!(
                        graph::compose(
                            &graph,
                            &prepared,
                            0..1,
                            if setup { u32::MAX } else { 1 << arch::segment::MTP },
                            rows,
                            (prepared.arena.address(), &offsets),
                            core::convert::identity,
                            |op, layer, rows, operands| probe.emit(op, layer, rows, operands),
                        )
                        .unwrap(),
                        if setup { 13 } else { 12 }
                    );
                    assert_eq!(probe.0.borrow()[0].0, rows);
                    // Replay refreshes the retained records and COPY inputs
                    // without reconstructing the batch's operand views.
                    let expected = records.to_vec();
                    unsafe {
                        core::ptr::write_bytes(c.host_pointer(HostBuffer::MtpRows).add(record_offset), 0x7f, expected.len() * 4);
                        core::ptr::write_bytes(cpu.add(bounds_at), 0x7f, 16);
                    }
                    assert_eq!(unsafe { draft.prepare(batch, &sequence[batch.position as usize + 1..=(batch.position + batch.rows) as usize]) }, copies);
                    assert_eq!(unsafe { core::slice::from_raw_parts(
                        c.host_pointer(HostBuffer::MtpRows).add(record_offset).cast::<i32>(), expected.len(),
                    ) }, expected);
                    assert_eq!(unsafe { core::slice::from_raw_parts(cpu.add(bounds_at).cast::<i32>(), 4) },
                        [0, rows as i32, 0, (rows * 4) as i32]);
                    retained.push((prepared, copies));
                }
                assert!(draft.batches.next().is_none());
                for ((batch, _), (first, rows)) in retained.iter().zip([(1, 128), (129, 128), (257, 3)]) {
                    assert_eq!(batch.rows, rows);
                    let (steps, _) = batch.live(0, vocabulary::NATIVE_WINDOW_STEPS).unwrap();
                    assert_eq!(unsafe { cpu.add((steps - host.virtual_address()) as usize).cast::<i32>().read() }, (17 + first) as i32);
                    let (address, bytes) = batch.live(0, vocabulary::MTP_BOUNDS).unwrap();
                    assert_eq!(bytes, 16);
                    let bounds = unsafe { core::slice::from_raw_parts(
                        cpu.add((address - host.virtual_address()) as usize).cast::<i32>(), 4,
                    ) };
                    assert_eq!(bounds, [0, rows as i32, 0, rows as i32 * 4]);
                }
                // Shift the source interval: records stay put; residuals move.
                let shifted_work = Work { count: original.count + 1, ..original };
                unsafe { c.inputs.stage(&sequence[shifted_work.position as usize..(shifted_work.position + shifted_work.count) as usize], layout.capacity, shifted_work.position..shifted_work.position + shifted_work.count) };
                let shifted = unsafe { c.draft_round(&model, shifted_work, 19) }.unwrap().unwrap();
                assert_eq!((shifted.capacity, shifted.rows), (draft.capacity, draft.rows));
                assert_eq!(facts, arch::draft_facts(&model, shifted.capacity, layout.units).unwrap());
                let front = arch::draft_graph(&model, options, false, &facts).unwrap();
                for ((before, before_copies), batch) in retained.iter().zip(shifted.batches.clone()) {
                    let after_copies = unsafe { shifted.prepare(batch, &sequence[batch.position as usize + 1..=(batch.position + batch.rows) as usize]) };
                    let after = shifted.record(batch, &model, &mappings);
                    assert_eq!(before.rows, after.rows);
                    if after.rows == 3 || batch.first == 2 {
                        bound_e9_matches_fresh(&mut owner, &model, &mappings, &front,
                            (before, before_copies), (&after, &after_copies));
                    }
                    for (i, stride) in [0, 40960].into_iter().enumerate() {
                        assert_eq!(before_copies[i].source + stride, after_copies[i].source);
                        assert_eq!((before_copies[i].destination, before_copies[i].bytes),
                            (after_copies[i].destination, after_copies[i].bytes));
                    }
                }
                drop(retained);
                drop(draft);
                for rows in [1, 7, 63, 64, 65, 127, 128] {
                    unsafe { c.inputs.stage(&sequence[original.position as usize..(original.position + rows) as usize], layout.capacity, original.position..original.position + rows) };
                    let mut tail = unsafe {
                        c.draft_round(
                            &model,
                            Work {
                                count: rows,
                                ..original
                            },
                            0,
                        )
                    }
                    .unwrap()
                    .unwrap();
                    assert_eq!(tail.capacity, rows.max(64));
                    let facts = arch::draft_facts(&model, tail.capacity, layout.units).unwrap();
                    let mut offsets = [0; MAX_BUFFERS];
                    arch::draft_graph(&model, options, true, &facts).unwrap().layout(tail.capacity, &mut offsets).unwrap();
                    assert_eq!(tail.destinations, [arch::draft_buffer::TOKENS, arch::draft_buffer::HIDDEN].map(|id| tail.arena.address() + offsets[id as usize]));
                    let batch = tail.batches.next().unwrap();
                    assert_eq!((batch.first, batch.rows, batch.position), (0, rows, 17));
                    assert!(tail.batches.next().is_none());
                }
                assert!(
                    unsafe { c.draft_round(&model, original, 277) }
                        .unwrap()
                        .is_none()
                );
            }
            owner.retire(tensor_mapping);
            owner.retire(arena);
            owner.retire(host);
            unsafe { dealloc(cpu, allocation) };
        })
        .unwrap()
        .join()
        .unwrap();
}

// Compare the production E-9 recorder and common binder over original ELF
// entries. GPU execution alone is emulated; no replacement tensor arithmetic.
fn bound_e9_matches_fresh(
    owner: &mut support::Owner,
    model: &Model<'_>,
    mappings: &[&Mapping],
    graph: &Graph<'_>,
    before: (&DraftBatch<'_, '_>, &[modelos_core::gpu::program::CopyOperands; 2]),
    after: (&DraftBatch<'_, '_>, &[modelos_core::gpu::program::CopyOperands; 2]),
) {
    use modelos_core::{
        gpu::{entry::DriverWindows, launch::LocalStorage, program::{Storage, RelocationSlot, TemplateStorage}},
        model::{program::{bind, BindingSlots, SlotStorage}},
    };
    let (before, before_copies) = before;
    let (after, after_copies) = after;
    let registry::Modules { modules, code, indices, mut templates, max_local } = registry::modules(model, owner);
    let frame = owner.map(0xc800000000, (4 << 20) + (1 << 20) + 4096);
    let local = owner.map(0xca00000000, LocalStorage::requirements(max_local, 512).unwrap().1);
    let weights = model.prompt().weights();
    let weight = weights.global(0).unwrap();
    let block = (0..weights.blocks()).map(|i| weights.block(i).unwrap()).find(|b| b.kind == weight.kind).unwrap();
    let embedding = owner.map(weight.native, u64::from(weight.ne0 / block.elements) * u64::from(block.bytes) * u64::from(weight.ne1));
    {
        let mut operands = mappings.to_vec();
        operands.push(&embedding);
        let mappings = operands.as_slice();
        let windows = DriverWindows { shared: 0x5000000000, local: 0x5800000000 };
        let entries = registry::register(model, &indices, &modules, &code,
            &mut templates, frame.virtual_address(), &windows);
        let registry = flash::program::Registry { entries: &entries };
        let areas = SlotStorage {
            rows: MappedRange::new(&frame, 5 << 20, 4),
            descriptors: MappedRange::new(&frame, 0, 4 << 20), descriptor_source: None,
            push: MappedRange::new(&frame, 4 << 20, 1 << 20),
            readback: MappedRange::new(&frame, (5 << 20) + 256, 4),
            signal: MappedRange::new(&frame, (5 << 20) + 512, 4), extra: None,
        };
        let slots = BindingSlots::new(support::preparation(areas), None);
        let signal = core::cell::UnsafeCell::new(0);
        let local = LocalStorage { address: local.virtual_address(), bytes: local.bytes(), bytes_per_thread: max_local, tpc_slots: 512 };
        let mut descriptors = vec![0; 4 << 20];
        let mut push = vec![0; (1 << 20) / 4];
        let mut template_descriptors = vec![0; 4 << 20];
        let mut template_push = vec![0; (1 << 20) / 4];
        let mut template_sites = vec![core::mem::MaybeUninit::uninit(); 4096];
        fn storage<'a>(areas: SlotStorage<'a>, descriptors: &'a mut [u8], push: &'a mut [u32],
            signal: &'a core::cell::UnsafeCell<u32>, windows: DriverWindows, local: LocalStorage) -> Storage<'a> {
            Storage { descriptors: areas.descriptors, descriptor_source: None, descriptor_bytes: descriptors,
                push: areas.push, push_words: push, signal: areas.signal, signal_cpu: signal,
                value: 1, windows, local, timing: None, initialize_context: false }
        }
        // The unchanged E-9 front contains both mutable COPY inputs. Its
        // cache suffix uses the same exact active width in production.
        let mut offsets = [0; MAX_BUFFERS]; graph.layout(before.rows, &mut offsets).unwrap();
        let part = |batch| (0..1, u32::MAX, modelos_core::model::graph::Fragment {
            graph: Some(*graph), places: vocabulary::PlanPlaces::new(batch), context: vocabulary::BankGroups::new(&[], before.rows),
            rows: before.rows, arena: (before.arena.address(), &offsets),
        });
        let mut commands = storage(areas, &mut descriptors, &mut push, &signal, windows, local);
        let mut source_sites = vec![core::mem::MaybeUninit::uninit(); 4096];
        let mut sequence = commands.record(RelocationSlot::initialize(&mut source_sites), &[]);
        let ports = crate::flash::vocabulary::tests::record_graph(&model, &[part(before)], &[], None, registry,
            &mut sequence, mappings, None).unwrap();
        let recorded = sequence.finish_template().unwrap();
        let recording = recorded.recording;
        assert_eq!(ports.len(), 2);
        let slot = slots.reserve().unwrap();
        let installed = modelos_core::gpu::program::ProgramTemplate::retain(&recorded, TemplateStorage {
                descriptors: &mut template_descriptors, push_words: &mut template_push,
                relocations: RelocationSlot::initialize(&mut template_sites),
            });
        let first = unsafe { bind(&installed, slot, commands, (before_copies, &|port| [][port]), &[]) }.unwrap();
        drop(first);
        for (batch, copies) in [(after, after_copies), (before, before_copies), (after, after_copies)] {
            let mut direct_descriptors = vec![0; 4 << 20];
            let mut direct_push = vec![0; (1 << 20) / 4];
            let direct = support::record(
                &mut Some(storage(areas, &mut direct_descriptors, &mut direct_push, &signal, windows, local)), &[],
                |sequence| crate::flash::vocabulary::tests::record_graph(&model, &[part(batch)], &[], None, registry,
                    sequence, mappings, None)).unwrap();
            assert_eq!(direct.0, recording);
            let bound = unsafe { bind(&installed, slots.reserve().unwrap(),
                storage(areas, &mut descriptors, &mut push, &signal, windows, local), (copies, &|port| [][port]), &[]) }.unwrap();
            unsafe { bound.submission(mappings) };
            drop(bound);
            assert_eq!(&descriptors[..recording.bytes], &direct.1.descriptor_bytes[..recording.bytes]);
            assert_eq!(&push[..recording.words], &direct.1.push_words[..recording.words]);
        }
    }
    owner.retire(embedding);
    owner.retire(local);
    owner.retire(frame);
    for mapping in code { owner.retire(mapping); }
}
