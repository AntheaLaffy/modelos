// SPDX-License-Identifier: MIT
use super::*;
use crate::flash;
use support::Owner;
extern crate std;
use std::{alloc::{alloc, dealloc}, vec, vec::Vec};
use modelos_core::{memory::{Kind, Range, Tier, state::transfer::MappedRange},
    gpu::{entry::DriverWindows, launch::LocalStorage}, model::graph::Graph};
#[path = "../../../../tests/support/gpu_program.rs"]
mod support;
#[path = "../../../../tests/support/flash_registry.rs"]
mod registry;
#[path = "../../../../tests/support/flash_catalogue.rs"]
mod catalogue;
fn full(mapping: &Mapping) -> MappedRange<'_> { MappedRange::new(mapping, 0, mapping.bytes()) }

#[test]
fn captured_windows_share_native_inputs_outputs_reset_and_command_slot() {
    std::thread::Builder::new().stack_size(32 << 20).spawn(|| {
        let mut data = super::super::tests::physical_parts_from(
            "/local-nvme/model-disks/item9-flash-agent-8k-20261123/flash-parts.raw").unwrap();
        // Install the current production catalogue in this in-memory fixture;
        // captured QMDs, state, ports and raw inputs remain the archived ones.
        let origin = u64::from_le_bytes(data[data.len()-24..data.len()-16].try_into().unwrap()) as usize;
        let directory_bytes = u64::from_le_bytes(data[data.len()-16..data.len()-8].try_into().unwrap()) as usize;
        let mut directory = data[origin..origin+directory_bytes].to_vec();
        let prompt_record = u32::from_le_bytes(directory[92..96].try_into().unwrap()) as usize;
        let catalogue = catalogue::load();
        directory[prompt_record..prompt_record+8].copy_from_slice(&(origin as u64).to_le_bytes());
        directory[prompt_record+8..prompt_record+16].copy_from_slice(&(catalogue.len() as u64).to_le_bytes());
        data.truncate(origin); data.extend_from_slice(catalogue);
        let origin = data.len().next_multiple_of(8); data.resize(origin, 0);
        directory[16..24].copy_from_slice(&(origin as u64).to_le_bytes());
        data.extend_from_slice(&directory);
        let total = (data.len()+32).next_multiple_of(512); data.resize(total-32, 0);
        data.extend_from_slice(b"MOSFLEND"); data.extend_from_slice(&(origin as u64).to_le_bytes());
        data.extend_from_slice(&(directory_bytes as u64).to_le_bytes());
        data.extend_from_slice(&1u32.to_le_bytes()); data.extend_from_slice(&0u32.to_le_bytes());
        let graphs = u32::from_le_bytes(data[origin+80..origin+84].try_into().unwrap()) as usize;
        let parsed = Model::parse(&data).unwrap();
        assert!(!parsed.image().graphs.captured());
        drop(parsed);
        data[origin+graphs+12..origin+graphs+16].copy_from_slice(&1u32.to_le_bytes());
        let model = Model::parse(&data).unwrap();
        assert!(model.image().graphs.captured());
        let window_template = |rows| (0..model.image().graphs.count()).find(|&index| {
            let t = model.image().graphs.get(index).unwrap();
            t.kind() == modelos_core::image::TEMPLATE_WINDOW && t.rows() == rows
        }).unwrap();
        let index = window_template(1);
        let graph = Graph::parse(model.architecture(0).unwrap()).unwrap();
        let composition = CompositionLayout::new(&model, &graph, 170, 2048).unwrap();
        let layout = NativeExecutionLayout::new(&model, composition).unwrap();
        assert!(layout.reset.bytes > 2 << 20);
        let allocation = core::alloc::Layout::from_size_align(
            layout.frame.size().next_multiple_of(4096), layout.frame.align()).unwrap();
        let cpu = unsafe { alloc(allocation) }; assert!(!cpu.is_null());
        let mut owner = Owner::new();
        let physical = Range { address: cpu as u64, bytes: allocation.size() as u64 };
        owner.memory.add_range(Tier::Ram, physical).unwrap();
        let object = owner.memory.import(Kind::Program, Tier::Ram, physical).unwrap();
        let host = owner.map_object(object, 0xb300000000);
        let workspace = owner.map(0xb400000000, layout.workspace.size() as u64);
        let mut arguments = unsafe { NativeExecutionArguments::initialize(layout, &model,
            core::slice::from_raw_parts_mut(cpu, layout.frame.size())) }.unwrap();
        unsafe { arguments.bind_mapping(full(&host)) }.unwrap();
        let (_, frame) = arguments.finish(graph, full(&workspace)).unwrap();
        // Repeated reset plans read pristine Image declarations even after
        // running state changes; no first-round table backup is involved.
        let mut resets = vec![CopyOperands { source: 0, destination: 0, bytes: 0 }; 8192];
        let count = frame.reset_copies(&model, 0, 0, &mut resets).unwrap();
        let mut chunk = [CopyOperands { source: 0, destination: 0, bytes: 0 }; 7];
        let mut cursor = 0;
        while cursor < count {
            let n = frame.reset_copies(&model, 0, cursor, &mut chunk).unwrap();
            assert_eq!(&resets[cursor..cursor+n], &chunk[..n]);
            cursor += n;
        }
        assert_eq!(frame.reset_copies(&model, 0, count, &mut chunk).unwrap(), 0);
        let mut aliases = Vec::new();
        for tensors in [&model.image().tensors, model.image().controls()] {
            for i in 0..tensors.maps() {
                let alias = tensors.alias(i).unwrap();
                let bank = tensors.bank(alias.bank).unwrap();
                aliases.push(owner.map(alias.va, bank.bytes));
            }
        }
        let context = model.image().graphs.context().unwrap();
        let windows = DriverWindows { local: context.local_window, shared: context.shared_window };
        let greedy = (0..model.prompt().kernels()).find(|&i| model.prompt().kernel(i).unwrap()
            .is_some_and(|k| k.name.contains("VerifyTreeGreedyIli"))).unwrap();
        let modules = registry::modules_with(&model, &mut owner, &[greedy,
            model.prompt().kernel_role(crate::flash::native_commit::COPY_KEY).unwrap().unwrap()]);
        let mut templates = modules.templates;
        let (entries, functions) = registry::register(&model, &modules.indices, &modules.modules,
            &modules.code, &mut templates, 0x550000000, &windows);
        let registry = Registry { entries: &entries, functions: &functions };
        for i in 0..model.image().program_aliases() {
            let alias = model.image().alias(i).unwrap();
            aliases.push(owner.map(alias.va, model.image().bank(alias.bank).unwrap().bytes));
        }
        let mut mappings = vec![&host, &workspace];
        mappings.extend(aliases.iter());
        mappings.extend(modules.code.iter());
        let preparation = frame.preparation();
        let original = model.image().graphs.get(index).unwrap().qmd(0).unwrap().words;
        for rows in [1usize, 2, 4, 6] {
            let tokens: Vec<_> = (0..rows).map(|i| 17+i as u32).collect();
            let positions: Vec<_> = (0..rows).map(|i| 30+i as u32).collect();
            let window = unsafe { frame.window_rows(&model, &tokens, &positions, rows == 1) }.unwrap();
            unsafe { window.prepare_acceptance((rows > 1).then_some(false), [None; MAX_WINDOW]) };
            let index = window_template(rows as u32);
            let shape = super::super::prompt::ProgramShape {
                captured: Some(index), bank: 0, rows: rows as u32,
                self_commit: rows == 1, draft: (0, 0), groups: [None; MAX_REQUESTS],
            };
            let passes = [modelos_core::model::graph::PassShape { id: 0, rows: rows as u32, segments: 1 }];
            let shapes = [modelos_core::model::graph::ShapeClass { id: crate::flash::arch::EXECUTION_CLASS, passes: &passes }];
            let graph = graph.with_shape_classes(&shapes);
            let template = model.image().graphs.get(index).unwrap();
            let workers = unsafe { frame.program_workers((0..template.waits()).map(|i| {
                let wait = template.wait(i).unwrap();
                Ok(gpu::program::CoherentFlag::after_prepare(
                    modelos_core::image::retained_range(&mappings, wait.flag, 4).unwrap(), wait.value))
            })) }.unwrap();
            let mut expected = None;
            for replay in [false, true] {
                let slot = preparation.slots().reserve().unwrap();
                let (mut storage, relocations) = unsafe { preparation.slot_recording_storage(&slot, windows,
                    LocalStorage { address: 0x900000000, bytes: 1 << 30,
                        bytes_per_thread: modules.max_local, tpc_slots: 512 }) }.unwrap();
                let (installed, storage) = if replay {
                    (unsafe { preparation.cached((0, shape)) }.unwrap(), storage)
                } else {
                    let mut sequence = storage.record(Some(relocations), workers).unwrap();
                    model.compile_graph(&[], &[], None, registry, &mut sequence,
                        &mappings, None, Some((index, &window))).unwrap();
                    let compiled = sequence.finish_template().unwrap();
                    assert!(!compiled.relocations.is_empty());
                    assert!(compiled.recording.kernels > 1000);
                    assert_eq!(compiled.recording.copies, if rows == 1 { 6 } else { 7 });
                    let installed = unsafe { preparation.retain_and_install(&graph,
                        crate::flash::arch::EXECUTION_CLASS, 1, &compiled,
                        &[], (0, shape)) }.unwrap();
                    (installed, storage)
                };
                let push = (storage.push_words.as_ptr(), storage.push_words.len());
                let bound = unsafe { modelos_core::model::program::bind(installed, slot, storage, (&[], &[]), workers) }.unwrap();
                let _submission = unsafe { bound.submission(&mappings) }.unwrap();
                let words = unsafe { core::slice::from_raw_parts(push.0, push.1) }.to_vec();
                if let Some(expected) = &expected { assert_eq!(&words, expected); }
                else { expected = Some(words); }
                drop(bound);
            }
        }
        assert_eq!(model.image().graphs.get(index).unwrap().qmd(0).unwrap().words, original);
        drop(frame);
        drop(mappings);
        for mapping in aliases { owner.retire(mapping); }
        for mapping in modules.code { owner.retire(mapping); }
        owner.retire(workspace); owner.retire(host);
        unsafe { dealloc(cpu, allocation) };
    }).unwrap().join().unwrap();
}
