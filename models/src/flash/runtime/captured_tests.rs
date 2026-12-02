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
#[path = "../../../../tests/support/preparation.rs"]
mod preparation_support;
#[path = "../../../../tests/support/flash_registry.rs"]
mod registry;
#[path = "../../../../tests/support/flash_catalogue.rs"]
mod catalogue;
fn full(mapping: &Mapping) -> MappedRange<'_> { MappedRange::new(mapping, 0, mapping.bytes()) }

#[test]
fn captured_windows_share_native_inputs_outputs_reset_and_command_slot() {
    std::thread::Builder::new().stack_size(32 << 20).spawn(|| {
        let mut data = super::super::tests::physical_parts_from(
            "/workspaces/modelos/cache/flash-wire6-captured/flash-parts.raw").unwrap();
        let origin = catalogue::attach(&mut data);
        let graphs = u32::from_le_bytes(data[origin+80..origin+84].try_into().unwrap()) as usize;
        // Regenerate only the new declaration from the retained capture recipe;
        // archived QMDs, controls and raw receipts remain untouched.
        let declarations = std::process::Command::new("python3")
            .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap())
            .arg("-c").arg(r#"
import json,struct,sys,tempfile
from pathlib import Path
from kernels.capture.image.program_templates import prepare
recipe=json.loads(Path('kernels/capture/image/rebuild.json').read_text())['graphs']['/local-nvme/model-disks/flash-parts.json']
with tempfile.TemporaryDirectory() as d:
 source=prepare(recipe['offload_graphs'],Path(d)/'graphs.h',programs=recipe['offload_programs'],state=recipe['offload_data']['prefill_state'])['source']
 for t in source['templates']:
  sys.stdout.buffer.write(struct.pack('<3I',t['kind'],t['rows'],t['patch_before']))
"#).output().unwrap();
        assert!(declarations.status.success(), "{}", std::string::String::from_utf8_lossy(&declarations.stderr));
        let table = u32::from_le_bytes(data[origin+graphs+4..origin+graphs+8].try_into().unwrap()) as usize;
        let count = u32::from_le_bytes(data[origin+graphs..origin+graphs+4].try_into().unwrap()) as usize;
        for entry in declarations.stdout.chunks_exact(12) {
            for index in 0..count {
                let at = origin + table + index * 64;
                if data[at..at+8] == entry[..8] {
                    data[at+12..at+16].copy_from_slice(&entry[8..]);
                }
            }
        }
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
        let preparation_layout = NativeExecutionLayout::preparation_layout(&model, layout.composition.staging).unwrap();
        let preparation_map = owner.map(0xc000000000, preparation_support::capacity(preparation_layout));
        let mut preparation_cpu = std::vec![0; preparation_map.bytes() as usize + preparation_support::alignment(preparation_layout)];
        let (handoff, _, _, _) = unsafe { preparation_support::handoff(preparation_layout, &preparation_map, &mut preparation_cpu) };
        let preparation = crate::activation::preparation::Preparation::new(preparation_map.object(), handoff).unwrap();
        let mut arguments = unsafe { NativeExecutionArguments::initialize(layout, &model,
            core::slice::from_raw_parts_mut(cpu, layout.frame.size())) }.unwrap();
        unsafe { arguments.bind_mapping(full(&host)) }.unwrap();
        let (composition, frame) = arguments.finish(graph, full(&workspace), &preparation).unwrap();
        // Repeated reset plans read pristine Image declarations even after
        // running state changes; no first-round table backup is involved.
        let mut resets = vec![CopyOperands { source: 0, destination: 0, bytes: 0 }; 8192];
        let count = frame.reset_copies(&model, 0, &mut resets).unwrap();
        let span = layout.composition.host(HostBuffer::CopyCommands);
        let capacity = span.bytes as usize / 4;
        let mut commands = vec![0; capacity];
        let encoded = modelos_core::gpu::dma::encode_batch(resets[..count].iter()
            .map(|copy| modelos_core::gpu::dma::DmaCopy { source: copy.source, destination: copy.destination, bytes: copy.bytes, release: 0x300000, value: 1 }), false, &mut commands).unwrap();
        assert_eq!(encoded, modelos_core::gpu::dma::batch_words(count).unwrap());
        let mut repeated = vec![CopyOperands { source: 0, destination: 0, bytes: 0 }; count];
        assert_eq!(frame.reset_copies(&model, 0, &mut repeated).unwrap(), count);
        assert_eq!(&resets[..count], &repeated);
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
        unsafe { composition.publish_mappings(&mappings, &[]) };
        let plan = model.live().plan;
        unsafe { modelos_core::platform::objects::with_memory(|memory|
            core::mem::swap(memory, &mut owner.memory)) };
        unsafe { frame.bind_window_ports(&model, &composition,
            modelos_core::model::Cache { va: plan.cache_base, blob: plan.cache_blob, slots: 0 }, 0, &[]) }.unwrap();
        unsafe { modelos_core::platform::objects::with_memory(|memory|
            core::mem::swap(memory, &mut owner.memory)) };
        let preparation = frame.preparation();
        let original = model.image().graphs.get(index).unwrap().qmd(0).unwrap().words;
        for rows in [1usize, 2, 4, 6] {
            let tokens: Vec<_> = (0..rows).map(|i| 17+i as u32).collect();
            let positions: Vec<_> = (0..rows).map(|i| 30+i as u32).collect();
            let window = unsafe { frame.window_rows(&tokens, &positions, rows == 1) }.unwrap();
            unsafe { window.prepare_acceptance((rows > 1).then_some(false), [None; MAX_WINDOW]) };
            let index = window_template(rows as u32);
            let mut key = modelos_core::model::graph::TemplateKey {
                image: preparation.image, shape: crate::flash::arch::EXECUTION_CLASS,
                pass: None, mask: u32::MAX, dimensions: [0; 20],
            };
            key.dimensions[0] = rows as u64;
            key.dimensions[1] = u64::from(index);
            let (selected, template, (start, count)) = unsafe { &*frame.captured.get() }[rows - 1].unwrap();
            assert_eq!(selected, index);
            assert_eq!(template.patch_before(), if rows == 1 { template.qmds() } else { template.qmds() - 4 });
            let workers = unsafe { frame.program_workers(0, [], start..start + count) }.unwrap();
            assert_eq!(workers.len(), template.waits() as usize);
            for (i, flag) in workers.iter().enumerate() {
                assert_eq!(flag.range().address(), template.wait(i as u32).unwrap().flag);
            }
            let mut expected = None;
            for replay in [false, true] {
                let slot = preparation.slots().reserve().unwrap();
                let (mut storage, relocations) = unsafe { preparation.slot_recording_storage(&slot, windows,
                    LocalStorage { address: 0x900000000, bytes: 1 << 30,
                        bytes_per_thread: modules.max_local, tpc_slots: 512 }) }.unwrap();
                let (installed, storage) = if replay {
                    (unsafe { preparation.cached(&key) }.unwrap(), storage)
                } else {
                    let mut sequence = storage.record(Some(relocations), workers);
                    model.compile_graph(&[], &[], None, registry, &mut sequence,
                        &mappings, None, Some((template, &window))).unwrap();
                    let compiled = sequence.finish_template().unwrap();
                    assert!(!compiled.relocations.is_empty());
                    assert!(compiled.recording.kernels > 1000);
                    assert_eq!(compiled.recording.copies, if rows == 1 { 9 } else { 10 });
                    let roles = model.live().roles;
                    let source = window.inputs();
                    let copied = |from: u64, to: u64, bytes: u64| {
                        assert!(compiled.push_words.windows(6).any(|w|
                            w[..4] == [(from >> 32) as u32, from as u32,
                                (to >> 32) as u32, to as u32] && u64::from(w[5]) == bytes));
                    };
                    copied(source.live(crate::flash::vocabulary::NATIVE_WINDOW_TOKENS).unwrap().unwrap().address(), roles.tok.va, rows as u64 * 4);
                    copied(source.live(crate::flash::vocabulary::NATIVE_WINDOW_STEPS).unwrap().unwrap().address(), roles.step.va, rows as u64 * 16);
                    let positions = source.live(crate::flash::vocabulary::NATIVE_WINDOW_POSITIONS).unwrap().unwrap();
                    assert!(positions.bytes() > roles.pos.bytes, "prefill storage exceeds the captured window ABI");
                    let g = model.geometry();
                    let stride = roles.pos.bytes / u64::from(g.heads + g.kv_heads + g.idx_heads) / 4;
                    let mut before = 0;
                    for heads in [g.heads, g.kv_heads, g.idx_heads].map(u64::from) {
                        copied(positions.address() + u64::from(composition.layout().capacity) * before * 4,
                            roles.pos.va + stride * before * 4, rows as u64 * heads * 4);
                        before += heads;
                    }
                    let installed = unsafe { preparation.retain_and_install(&compiled,
                        &[], key, Default::default()) }.unwrap();
                    (installed, storage)
                };
                let push = (storage.push_words.as_ptr(), storage.push_words.len());
                let bound = unsafe { modelos_core::model::program::bind(installed, slot, storage, (&[], &|port| [][port]), workers) }.unwrap();
                let _submission = unsafe { bound.submission(&mappings) };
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
