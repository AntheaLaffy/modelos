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
        let mut data = super::tests::physical_parts_from(
            "/workspaces/modelos/cache/flash-live8-captured/flash-parts.raw").unwrap();
        let origin = catalogue::attach(&mut data);
        let graphs = u64::from_le_bytes(data[data.len()-16..data.len()-8].try_into().unwrap()) as usize;
        let live = u32::from_le_bytes(data[origin+100..origin+104].try_into().unwrap()) as usize;
        let tail = data[origin+live..origin+graphs].to_vec();
        let graphs = graphs.next_multiple_of(8);
        let declarations = std::process::Command::new("python3")
            .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap())
            .arg("-c").arg(r#"
import json,sys,tempfile
from pathlib import Path
from kernels.capture.image.program_templates import prepare
from kernels.capture.image.flash_descriptor import _graphs
recipe=json.loads(Path('kernels/capture/image/rebuild.json').read_text())['graphs']['/local-nvme/model-disks/flash-live8/flash-parts.json']
with tempfile.TemporaryDirectory() as d:
 source=prepare(recipe['offload_graphs'],Path(d)/'graphs.h',programs=recipe['offload_programs'],state=recipe['offload_data']['prefill_state'])['source']
 build=json.loads(Path('/workspaces/modelos/cache/flash-live8-captured/rebuild.json').read_text())
 initializer=Path(build['initializer'])
 sys.stdout.buffer.write(_graphs(source,int(sys.argv[1]),build['data']['controls']['source'],initializer,initializer.stat().st_size))
"#).arg(std::format!("{graphs}")).output().unwrap();
        assert!(declarations.status.success(), "{}", std::string::String::from_utf8_lossy(&declarations.stderr));
        data.truncate(origin+graphs);
        data[origin+80..origin+84].copy_from_slice(&(graphs as u32).to_le_bytes());
        data.extend_from_slice(&declarations.stdout);
        for field in [44, 100, 104] {
            let old = u32::from_le_bytes(data[origin+field..origin+field+4].try_into().unwrap()) as usize;
            let new = (data.len()-origin + old-live) as u32;
            data[origin+field..origin+field+4].copy_from_slice(&new.to_le_bytes());
        }
        data.extend_from_slice(&tail);
        let directory_bytes = data.len()-origin;
        let total = (data.len()+32).next_multiple_of(512); data.resize(total-32, 0);
        data.extend_from_slice(b"MOSFLEND"); data.extend_from_slice(&(origin as u64).to_le_bytes());
        data.extend_from_slice(&(directory_bytes as u64).to_le_bytes()); data.extend_from_slice(&[1,0,0,0,0,0,0,0]);
        assert!(!Model::parse(&data).unwrap().image().graphs.captured());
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

        let allocation = core::alloc::Layout::from_size_align(
            layout.frame.size().next_multiple_of(4096), layout.frame.align()).unwrap();
        let cpu = unsafe { alloc(allocation) }; assert!(!cpu.is_null());
        let mut owner = Owner::new();
        let physical = Range { address: cpu as u64, bytes: allocation.size() as u64 };
        owner.memory.add_range(Tier::Ram, physical).unwrap();
        let object = owner.memory.import(Kind::Program, Tier::Ram, physical).unwrap();
        let host = owner.map_object(object, 0xb300000000);
        let workspace = owner.map(0xb400000000, layout.workspace.size() as u64);
        let preparation_layout = NativeExecutionLayout::preparation_layout(layout.composition.staging).unwrap();
        let preparation_map = owner.map(0xc000000000, preparation_support::capacity(preparation_layout));
        let mut preparation_cpu = std::vec![0; preparation_map.bytes() as usize + preparation_support::alignment(preparation_layout)];
        let (handoff, _, _, _) = unsafe { preparation_support::handoff(preparation_layout, &preparation_map, &mut preparation_cpu) };
        let preparation = crate::activation::preparation::Preparation::new(preparation_map.object(), handoff).unwrap();
        let state_layout = crate::flash::state::allocation::StateLayout::for_model(&model).unwrap();
        let state_cpu = unsafe { std::alloc::alloc_zeroed(state_layout.metadata) }; assert!(!state_cpu.is_null());
        let state_physical = Range { address:state_cpu as u64, bytes:state_layout.metadata.size() as u64 };
        owner.memory.add_range(Tier::Ram,state_physical).unwrap();
        let state_id = owner.memory.import(Kind::Program,Tier::Ram,state_physical).unwrap();
        let state_source = owner.map_object(state_id,0x600000000000);
        let state_destination = owner.map(0x610000000000,state_layout.metadata_device_bytes);
        let state = unsafe { state_layout.bind_with_rotary(&model,full(&state_source),
            core::slice::from_raw_parts(state_cpu.cast(),state_layout.metadata.size()),
            full(&state_destination),full(&workspace),&[]) }.unwrap();
        unsafe { model.bind_native_state(state) };
        let mut arguments = unsafe { NativeExecutionArguments::initialize(&layout, &model,
            core::slice::from_raw_parts_mut(cpu, layout.frame.size())) }.unwrap();
        unsafe { arguments.bind_mapping(&model, full(&host)) }.unwrap();
        let (composition, frame) = arguments.finish(graph, full(&workspace), &preparation).unwrap();
        let resets: Vec<_> = model.state_frame().unwrap().reset(0).collect::<Result<_>>().unwrap();
        assert!(resets.iter().all(|copy| model.state().unwrap().visit_access_regions(|_, region| {
            if (5..=9).contains(&region.role) { assert!(copy.destination >= region.address + region.bytes || copy.destination + u64::from(copy.bytes) <= region.address); }
            Ok(())
        }).is_ok()));
        let mut copies = resets.iter();
        for raw in &model.initialization {
            let mut done = 0;
            while done < raw.bytes {
                let copy = copies.next().unwrap();
                assert_eq!(copy.destination, raw.offset + done);
                assert!(u64::from(copy.bytes) <= raw.bytes - done);
                if state_source.virtual_address() <= copy.source && copy.source + u64::from(copy.bytes) <= state_source.virtual_address() + state_source.bytes() {
                    let bytes = unsafe { core::slice::from_raw_parts(state_cpu.add((copy.source - state_source.virtual_address()) as usize), copy.bytes as usize) };
                    match raw.source {
                        modelos_core::image::Initialization::Payload(at) => assert_eq!(bytes, model.image().data(at + done, u64::from(copy.bytes)).unwrap()),
                        _ => assert!(bytes.iter().all(|&byte| byte == 0)),
                    }
                } else { assert_eq!(copy.source, raw.offset); assert!(u64::from(copy.bytes) <= done); }
                done += u64::from(copy.bytes);
            }
        }
        assert!(copies.next().is_none());
        let mut aliases = Vec::new();
        for tensors in [&model.image().tensors, model.image().controls()] {
            for i in 0..tensors.maps() {
                let alias = tensors.alias(i).unwrap();
                let bank = tensors.bank(alias.bank).unwrap();
                aliases.push(owner.map_in(if bank.tier == 0 { Tier::Ram } else { Tier::Vram }, alias.va, bank.bytes));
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
        owner.memory.add_range(Tier::Ram, Range { address: 1 << 44, bytes: 1 << 40 }).unwrap();
        let staging: Vec<_> = modelos_core::image::staged_banks(model.image()).enumerate().map(|(i, (control, bank))| {
            let tensors = if control { model.image().controls() } else { &model.image().tensors };
            owner.map_in(Tier::Ram, 0xd000000000 + (i as u64) * (1 << 32),
                modelos_core::image::BANK_ALIGN + tensors.bank(bank).unwrap().bytes)
        }).collect();
        let mut mappings = vec![&host, &workspace, &state_source, &state_destination];
        mappings.extend(aliases.iter());
        mappings.extend(modules.code.iter());
        mappings.extend(staging.iter());
        unsafe { composition.publish_mappings(&mappings, &[]) };
        let plan = model.live().plan;
        unsafe { modelos_core::platform::objects::with_memory(|memory|
            core::mem::swap(memory, &mut owner.memory)) };
        let (control, bank) = modelos_core::image::staged_banks(model.image()).next().unwrap();
        let tensors = if control { model.image().controls() } else { &model.image().tensors };
        let alias = tensors.alias(tensors.bank(bank).unwrap().alias).unwrap();
        let expected = unsafe { modelos_core::platform::objects::ram_cpu_address(staging[0].object(), staging[0].bytes()) };
        assert_eq!(model.bind_host(&mappings, crate::flash::Role { va: alias.va + 8, bytes: 4 }).unwrap(),
            unsafe { expected.add(modelos_core::image::BANK_ALIGN as usize + 8) });
        unsafe { frame.bind_window_ports(&model, &composition, &mappings,
            modelos_core::model::Cache { va: plan.cache_base, blob: plan.cache_blob, slots: 0 }, 0, &[]) }.unwrap();
        unsafe { modelos_core::platform::objects::with_memory(|memory|
            core::mem::swap(memory, &mut owner.memory)) };
        let preparation = frame.preparation();
        let original = model.image().graphs.get(index).unwrap().qmd(0).unwrap().words;
        for rows in [1usize, 2, 4, 5, 6] {
            let tokens: Vec<_> = (0..rows).map(|i| 17+i as u32).collect();
            let positions: Vec<_> = (0..rows).map(|i| 30+i as u32).collect();
            let window = unsafe { NativeWindowFrame::initialize_rows(&layout.window,
                frame.inputs.stage(&tokens, layout.window.capacity, positions.iter().copied()).unwrap(), rows == 1,
                frame.cpu(layout.window_host), frame.host.sub(layout.window_host.offset, layout.window_host.bytes),
                frame.workspace.sub(layout.window_device.offset, layout.window_device.bytes)) }.unwrap();
            unsafe { window.prepare_acceptance((rows > 1).then_some(false), [None; MAX_WINDOW], None) };
            let index = window_template(rows as u32);
            let mut key = modelos_core::model::graph::TemplateKey {
                image: preparation.image, shape: crate::flash::arch::EXECUTION_CLASS,
                mask: u32::MAX, dimensions: [0; 20],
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
                        bytes_per_thread: modules.max_local, tpc_slots: 512 }) };
                let (installed, storage) = if replay {
                    let (_, modelos_core::image::activation::resources::ProgramImage::Native(program)) = (unsafe { preparation.cached(&key, false) }).unwrap() else { unreachable!() };
                    (&**program, storage)
                } else {
                    let base = storage.descriptors.address();
                    let mut sequence = storage.record(relocations, workers);
                    sequence.import_captured(template, |role| window.inputs().live(role)
                        .map_err(|_| modelos_core::gpu::Error::Invalid)?
                        .map(|range| range.address()).ok_or(modelos_core::gpu::Error::Missing),
                        |sequence| window.captured_outputs(&model, registry, &mappings, sequence)).unwrap();
                    let compiled = sequence.finish_template().unwrap();
                    assert!(!compiled.relocations.is_empty());
                    assert!(compiled.recording.kernels > 1000);
                    assert_eq!(compiled.recording.copies, if rows == 1 { 3 } else { 4 });
                    assert_eq!(template.inputs(), 3);
                    for index in 0..template.inputs() {
                        let (qmd, role, parameter, constants, _) = template.input(index).unwrap();
                        let original = template.qmd(qmd).unwrap().words;
                        let rebound = compiled.descriptors.chunks_exact(256).enumerate().find_map(|(index, _)| {
                            let at = index * 256;
                            let bytes = compiled.descriptors.get(at..at+384)?;
                            let words = |i: usize| u32::from_le_bytes(bytes[i*4..i*4+4].try_into().unwrap());
                            let rebound = ((u64::from(words(43) & 0x7ffff) << 32) | u64::from(words(42))) << 6;
                            let bank = usize::try_from(rebound.checked_sub(base)?).ok()?;
                            (words(32) == original[32] && words(33) == original[33] && words(39) == original[39]
                                && compiled.descriptors.get(bank+0x380..bank+0x388)? == &constants[0x380..0x388]).then_some(rebound)
                        }).unwrap();
                        let bank = (rebound - base) as usize;
                        let source = window.inputs().live(role).unwrap().unwrap();
                        assert_eq!(&compiled.descriptors[bank+parameter..bank+parameter+8], &source.address().to_le_bytes());
                        assert_eq!(&compiled.descriptors[bank+0x380..bank+0x388], &constants[0x380..0x388]);
                    }
                    let installed = unsafe { preparation.retain_and_install(&compiled,
                        &[], key) }.unwrap();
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
        for mapping in aliases.into_iter().chain(staging) { owner.retire(mapping); }
        for mapping in modules.code { owner.retire(mapping); }
        unsafe { model.release_native_state() };
        owner.retire(state_destination); owner.retire(state_source); owner.retire(workspace); owner.retire(host);
        unsafe { dealloc(state_cpu, state_layout.metadata); dealloc(cpu, allocation) };
    }).unwrap().join().unwrap();
}
