// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use crate::flash::native_mtp_front::{draft_forward, draft_front};
use crate::flash::{
    self, native_hc, native_mmvf, native_mmvq, native_moe, native_mtp_experts, program::Registry,
    state,
};
use core::cell::UnsafeCell;
use modelos_core::image::Part;
use modelos_core::{
    gpu::{
        entry::DriverWindows, launch::LocalStorage, page_tables::Mapping,
        program::Storage,
    },
    image::BankBinding,
    memory::{state::transfer::MappedRange, Tier},
    model::graph::{self, Places, MAX_BUFFERS},
    Handle, Work,
};
use std::vec::Vec;
#[path = "../../../tests/support/gpu_program.rs"]
mod support;
use support::Owner;
#[path = "../../../tests/support/flash_registry.rs"]
mod flash_registry;

struct Addresses;
impl Places for Addresses {
    fn weight(&self, _: u32, _: u32) -> Result<(u64, u64)> {
        Err(Error::Invalid)
    }
    fn state(&self, _: u32) -> Result<(u64, u64)> {
        Err(Error::Invalid)
    }
    fn live(&self, _: u32, role: u32) -> Result<(u64, u64)> {
        Ok((0xe000000000 + u64::from(role) * (64 << 20), 64 << 20))
    }
}

fn state_maps(model: &Model<'_>, owner: &mut Owner) -> Vec<Mapping> {
    let schema = model.slot_schema(0).unwrap();
    if schema.ranges() != 0 {
        return (0..schema.ranges())
            .map(|i| {
                let (_, address, bytes) = schema.range(i).unwrap();
                owner.map(address, bytes)
            })
            .collect();
    }
    let mut regions = Vec::new();
    crate::flash::state::Shape::parse(model.image().part(Part::State).unwrap().unwrap()).unwrap().visit_access_regions(|_, r| {
        regions.push(r);
        Ok(())
    })
    .unwrap();
    let t = &model.image().tensors;
    (0..t.maps())
        .filter_map(|i| {
            let a = t.alias(i).unwrap();
            let b = t.bank(a.bank).unwrap();
            regions
                .iter()
                .any(|r| a.va <= r.address && r.address < a.va + b.bytes)
                .then(|| owner.map(a.va, b.bytes))
        })
        .collect()
}
fn assets(model: &Model<'_>, owner: &mut Owner, states: &[Mapping]) -> Vec<Mapping> {
    let w = model.prompt().weights();
    let g = w.geometry().unwrap();
    let r = w.state().unwrap().rotary;
    let first = w.draft_tensor(W::EMBEDDING).unwrap().native;
    let last = w.draft_tensor(W::HIDDEN_NORM).unwrap().data + u64::from(g.n) * u64::from(g.hc) * 4;
    let head = w.head_tensor(Tensor::Draft).unwrap();
    let map = w.head_tensor(Tensor::Vocabulary).unwrap();
    let embedding = w.global(0).unwrap();
    let embedding_block = (0..w.blocks())
        .map(|i| w.block(i).unwrap())
        .find(|b| b.kind == embedding.kind)
        .unwrap();
    let pool = w.draft_experts().unwrap();
    let block = (0..w.blocks())
        .map(|i| w.block(i).unwrap())
        .find(|b| b.kind == head.kind)
        .unwrap();
    let mut spans: Vec<_> = [
        (first, last - first),
        (
            embedding.native,
            u64::from(embedding.ne0 / embedding_block.elements)
                * u64::from(embedding.ne1)
                * u64::from(embedding_block.bytes),
        ),
        (
            head.native,
            u64::from(head.ne0 / block.elements) * u64::from(head.ne1) * u64::from(block.bytes),
        ),
        (map.data, u64::from(map.ne0) * 4),
        (pool.data, u64::from(pool.ne0)),
        (r.cos, u64::from(r.max_pos) * 32 * 4),
        (r.sin, u64::from(r.max_pos) * 32 * 4),
    ]
    .into_iter()
    .map(|(at, n)| (at & !4095, (at + n).next_multiple_of(4096)))
    .collect();
    spans.sort();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (lo, hi) in spans {
        if let Some(last) = merged.last_mut().filter(|last| lo <= last.1) {
            last.1 = last.1.max(hi)
        } else {
            merged.push((lo, hi));
        }
    }
    merged
        .into_iter()
        .filter(|&(lo, hi)| {
            !states
                .iter()
                .any(|m| m.virtual_address() <= lo && hi <= m.virtual_address() + m.bytes())
        })
        .map(|(lo, hi)| owner.map(lo, hi - lo))
        .collect()
}
struct Ports<'a, 'image> {
    model: &'a Model<'image>,
    device: &'a Mapping,
    host: &'a Mapping,
    capacity: u32,
}
impl Places for Ports<'_, '_> {
    fn weight(&self, _: u32, role: u32) -> Result<(u64, u64)> {
        let w = self.model.prompt().weights();
        let t = w.draft_tensor(role)?;
        let count = u64::from(t.ne0) * u64::from(t.ne1.max(1));
        match t.kind {
            0 => Ok((t.data, count * 4)),
            30 => Ok((t.data, count * 2)),
            8 => {
                let b = (0..w.blocks())
                    .map(|i| w.block(i))
                    .find_map(|b| b.ok().filter(|b| b.kind == 8))
                    .ok_or(Error::Invalid)?;
                Ok((t.native, count / u64::from(b.elements) * u64::from(b.bytes)))
            }
            _ => Err(Error::Invalid),
        }
    }
    fn state(&self, _: u32) -> Result<(u64, u64)> {
        Err(Error::Invalid)
    }
    fn live(&self, _: u32, role: u32) -> Result<(u64, u64)> {
        let (at, n) = match role {
            V::NATIVE_MTP_OUTPUT => return Ok((self.host.virtual_address(), 64)),
            V::NATIVE_MTP_PROBABILITY => return Ok((self.host.virtual_address() + 4096, 64)),
            V::MTP_NEXT_TOKENS => (200 << 10, 4),
            V::MTP_RESIDUAL => (204 << 10, 10240 * 4),
            V::MTP_BOUNDS => (248 << 10, 16),
            V::MTP_MMQ_FIXUP => (256 << 10, 16 << 20),
            V::NATIVE_MTP_QUANTIZED => (0, 2560 / 32 * 36),
            V::NATIVE_RESIDUAL => (4096, 10240 * 4),
            V::NATIVE_INJECTION => (48 << 10, 16),
            V::NATIVE_MTP_IDS => (64 << 10, u64::from(self.capacity) * 4),
            V::NATIVE_WINDOW_STEPS => (128 << 10, 16),
            V::NATIVE_WINDOW_POSITIONS => (132 << 10, 24 * 4),
            V::NATIVE_MTP_ROW => (136 << 10, 4),
            V::NATIVE_MTP_NEXT_RESIDUAL => (140 << 10, 10240 * 4),
            V::NATIVE_MTP_NEXT_TOKEN => (184 << 10, 4),
            _ => return Err(Error::Invalid),
        };
        Ok((self.device.virtual_address() + at, n))
    }
}
fn input_row(frame: &flash::runtime::NativeMtpFrame<'_>, cpu: *const u8, host: &Mapping) -> [u32; 2] {
    let offset = frame.records().unwrap().address() - host.virtual_address();
    unsafe {
        let record = cpu.add(offset as usize).cast::<u32>();
        [record.read(), record.add(1).read()]
    }
}

fn record_mtp<'a, 'image>(
    model: &'a Model<'image>,
    mtp: &flash::runtime::NativeMtpFrame<'a>,
    input: flash::runtime::NativeMtpInput<'a>,
    bank: &'a BankBinding<'a>, registry: Registry<'a>,
    storage: &mut Option<Storage<'a>>,
    maps: &'a [&'a Mapping], complete: bool,
    copied: Option<&modelos_core::gpu::program::CoherentFlag<'_>>,
) -> modelos_core::gpu::Result<(modelos_core::gpu::program::Recording, Storage<'a>, Vec<modelos_core::gpu::program::CopySlot>)> {
    let places = mtp.places(model, maps, input).map_err(|_| modelos_core::gpu::Error::Invalid)?;
    support::record(storage, &copied.into_iter().collect::<Vec<_>>(), |sequence| model.compile_graph(&[flash::vocabulary::Part {
        banks: flash::vocabulary::BankGroups::new(&[flash::vocabulary::BankGroup { bank, first: 0, rows: 1 }], 1), rows: 1,
        graph: mtp.graph(), layers: 0..1,
        segments: if complete { u32::MAX } else { (1 << segment::MTP_SETUP) | (1 << segment::MTP) },
        arena: mtp.arena().map_err(|_| modelos_core::gpu::Error::Invalid)?.address(),
        places: flash::vocabulary::PlanPlaces::new(&places),
    }], &[], None, registry, sequence, maps, copied, None))
}
#[test]
fn native_mtp_rest_and_forward_compile_with_retained_inputs_state_and_publications() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = flash::runtime::tests::physical_parts().unwrap();
            // The installed Image supplies weights, original modules and
            // entry bindings together; no in-memory catalogue substitution.
            let model = Model::parse(&data).unwrap();
            let mut owner = Owner::new();
            let states = state_maps(&model, &mut owner);
            let state_refs: Vec<_> = states.iter().collect();
            let bank = unsafe {
                BankBinding::after_activation(model.slot_schema(0).unwrap(), &state_refs)
            };
            let weights = assets(&model, &mut owner, &states);
            let inputs = owner.map(0xb800000000, (16 << 20) + (256 << 10));
            let outputs = owner.map_in(Tier::Ram, 0xb900000000, 8192);
            let keys = [
                native_mmvq::QUANTIZE_KEY,
                native_hc::down_key(1).unwrap(),
                native_hc::up_key(1).unwrap(),
                native_hc::POST_KEY,
                native_qsa::norm_rope_key(true),
                native_qsa::FWHT_KEY,
                native_qsa::kv_append_key(true),
                native_qsa::chunks_key(1).unwrap(),
                native_qsa::MERGE_KEY,
                native_qsa::GATE_KEY,
                native_mmvf::key(1).unwrap(),
                native_moe::router_key(1).unwrap(),
                native_moe::SWIGLU_KEY,
                native_moe::SCALE_KEY,
                "16combine_k10_vec4EPK6float4PKfS4_PS2_l",
                native_mtp_experts::RESIDENT_KEY,
                native_mtp_experts::QUANTIZE_KEY,
                native_mtp_experts::GU_KEY,
                native_mtp_experts::SWIGLU_KEY,
                native_mtp_experts::DOWN_KEY,
                flash::native_head::GREEDY_KEY,
                native_mtp_head::PROBABILITY_KEY,
                native_mtp_head::MAP_KEY,
                native_mtp_head::SELECT_KEY,
                flash::native_commit::COPY_KEY,
                "27copy_i32_from_mapped_kernelE",
            ];
            let w = model.prompt().weights();
            let mut extra: Vec<_> = keys
                .iter()
                .map(|k| model.prompt().kernel_role(k).unwrap().unwrap_or_else(|| panic!("missing original role {k}")))
                .collect();
            for weight in [
                W::KEY,
                W::VALUE,
                W::QUERY,
                W::OUTPUT,
                W::SHARED_GATE,
                W::SHARED_UP,
                W::SHARED_DOWN,
            ]
            .map(|role| w.draft_tensor(role).unwrap())
            .into_iter()
            .chain([w.head_tensor(Tensor::Draft).unwrap()])
            {
                let rows = if weight.kind == 8 {
                    0
                } else {
                    model
                        .prompt()
                        .native_mmvq_for(weight.kind, 1, weight.ne1)
                        .unwrap()
                        .unwrap()
                };
                let s = native_mmvq::Selection::new(
                    flash::PromptNativeMmvq {
                        kind: weight.kind,
                        columns: 1,
                        outputs: weight.ne1,
                        warp_rows: rows,
                    },
                    weight.ne0,
                )
                .unwrap();
                extra.push(model.prompt().kernel_role(&s.symbol).unwrap().unwrap());
            }
            let flash_registry::Modules {
                modules,
                code,
                indices,
                mut templates,
                max_local,
            } = flash_registry::modules_with(&model, &mut owner, &extra);
            let frame = owner.map_in(Tier::Ram, 0x4000000000, (1 << 20) + 32768);
            let windows = DriverWindows {
                shared: 0x5000000000,
                local: 0x5800000000,
            };
            let (entries, functions) = flash_registry::register(
                &model,
                &indices,
                &modules,
                &code,
                &mut templates,
                frame.virtual_address(),
                &windows,
            );
            let (_, n) = LocalStorage::requirements(max_local, 512).unwrap();
            let local_map = owner.map(0x6000000000, n);
            let local = LocalStorage {
                address: local_map.virtual_address(),
                bytes: local_map.bytes(),
                bytes_per_thread: max_local,
                tpc_slots: 512,
            };
            let mut full_kernels = 0;
            for capacity in [64, 8192] {
                let mut prefix_kernels = 0;
                for mode in 0..4u32 {
                    let mut raw = std::vec![0;GRAPH_BYTES];
                    let n = match mode {
                        0 => draft_rest(&model, capacity, 3, &mut raw).unwrap().0,
                        1 => 0,
                        2 => draft_front(&model, 80, &mut raw).unwrap().0,
                        _ => {
                            draft_forward(&model, 80, capacity, 3, &mut raw).unwrap().0
                        }
                    };
                    let facts = draft_facts(&model, 1, 80).unwrap();
                    let graph = if mode == 1 {
                        draft_graph(&model, w.draft_options().unwrap(), false, &facts).unwrap()
                    } else {
                        Graph::parse(&raw[..n]).unwrap()
                    };
                    let size = graph.layout(1, &mut [0; MAX_BUFFERS]).unwrap();
                    let arena = owner.map(
                        0xba00000000
                            + u64::from(capacity) * (16 << 20)
                            + u64::from(mode) * (1 << 40),
                        size,
                    );
                    let ports = Ports {
                        model: &model,
                        device: &inputs,
                        host: &outputs,
                        capacity,
                    };
                    let mut maps = state_refs.clone();
                    maps.extend(weights.iter());
                    maps.extend(code.iter());
                    maps.extend([&frame, &local_map, &inputs, &arena, &outputs]);
                    let attention = if w.draft_options().unwrap().rotate_cache {
                        11
                    } else {
                        9
                    };
                    let mut cases = std::vec![
                        (1 << segment::ATTENTION, attention),
                        (1 << segment::ROUTE, 2),
                        (1 << segment::SHARED, 7),
                        (1 << segment::GROUPS, 5),
                        (1 << segment::EXPERTS, 2),
                        (1 << segment::HEAD, 8),
                        (u32::MAX, attention + 24),
                    ];
                    let front_add = if w.draft_options().unwrap().rotate_cache { 9 } else { 7 };
                    if mode != 0 {
                        cases = std::vec![(
                            u32::MAX,
                            match mode {
                                1 => 0,
                                2 => prefix_kernels + front_add,
                                _ => prefix_kernels + front_add + attention + 24,
                            }
                        )];
                    }
                    let mut offsets = [0; MAX_BUFFERS];
                    graph.layout(1, &mut offsets).unwrap();
                    for (mask, count) in cases {
                        let mut descriptor_bytes = std::vec![0;1<<20];
                        let mut push_words = std::vec![0;4096];
                        let signal = UnsafeCell::new(0);
                        let p = support::record(&mut Some(Storage {
                                    descriptors: MappedRange::new(&frame, 0, 1 << 20),
                                    descriptor_source: None,
                                    descriptor_bytes: &mut descriptor_bytes,
                                    push: MappedRange::new(&frame, 1 << 20, 16384),
                                    push_words: &mut push_words,
                                    signal: MappedRange::new(&frame, (1 << 20) + 16384, 4),
                                    signal_cpu: &signal,
                                    value: 91,
                                    windows: DriverWindows {
                                        shared: windows.shared,
                                        local: windows.local,
                                    },
                                    local,
                                    timing: None,
                                    initialize_context: true,
                                }), &None.into_iter().collect::<Vec<_>>(), |sequence| model.compile_graph(&[crate::flash::vocabulary::Part {
                                    banks: crate::flash::vocabulary::BankGroups::new(&[flash::vocabulary::BankGroup { bank: &bank, first: 0, rows: 1 }], 1),
                                    rows: 1,
                                    graph: &graph,
                                    layers: 0..1,
                                    segments: mask,
                                    arena: arena.virtual_address(),
                                    places: crate::flash::vocabulary::PlanPlaces::new(&ports),
                                }], &[], None, Registry {
                                    entries: &entries,
                                    functions: &functions,
                                }, sequence, &maps, None, None))
                            .unwrap_or_else(|e| {
                                panic!("mode={mode} capacity={capacity} mask={mask}: {e:?}")
                            });
                        if mode == 1 {
                            prefix_kernels = p.0.kernels;
                        } else {
                            assert_eq!(p.0.kernels, count, "mode={mode}");
                        }
                        if mode == 3 {
                            full_kernels = p.0.kernels;
                        }
                        assert_eq!(p.0.copies, if mode == 0 { 0 } else { 3 }, "mode={mode}");
                        assert!(unsafe { support::submission(&p.1, p.0, &maps) }.is_ok());
                        if mode == 1 {
                            let single_group = [flash::vocabulary::BankGroup { bank: &bank, first: 0, rows: 1 }];
                            let parts: Vec<_> = (0..2).map(|_| crate::flash::vocabulary::Part {
                                    banks: crate::flash::vocabulary::BankGroups::new(&single_group, 1),
                                rows: 1, graph: &graph, layers: 0..1,
                                segments: mask, arena: arena.virtual_address(),
                                places: crate::flash::vocabulary::PlanPlaces::new(&ports),
                            }).collect();
                            let combined = support::record(&mut Some(p.1), &None.into_iter().collect::<Vec<_>>(), |sequence| model.compile_graph(&parts, &[], None, Registry { entries: &entries, functions: &functions }, sequence, &maps, None, None)).unwrap();
                            assert_eq!(combined.0.kernels, 2 * prefix_kernels);
                            assert_eq!(combined.0.copies, 6);
                            assert!(unsafe { support::submission(&combined.1, combined.0, &maps) }.is_ok());
                        }
                    }
                }
            }
            // Use a real charged coherent alias for the production frame's
            // CPU metadata and zero word; device arithmetic stays unexecuted.
            use flash::runtime::{NativeMtpFrame, NativeMtpInput, NativeMtpLayout};
            use std::alloc::{alloc, dealloc};
            let graph = graph::Graph::parse(model.architecture(0).unwrap()).unwrap();
            let composition = flash::runtime::CompositionLayout::new(&model, &graph, 80, 512).unwrap();
            let layout = NativeMtpLayout::new(&model, &composition, 8192, 4).unwrap();
            let allocation = core::alloc::Layout::from_size_align(
                layout.host.size().next_multiple_of(4096),
                2 << 20,
            )
            .unwrap();
            let cpu = unsafe { alloc(allocation) };
            assert!(!cpu.is_null());
            let physical = modelos_core::memory::Range {
                address: cpu as u64,
                bytes: allocation.size() as u64,
            };
            owner.memory.add_range(Tier::Ram, physical).unwrap();
            let id = owner
                .memory
                .import(modelos_core::memory::Kind::Program, Tier::Ram, physical)
                .unwrap();
            let mtp_host = owner.map_object(id, 0xd300000000);
            let mtp_device = owner.map(0xd400000000, layout.device.size() as u64);
            let work = Work {
                handle: Handle {
                    slot: 0,
                },
                request: 1,
                position: 7,
                token: 7,
                count: 1,
            };
            let mut mtp = unsafe {
                layout
                    .initialize(
                        &model,
                        core::slice::from_raw_parts_mut(cpu, layout.host.size()),
                    )
                    .unwrap();
                NativeMtpFrame::bind(
                    layout,
                    work,
                    0,
                    0,
                    core::slice::from_raw_parts(cpu.cast(), layout.host.size()),
                    MappedRange::new(&mtp_host, 0, mtp_host.bytes()),
                    MappedRange::new(&mtp_device, 0, mtp_device.bytes()),
                )
            };
            let input = NativeMtpInput {
                residual: MappedRange::new(&inputs, 204 << 10, 10240 * 4),
                token: MappedRange::new(&inputs, 200 << 10, 4),
            };
            let mut maps = state_refs.clone();
            maps.extend(weights.iter());
            maps.extend(code.iter());
            maps.extend([&frame, &local_map, &inputs, &mtp_device, &mtp_host]);
            let mut descriptor_bytes = std::vec![0;1<<20];
            let mut push_words = std::vec![0;4096];
            let signal = UnsafeCell::new(0);
            let p = record_mtp(
                    &model, &mtp,
                    input,
                    &bank,
                    Registry {
                        entries: &entries,
                        functions: &functions,
                    },
                    &mut Some(Storage {
                        descriptors: MappedRange::new(&frame, 0, 1 << 20),
                        descriptor_source: None,
                        descriptor_bytes: &mut descriptor_bytes,
                        push: MappedRange::new(&frame, 1 << 20, 16384),
                        push_words: &mut push_words,
                        signal: MappedRange::new(&frame, (1 << 20) + 16384, 4),
                        signal_cpu: &signal,
                        value: 91,
                        windows: DriverWindows {
                            shared: windows.shared,
                            local: windows.local,
                        },
                        local,
                        timing: None,
                        initialize_context: true,
                    }),
                    &maps,
                    true,
                    None,
                )
                .unwrap();
            assert_eq!(p.0.kernels, full_kernels + 1); // original dense iota
            assert_eq!(p.0.copies, 3);
            assert!(unsafe { support::submission(&p.1, p.0, &maps) }.is_ok());
            let full_descriptors = (&p.1.descriptor_bytes[..p.0.bytes]).to_vec();
            let full_push = (&p.1.push_words[..p.0.words]).to_vec();
            let suffix = if w.draft_options().unwrap().rotate_cache {
                35
            } else {
                33
            };
            let front = record_mtp(
                    &model, &mtp,
                    input,
                    &bank,
                    Registry {
                        entries: &entries,
                        functions: &functions,
                    },
                    &mut Some(p.1),
                    &maps,
                    false,
                    None,
                )
                .unwrap();
            assert_eq!(front.0.kernels, full_kernels + 1 - suffix);
            assert_eq!(front.0.copies, 3); // inputs only; no head counter reader
            assert!(unsafe { support::submission(&front.1, front.0, &maps) }.is_ok());
            let front_descriptors = (&front.1.descriptor_bytes[..front.0.bytes]).to_vec();
            let front_push = (&front.1.push_words[..front.0.words]).to_vec();
            // Recording consumes the retained row tables without any owner Work loan.
            let mut storage = front.1;
            for complete in [true, false] {
                let registry = Registry {
                    entries: &entries,
                    functions: &functions,
                };
                let program = record_mtp(
                        &model, &mtp, input, &bank, registry, &mut Some(storage), &maps, complete, None,
                    )
                    .unwrap();
                assert_eq!(input_row(&mtp, cpu, &mtp_host)[1], 7);
                assert_eq!(
                    (&program.1.descriptor_bytes[..program.0.bytes]),
                    if complete {
                        &full_descriptors
                    } else {
                        &front_descriptors
                    }
                );
                assert_eq!(
                    (&program.1.push_words[..program.0.words]),
                    if complete { &full_push } else { &front_push }
                );
                assert!(unsafe { support::submission(&program.1, program.0, &maps) }.is_ok());
                storage = program.1;
                let advanced = unsafe { mtp.advance(Work { position: 30, ..work }) };
                let replay = record_mtp(
                    &model, &advanced, input, &bank, registry, &mut Some(storage), &maps, complete, None,
                ).unwrap();
                assert_eq!((&replay.1.descriptor_bytes[..replay.0.bytes]), if complete { &full_descriptors } else { &front_descriptors });
                assert_eq!((&replay.1.push_words[..replay.0.words]), if complete { &full_push } else { &front_push });
                storage = replay.1;
                mtp = unsafe { advanced.advance(work) };
            }
            // Only retained operand mappings outlive this local recording view.
            let program = {
                let places = mtp.places(&model, &maps, input).unwrap();
                support::record(&mut Some(storage), &None.into_iter().collect::<Vec<_>>(), |sequence| model.compile_graph(&[crate::flash::vocabulary::Part {
                                    banks: crate::flash::vocabulary::BankGroups::new(&[flash::vocabulary::BankGroup { bank: &bank, first: 0, rows: 1 }], 1),
                            rows: 1,
                            graph: mtp.graph(),
                            layers: 0..1,
                            segments: u32::MAX,
                            arena: mtp.arena().unwrap().address(),
                            places: crate::flash::vocabulary::PlanPlaces::new(&places),
                        }], &[], None, Registry {
                            entries: &entries,
                            functions: &functions,
                        }, sequence, &maps, None, None))
                    .unwrap()
            };
            assert_eq!((&program.1.descriptor_bytes[..program.0.bytes]), full_descriptors);
            assert_eq!((&program.1.push_words[..program.0.words]), full_push);
            storage = program.1;
            // One front and two drafts share a recording and GPU scratch.
            // Every proposal writes its own mapped cell directly.
            let mut chain = Vec::new();
            for (row, complete, output) in [(1, false, 0), (2, true, 0), (3, true, 1)] {
                let bound = unsafe { NativeMtpFrame::bind(
                    layout, Work { position: work.position + row, ..work }, row, output,
                    core::slice::from_raw_parts(cpu.cast(), layout.host.size()),
                    MappedRange::new(&mtp_host, 0, mtp_host.bytes()),
                    MappedRange::new(&mtp_device, 0, mtp_device.bytes()),
                ) };
                let source = if output == 0 { input } else { bound.chain_input().unwrap() };
                chain.push((bound, source, complete));
            }
            let views: Vec<_> = chain.iter().map(|(frame, input, _)| frame.places(&model, &maps, *input).unwrap()).collect();
            assert_eq!(views[2].live(0, V::NATIVE_MTP_OUTPUT).unwrap().0,
                views[1].live(0, V::NATIVE_MTP_OUTPUT).unwrap().0 + 4);
            assert_eq!(views[2].live(0, V::NATIVE_MTP_PROBABILITY).unwrap().0,
                views[1].live(0, V::NATIVE_MTP_PROBABILITY).unwrap().0 + 4);
            let single_group = [flash::vocabulary::BankGroup { bank: &bank, first: 0, rows: 1 }];
            let parts: Vec<_> = chain.iter().zip(&views).map(|((frame, _, complete), places)| flash::vocabulary::Part {
                banks: flash::vocabulary::BankGroups::new(&single_group, 1), rows: 1,
                graph: frame.graph(), layers: 0..1,
                segments: if *complete { u32::MAX } else { (1 << segment::MTP_SETUP) | (1 << segment::MTP) },
                arena: frame.arena().unwrap().address(), places: flash::vocabulary::PlanPlaces::new(places),
            }).collect();
            let combined = support::record(&mut Some(storage), &None.into_iter().collect::<Vec<_>>(), |sequence| model.compile_graph(&parts, &[], None, Registry { entries: &entries, functions: &functions }, sequence, &maps, None, None)).unwrap();
            assert_eq!(combined.0.copies, 9);
            assert_eq!(combined.0.kernels, (full_kernels + 1) * 3 - suffix);
            assert!(unsafe { support::submission(&combined.1, combined.0, &maps) }.is_ok());
            let recorded = (&combined.1.descriptor_bytes[..combined.0.bytes]).to_vec();
            let commands = (&combined.1.push_words[..combined.0.words]).to_vec();
            for (row, output) in [(1, 0), (2, 0), (3, 1)] {
                unsafe { NativeMtpFrame::bind(
                    layout, Work { position: 30 + row, ..work }, row, output,
                    core::slice::from_raw_parts(cpu.cast(), layout.host.size()),
                    MappedRange::new(&mtp_host, 0, mtp_host.bytes()),
                    MappedRange::new(&mtp_device, 0, mtp_device.bytes()),
                ) };
            }
            assert_eq!((&combined.1.descriptor_bytes[..combined.0.bytes]), recorded);
            assert_eq!((&combined.1.push_words[..combined.0.words]), commands);
            storage = combined.1;
            // The original indexed copy consumes GPU keep-1 (injected below;
            // the existing banked/window fixture covers the verifier), including
            // the one-row self-commit path. Head, catch-up and every draft remain
            // one submission; changing keep or position changes tables only.
            use flash::runtime::{NativeInputFrame, NativeInputLayout, NativeWindowFrame, NativeWindowLayout, Stage};
            let window_layout = NativeWindowLayout::new(&model, 8).unwrap();
            let input_layout = NativeInputLayout::new(&model, 8).unwrap();
            let (host_layout, input_host_at) = window_layout.host.extend(input_layout.host).unwrap();
            let (device_layout, input_device_at) = window_layout.device.extend(input_layout.device).unwrap();
            let window_allocation = core::alloc::Layout::from_size_align(
                host_layout.size().next_multiple_of(4096), 2 << 20).unwrap();
            let window_cpu = unsafe { alloc(window_allocation) };
            assert!(!window_cpu.is_null());
            unsafe { window_layout.initialize_graphs(&model,
                core::slice::from_raw_parts_mut(window_cpu, window_layout.host.size())) }.unwrap();
            unsafe { input_layout.initialize_graph(&model,
                core::slice::from_raw_parts_mut(window_cpu.add(input_host_at), input_layout.host.size())) }.unwrap();
            let physical = modelos_core::memory::Range { address: window_cpu as u64,
                bytes: window_allocation.size() as u64 };
            owner.memory.add_range(Tier::Ram, physical).unwrap();
            let object = owner.memory.import(modelos_core::memory::Kind::Program, Tier::Ram, physical).unwrap();
            let window_host = owner.map_object(object, 0xe300000000);
            let window_device = owner.map(0xe400000000, device_layout.size() as u64);
            let inputs = unsafe { NativeInputFrame::bind(input_layout,
                core::slice::from_raw_parts(window_cpu.add(input_host_at).cast(), input_layout.host.size()),
                MappedRange::new(&window_host, input_host_at as u64, input_layout.host.size() as u64),
                MappedRange::new(&window_device, input_device_at as u64, input_layout.device.size() as u64)) };
            {
            let mut tail_maps = maps.clone();
            tail_maps.extend([&window_host, &window_device]);
            let maps = &tail_maps;
            let mut raw_head = [0; 1024];
            let mut writer = modelos_core::model::graph::Writer::<0, 0, 1, 64>::new([]);
            let live = |index| modelos_core::model::graph::Operand { kind: modelos_core::model::graph::Operand::LIVE, index };
            writer.stage("mapped_i32", 0, 0, 0, 0, segment::HEAD,
                &[live(V::NATIVE_WINDOW_TOKENS), live(V::NATIVE_TARGET_IDS)]).unwrap();
            let used = writer.finish(&mut raw_head).unwrap();
            let head = Graph::parse(&raw_head[..used]).unwrap();
            for rows in [1, 3, 8] {
                let mut original = None;
                for position in [7, 30] {
                    let tokens: Vec<u32> = (0..rows).map(|row| 17 + row).collect();
                    let window = unsafe { NativeWindowFrame::initialize_rows(window_layout,
                        inputs.stage(&tokens, position..position + rows).unwrap(), rows == 1,
                        core::slice::from_raw_parts_mut(window_cpu, window_layout.host.size()),
                        MappedRange::new(&window_host, 0, window_host.bytes()),
                        MappedRange::new(&window_device, 0, window_device.bytes())) }.unwrap();
                    let mut fronts = Vec::new();
                    let mut seeds = [None; 8];
                    for row in 0..rows - 1 {
                        let frame = unsafe { NativeMtpFrame::bind(layout,
                            Work { position: position + row, ..work }, row, 0,
                            core::slice::from_raw_parts(cpu.cast(), layout.host.size()),
                            MappedRange::new(&mtp_host, 0, mtp_host.bytes()),
                            MappedRange::new(&mtp_device, 0, mtp_device.bytes())) };
                        let residual = NativeMtpInput::from_target(&window, row).unwrap().1.residual;
                        let input = frame.seed_input(residual).unwrap();
                        seeds[row as usize] = Some((input.token, None));
                        fronts.push((frame, input));
                    }
                    let mut drafts = [const { None }; 8];
                    for draft in 0..4 {
                        drafts[draft as usize] = Some(unsafe { NativeMtpFrame::bind(layout,
                            Work { position: position + draft, ..work }, rows + draft, draft,
                            core::slice::from_raw_parts(cpu.cast(), layout.host.size()),
                            MappedRange::new(&mtp_host, 0, mtp_host.bytes()),
                            MappedRange::new(&mtp_device, 0, mtp_device.bytes())) });
                    }
                    unsafe { window.prepare_acceptance(None, seeds); window.prepare_tail(&drafts) }.unwrap();
                    let views: Vec<_> = fronts.iter().map(|(frame, input)| frame.places(&model, &maps, *input).unwrap()).collect();
                    let draft_views: Vec<_> = drafts.iter().flatten().map(|frame| frame.places(&model, &maps, frame.chain_input().unwrap()).unwrap()).collect();
                    let single_group = [flash::vocabulary::BankGroup { bank: &bank, first: 0, rows: 1 }];
                    let mut parts = std::vec![flash::vocabulary::Part {
                        banks: flash::vocabulary::BankGroups::new(&single_group, 1), rows, graph: &head,
                        layers: 0..1, segments: 1 << segment::HEAD, arena: 0,
                        places: window.places(&Addresses, Stage::Head { acceptance: true }),
                    }];
                    parts.extend(fronts.iter().zip(&views).map(|((frame, _), places)| flash::vocabulary::Part {
                        banks: flash::vocabulary::BankGroups::new(&single_group, 1), rows: 1,
                        graph: frame.graph(), layers: 0..1, segments: (1 << segment::MTP_SETUP) | (1 << segment::MTP),
                        arena: frame.arena().unwrap().address(), places: flash::vocabulary::PlanPlaces::new(places),
                    }));
                    parts.extend(drafts.iter().flatten().zip(&draft_views).map(|(frame, places)| flash::vocabulary::Part {
                        banks: flash::vocabulary::BankGroups::new(&single_group, 1), rows: 1,
                        graph: frame.graph(), layers: 0..1, segments: u32::MAX,
                        arena: frame.arena().unwrap().address(), places: flash::vocabulary::PlanPlaces::new(places),
                    }));
                    let registry = Registry { entries: &entries, functions: &functions };
                    let prefix = support::record(&mut Some(storage), &None.into_iter().collect::<Vec<_>>(), |sequence| model.compile_graph(&parts[..1], &[], None, registry, sequence, &maps, None, None)).unwrap();
                    let prefix_kernels = prefix.0.kernels;
                    storage = prefix.1;
                    let commit = window.places(&Addresses, Stage::Commit { banked: false }).live(0, V::NATIVE_COMMIT_HOST).unwrap().0;
                    for keep in 1..=rows {
                        // Codec sentinel for the original GPU producer, no
                        // token arithmetic or model outputs are emulated.
                        unsafe { window_cpu.add((commit - window_host.virtual_address()) as usize)
                            .cast::<i32>().add(1).write(keep as i32 - 1); }
                        let program = support::record(&mut Some(storage), &None.into_iter().collect::<Vec<_>>(), |sequence| model.compile_graph(&parts, &[], None, registry, sequence, &maps, None, None)).unwrap();
                        assert_eq!(program.0.kernels, prefix_kernels + (rows - 1) * (full_kernels + 1 - suffix) + 4 * (full_kernels + 1));
                        assert_eq!(program.0.copies, 3 * (rows - 1 + 4));
                        assert!(unsafe { support::submission(&program.1, program.0, &maps) }.is_ok());
                        let source = unsafe { drafts[0].as_ref().unwrap().tail_records(position) }.unwrap();
                        for (draft, frame) in drafts.iter().flatten().enumerate() {
                            let record = frame.records().unwrap();
                            let parameters = flash::native_commit::CopyIndexed { output: record.address(),
                                input: source.address() + draft as u64 * record.bytes(), elements: record.bytes() / 4,
                                index: commit + 4, stride: record.bytes() / 4 }.parameters();
                            assert!(program.1.descriptor_bytes[..program.0.bytes].windows(parameters.bytes().len()).any(|bytes| bytes == parameters.bytes()));
                        }
                        let bytes = (program.1.descriptor_bytes[..program.0.bytes].to_vec(), program.1.push_words[..program.0.words].to_vec());
                        if let Some(original) = &original { assert_eq!(original, &bytes); } else { original = Some(bytes); }
                        storage = program.1;
                    }
                }
            }
            drop(storage);
            }
            // End the window Mapping loans before releasing their true owners.
            owner.retire(window_device); owner.retire(window_host);
            unsafe { dealloc(window_cpu, window_allocation) };
            // A retained graph view must survive selecting another output
            // slot and updating the chain's token/row records.
            let original = *mtp.graph();
            let stages: Vec<_> = (0..original.stages())
                .map(|index| original.stage(index).unwrap())
                .collect();
            let mut mtp = unsafe {
                mtp.advance(
                    Work {
                        position: work.position + 1,
                        ..work
                    },
                )
            };
            assert_eq!(input_row(&mtp, cpu, &mtp_host)[1], work.position + 1);
            assert_eq!(
                (0..original.stages())
                    .map(|index| original.stage(index).unwrap())
                    .collect::<Vec<_>>(),
                stages,
                "advance must not rewrite any retained pass graph"
            );
            let mut mtp = unsafe { mtp.advance(work) };
            assert_eq!(
                (0..mtp.graph().stages())
                    .map(|index| mtp.graph().stage(index).unwrap())
                    .collect::<Vec<_>>(),
                stages
            );
            drop(mtp);
            // A later Step binds only data into the same activation. It must
            // preserve graph views retained from the preceding Step as well.
            let rebound = unsafe {
                NativeMtpFrame::bind(
                    layout,
                    Work { token: 11, ..work },
                    0,
                    0,
                    core::slice::from_raw_parts(cpu.cast(), layout.host.size()),
                    MappedRange::new(&mtp_host, 0, mtp_host.bytes()),
                    MappedRange::new(&mtp_device, 0, mtp_device.bytes()),
                )
            };
            assert_eq!(input_row(&rebound, cpu, &mtp_host)[0], 11);
            assert_eq!(
                (0..original.stages())
                    .map(|index| original.stage(index).unwrap())
                    .collect::<Vec<_>>(),
                stages,
                "a new Step must preserve the activation's immutable graphs"
            );
            drop(rebound);
            drop(maps);
            owner.retire(mtp_device);
            owner.retire(mtp_host);
            unsafe {
                dealloc(cpu, allocation);
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
