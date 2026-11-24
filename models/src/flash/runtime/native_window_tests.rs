// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use crate::flash::vocabulary as V;
use modelos_core::{
    memory::{Kind, Range, Tier},
    model::graph::{self, Resolved},
};
use std::{
    alloc::{alloc, dealloc},
    cell::RefCell,
    vec::Vec,
};
#[path = "../../../../tests/support/flash_catalogue.rs"]
mod catalogue;
#[path = "../../../../tests/support/gpu_program.rs"]
mod support;
struct Base;
impl Places for Base {
    fn weight(&self, l: u32, r: u32) -> Result<(u64, u64)> {
        Ok((
            0xe000000000 + u64::from(l) * (1 << 20) + u64::from(r) * 4096,
            4096,
        ))
    }
    fn state(&self, g: u32) -> Result<(u64, u64)> {
        Ok((0xe100000000 + u64::from(g) * (1 << 20), 1 << 20))
    }
    fn live(&self, _: u32, r: u32) -> Result<(u64, u64)> {
        Ok((0xe200000000 + u64::from(r) * (1 << 20), 1 << 20))
    }
}
#[derive(Default)]
struct Trace(RefCell<Vec<(std::string::String, Vec<Resolved>)>>);
impl graph::Vocabulary for Trace {
    fn emit(&self, op: &str, _: u32, _: u32, o: &[Resolved]) -> Result<()> {
        self.0.borrow_mut().push((op.into(), o.to_vec()));
        Ok(())
    }
}
fn full(m: &modelos_core::gpu::page_tables::Mapping) -> MappedRange<'_> {
    MappedRange::new(m, 0, m.bytes()).unwrap()
}
fn span(r: MappedRange<'_>) -> (u64, u64) {
    (r.address(), r.bytes())
}

#[test]
fn native_window_retains_each_layers_commit_inputs_and_connects_the_raw_residual_head() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = crate::flash::runtime::tests::physical_parts().unwrap();
            let mut model = Model::parse(&data).unwrap();
            model.prompt = crate::flash::Prompt::parse(catalogue::load()).unwrap();
            for capacity in [1, 8] {
                let layout = NativeWindowLayout::new(&model, capacity).unwrap();
                assert_eq!(layout.layers, model.experts().layers());
                assert_eq!(
                    layout.frames.bytes as usize,
                    layout.layers as usize * core::mem::size_of::<NativeLayerFrame<'_>>()
                );
                let allocation =
                    Layout::from_size_align(layout.host.size().next_multiple_of(4096), 2 << 20)
                        .unwrap();
                let cpu = unsafe { alloc(allocation) };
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
                let host = owner.map_object(object, 0xd500000000);
                let device = owner.map(0xd600000000, layout.device.size() as u64);
                for rows in [1, 3, 8].into_iter().filter(|&n| n <= capacity) {
                    for self_commit in [false, true].into_iter().filter(|&c| !c || rows == 1) {
                        let tokens: Vec<u32> = (0..rows).map(|i| 17 + i).collect();
                        let window = unsafe {
                            NativeWindowFrame::initialize(
                                layout,
                                &model,
                                &tokens,
                                4096,
                                self_commit,
                                true,
                                core::slice::from_raw_parts_mut(cpu, layout.host.size()),
                                full(&host),
                                full(&device),
                            )
                        }
                        .unwrap();
                        assert_eq!(window.inputs().rows(), rows);
                        let residual = window.inputs().residual().unwrap();
                        let mut prior_end =
                            window.inputs().arena().address() + window.inputs().arena().bytes();
                        let mut prior_host_end = host.virtual_address()
                            + layout.input_host.offset
                            + layout.input_host.bytes;
                        let mut gdn = 0;
                        let mut qsa = 0;
                        for layer in 0..layout.layers {
                            let frame = window.layer(layer).unwrap();
                            let arena = frame.arena().unwrap();
                            assert!(arena.address() >= prior_end);
                            // The next layer follows the entire frame, including hidden/hits.
                            prior_end = arena.address() + frame.layout().device.size() as u64;
                            let ids = frame.host(super::super::NativeHost::RouteIds).unwrap();
                            assert!(ids.address() > prior_host_end);
                            prior_host_end = ids.address()
                                - frame
                                    .layout()
                                    .host(super::super::NativeHost::RouteIds)
                                    .offset
                                + frame.layout().host.size() as u64;
                            let places = window.places(layer, &Base).unwrap();
                            assert_eq!(
                                places.live(layer, V::NATIVE_RESIDUAL).unwrap(),
                                span(residual)
                            );
                            assert_eq!(
                                places.live(layer, V::JOIN_TABLE),
                                Base.live(layer, V::JOIN_TABLE)
                            );
                            assert_eq!(
                                places.live(layer, V::QSA_INDEX_STEPS),
                                window
                                    .inputs()
                                    .places(&Base)
                                    .live(layer, V::QSA_INDEX_STEPS)
                            );
                            let trace = Trace::default();
                            graph::compose(
                                frame.graph(),
                                &trace,
                                &places,
                                layer..layer + 1,
                                1 << arch::segment::ATTENTION,
                                rows,
                                arena.address(),
                            )
                            .unwrap();
                            let calls = trace.0.borrow();
                            assert_eq!(calls[0].0, "native_hc");
                            assert_eq!(calls[0].1[2].value, residual.address());
                            if layer > 1 {
                                let previous = window.layer(layer - 1).unwrap();
                                let p = previous.layout().ports;
                                assert_eq!(
                                    calls[0].1[8].value,
                                    previous.buffer(p.combined).unwrap().address()
                                );
                                assert_eq!(
                                    calls[0].1[9].value,
                                    previous.buffer(p.injection).unwrap().address()
                                );
                            } else {
                                assert_eq!(calls[0].1.len(), 8);
                            }
                            let inputs = match window.commit_inputs(layer).unwrap() {
                                NativeCommitInputs::Gdn {
                                    qkv,
                                    convolved,
                                    gate,
                                    beta,
                                    z,
                                    value,
                                } => {
                                    gdn += 1;
                                    assert!(frame.layout().ports.gdn_commit.is_some());
                                    [qkv, convolved, gate, beta, z, value].to_vec()
                                }
                                NativeCommitInputs::Qsa {
                                    index_key,
                                    snapshot,
                                } => {
                                    qsa += 1;
                                    assert!(frame.layout().ports.qsa_commit.is_some());
                                    [index_key, snapshot].to_vec()
                                }
                            };
                            for input in inputs {
                                assert!(input.address() >= arena.address());
                                assert!(
                                    input.address() + input.bytes()
                                        <= arena.address() + arena.bytes()
                                );
                                assert!(input.bytes() > 0);
                            }
                        }
                        assert_eq!((gdn, qsa), (36, 12));
                        assert!(window.ple_arena().address() >= prior_end);
                        assert!(
                            window.head_arena().address()
                                >= window.ple_arena().address() + window.ple_arena().bytes()
                        );
                        let snapshots = window.ple_snapshots().unwrap();
                        assert_eq!(snapshots.bytes(), u64::from(rows) * 9 * 4 * 2560 * 4);
                        assert!(snapshots.address() >= window.ple_arena().address());
                        assert!(
                            snapshots.address() + snapshots.bytes()
                                <= window.ple_arena().address() + window.ple_arena().bytes()
                        );
                        let ple_inputs =
                            unsafe { window.inputs().prepare_ple(&model, [33, 22]) }.unwrap();
                        assert_eq!(ple_inputs.ple_rows.len(), rows as usize * 16);
                        let places = window.head_places(&Base);
                        let source = places.live(1, V::PLE_INPUT).unwrap();
                        assert_eq!(
                            ple_inputs.ple_output as usize,
                            cpu as usize + (source.0 - host.virtual_address()) as usize
                        );
                        let ple_trace = Trace::default();
                        graph::compose(
                            window.ple(),
                            &ple_trace,
                            &places,
                            1..2,
                            1 << arch::segment::ATTENTION,
                            rows,
                            window.ple_arena().address(),
                        )
                        .unwrap();
                        let ple_calls = ple_trace.0.borrow();
                        assert_eq!(ple_calls.len(), 2);
                        assert_eq!(ple_calls[0].0, "mapped_i32");
                        assert_eq!(ple_calls[0].1[0].value, source.0);
                        assert_eq!(ple_calls[1].0, "native_ple");
                        assert_eq!(ple_calls[1].1[1].value, residual.address());
                        assert_eq!(ple_calls[1].1[9].value, snapshots.address());
                        assert!(matches!(
                            window.ple_buffer(MAX_BUFFERS as u32),
                            Err(Error::Invalid)
                        ));
                        assert!(window.head_arena().address() >= prior_end);
                        assert!(
                            window.head_arena().address() + window.head_arena().bytes()
                                <= device.virtual_address() + layout.device.size() as u64
                        );
                        assert_eq!(
                            window
                                .head_buffer(arch::decode_head_buffer::IDS)
                                .unwrap()
                                .bytes(),
                            u64::from(rows) * 4
                        );
                        let trace = Trace::default();
                        graph::compose(
                            window.head(),
                            &trace,
                            &window.head_places(&Base),
                            0..1,
                            1 << arch::segment::HEAD,
                            rows,
                            window.head_arena().address(),
                        )
                        .unwrap();
                        let calls = trace.0.borrow();
                        assert_eq!(calls.len(), 9 + layout.layers as usize + PROBE_PLANES);
                        assert_eq!(calls[5].0, "mapped_i32");
                        assert_eq!(
                            calls[5].1[0].value,
                            window
                                .head_buffer(arch::decode_head_buffer::IDS)
                                .unwrap()
                                .address()
                        );
                        let readback = window
                            .head_places(&Base)
                            .live(0, V::NATIVE_TARGET_IDS)
                            .unwrap();
                        assert_eq!((calls[5].1[1].value, calls[5].1[1].bytes), readback);
                        assert_eq!(readback.1, u64::from(rows) * 4);
                        for (plane, source) in [
                            residual,
                            window.head_buffer(arch::decode_head_buffer::MIXED).unwrap(),
                            window
                                .head_buffer(arch::decode_head_buffer::LOGITS)
                                .unwrap(),
                        ]
                        .into_iter()
                        .chain((0..layout.layers).map(|layer| {
                            let frame = window.layer(layer).unwrap();
                            frame.buffer(frame.layout().ports.combined).unwrap()
                        }))
                        .enumerate()
                        {
                            let call = &calls[6 + plane];
                            assert_eq!(call.0, "mapped_i32");
                            assert_eq!(
                                call.1[0].value,
                                source.address()
                                    + source.bytes() / u64::from(rows) * u64::from(rows - 1)
                            );
                            assert_eq!(call.1[0].bytes, (HEAD_WORDS * 4) as u64);
                            let destination = &call.1[1];
                            assert_eq!(destination.bytes, (HEAD_WORDS * 4) as u64);
                            assert!(destination.value >= readback.0 + readback.1);
                            assert!(
                                destination.value + destination.bytes
                                    <= host.virtual_address() + host.bytes()
                            );
                            assert_eq!(
                                unsafe { window.head_words(plane) }.unwrap(),
                                [u32::MAX; HEAD_WORDS]
                            );
                            // Frozen device readback bits, without simulating head math.
                            let words = unsafe {
                                core::slice::from_raw_parts_mut(
                                    cpu.add((destination.value - host.virtual_address()) as usize)
                                        .cast::<u32>(),
                                    HEAD_WORDS,
                                )
                            };
                            words.fill(0x3f800000 + plane as u32);
                            assert_eq!(
                                unsafe { window.head_words(plane) }.unwrap(),
                                [0x3f800000 + plane as u32; HEAD_WORDS]
                            );
                        }
                        let width = (HEAD_WORDS * 4) as u64;
                        for probe in 0..PROBE_PLANES {
                            let plane = HEAD_PLANES + layout.layers as usize + probe;
                            let call = &calls[6 + plane];
                            assert_eq!(call.0, "mapped_i32");
                            let (address, bytes) = window.probe(probe as u32).unwrap();
                            let last = address + bytes / u64::from(rows) * u64::from(rows - 1);
                            assert_eq!(
                                call.1[0].value,
                                last.min((address + bytes).saturating_sub(width))
                                    .max(address)
                            );
                            assert!(call.1[0].value >= address);
                            assert_eq!(call.1[0].bytes, width);
                            assert_eq!(call.1[1].bytes, width);
                            assert!(
                                call.1[1].value + call.1[1].bytes
                                    <= host.virtual_address() + host.bytes()
                            );
                            assert_eq!(
                                unsafe { window.head_words(plane) }.unwrap(),
                                [u32::MAX; HEAD_WORDS]
                            );
                        }
                        assert_eq!(window.probe(PROBE_PLANES as u32), Err(Error::Invalid));
                        assert_eq!(
                            unsafe {
                                window
                                    .head_words(HEAD_PLANES + layout.layers as usize + PROBE_PLANES)
                            },
                            Err(Error::Invalid)
                        );
                        assert!(
                            host.virtual_address() <= readback.0
                                && readback.0 + readback.1 <= host.virtual_address() + host.bytes()
                        );
                        assert_eq!(calls[0].0, "native_head_mix");
                        assert_eq!(calls[0].1[0].value, residual.address());
                        assert_ne!(
                            calls[0].1[0].value,
                            window
                                .head_buffer(arch::decode_head_buffer::MIXED)
                                .unwrap()
                                .address()
                        );
                        assert!(matches!(window.layer(layout.layers), Err(Error::Invalid)));
                        assert!(matches!(
                            window.places(layout.layers, &Base),
                            Err(Error::Invalid)
                        ));
                        assert!(matches!(
                            window.head_buffer(MAX_BUFFERS as u32),
                            Err(Error::Invalid)
                        ));
                    }
                }
                for (tokens, commit) in [(&[][..], false), (&[17, 18][..], true)] {
                    assert!(matches!(
                        unsafe {
                            NativeWindowFrame::initialize(
                                layout,
                                &model,
                                tokens,
                                0,
                                commit,
                                false,
                                core::slice::from_raw_parts_mut(cpu, layout.host.size()),
                                full(&host),
                                full(&device),
                            )
                        },
                        Err(Error::Invalid)
                    ));
                }
                assert!(matches!(
                    unsafe {
                        NativeWindowFrame::initialize(
                            layout,
                            &model,
                            &[17],
                            0,
                            false,
                            false,
                            core::slice::from_raw_parts_mut(cpu, layout.host.size()),
                            full(&host),
                            MappedRange::new(&device, 0, layout.device.size() as u64 - 1).unwrap(),
                        )
                    },
                    Err(Error::Capacity)
                ));
                owner.retire(device);
                owner.retire(host);
                unsafe { dealloc(cpu, allocation) };
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn native_full_context_tail_keeps_window_and_mtp_positions_past_32k() {
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(|| {
            use crate::flash::runtime::{NativeMtpFrame, NativeMtpLayout};
            use modelos_core::Work;
            let data = crate::flash::runtime::tests::physical_parts_from(
                "/local-nvme/model-disks/flash-parts.raw",
            )
            .unwrap();
            let model = Model::parse(&data).unwrap();
            assert_eq!(model.image().description().context, 262144);
            let layout = NativeWindowLayout::new(&model, 8).unwrap();
            let mtp_layout = NativeMtpLayout::new(&model, 170, 262144, 8).unwrap();
            let mut owner = support::Owner::new();
            let allocation =
                Layout::from_size_align(layout.host.size().next_multiple_of(4096), 2 << 20)
                    .unwrap();
            let cpu = unsafe { alloc(allocation) };
            assert!(!cpu.is_null());
            let range = Range {
                address: cpu as u64,
                bytes: allocation.size() as u64,
            };
            owner.memory.add_range(Tier::Ram, range).unwrap();
            let object = owner
                .memory
                .import(Kind::Program, Tier::Ram, range)
                .unwrap();
            let host = owner.map_object(object, 0xd500000000);
            let device = owner.map(0xd600000000, layout.device.size() as u64);
            let mtp_allocation =
                Layout::from_size_align(mtp_layout.host.size().next_multiple_of(4096), 2 << 20)
                    .unwrap();
            let mtp_cpu = unsafe { alloc(mtp_allocation) };
            assert!(!mtp_cpu.is_null());
            let range = Range {
                address: mtp_cpu as u64,
                bytes: mtp_allocation.size() as u64,
            };
            owner.memory.add_range(Tier::Ram, range).unwrap();
            let object = owner
                .memory
                .import(Kind::Program, Tier::Ram, range)
                .unwrap();
            let mtp_host = owner.map_object(object, 0xd700000000);
            let mtp_device = owner.map(0xd800000000, mtp_layout.device.size() as u64);
            for position in [8191, 32768, 33644, 262142] {
                let window = unsafe {
                    NativeWindowFrame::initialize(
                        layout,
                        &model,
                        &[17],
                        position,
                        true,
                        true,
                        core::slice::from_raw_parts_mut(cpu, layout.host.size()),
                        full(&host),
                        full(&device),
                    )
                }
                .unwrap();
                assert_eq!(window.inputs().position(), position);
                let _mtp = unsafe {
                    NativeMtpFrame::initialize(
                        mtp_layout,
                        &model,
                        Work {
                            handle: modelos_core::Handle {
                                slot: 0,
                                generation: 1,
                            },
                            request: 1,
                            position,
                            token: 17,
                            count: 1,
                        },
                        0,
                        core::slice::from_raw_parts_mut(mtp_cpu, mtp_layout.host.size()),
                        full(&mtp_host),
                        full(&mtp_device),
                    )
                }
                .unwrap();
            }
            owner.retire(mtp_device);
            owner.retire(mtp_host);
            owner.retire(device);
            owner.retire(host);
            unsafe {
                dealloc(mtp_cpu, mtp_allocation);
                dealloc(cpu, allocation);
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn charged_target_ids_reuse_the_shared_greedy_prefix_after_readback() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = crate::flash::runtime::tests::physical_parts().unwrap();
            let mut model = Model::parse(&data).unwrap();
            model.prompt = crate::flash::Prompt::parse(catalogue::load()).unwrap();
            let layout = NativeWindowLayout::new(&model, 8).unwrap();
            let allocation =
                Layout::from_size_align(layout.host.size().next_multiple_of(4096), 2 << 20)
                    .unwrap();
            let cpu = unsafe { alloc(allocation) };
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
            let host = owner.map_object(object, 0xd500000000);
            let device = owner.map(0xd600000000, layout.device.size() as u64);
            let vocab = model.image().description().vocab;
            for rows in [1, 3, 8] {
                let tokens: Vec<_> = (0..rows).map(|i| 17 + i).collect();
                let window = unsafe {
                    NativeWindowFrame::initialize(
                        layout,
                        &model,
                        &tokens,
                        4096,
                        false,
                        true,
                        core::slice::from_raw_parts_mut(cpu, layout.host.size()),
                        full(&host),
                        full(&device),
                    )
                }
                .unwrap();
                let readback = window
                    .head_places(&Base)
                    .live(0, V::NATIVE_TARGET_IDS)
                    .unwrap();
                let cells = unsafe {
                    cpu.add((readback.0 - host.virtual_address()) as usize)
                        .cast::<i32>()
                };
                // Identity metadata only, testing the readback/verdict port rather
                // than simulating any model head or comparing reference tokens.
                assert_eq!(unsafe { window.target_tokens(vocab) }, Err(Error::Invalid));
                for keep in 1..=rows {
                    for i in 0..rows {
                        unsafe {
                            cells.add(i as usize).write(if i + 1 < keep {
                                tokens[i as usize + 1] as i32
                            } else {
                                999
                            })
                        };
                    }
                    core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
                    assert_eq!(unsafe { window.greedy_keep(vocab) }, Ok(keep));
                    let picks = unsafe { window.target_tokens(vocab) }.unwrap();
                    assert_eq!(picks.len(), rows as usize);
                    let places = unsafe { window.prepare_commit(keep, &Base) }.unwrap();
                    let (records, n) = places.live(0, V::NATIVE_COMMIT_HOST).unwrap();
                    assert_eq!(n, u64::from(rows + 2) * 4);
                    let record = unsafe {
                        cpu.add((records - host.virtual_address()) as usize)
                            .cast::<i32>()
                    };
                    assert_eq!(unsafe { record.read() }, keep as i32);
                    assert_eq!(unsafe { record.add(1).read() }, keep as i32 - 1);
                }
                for invalid in [-1, vocab as i32] {
                    unsafe { cells.write(invalid) };
                    assert_eq!(unsafe { window.target_tokens(vocab) }, Err(Error::Invalid));
                }
            }
            drop(host);
            unsafe { dealloc(cpu, allocation) };
        })
        .unwrap()
        .join()
        .unwrap();
}
