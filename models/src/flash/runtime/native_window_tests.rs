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
    vec,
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
impl Trace {
    fn emit(&self, op: &str, _: u32, _: u32, o: &[Resolved]) -> Result<()> {
        self.0.borrow_mut().push((op.into(), o.to_vec()));
        Ok(())
    }
}
fn full(m: &modelos_core::gpu::page_tables::Mapping) -> MappedRange<'_> {
    MappedRange::new(m, 0, m.bytes())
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
                unsafe { layout.initialize_graphs(&model, core::slice::from_raw_parts_mut(cpu, layout.host.size())) }.unwrap();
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
                for rows in [1, 3, 8, 3, 1, 8].into_iter().filter(|&n| n <= capacity) {
                    for self_commit in [false, true].into_iter().filter(|&c| !c || rows == 1) {
                        let tokens: Vec<u32> = (0..rows).map(|i| 17 + i).collect();
                        let window = unsafe {
                            NativeWindowFrame::initialize(
                                layout,
                                &model,
                                &tokens,
                                4096,
                                self_commit,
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
                            prior_end = arena.address() + frame.layout.device.size() as u64;
                            let keep = window
                                .places(&Base, Stage::Body { ids: (0, 0) })
                                .live(layer, V::GDN_KEEP).unwrap().0;
                            assert!(keep > prior_host_end);
                            prior_host_end =
                                keep - frame.layout.keep().offset + frame.layout.host.size() as u64;
                            let places = window.places(&Base, Stage::Body { ids: (0, 0) });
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
                                    .places(&Base, Stage::Inputs)
                                    .live(layer, V::QSA_INDEX_STEPS)
                            );
                            let trace = Trace::default();
                            graph::compose(
                                frame.graph(),
                                &places,
                                layer..layer + 1,
                                1 << arch::segment::ATTENTION,
                                rows,
                                arena.address(),
                                core::convert::identity,
                                |op, layer, rows, operands| trace.emit(op, layer, rows, operands),
                            )
                            .unwrap();
                            let calls = trace.0.borrow();
                            assert_eq!(calls[0].0, "native_hc");
                            assert_eq!(calls[0].1[2].value, residual.address());
                            if layer > 1 {
                                let previous = window.layer(layer - 1).unwrap();
                                let p = previous.layout.ports;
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
                                    assert!(frame.layout.ports.gdn_commit.is_some());
                                    [qkv, convolved, gate, beta, z, value].to_vec()
                                }
                                NativeCommitInputs::Qsa {
                                    index_key,
                                    snapshot,
                                } => {
                                    qsa += 1;
                                    assert!(frame.layout.ports.qsa_commit.is_some());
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
                            unsafe { window.inputs().prepare_ple_with(&model, core::iter::repeat([33, 22]).take(rows as usize)) }.unwrap();
                        assert_eq!(ple_inputs.ple_rows.len(), rows as usize * 16);
                        let places = window.places(&Base, Stage::Head { verdict: false });
                        let source = places.live(1, V::PLE_INPUT).unwrap();
                        assert_eq!(
                            ple_inputs.ple_output as usize,
                            cpu as usize + (source.0 - host.virtual_address()) as usize
                        );
                        let ple_trace = Trace::default();
                        graph::compose(
                            window.ple(),
                            &places,
                            1..2,
                            1 << arch::segment::ATTENTION,
                            rows,
                            window.ple_arena().address(),
                            core::convert::identity,
                            |op, layer, rows, operands| ple_trace.emit(op, layer, rows, operands),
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
                            &window.places(&Base, Stage::Head { verdict: false }),
                            0..1,
                            1 << arch::segment::HEAD,
                            rows,
                            window.head_arena().address(),
                            core::convert::identity,
                            |op, layer, rows, operands| trace.emit(op, layer, rows, operands),
                        )
                        .unwrap();
                        let calls = trace.0.borrow();
                        assert_eq!(calls.len(), 6);
                        assert_eq!(calls[5].0, "mapped_i32");
                        assert_eq!(
                            calls[5].1[0].value,
                            window
                                .head_buffer(arch::decode_head_buffer::IDS)
                                .unwrap()
                                .address()
                        );
                        let readback = window
                            .places(&Base, Stage::Head { verdict: false })
                            .live(0, V::NATIVE_TARGET_IDS)
                            .unwrap();
                        assert_eq!((calls[5].1[1].value, calls[5].1[1].bytes), readback);
                        assert_eq!(readback.1, u64::from(rows) * 4);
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
                        if !self_commit {
                            for matched in 0..rows {
                                unsafe { window.prepare_verdict(Some(false), model.image().description().vocab, [None; crate::flash::runtime::MAX_WINDOW]) };
                                let verdict = unsafe { &*window.verdict };
                                assert_eq!(verdict.head.load(core::sync::atomic::Ordering::Acquire), 0);
                                assert_eq!(verdict.done.load(core::sync::atomic::Ordering::Acquire), 0);
                                for (i, target) in window.targets[..rows as usize].iter().enumerate() {
                                    unsafe { target.get().write(if i < matched as usize { tokens[i + 1] as i32 } else { 7 }) };
                                }
                                // Emulate only the actual head's coherent publication.
                                verdict.head.store(1, core::sync::atomic::Ordering::Release);
                                unsafe { verdict.run() }.unwrap();
                                assert_eq!(window.verdict_keep(), matched + 1);
                                assert_eq!(verdict.done.load(core::sync::atomic::Ordering::Acquire), 1);
                                let records: Vec<_> = window.commit_cpu[..rows as usize + 2].iter().map(|word| unsafe { word.get().read() }).collect();
                                assert_eq!(&records[..2], &[matched as i32 + 1, matched as i32]);
                                for (i, &position) in records[2..].iter().enumerate() {
                                    assert_eq!(position, if i <= matched as usize { 4096 + i as i32 } else { -1 });
                                }
                            }
                            unsafe { window.prepare_verdict(Some(false), model.image().description().vocab, [None; crate::flash::runtime::MAX_WINDOW]) };
                            unsafe { window.targets[0].get().write(model.image().description().vocab as i32) };
                            assert!(matches!(unsafe { (&*window.verdict).run() }, Err(Error::Invalid)));
                            // Releasing a failed worker leaves safe full-row records;
                            // the failed Step retains the pre-body recovery state.
                            assert_eq!(window.verdict_keep(), rows);
                            assert_eq!(unsafe { &*window.verdict }.done.load(core::sync::atomic::Ordering::Acquire), 1);
                            unsafe { window.prepare_verdict(Some(true), model.image().description().vocab, [None; crate::flash::runtime::MAX_WINDOW]) };
                            unsafe { (&*window.verdict).run() }.unwrap();
                            assert_eq!(window.verdict_keep(), rows);
                            let records: Vec<_> = window.commit_cpu.iter().map(|word| unsafe { word.get().read() }).collect();
                            let mut seeds = vec![17u32; rows as usize];
                            let destinations = core::array::from_fn(|row| {
                                (row < rows as usize).then(|| unsafe { seeds.as_mut_ptr().add(row) })
                            });
                            for (row, target) in window.targets[..rows as usize].iter().enumerate() {
                                unsafe { target.get().write(7 + row as i32) };
                            }
                            unsafe { window.prepare_verdict(None, model.image().description().vocab, destinations) };
                            unsafe { (&*window.verdict).run() }.unwrap();
                            assert_eq!(seeds, (7..7 + rows).collect::<Vec<_>>());
                            assert_eq!(records, window.commit_cpu.iter().map(|word| unsafe { word.get().read() }).collect::<Vec<_>>());
                            seeds.fill(17);
                            unsafe { window.targets[rows as usize - 1].get().write(model.image().description().vocab as i32) };
                            unsafe { window.prepare_verdict(None, model.image().description().vocab, destinations) };
                            assert!(matches!(unsafe { (&*window.verdict).run() }, Err(Error::Invalid)));
                            assert!(seeds.iter().all(|&token| token == 17));
                            assert_eq!(unsafe { &*window.verdict }.done.load(core::sync::atomic::Ordering::Acquire), 1);
                            assert_eq!(records, window.commit_cpu.iter().map(|word| unsafe { word.get().read() }).collect::<Vec<_>>());
                        }
                        if self_commit {
                            let mut seed = 17u32;
                            let mut destinations = [None; crate::flash::runtime::MAX_WINDOW];
                            destinations[0] = Some(&mut seed as *mut u32);
                            unsafe { window.targets[0].get().write(7) };
                            unsafe { window.prepare_verdict(Some(true), model.image().description().vocab, destinations) };
                            unsafe { (&*window.verdict).run() }.unwrap();
                            assert_eq!(seed, 7);
                            seed = 17;
                            unsafe { window.targets[0].get().write(model.image().description().vocab as i32) };
                            unsafe { window.prepare_verdict(Some(true), model.image().description().vocab, destinations) };
                            assert!(matches!(unsafe { (&*window.verdict).run() }, Err(Error::Invalid)));
                            assert_eq!(seed, 17);
                            assert_eq!(unsafe { &*window.verdict }.done.load(core::sync::atomic::Ordering::Acquire), 1);
                        }
                        assert!(matches!(window.layer(layout.layers), Err(Error::Invalid)));
                        assert!(matches!(
                            window.head_buffer(MAX_BUFFERS as u32),
                            Err(Error::Invalid)
                        ));
                    }
                }
                for (tokens, commit) in [(&[][..], false), (&[17, 18][..], true), (&[u32::MAX][..], false)] {
                    assert!(matches!(
                        unsafe {
                            NativeWindowFrame::initialize(
                                layout,
                                &model,
                                tokens,
                                0,
                                commit,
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
                            core::slice::from_raw_parts_mut(cpu, layout.host.size()),
                            full(&host),
                            MappedRange::new(&device, 0, layout.device.size() as u64 - 1),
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
