// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use crate::flash::runtime::NativeInputLayout;
use crate::flash::vocabulary as V;
use modelos_core::{
    memory::{Kind, Range, Tier}, model::graph::Places,
};
use std::{
    alloc::{alloc_zeroed, dealloc},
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
                let inputs = NativeInputLayout::new(&model, capacity).unwrap();
                let mut host_layout = layout.host;
                let input_host = append(&mut host_layout, inputs.host).unwrap();
                let mut device_layout = layout.device;
                let input_device = append(&mut device_layout, inputs.device).unwrap();
                let allocation =
                    Layout::from_size_align(host_layout.size().next_multiple_of(4096), 2 << 20)
                        .unwrap();
                let cpu = unsafe { alloc_zeroed(allocation) };
                assert!(!cpu.is_null());
                unsafe { layout.initialize(core::slice::from_raw_parts_mut(cpu, layout.host.size())) };
                assert!(unsafe { core::slice::from_raw_parts(cpu.add(layout.commit_host.offset as usize), layout.commit_host.bytes as usize) }.iter().all(|&byte| byte == 0));
                unsafe { inputs.initialize_graph(&model, core::slice::from_raw_parts_mut(cpu.add(input_host.offset as usize), input_host.bytes as usize)) }.unwrap();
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
                let device = owner.map(0xd600000000, device_layout.size() as u64);
                unsafe { layout.bind_mapping(cpu, full(&host), full(&device)); }
                let input = unsafe { NativeInputFrame::bind(inputs,
                    core::slice::from_raw_parts(cpu.add(input_host.offset as usize).cast(), input_host.bytes as usize),
                    full(&host).sub(input_host.offset, input_host.bytes),
                    full(&device).sub(input_device.offset, input_device.bytes)) };
                for rows in [1, 1, 3, 3, 8, 8, 3, 1, 8].into_iter().filter(|&n| n <= capacity) {
                    for self_commit in [false, true].into_iter().filter(|&c| !c || rows == 1) {
                        let tokens: Vec<u32> = (0..rows).map(|i| 17 + i).collect();
                        unsafe { cpu.add((layout.commit_host.offset + layout.commit_host.bytes - 4) as usize).cast::<i32>().write(-77); }
                        let window = unsafe {
                            NativeWindowFrame::initialize_rows(
                                &layout,
                                input.stage(&tokens, inputs.capacity, 4096..4096 + rows).unwrap(),
                                self_commit,
                                core::slice::from_raw_parts_mut(cpu, layout.host.size()),
                                full(&host),
                                full(&device),
                            )
                        }
                        .unwrap();
                        assert_eq!(window.inputs().rows(), rows);
                        assert_eq!(unsafe { window.commit_cpu.last().unwrap().get().read() }, -77);
                        let graph = window.ple();
                        let mut offsets = [0; MAX_BUFFERS];
                        graph.layout(rows, &mut offsets).unwrap();
                        for index in 0..graph.buffers() {
                            assert_eq!(span(window.ple_buffer(index).unwrap()), (
                                window.ple_arena().address() + offsets[index as usize],
                                graph.buffer_bytes(index, rows).unwrap(),
                            ));
                        }
                        assert!(matches!(window.ple_buffer(graph.buffers()), Err(Error::Invalid)));
                        let residual = window.inputs().residual().unwrap();
                        let mut prior_end = device.virtual_address();
                        let mut prior_host_end = host.virtual_address()
                            + (layout.parsed.offset + layout.parsed.bytes).next_multiple_of(256);
                        let mut gdn = 0;
                        let mut qsa = 0;
                        for layer in 0..layout.layers {
                            let frame = window.layer(layer).unwrap();
                            let arena = frame.arena();
                            assert!(arena.address() >= prior_end);
                            // The next layer follows the entire frame, including hidden/hits.
                            prior_end = arena.address() + frame.layout.device.size() as u64;
                            let keep = V::PlanPlaces::window(&Base, &window, Stage::Body { ids: (0, 0) })
                                .live(layer, V::GDN_KEEP).unwrap().0;
                            assert!(keep >= prior_host_end);
                            assert!(keep + 4 <= frame.host.address() + frame.layout.host.size() as u64);
                            prior_host_end =
                                frame.host.address() + frame.layout.host.size() as u64;
                            let places = V::PlanPlaces::window(&Base, &window, Stage::Body { ids: (0, 0) });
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
                                V::PlanPlaces::window(&Base, &window, Stage::Inputs)
                                    .live(layer, V::QSA_INDEX_STEPS)
                            );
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
                        let snapshots = window.ple_buffer(native_ple::decode_ple_buffer::SNAPSHOTS).unwrap();
                        assert_eq!(snapshots.bytes(), u64::from(rows) * 9 * 4 * 2560 * 4);
                        assert!(snapshots.address() >= window.ple_arena().address());
                        assert!(
                            snapshots.address() + snapshots.bytes()
                                <= window.ple_arena().address() + window.ple_arena().bytes()
                        );
                        let ple_inputs =
                            unsafe { window.inputs().prepare_ple_with(core::iter::repeat([33, 22]).take(rows as usize)) };
                        assert_eq!(ple_inputs.ple_rows.len(), rows as usize * 16);
                        let places = V::PlanPlaces::window(&Base, &window, Stage::Head);
                        let source = places.live(1, V::PLE_INPUT).unwrap();
                        assert_eq!(
                            ple_inputs.ple_output.as_ptr() as usize,
                            cpu as usize + (source.0 - host.virtual_address()) as usize
                        );
                        assert!(matches!(
                            window.ple_buffer(MAX_BUFFERS as u32),
                            Err(Error::Invalid)
                        ));
                        assert!(window.head_arena().address() >= prior_end);
                        assert!(
                            window.head_arena().address() + window.head_arena().bytes()
                                <= device.virtual_address() + layout.device.size() as u64
                        );
                        let readback = V::PlanPlaces::window(&Base, &window, Stage::Head)
                            .live(0, V::NATIVE_TARGET_IDS)
                            .unwrap();
                        assert_eq!(readback.1, u64::from(rows) * 4);
                        for row in 0..rows {
                            let (position, input) = super::super::NativeMtpInput::from_target(&window, row).unwrap();
                            assert_eq!((position, span(input.token)), (4096 + row, (readback.0 + u64::from(row) * 4, 4)));
                        }
                        assert!(
                            host.virtual_address() <= readback.0
                                && readback.0 + readback.1 <= host.virtual_address() + host.bytes()
                        );
                        for known in [None, Some(false), Some(true)] {
                            let mut seeds = [None; crate::flash::runtime::MAX_WINDOW];
                            let token = known.filter(|k| *k).map(|_| 29);
                            seeds[0] = Some((window.inputs().residual().unwrap().sub(0,4), token));
                            let data = unsafe { window.acceptance.cast::<u8>().add(core::mem::size_of::<Acceptance<'_>>()) };
                            let bytes = layout.acceptance.bytes as usize - core::mem::size_of::<Acceptance<'_>>();
                            unsafe { core::ptr::write_bytes(data.cast_mut(), 0x73, bytes); window.targets[0].get().write(37); }
                            unsafe { window.prepare_acceptance(known, seeds, None) };
                            let declaration = unsafe { &*window.acceptance };
                            assert_eq!(declaration.known, known);
                            if known != Some(false) { assert!(unsafe { core::slice::from_raw_parts(data, bytes) }.iter().all(|&byte| byte == 0x73)); }
                            assert_eq!(declaration.seeds[0].unwrap().0.address(), seeds[0].unwrap().0.address());
                            let selected = declaration.selectors[0] as usize;
                            assert_eq!(selected, if token.is_some() { capacity as usize } else { 0 });
                            assert_eq!(unsafe { window.targets[selected].get().read() }, token.unwrap_or(37) as i32);
                            if known == Some(false) && !self_commit {
                                let greedy = modelos_core::model::speculation::Greedy { batch: 1, width: capacity as usize, wide: false };
                                let table = unsafe { data.add((1+greedy.cells())*8).cast::<i32>() };
                                for column in 0..rows {
                                    let keep = column+1;
                                    let selected = unsafe { core::slice::from_raw_parts(table.add(column as usize*(capacity as usize+2)), rows as usize+2) };
                                    assert_eq!(&selected[..2], &[keep as i32,keep as i32-1]);
                                    for (i,&position) in selected[2..].iter().enumerate() {
                                        assert_eq!(position,if i<keep as usize { 4096+i as i32 } else { -1 });
                                    }
                                    // Original GPU indexed copy returns these bytes.
                                    for (cell,&value) in window.commit_cpu.iter().zip(selected) { unsafe { cell.get().write(value); } }
                                    assert_eq!(window.accepted_keep().unwrap(),keep);
                                }
                            }
                        }
                        for invalid in [-1,0,rows as i32+1] {
                            unsafe { window.commit_cpu[0].get().write(invalid); }
                            assert_eq!(window.accepted_keep(),Err(Error::Invalid));
                        }
                        for (row,target) in window.targets[..rows as usize].iter().enumerate() {
                            unsafe { target.get().write(7+row as i32); }
                        }
                        assert_eq!(unsafe { window.target_tokens(model.image().description().vocab) }.unwrap(),(7..7+rows).collect::<Vec<_>>());
                        for invalid in [-1,model.image().description().vocab as i32] {
                            unsafe { window.targets[rows as usize-1].get().write(invalid); }
                            assert!(matches!(unsafe { window.target_tokens(model.image().description().vocab) },Err(Error::Invalid)));
                        }
                        assert!(matches!(window.layer(layout.layers), Err(Error::Invalid)));
                    }
                }
                // An internal logical span does not revalidate allocated geometry;
                // the actual Mapping still retains the whole device frame.
                let backed = unsafe {
                    NativeWindowFrame::initialize_rows(
                        &layout, input.stage(&[17], inputs.capacity, 0..1).unwrap(), false,
                        core::slice::from_raw_parts_mut(cpu, layout.host.size()),
                        full(&host), MappedRange::new(&device, 0, layout.device.size() as u64 - 1),
                    )
                }.unwrap();
                assert_eq!(backed.layer(layout.layers - 1).unwrap().arena().mapping().object(), device.object());
                owner.retire(device);
                owner.retire(host);
                unsafe { dealloc(cpu, allocation) };
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
