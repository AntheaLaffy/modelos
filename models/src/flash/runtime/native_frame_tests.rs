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

#[test]
fn native_layout_charges_graph_commit_inputs_and_typed_host_buffers() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = crate::flash::runtime::tests::physical_parts().unwrap();
            let model = Model::parse(&data).unwrap();
            for layer in 0..model.experts().layers() {
                for capacity in [1, 3, 8] {
                    let l = NativeLayerLayout::new(&model, layer, capacity).unwrap();
                    let mut raw = [0; arch::GRAPH_BYTES];
                    let (n, _) = arch::decode_layer(&model, layer, false, false, &mut raw).unwrap();
                    let graph = Graph::parse(&raw[..n]).unwrap();
                    let mut offsets = [0; MAX_BUFFERS];
                    assert_eq!(graph.layout(capacity, &mut offsets).unwrap(), l.arena.bytes);
                    assert_eq!(l.arena.offset, 0);
                    assert!(l.hidden.offset >= l.arena.bytes);
                    assert!(l.hits.offset >= l.hidden.offset + l.hidden.bytes);
                    assert_eq!(l.hidden.bytes, u64::from(capacity) * 10 * 20 * 36);
                    assert_eq!(l.hits.bytes, u64::from(capacity) * 10 * 2560 * 4);
                    assert_eq!(
                        l.host(NativeHost::RouteIds).bytes,
                        u64::from(capacity) * 10 * 4
                    );
                    assert_eq!(
                        l.host(NativeHost::Input).bytes,
                        u64::from(capacity) * 2560 * 4
                    );
                    assert_eq!(l.host(NativeHost::Routed).bytes, l.hits.bytes);
                    assert_eq!(
                        l.host(NativeHost::Pointers).bytes,
                        u64::from(capacity) * 10 * 8
                    );
                    assert_eq!(
                        l.host(NativeHost::Starts).bytes,
                        (u64::from(capacity) * 10 + 1) * 4
                    );
                    let mut end = l.graph.offset + l.graph.bytes;
                    for span in l.fields {
                        assert_eq!(span.offset % 256, 0);
                        assert!(span.offset >= end);
                        end = span.offset + span.bytes;
                    }
                    assert!(end <= l.host.size() as u64);
                    for id in [
                        l.ports.combined,
                        l.ports.injection,
                        l.ports.expert_q81,
                        l.ports.route_ids,
                        l.ports.route_weights,
                    ]
                    .into_iter()
                    .chain(l.ports.gdn_commit.into_iter().flatten())
                    .chain(l.ports.qsa_commit.into_iter().flatten())
                    {
                        assert!(
                            offsets[id as usize] + graph.buffer_bytes(id, capacity).unwrap()
                                <= l.arena.bytes
                        );
                    }
                }
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
#[derive(Default)]
struct Trace(RefCell<Vec<(std::string::String, Vec<Resolved>)>>);
impl Trace {
    fn emit(&self, op: &str, _: u32, _: u32, o: &[Resolved]) -> Result<()> {
        self.0.borrow_mut().push((op.into(), o.to_vec()));
        Ok(())
    }
}
struct Base;
impl Places for Base {
    fn weight(&self, l: u32, r: u32) -> Result<(u64, u64)> {
        Ok((u64::from(l) * 4096 + u64::from(r) * 16, 16))
    }
    fn state(&self, g: u32) -> Result<(u64, u64)> {
        Ok((u64::from(g) * 4096, 4096))
    }
    fn live(&self, _: u32, r: u32) -> Result<(u64, u64)> {
        Ok((0xfc00000000 + u64::from(r) * 4096, 4096))
    }
}
#[test]
fn borrowed_native_frame_recomputes_active_rows_and_owns_no_source_readiness() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = crate::flash::runtime::tests::physical_parts().unwrap();
            let model = Model::parse(&data).unwrap();
            fn full(m: &modelos_core::gpu::page_tables::Mapping) -> MappedRange<'_> {
                MappedRange::new(m, 0, m.bytes()).unwrap()
            }
            for layer in [0, 3] {
                let mut owner = support::Owner::new();
                let residual = owner.map(0xc800000000, 8 * 4 * 2560 * 4);
                let previous = owner.map(0xc810000000, 8 * 2560 * 4);
                let injection = owner.map(0xc820000000, 8 * 4 * 4);
                let layout = NativeLayerLayout::new(&model, layer, 8).unwrap();
                let allocation =
                    Layout::from_size_align(layout.host.size().next_multiple_of(4096), 2 << 20)
                        .unwrap();
                let cpu = unsafe { alloc(allocation) };
                assert!(!cpu.is_null());
                let physical = Range {
                    address: cpu as u64,
                    bytes: allocation.size() as u64,
                };
                owner.memory.add_range(Tier::Ram, physical).unwrap();
                let object = owner
                    .memory
                    .import(Kind::Program, Tier::Ram, physical)
                    .unwrap();
                let host = owner.map_object(object, 0xd000000000 + u64::from(layer) * (64 << 20));
                let device = owner.map(
                    0xd800000000 + u64::from(layer) * (64 << 20),
                    layout.device.size() as u64,
                );
                for (rows, commit) in [(0, false), (9, false), (3, true)] {
                    assert!(matches!(
                        unsafe {
                            NativeLayerFrame::initialize(
                                layout,
                                &model,
                                rows,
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
                        NativeLayerFrame::initialize(
                            layout,
                            &model,
                            1,
                            true,
                            false,
                            core::slice::from_raw_parts_mut(cpu, layout.host.size()),
                            MappedRange::new(&host, 0, layout.host.size() as u64 - 4).unwrap(),
                            full(&device),
                        )
                    },
                    Err(Error::Capacity)
                ));
                for rows in [1, 3, 8] {
                    for hits in [false, true] {
                        let frame = unsafe {
                            NativeLayerFrame::initialize(
                                layout,
                                &model,
                                rows,
                                rows == 1,
                                hits,
                                core::slice::from_raw_parts_mut(cpu, layout.host.size()),
                                full(&host),
                                full(&device),
                            )
                        }
                        .unwrap();
                        assert_eq!(frame.rows, rows);
                        assert_eq!(
                            unsafe { frame.host_pointer(NativeHost::Keep).cast::<u32>().read() },
                            1
                        );
                        assert_eq!(
                            unsafe { frame.host_pointer(NativeHost::Count).cast::<u32>().read() },
                            0
                        );
                        let tables = frame.group_tables().unwrap();
                        assert_eq!(
                            tables.pointers.address(),
                            frame.host(NativeHost::Pointers).unwrap().address()
                        );
                        let work = frame.group_work(false, true).unwrap();
                        assert_eq!(
                            work.mixed.address(),
                            frame.buffer(layout.ports.expert_q81).unwrap().address()
                        );
                        assert_eq!(
                            work.output.address(),
                            if hits {
                                range(full(&device), layout.hits).unwrap().address()
                            } else {
                                frame.host(NativeHost::Routed).unwrap().address()
                            }
                        );
                        assert!(!work.mixed.overlaps(work.hidden));
                        assert!(!work.hidden.overlaps(work.output));
                        let places = frame.places(
                            &Base,
                            full(&residual),
                            Some((full(&previous), full(&injection))),
                        );
                        assert_eq!(places.weight(layer, 2), Base.weight(layer, 2));
                        assert_eq!(places.state(7), Base.state(7));
                        assert_eq!(
                            places.live(layer, V::QSA_INDEX_STEPS),
                            Base.live(layer, V::QSA_INDEX_STEPS)
                        );
                        let trace = Trace::default();
                        graph::compose(
                            frame.graph(),
                            &places,
                            layer..layer + 1,
                            u32::MAX,
                            rows,
                            frame.arena().unwrap().address(),
                            core::convert::identity,
                            |op, layer, rows, operands| trace.emit(op, layer, rows, operands),
                        )
                        .unwrap();
                        let calls = trace.0.borrow();
                        let find = |op: &str| &calls.iter().find(|(name, _)| name == op).unwrap().1;
                        assert_eq!(
                            find("route_readback")[1].value,
                            frame.host(NativeHost::RouteIds).unwrap().address()
                        );
                        assert_eq!(find("native_hc")[2].value, residual.virtual_address());
                        if layer > 1 {
                            assert_eq!(find("native_hc")[8].value, previous.virtual_address());
                            assert_eq!(find("native_hc")[9].value, injection.virtual_address());
                        }
                        assert_eq!(
                            find("native_expert_quantize")[1].value,
                            work.mixed.address()
                        );
                        assert_eq!(
                            find("native_combine")[0].value,
                            frame.host(NativeHost::Routed).unwrap().address()
                        );
                        if hits {
                            assert_eq!(find("native_combine")[5].value, work.output.address());
                            assert_eq!(
                                find("native_combine")[6].value,
                                frame.host(NativeHost::HitDestinations).unwrap().address()
                            );
                        }
                        let mut offsets = [0; MAX_BUFFERS];
                        frame.graph().layout(rows, &mut offsets).unwrap();
                        assert_eq!(
                            work.mixed.address(),
                            frame.arena().unwrap().address()
                                + offsets[layout.ports.expert_q81 as usize]
                        );
                        assert_eq!(
                            frame.buffer(layout.ports.combined).unwrap().bytes(),
                            u64::from(rows) * 2560 * 4
                        );
                        assert!(frame.buffer(u32::MAX).is_err());
                    }
                }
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
fn native_group_tables_reuse_original_expert_row_order_and_actual_blob_views() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            use crate::flash::{
                expert::ExpertBlob,
                native_moe::{Grouped, DeclaredGroups},
            };
            use support::Owner;
            let data = crate::flash::runtime::tests::physical_parts().unwrap();
            let mut model = Model::parse(&data).unwrap();
            model.prompt = crate::flash::Prompt::parse(catalogue::load()).unwrap();
            let layout = NativeLayerLayout::new(&model, 0, 8).unwrap();
            let allocation =
                Layout::from_size_align(layout.host.size().next_multiple_of(4096), 2 << 20)
                    .unwrap();
            let cpu = unsafe { alloc(allocation) };
            assert!(!cpu.is_null());
            let mut owner = Owner::new();
            let physical = Range {
                address: cpu as u64,
                bytes: allocation.size() as u64,
            };
            owner.memory.add_range(Tier::Ram, physical).unwrap();
            let object = owner
                .memory
                .import(Kind::Program, Tier::Ram, physical)
                .unwrap();
            let host = owner.map_object(object, 0xd000000000);
            let device = owner.map(0xd800000000, layout.device.size() as u64);
            let format = model.experts().format(0).unwrap();
            let sources = owner.map(0xb000000000, format.bytes * 3);
            fn full(m: &modelos_core::gpu::page_tables::Mapping) -> MappedRange<'_> {
                MappedRange::new(m, 0, m.bytes()).unwrap()
            }
            {
                let frame = unsafe {
                    NativeLayerFrame::initialize(
                        layout,
                        &model,
                        3,
                        false,
                        true,
                        core::slice::from_raw_parts_mut(cpu, layout.host.size()),
                        full(&host),
                        full(&device),
                    )
                }
                .unwrap();
                let cpu_rows = unsafe { frame.cpu_rows() };
                assert_eq!(cpu_rows.rows, 3);
                assert!(cpu_rows.slots.is_null());
                assert_eq!(
                    cpu_rows.ids,
                    unsafe { frame.host_pointer(NativeHost::RouteIds).cast::<i32>() }.cast_const()
                );
                assert_eq!(
                    cpu_rows.input,
                    unsafe { frame.host_pointer(NativeHost::Input).cast::<f32>() }.cast_const()
                );
                assert_eq!(cpu_rows.output, unsafe {
                    frame.host_pointer(NativeHost::Routed).cast::<f32>()
                });
                let ids = unsafe {
                    core::slice::from_raw_parts_mut(
                        frame.host_pointer(NativeHost::RouteIds).cast::<i32>(),
                        30,
                    )
                };
                for row in ids.chunks_exact_mut(10) {
                    for (rank, e) in row.iter_mut().enumerate() {
                        *e = rank as i32;
                    }
                }
                // CPU fixture only; actual transfers/publication remain the owner's.
                let blobs: Vec<_> = [1, 9]
                    .into_iter()
                    .enumerate()
                    .map(|(i, e)| unsafe {
                        ExpertBlob::after_transfer(
                            &model,
                            0,
                            e,
                            MappedRange::new(&sources, i as u64 * format.bytes, format.bytes)
                                .unwrap(),
                        )
                        .unwrap()
                    })
                    .collect();
                // Declaration precedes route-dependent data. The same full
                // source Object covers every subsequent table selection.
                let source_ranges = [full(&sources)];
                let groups = unsafe {
                    DeclaredGroups::new(&model, 0, 3, &source_ranges, frame.group_tables().unwrap())
                }.unwrap();
                let work = frame.group_work(false, true).unwrap();
                let maps = [&host, &device, &sources];
                let emit = || {
                    let mut calls = Vec::new();
                    model.native_grouped_calls(&groups, &work, &[], &maps, &mut |c| {
                        assert_eq!(c.grid[1], crate::flash::walk::prompt::GROUP as u32);
                        calls.push(c.parameters.to_vec());
                        Ok(())
                    }).unwrap();
                    calls
                };
                assert_eq!(unsafe { frame.host_pointer(NativeHost::Count).cast::<u32>().read() }, 0);
                // Even before routing, the unused source suffix cannot be
                // borrowed as an output of this fixed retained command.
                let mut alias = frame.group_work(false, true).unwrap();
                alias.hidden = MappedRange::new(&sources, format.bytes * 2, alias.hidden.bytes()).unwrap();
                assert!(model.native_grouped_calls(&groups, &alias, &[], &maps, &mut |_| {
                    panic!("unselected source alias emitted a launch")
                }).is_err());
                let cold = emit();
                assert_eq!(
                    unsafe { frame.write_group(&model, &blobs) }.unwrap(),
                    (2, 6)
                );
                let words = |id, n| unsafe {
                    core::slice::from_raw_parts(frame.host_pointer(id).cast::<i32>(), n)
                };
                assert_eq!(words(NativeHost::Starts, 3), [0, 3, 6]);
                assert_eq!(words(NativeHost::Tokens, 6), [0, 1, 2, 0, 1, 2]);
                assert_eq!(words(NativeHost::Destinations, 6), [1, 11, 21, 9, 19, 29]);
                assert_eq!(
                    words(NativeHost::HitDestinations, 6),
                    [1, 11, 21, 9, 19, 29]
                );
                assert_eq!(words(NativeHost::HitCount, 1), [6]);
                let pointers = unsafe {
                    core::slice::from_raw_parts(
                        frame.host_pointer(NativeHost::Pointers).cast::<u64>(),
                        2,
                    )
                };
                assert_eq!(
                    pointers,
                    [blobs[0].data().address(), blobs[1].data().address()]
                );
                let calls = emit();
                assert_eq!(calls, cold);
                assert_eq!(calls.len(), 2);
                let gu = crate::flash::record::<Grouped>(&calls[0], 0).unwrap();
                let down = crate::flash::record::<Grouped>(&calls[1], 0).unwrap();
                assert_eq!(
                    gu.entries,
                    frame.host(NativeHost::Tokens).unwrap().address()
                );
                assert_eq!(
                    down.entries,
                    frame.host(NativeHost::Destinations).unwrap().address()
                );
                assert_eq!(gu.input, work.mixed.address());
                assert_eq!(down.input, gu.output);
                assert_eq!(down.output, work.output.address());
                let second = [unsafe {
                    ExpertBlob::after_transfer(
                        &model,
                        0,
                        7,
                        MappedRange::new(&sources, format.bytes * 2, format.bytes).unwrap(),
                    )
                    .unwrap()
                }];
                assert_eq!(
                    unsafe { frame.write_group(&model, &second) }.unwrap(),
                    (1, 3)
                );
                assert_eq!(emit(), cold);
                assert_eq!(words(NativeHost::Starts, 2), [0, 3]);
                assert_eq!(words(NativeHost::HitCount, 1), [9]);
                assert_eq!(
                    words(NativeHost::HitDestinations, 9),
                    [1, 11, 21, 9, 19, 29, 7, 17, 27]
                );
                assert_eq!(unsafe { frame.write_group(&model, &[]) }, Ok((0, 0)));
                assert_eq!(words(NativeHost::Count, 1), [0]);
                assert_eq!(words(NativeHost::Starts, 1), [0]);
                assert_eq!(emit(), cold);
                assert_eq!(words(NativeHost::HitCount, 1), [9]);
                assert_eq!(words(NativeHost::HitDestinations, 9), [1, 11, 21, 9, 19, 29, 7, 17, 27]);
            }
            owner.retire(sources);
            owner.retire(device);
            owner.retire(host);
            unsafe { dealloc(cpu, allocation) };
        })
        .unwrap()
        .join()
        .unwrap();
}
