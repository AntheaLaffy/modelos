// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use core::cell::RefCell;
use modelos_core::{
    memory::{Kind, Range, Tier},
    model::graph::{self, Resolved},
};
use std::{
    alloc::{alloc, dealloc},
    vec::Vec,
};
#[path = "../../../../tests/support/flash_catalogue.rs"]
mod catalogue;
#[path = "../../../../tests/support/gpu_program.rs"]
mod support;

#[derive(Default)]
struct Trace(RefCell<Vec<(std::string::String, Vec<Resolved>)>>);
impl Trace {
    fn emit(&self, op: &str, _: u32, rows: u32, o: &[Resolved]) -> Result<()> {
        assert_eq!(rows, 1);
        self.0.borrow_mut().push((op.into(), o.to_vec()));
        Ok(())
    }
}
fn full(m: &Mapping) -> MappedRange<'_> {
    MappedRange::new(m, 0, m.bytes()).unwrap()
}

#[test]
fn charged_mtp_records_dense_setup_chain_ports_and_counter_copy_use_original_conventions() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = crate::flash::runtime::tests::physical_parts().unwrap();
            let mut model = Model::parse(&data).unwrap();
            model.prompt = crate::flash::Prompt::parse(catalogue::load()).unwrap();
            for (capacity, position) in [(64, 0), (64, 63), (8192, 4096)] {
                let l = NativeMtpLayout::new(&model, 80, capacity, 4).unwrap();
                let allocation =
                    Layout::from_size_align(l.host.size().next_multiple_of(4096), 2 << 20).unwrap();
                let cpu = unsafe { alloc(allocation) };
                assert!(!cpu.is_null());
                let mut owner = support::Owner::new();
                let physical = Range {
                    address: cpu as u64,
                    bytes: allocation.size() as u64,
                };
                owner.memory.add_range(Tier::Ram, physical).unwrap();
                let id = owner
                    .memory
                    .import(Kind::Program, Tier::Ram, physical)
                    .unwrap();
                let host = owner.map_object(id, 0xd300000000);
                let device = owner.map(0xd400000000, l.device.size() as u64);
                let raw = owner.map(0xd500000000, u64::from(l.wide) * 4);
                let w = model.prompt().weights();
                let g = w.geometry().unwrap();
                let start = w
                    .draft_tensor(crate::flash::mtp::tensor::EMBEDDING)
                    .unwrap()
                    .native;
                let end = w
                    .draft_tensor(crate::flash::mtp::tensor::HIDDEN_NORM)
                    .unwrap()
                    .data
                    + u64::from(l.wide) * 4;
                let weights = owner.map(start, end - start);
                let maps = [&weights, &host, &device, &raw];
                let work = Work {
                    handle: modelos_core::Handle {
                        slot: 0,
                        generation: 1,
                    },
                    request: 1,
                    position,
                    token: 42,
                    count: 1,
                };
                let frame = unsafe {
                    l
                        .initialize(
                            &model,
                            core::slice::from_raw_parts_mut(cpu, l.host.size()),
                        )
                        .unwrap();
                    NativeMtpFrame::bind(
                        l,
                        &model,
                        work,
                        3,
                        core::slice::from_raw_parts(cpu.cast(), l.host.size()),
                        full(&host),
                        full(&device),
                    )
                }
                .unwrap();
                assert_eq!(frame.work(), &[work]);
                assert_eq!((frame.graph().buffers(), frame.graph().stages()), (49, 38));
                let input = frame.seed_input(full(&raw)).unwrap();
                let places = frame.places(&model, &maps, input).unwrap();
                let read = |r: MappedRange<'_>, n: usize| unsafe {
                    core::slice::from_raw_parts(
                        cpu.add((r.address() - host.virtual_address()) as usize)
                            .cast::<i32>(),
                        n,
                    )
                };
                let steps = range(
                    frame.host,
                    Span {
                        offset: l.records.offset + 4,
                        bytes: 16,
                    },
                )
                .unwrap();
                assert_eq!(
                    read(steps, 4),
                    &[
                        position as i32,
                        (position + 1) as i32,
                        ((position + 1) / 4) as i32,
                        (position + 1) as i32
                    ]
                );
                let positions = range(
                    frame.host,
                    Span {
                        offset: l.records.offset + 20,
                        bytes: u64::from(g.heads) * 4,
                    },
                )
                .unwrap();
                assert!(read(positions, g.heads as usize)
                    .iter()
                    .all(|&n| n == position as i32));
                assert_eq!(read(range(frame.host, l.bounds).unwrap(), 4), &[0, 1, 0, 4]);
                assert_eq!(
                    places.live(0, V::MTP_NEXT_TOKENS).unwrap(),
                    (input.token.address(), 4)
                );
                assert_eq!(
                    places.live(0, V::MTP_RESIDUAL).unwrap(),
                    (raw.virtual_address(), u64::from(l.wide) * 4)
                );
                assert!(places.live(0, V::MTP_INPUT).is_err());
                let trace = Trace::default();
                graph::compose(
                    frame.graph(),
                    &places,
                    0..1,
                    u32::MAX,
                    1,
                    frame.arena().unwrap().address(),
                    core::convert::identity,
                    |op, layer, rows, operands| trace.emit(op, layer, rows, operands),
                )
                .unwrap();
                let calls = trace.0.borrow();
                assert_eq!(calls[0].0, "mtp_identity");
                assert_eq!(calls[0].1[0].value, u64::from(capacity));
                assert_eq!(calls[0].1[1].bytes, u64::from(capacity) * 4);
                assert_eq!(calls[1].0, "mtp_identity");
                assert_eq!(calls[1].1[0].value, 4);
                assert_ne!(calls[0].1[1].value, calls[1].1[1].value);
                let copy = frame.counter_copy().unwrap()[0];
                assert_eq!(copy.2, 4);
                assert_eq!(calls.last().unwrap().0, "native_mtp_head_tail");
                assert_eq!(copy.1, calls.last().unwrap().1[4].value);
                assert_eq!(
                    unsafe {
                        cpu.add((copy.0 - host.virtual_address()) as usize)
                            .cast::<u32>()
                            .read()
                    },
                    0
                );
                let chain = frame.chain_input().unwrap();
                assert_eq!(chain.residual.bytes(), u64::from(l.wide) * 4);
                assert_eq!(chain.token.bytes(), 4);
                let chained = frame.places(&model, &maps, chain).unwrap();
                assert_eq!(
                    chained.live(0, V::MTP_RESIDUAL).unwrap().0,
                    chain.residual.address()
                );
                assert_eq!(
                    chained.live(0, V::MTP_NEXT_TOKENS).unwrap().0,
                    chain.token.address()
                );
                assert_eq!(
                    places.live(0, V::NATIVE_MTP_NEXT_RESIDUAL).unwrap().0,
                    chain.residual.address()
                );
                assert_eq!(
                    places.live(0, V::NATIVE_MTP_NEXT_TOKEN).unwrap().0,
                    chain.token.address()
                );
                assert!(frame.places(&model, &maps[..1], input).is_ok()); // tensor view construction, not a retention receipt
                assert!(frame.places(&model, &maps[1..], input).is_err());
                assert!(unsafe { frame.output(l.outputs) }.is_err());
                drop(calls);
                let frame = if position + 1 < capacity {
                    // Codec sentinels only: no device arithmetic or generated
                    // token is emulated. Advancing preserves earlier slots.
                    unsafe {
                        cpu.add(l.result.offset as usize)
                            .cast::<u32>()
                            .write(0xdeadbeef);
                        cpu.add(l.probability.offset as usize)
                            .cast::<u32>()
                            .write(0x3f400000);
                    }
                    unsafe { frame.collect_output(0) }.unwrap();
                    assert!(unsafe { frame.collect_output(l.outputs) }.is_err());
                    let next = unsafe {
                        frame.advance(
                            &model,
                            Work {
                                position: position + 1,
                                ..work
                            },
                            1,
                        )
                    }
                    .unwrap();
                    assert_eq!(next.work()[0].position, position + 1);
                    assert_eq!(unsafe { next.output(0) }.unwrap().0, 0xdeadbeef);
                    assert_eq!(unsafe { next.output(0) }.unwrap().1.to_bits(), 0x3f400000);
                    let trace = Trace::default();
                    let places = next
                        .places(&model, &maps, next.chain_input().unwrap())
                        .unwrap();
                    graph::compose(
                        next.graph(),
                        &places,
                        0..1,
                        u32::MAX,
                        1,
                        next.arena().unwrap().address(),
                        core::convert::identity,
                        |op, layer, rows, operands| trace.emit(op, layer, rows, operands),
                    )
                    .unwrap();
                    assert_eq!(trace.0.borrow().last().unwrap().1[0].value, 0);
                    // The logical output slot is owner data, never a recorded scalar.
                    next
                } else {
                    frame
                };
                drop(frame);
                for (bad, draft) in [
                    (Work { count: 2, ..work }, 0),
                    (
                        Work {
                            position: capacity,
                            ..work
                        },
                        0,
                    ),
                    (
                        Work {
                            token: model.image().description().vocab,
                            ..work
                        },
                        0,
                    ),
                    (work, l.outputs),
                ] {
                    assert!(unsafe {
                        NativeMtpFrame::bind(
                            l,
                            &model,
                            bad,
                            draft,
                            core::slice::from_raw_parts(cpu.cast(), l.host.size()),
                            full(&host),
                            full(&device),
                        )
                    }
                    .is_err());
                }
                assert!(unsafe {
                    NativeMtpFrame::bind(
                        l,
                        &model,
                        work,
                        0,
                        core::slice::from_raw_parts(cpu.add(1).cast(), l.host.size()),
                        full(&host),
                        full(&device),
                    )
                }
                .is_err());
                owner.retire(weights);
                owner.retire(raw);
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
fn native_target_rows_bind_raw_residual_and_head_ids_in_shared_charged_storage() {
    use super::super::{NativeWindowFrame, NativeWindowLayout};
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = crate::flash::runtime::tests::physical_parts().unwrap();
            let mut model = Model::parse(&data).unwrap();
            model.prompt = crate::flash::Prompt::parse(catalogue::load()).unwrap();
            for (capacity, rows, positioned) in
                [(1, 1, false), (8, 3, false), (8, 8, false), (8, 3, true)]
            {
                let target_layout = NativeWindowLayout::new(&model, capacity).unwrap();
                let mtp_layout = NativeMtpLayout::new(&model, 80, 8192, 4).unwrap();
                let (host_layout, host_offset) =
                    target_layout.host.extend(mtp_layout.host).unwrap();
                let (device_layout, device_offset) =
                    target_layout.device.extend(mtp_layout.device).unwrap();
                let allocation =
                    Layout::from_size_align(host_layout.size().next_multiple_of(4096), 2 << 20)
                        .unwrap();
                let cpu = unsafe { alloc(allocation) };
                assert!(!cpu.is_null());
                let mut owner = support::Owner::new();
                let physical = Range {
                    address: cpu as u64,
                    bytes: allocation.size() as u64,
                };
                owner.memory.add_range(Tier::Ram, physical).unwrap();
                let id = owner
                    .memory
                    .import(Kind::Program, Tier::Ram, physical)
                    .unwrap();
                let host = owner.map_object(id, 0xd300000000);
                let device = owner.map(0xd400000000, device_layout.size() as u64);
                let target_host =
                    MappedRange::new(&host, 0, target_layout.host.size() as u64).unwrap();
                let target_device =
                    MappedRange::new(&device, 0, target_layout.device.size() as u64).unwrap();
                let mtp_host =
                    MappedRange::new(&host, host_offset as u64, mtp_layout.host.size() as u64)
                        .unwrap();
                let mtp_device = MappedRange::new(
                    &device,
                    device_offset as u64,
                    mtp_layout.device.size() as u64,
                )
                .unwrap();
                let tokens: Vec<_> = (0..rows).map(|i| 17 + i).collect();
                let position = 7;
                let positions: Vec<_> = if positioned {
                    std::vec![30, 31, 7]
                } else {
                    (position..position + rows).collect()
                };
                let target = unsafe {
                    let cpu = core::slice::from_raw_parts_mut(cpu, target_layout.host.size());
                    target_layout.initialize_graphs(&model, cpu).unwrap();
                    if positioned {
                        NativeWindowFrame::initialize_rows(
                            target_layout,
                            &model,
                            &tokens,
                            positions.iter().copied(),
                            false,
                            false,
                            cpu,
                            target_host,
                            target_device,
                        )
                    } else {
                        NativeWindowFrame::initialize(
                            target_layout,
                            &model,
                            &tokens,
                            position,
                            false,
                            false,
                            cpu,
                            target_host,
                            target_device,
                        )
                    }
                }
                .unwrap();
                let w = model.prompt().weights();
                let g = w.geometry().unwrap();
                let wide = u64::from(g.n) * u64::from(g.hc) * 4;
                let first = w
                    .draft_tensor(crate::flash::mtp::tensor::EMBEDDING)
                    .unwrap()
                    .native;
                let end = w
                    .draft_tensor(crate::flash::mtp::tensor::HIDDEN_NORM)
                    .unwrap()
                    .data
                    + wide;
                let weights = owner.map(first, end - first);
                let maps = [&weights, &host, &device];
                let raw = target.inputs().residual().unwrap();
                let ids = target.head_buffer(arch::decode_head_buffer::IDS).unwrap();
                let mixed = target.head_buffer(arch::decode_head_buffer::MIXED).unwrap();
                for row in 0..rows {
                    let (cell, input) = NativeMtpInput::from_target(&target, row).unwrap();
                    assert_eq!(cell, positions[row as usize]);
                    assert_eq!(target.inputs().position_at(row).unwrap(), cell);
                    assert_eq!(
                        input.residual.address(),
                        raw.address() + u64::from(row) * wide
                    );
                    assert_eq!(input.residual.bytes(), wide);
                    assert_eq!(input.token.address(), ids.address() + u64::from(row) * 4);
                    assert_eq!(input.token.bytes(), 4);
                    assert_ne!(input.residual.address(), mixed.address());
                    assert!(core::ptr::eq(input.residual.mapping(), &device));
                    assert!(core::ptr::eq(input.token.mapping(), &device));
                    let work = Work {
                        handle: modelos_core::Handle {
                            slot: 0,
                            generation: 1,
                        },
                        request: 1,
                        position: cell,
                        token: tokens[row as usize],
                        count: 1,
                    };
                    let mtp = unsafe {
                        mtp_layout
                            .initialize(
                                &model,
                                core::slice::from_raw_parts_mut(cpu.add(host_offset), mtp_layout.host.size()),
                            )
                            .unwrap();
                        NativeMtpFrame::bind(
                            mtp_layout,
                            &model,
                            work,
                            0,
                            core::slice::from_raw_parts(cpu.add(host_offset).cast(), mtp_layout.host.size()),
                            mtp_host,
                            mtp_device,
                        )
                    }
                    .unwrap();
                    let places = mtp.places(&model, &maps, input).unwrap();
                    assert_eq!(mtp.work()[0].position, cell);
                    assert_eq!(
                        places.live(0, V::MTP_RESIDUAL).unwrap(),
                        (input.residual.address(), wide)
                    );
                    assert_eq!(
                        places.live(0, V::MTP_NEXT_TOKENS).unwrap(),
                        (input.token.address(), 4)
                    );
                    let trace = Trace::default();
                    graph::compose(
                        mtp.graph(),
                        &places,
                        0..1,
                        (1 << arch::segment::MTP_SETUP) | (1 << arch::segment::MTP),
                        1,
                        mtp.arena().unwrap().address(),
                        core::convert::identity,
                        |op, layer, rows, operands| trace.emit(op, layer, rows, operands),
                    )
                    .unwrap();
                    let calls = trace.0.borrow();
                    assert_eq!(calls.len(), 16);
                    assert_eq!(calls.last().unwrap().0, "mtp_cache");
                    let copied = &calls.iter().find(|c| c.0 == "mtp_hidden").unwrap().1;
                    assert_eq!(copied[0].value, input.residual.address());
                    let tokens = &calls.iter().find(|c| c.0 == "mtp_inputs").unwrap().1;
                    assert_eq!(tokens[0].value, input.token.address());
                    assert!(!calls.iter().any(|c| c.0 == "native_mtp_head_tail"));
                }
                assert!(NativeMtpInput::from_target(&target, rows).is_err());
                assert!(NativeMtpInput::from_target(&target, u32::MAX).is_err());
                assert!(target.inputs().position_at(rows).is_err());
                owner.retire(weights);
                owner.retire(device);
                owner.retire(host);
                unsafe { dealloc(cpu, allocation) };
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
