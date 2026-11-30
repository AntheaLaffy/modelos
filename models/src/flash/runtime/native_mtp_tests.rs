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
