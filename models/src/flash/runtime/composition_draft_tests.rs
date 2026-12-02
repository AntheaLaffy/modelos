// SPDX-License-Identifier: MIT
//! Actual charged frame and mappings -> E-9 sub-batch Work/ports. No tensor
//! arithmetic, GPU submission or claim of a complete registered E-9 Image.
extern crate std;
use super::*;
use core::cell::RefCell;
use modelos_core::{
    memory::{Kind, Range, Tier},
    model::graph::{self, Resolved},
    Handle,
};
use std::{
    alloc::{alloc_zeroed, dealloc, Layout},
    vec,
    vec::Vec,
};
#[path = "../../../../tests/support/gpu_program.rs"]
mod support;

#[derive(Default)]
struct Walk(RefCell<Vec<(u32, Vec<Resolved>)>>);
impl Walk {
    fn emit(&self, op: &str, _: u32, rows: u32, operands: &[Resolved]) -> Result<()> {
        if op == "mtp_hc" {
            self.0.borrow_mut().push((rows, operands.to_vec()));
        }
        Ok(())
    }
}
#[test]
fn charged_e9_rows_skip_exact_cells_and_keep_a_three_row_tail() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = crate::flash::runtime::tests::physical_parts().unwrap();
            let model = Model::parse(&data).unwrap();
            let mut graph_bytes = vec![0; arch::GRAPH_BYTES];
            let used = arch::prompt_pass(&model, &mut graph_bytes).unwrap();
            let graph = Graph::parse(&graph_bytes[..used]).unwrap();
            let layout = CompositionLayout::new(&model, &graph, 170, 512).unwrap();
            let allocation =
                Layout::from_size_align(layout.frame.size().next_multiple_of(4096), 2 << 20)
                    .unwrap();
            let cpu = unsafe { alloc_zeroed(allocation) };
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
            let host = owner.map_object(object, 0xa400000000);
            let arena = owner.map(0xa800000000, layout.arena_bytes);
            let weights = model.prompt().weights();
            let start = weights.draft_tensor(mtp::tensor::EMBEDDING).unwrap().native;
            let end = weights.draft_tensor(mtp::tensor::HIDDEN_NORM).unwrap().data
                + u64::from(model.geometry().n) * u64::from(model.geometry().hc) * 4;
            let tensor_mapping = owner.map(start, end - start);
            let mappings = [&host, &arena, &tensor_mapping];
            {
                let mut frame = unsafe {
                    CompositionFrame::initialize(
                        layout,
                        core::slice::from_raw_parts_mut(cpu, layout.frame.size()),
                    )
                }
                .unwrap();
                unsafe {
                    frame.bind_mapping(
                        MappedRange::new(&host, 0, layout.frame.size() as u64),
                    )
                }
                .unwrap();
                let c = frame
                    .finish(
                        graph,
                        MappedRange::new(&arena, 0, layout.arena_bytes),
                    )
                    .unwrap();
                let sequence: Vec<_> = (0..300).collect();
                let original = Work {
                    handle: Handle {
                        slot: 0,
                    },
                    request: 7,
                    position: 17,
                    token: 17,
                    count: 260,
                };
                unsafe { c.prompt_inputs(&model, &sequence, original.position, original.count) }
                    .unwrap();
                let g = model.geometry();
                let mut offset = 0;
                for heads in [g.heads, g.kv_heads, g.idx_heads] {
                    let positions = unsafe { core::slice::from_raw_parts(
                        c.host_pointer(HostBuffer::QsaPositions).cast::<i32>().add(offset),
                        original.count as usize * heads as usize,
                    ) };
                    for (row, positions) in positions.chunks_exact(heads as usize).enumerate() {
                        assert!(positions.iter().all(|&position| position == 17 + row as i32));
                    }
                    offset += layout.capacity as usize * heads as usize;
                }
                let options = mtp::Options {
                    hidden_per_stream: false,
                    rotate_cache: true,
                };
                let mut draft =
                    unsafe { c.draft_round(&model, original, 18, options, Some((65, 4))) }
                        .unwrap()
                        .unwrap();
                assert_eq!(draft.capacity(), 128);
                let worker = unsafe { c.host_pointer(HostBuffer::MtpBatch).add(arch::GRAPH_BYTES) };
                let worker_bytes = core::mem::size_of::<crate::flash::runtime::PromptBody<'_>>();
                unsafe { core::ptr::write_bytes(worker, 0x73, worker_bytes) };
                let mut retained = Vec::new();
                let mut graph_size = None;
                for (first, rows, setup) in [(1, 128, true), (129, 128, false), (257, 3, false)] {
                    let batch = draft.next().unwrap();
                    assert_eq!(
                        batch,
                        mtp::Batch {
                            first,
                            rows,
                            position: 17 + first
                        }
                    );
                    // The real Image tensor records resolve against retained
                    // mappings; the fixture executes no tensor arithmetic.
                    // Rebinding row data needs no tensor discovery on replay.
                    assert!(unsafe { draft.prepare(batch, &model, &[]) }.is_ok());
                    let prepared = unsafe { draft.prepare(batch, &model, &mappings) }.unwrap();
                    assert_eq!(
                        prepared.work,
                        [Work {
                            position: 17 + first,
                            token: 18 + first,
                            count: rows,
                            ..original
                        }]
                    );
                    let slot = layout.host(HostBuffer::MtpBatch);
                    let binding = ((first - 1) / draft.capacity()) as usize;
                    let work_at = slot.offset as usize + arch::GRAPH_BYTES + worker_bytes
                        + binding * (core::mem::size_of::<Work>() + 16);
                    assert_eq!(prepared.work.as_ptr() as usize, unsafe { cpu.add(work_at) }
                        as usize);
                    let bounds = unsafe {
                        core::slice::from_raw_parts(
                            cpu.add(work_at + core::mem::size_of::<Work>())
                                .cast::<i32>(),
                            4,
                        )
                    };
                    assert_eq!(bounds, [0, rows as i32, 0, (rows * 4) as i32]);
                    let (tokens, bytes) = prepared.live(0, vocabulary::MTP_NEXT_TOKENS).unwrap();
                    assert_eq!(
                        tokens,
                        c.host(HostBuffer::MtpRecords).unwrap().address() + u64::from(first) * 4
                    );
                    assert_eq!(bytes, u64::from(rows) * 4);
                    let heads = model.geometry().kv_heads as usize;
                    let record_offset = (first - 1) as usize * (heads + 5) * 4;
                    let records = unsafe { core::slice::from_raw_parts(
                        c.host_pointer(HostBuffer::MtpRows).add(record_offset).cast::<i32>(), rows as usize * (heads + 5),
                    ) };
                    let record_base = c.host(HostBuffer::MtpRows).unwrap().address() + record_offset as u64;
                    assert_eq!(prepared.live(0, vocabulary::NATIVE_WINDOW_STEPS).unwrap(),
                        (record_base + u64::from(rows) * 4, u64::from(rows) * 16));
                    assert_eq!(prepared.live(0, vocabulary::NATIVE_WINDOW_POSITIONS).unwrap(),
                        (record_base + u64::from(rows) * 20, u64::from(rows) * heads as u64 * 4));
                    for row in 0..rows as usize {
                        assert_eq!(records[rows as usize + row * 4], batch.position as i32 + row as i32);
                        assert!(records[rows as usize * 5 + row * heads..][..heads]
                            .iter().all(|&position| position == batch.position as i32 + row as i32));
                    }
                    let (raw, bytes) = prepared.live(0, vocabulary::MTP_RESIDUAL).unwrap();
                    let residual = c.buffer(arch::buffer::RESIDUAL, 260).unwrap();
                    assert_eq!(raw, residual.address() + u64::from(first) * 40960);
                    assert_eq!(bytes, u64::from(rows) * 40960);
                    assert_eq!(
                        prepared.arena.address(),
                        c.device(DeviceBuffer::StreamRing).unwrap().address()
                    );
                    assert_eq!(
                        prepared.live(0, vocabulary::MTP_MMQ_FIXUP).unwrap().0,
                        c.device(DeviceBuffer::Fixup).unwrap().address()
                    );
                    let size = *graph_size.get_or_insert(prepared.arena.bytes());
                    assert_eq!(size, prepared.arena.bytes());
                    let graph_bytes = unsafe { core::slice::from_raw_parts_mut(c.host_pointer(HostBuffer::MtpBatch), arch::GRAPH_BYTES) };
                    let graph = prepared.record_graph(layout.units, graph_bytes).unwrap();
                    assert!(unsafe { core::slice::from_raw_parts(worker, worker_bytes) }.iter().all(|&byte| byte == 0x73));
                    let probe = Walk::default();
                    assert_eq!(
                        graph::compose(
                            &graph,
                            &prepared,
                            0..1,
                            prepared.segments,
                            rows,
                            prepared.arena.address(),
                            core::convert::identity,
                            |op, layer, rows, operands| probe.emit(op, layer, rows, operands),
                        )
                        .unwrap(),
                        if setup { 13 } else { 12 }
                    );
                    assert_eq!(probe.0.borrow()[0].0, rows);
                    retained.push(prepared);
                }
                assert!(draft.next().is_none());
                for (batch, (first, rows)) in retained.iter().zip([(1, 128), (129, 128), (257, 3)]) {
                    assert_eq!((batch.work[0].position, batch.work[0].count), (17 + first, rows));
                    let (address, bytes) = batch.live(0, vocabulary::MTP_BOUNDS).unwrap();
                    assert_eq!(bytes, 16);
                    let bounds = unsafe { core::slice::from_raw_parts(
                        cpu.add((address - host.virtual_address()) as usize).cast::<i32>(), 4,
                    ) };
                    assert_eq!(bounds, [0, rows as i32, 0, rows as i32 * 4]);
                }
                drop(retained);
                drop(draft);
                for rows in [1, 7, 63] {
                    unsafe { c.prompt_inputs(&model, &sequence, original.position, rows) }.unwrap();
                    let mut tail = unsafe {
                        c.draft_round(
                            &model,
                            Work {
                                count: rows,
                                ..original
                            },
                            0,
                            options,
                            None,
                        )
                    }
                    .unwrap()
                    .unwrap();
                    assert_eq!(tail.capacity(), 64);
                    let batch = tail.next().unwrap();
                    assert_eq!((batch.first, batch.rows, batch.position), (0, rows, 17));
                    assert!(tail.next().is_none());
                }
                assert!(
                    unsafe { c.draft_round(&model, original, 277, options, None) }
                        .unwrap()
                        .is_none()
                );
                assert!(matches!(
                    unsafe { c.draft_round(&model, original, 18, options, Some((2, 4))) },
                    Err(Error::Capacity)
                ));
            }
            owner.retire(tensor_mapping);
            owner.retire(arena);
            owner.retire(host);
            unsafe { dealloc(cpu, allocation) };
        })
        .unwrap()
        .join()
        .unwrap();
}
