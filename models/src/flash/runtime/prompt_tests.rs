// SPDX-License-Identifier: MIT
//! Prompt continuation control on real CPU queues and retained mappings.
extern crate std;
#[path = "../../../../tests/support/gpu_program.rs"]
mod test_owner;
use super::*;
use modelos_core::{
    engine::{CpuKernels, CpuQueue},
    memory::{Kind, Range, Tier},
    model::graph::Graph,
    step::{Device, Rows, Status, Step},
};
use std::alloc::{alloc_zeroed, dealloc, Layout};
struct Source<'a>(&'a crate::flash::walk::Filler);
impl CpuKernels for Source<'_> {
    fn run(&mut self, kernel: u64, args: u64, _: Rows) -> Result<()> {
        assert_eq!(kernel, crate::flash::walk::PROMPT_SOURCE);
        // Same mailbox executed by Walk::run; no PLE payload, Expert
        // arithmetic or GPU result is supplied by this control fixture.
        unsafe { self.0.run_prompt_source(args) }
    }
}
#[test]
fn prompt_inputs_retire_on_the_same_step_without_publishing_an_unfinished_prefix() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = super::super::tests::physical_parts().expect("Workspace Flash parts");
            let model = Model::parse(&data).unwrap();
            let mut graph_bytes = std::vec![0; crate::flash::arch::GRAPH_BYTES];
            let n = crate::flash::arch::prompt_pass(&model, &mut graph_bytes).unwrap();
            let graph = Graph::parse(&graph_bytes[..n]).unwrap();
            let layout = CompositionLayout::new(&model, &graph, 170, 512).unwrap();
            let allocation =
                Layout::from_size_align(layout.frame.size().next_multiple_of(4096), 4096).unwrap();
            let cpu = unsafe { alloc_zeroed(allocation) };
            assert!(!cpu.is_null());
            let mut owner = test_owner::Owner::new();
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
            let mut frame = unsafe {
                CompositionFrame::initialize(
                    layout,
                    core::slice::from_raw_parts_mut(cpu, layout.frame.size()),
                )
            }
            .unwrap();
            unsafe {
                frame.bind_mapping(MappedRange::new(&host, 0, layout.frame.size() as u64).unwrap())
            }
            .unwrap();
            let mut composition = Some(
                frame
                    .finish(
                        graph,
                        MappedRange::new(&arena, 0, layout.arena_bytes).unwrap(),
                    )
                    .unwrap(),
            );
            let schema = model.slot_schema(0).unwrap();
            let maps: std::vec::Vec<_> = (0..schema.ranges())
                .map(|i| {
                    let r = schema.range(i).unwrap();
                    owner.map(r.selected, r.bytes)
                })
                .collect();
            let retained: std::vec::Vec<_> = maps.iter().collect();
            let bank =
                unsafe { modelos_core::image::BankBinding::after_activation(schema, &retained) }
                    .unwrap();
            let batch = [Work {
                handle: modelos_core::Handle {
                    slot: 0,
                    generation: 1,
                },
                request: 17,
                position: 1,
                token: 8,
                count: 2,
            }];
            let filler = crate::flash::walk::Filler::new();
            // Emulated pool assignment: only mapping publication is tested;
            // neither pool's payload is consumed or claimed initialized.
            let pool_a = owner.map_in(Tier::Ram, 0xf700000000, 8192);
            let pool_b = owner.map_in(Tier::Ram, 0xf710000000, 8192);
            let first = [&pool_a];
            let next = [&pool_b];
            let published = core::cell::Cell::new(&first[..]);
            for mode in 0..3 {
                published.set(&first);
                let requested = filler.state().requested;
                let mut slot = FlashSlot::device_less(73, &model);
                slot.filler = Some(&filler);
                unsafe { slot.bind_pool_mappings(&published) };
                slot.bind_composition(composition.take().unwrap());
                let mut banks = [None; MAX_REQUESTS];
                banks[0] = Some(&bank);
                slot.bind_state_banks(banks);
                slot.reserve(batch[0], &[7, 8, 9, 10, 11], 3).unwrap();
                // Bank ownership and committed values are emulated; no
                // preceding GPU execution is claimed by this test.
                let request = slot.requests[0].as_mut().unwrap();
                request.bank = Some(0);
                request.frontier = 1;
                let mut nodes = [Node {
                    device: 0,
                    op: Op::Cpu {
                        kernel: 0,
                        args: 0,
                        rows: Rows { first: 0, count: 0 },
                        producer: modelos_core::step::Producer::NONE,
                        release: modelos_core::step::Release::NONE,
                    },
                    after: &[],
                }];
                assert_eq!(slot.prepare_prompt(&batch, 91, &mut nodes), Ok(1));
                assert!(slot.round_open());
                assert!(!slot.is_idle());
                assert!(slot
                    .native
                    .as_ref()
                    .unwrap()
                    .operands
                    .iter()
                    .any(|&m| core::ptr::eq(m, &pool_a)));
                // Model-side publication writes the shared cell, without
                // borrowing Slot while the owner holds its Runtime port.
                let runtime: &mut dyn Runtime = &mut slot;
                published.set(&next);
                assert!(!runtime.is_idle());
                assert!(slot
                    .native
                    .as_ref()
                    .unwrap()
                    .operands
                    .iter()
                    .any(|&m| core::ptr::eq(m, &pool_a)));
                assert!(!slot
                    .native
                    .as_ref()
                    .unwrap()
                    .operands
                    .iter()
                    .any(|&m| core::ptr::eq(m, &pool_b)));
                assert_eq!(filler.state().requested, requested, "staging starts no I/O");
                let mut step = Step::<2>::open(91, &batch).unwrap();
                step.append(nodes[0]).unwrap();
                let mut output = [0xdeadbeef];
                // A drained foreign Step must not clear a staged source
                // whose actual accepted Op could still execute later.
                let mut foreign = Step::<2>::open(92, &batch).unwrap();
                foreign.cancel();
                assert_eq!(slot.retire(&foreign, &mut output, false), Err(Error::Stale));
                if mode == 0 {
                    step.cancel();
                } else {
                    let mut queue = CpuQueue::<1>::new();
                    let (mut device, mut worker) = queue.split().unwrap();
                    // Same descriptor, remapped to device 0 for this fixture's
                    // sole CPU port, while production uses the walk at 1.
                    let node = Node {
                        device: 0,
                        op: nodes[0].op,
                        after: &[],
                    };
                    step = Step::<2>::open(91, &batch).unwrap();
                    step.append(node).unwrap();
                    step.post_ready(&mut [&mut device]).unwrap();
                    assert_eq!(filler.state().requested, requested);
                    if mode == 1 {
                        step.cancel();
                        assert_eq!(step.status(), Status::Draining);
                    }
                    assert!(worker.run_one(&mut Source(&filler)));
                    assert!(!step.is_drained());
                    let done = device.poll().unwrap().unwrap();
                    step.complete(0, done).unwrap();
                    if mode == 2 {
                        // The input CPU Op really completed. A missing GPU
                        // registry makes the continuation fail before post;
                        // this is a failure case, never a completed prefix.
                        assert_eq!(slot.continue_round(91, 1, &mut nodes), Err(Error::State));
                        step.seal().unwrap();
                        assert_eq!(slot.retire(&step, &mut output, true), Err(Error::State));
                    }
                }
                assert!(step.is_drained());
                slot.retire(&step, &mut output, false).unwrap();
                assert_eq!(slot.requests[0].as_ref().unwrap().frontier, 1);
                assert_eq!(output, [0xdeadbeef]);
                assert!(slot.is_idle());
                assert!(!slot.round_open());
                published.set(&[]);
                // The same input mailbox can be used after actual drainage.
                let c = slot.composition.as_ref().unwrap();
                let inputs = unsafe { c.prompt_inputs(&model, &[7, 8, 9, 10], 1, 1) }.unwrap();
                let source = unsafe {
                    filler.prepare_prompt_inputs(&model, inputs.ple_rows, inputs.ple_output)
                }
                .unwrap();
                unsafe { filler.abandon_prompt_source(source) }.unwrap();
                composition = slot.composition.take();
            }
            drop(composition);
            drop(bank);
            drop(retained);
            owner.retire(pool_a);
            owner.retire(pool_b);
            for mapping in maps {
                owner.retire(mapping);
            }
            owner.retire(host);
            owner.retire(arena);
            unsafe { dealloc(cpu, allocation) };
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn current_placement_share_keeps_cold_sources_on_cpu_and_exact_miss_order() {
    let ids = [4, 1, 3, 2, 0, 4, 1, 2];
    // Resident 1/0 stay on GPU. Miss order is 4,3,2; only the last two
    // are eligible at share 192. Warm 4 must not replace cold 3 in it.
    let mut cpu = [false; 5];
    cpu_assignment(
        &ids,
        &mut cpu,
        192,
        16,
        |e| Ok([0, 1].contains(&e)),
        |e| [4, 2].contains(&e),
    )
    .unwrap();
    assert_eq!(cpu, [false, false, false, true, true]);
    cpu_assignment(&ids, &mut cpu, 0, 16, |e| Ok([0, 1].contains(&e)), |_| true).unwrap();
    assert_eq!(cpu, [false, false, true, true, true]);
    cpu_assignment(
        &ids,
        &mut cpu,
        256,
        1,
        |e| Ok([0, 1].contains(&e)),
        |_| true,
    )
    .unwrap();
    assert_eq!(cpu, [false, false, true, true, false]);
    assert_eq!(
        cpu_assignment(&[-1], &mut cpu, 0, 16, |_| Ok(false), |_| false),
        Err(Error::Invalid)
    );
    assert_eq!(
        cpu_assignment(&[5], &mut cpu, 0, 16, |_| Ok(false), |_| false),
        Err(Error::Invalid)
    );
}
