// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use modelos_core::memory::{Kind, Range, Tier};
use std::{
    alloc::{alloc, dealloc},
    vec,
    vec::Vec,
};
#[path = "../../../../tests/support/gpu_program.rs"]
mod support;

fn full(mapping: &Mapping) -> MappedRange<'_> {
    MappedRange::new(mapping, 0, mapping.bytes()).unwrap()
}

#[test]
fn native_activation_views_share_charged_objects_without_initializing_state() {
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(|| {
            let data = crate::flash::runtime::tests::physical_parts().unwrap();
            let model = Model::parse(&data).unwrap();
            let mut raw_graph = vec![0; crate::flash::arch::GRAPH_BYTES];
            let n = crate::flash::arch::prompt_pass(&model, &mut raw_graph).unwrap();
            let graph = Graph::parse(&raw_graph[..n]).unwrap();
            let composition = CompositionLayout::new(&model, &graph, 170, 2048).unwrap();
            let layout = NativeExecutionLayout::new(&model, composition).unwrap();
            assert_eq!(layout.composition.rows, model.prompt().chunk());
            assert_eq!(layout.window.capacity, 8);
            assert_eq!(
                u64::from(layout.mtp.capacity),
                model.image().description().context
            );
            assert!(layout.window_host.offset >= composition.frame.size() as u64);
            assert!(layout.window_device.offset >= composition.arena_bytes);
            assert!(layout.mtp_host.offset >= layout.window_host.offset + layout.window_host.bytes);
            assert!(
                layout.mtp_device.offset
                    >= layout.window_device.offset + layout.window_device.bytes
            );
            assert_eq!(layout.recovery.space.region_capacity, 38);
            assert!(
                layout.conversation_host.offset
                    >= layout.recovery_host.offset + layout.recovery_host.bytes
            );
            assert_eq!(
                layout.conversation_host.bytes,
                layout.conversation.storage.size() as u64
            );
            let allocation = Layout::from_size_align(
                layout.frame.size().next_multiple_of(4096),
                layout.frame.align(),
            )
            .unwrap();
            let cpu = unsafe { alloc(allocation) };
            assert!(!cpu.is_null());
            let sentinel = layout.recovery_host.offset as usize + layout.recovery.payload as usize;
            let conversation_sentinel =
                (layout.conversation_host.offset + layout.conversation_host.bytes - 4096) as usize;
            unsafe {
                cpu.add(sentinel).write(0xa7);
                cpu.add(conversation_sentinel).write(0x3c);
            }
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
            let host = owner.map_object(object, 0xb300000000);
            let device = owner.map(0xb400000000, layout.workspace.size() as u64);
            let host_range = MappedRange::new(&host, 0, layout.frame.size() as u64).unwrap();
            let mut args = unsafe {
                NativeExecutionArguments::initialize(
                    layout,
                    core::slice::from_raw_parts_mut(cpu, layout.frame.size()),
                )
            }
            .unwrap();
            assert!(args.finish(graph, full(&device)).is_err());
            let short = MappedRange::new(&host, 0, layout.frame.size() as u64 - 1).unwrap();
            assert!(unsafe { args.bind_mapping(short) }.is_err());
            unsafe { args.bind_mapping(host_range) }.unwrap();
            assert!(unsafe { args.bind_mapping(host_range) }.is_err());
            assert!(args.finish(graph, host_range).is_err());
            assert!(args
                .finish(
                    graph,
                    MappedRange::new(&device, 0, layout.workspace.size() as u64 - 1).unwrap()
                )
                .is_err());
            let (composition, native) = args.finish(graph, full(&device)).unwrap();
            assert_eq!(composition.layout().rows, model.prompt().chunk());
            assert_eq!(unsafe { cpu.add(sentinel).read() }, 0xa7);
            assert_eq!(unsafe { cpu.add(conversation_sentinel).read() }, 0x3c);
            let conversation = native.conversation();
            let recovery = native.recovery_range().unwrap();
            let last_payload = conversation.payload(ConversationLayout::SLOTS - 1).unwrap();
            assert!(
                last_payload.address() <= host.virtual_address() + conversation_sentinel as u64
            );
            assert!(
                host.virtual_address() + (conversation_sentinel as u64)
                    < last_payload.address() + last_payload.bytes()
            );
            let mut payloads = Vec::new();
            for slot in 0..ConversationLayout::SLOTS {
                assert!(unsafe { conversation.tokens(slot) }.unwrap().is_empty());
                let payload = conversation.payload(slot).unwrap();
                assert_eq!(payload.mapping().object(), object);
                assert_eq!(payload.bytes(), layout.recovery.space.payload_bytes);
                assert!(!modelos_core::gpu::program::overlap(payload, recovery));
                assert!(payloads
                    .iter()
                    .all(|&p| !modelos_core::gpu::program::overlap(payload, p)));
                payloads.push(payload);
            }
            for bank in 0..layout.banks {
                let record = unsafe { native.version_record(bank) }.unwrap();
                assert_eq!(unsafe { record.read() }, Version::default());
            }
            assert!(unsafe { native.version_record(layout.banks) }.is_err());
            for rows in [1, 3, 8] {
                let tokens: Vec<_> = (17..17 + rows).collect();
                let window =
                    unsafe { native.window(&model, &tokens, 2048, rows == 1, true) }.unwrap();
                assert_eq!(window.inputs().tokens(), tokens);
                assert_eq!(window.inputs().rows(), rows);
                assert_eq!(window.layout().capacity, layout.window.capacity);
                assert_eq!(window.inputs().arena().mapping().object(), device.object());
                let work = Work {
                    handle: modelos_core::resources::Handle {
                        slot: 1,
                        generation: 1,
                    },
                    request: 1,
                    position: 2048,
                    token: 17,
                    count: 1,
                };
                let mtp = unsafe { native.mtp(&model, work) }.unwrap();
                assert_eq!(mtp.work(), &[work]);
                assert_eq!(mtp.arena().unwrap().mapping().object(), device.object());
            }
            let raw = model.image().part(Part::State).unwrap().unwrap();
            let mut regions =
                vec![Region::default(); layout.recovery.space.region_capacity as usize];
            state::running_regions(raw, 2048, &mut regions).unwrap();
            let schema = model.slot_schema(0).unwrap();
            let states: Vec<_> = if schema.ranges() != 0 {
                (0..schema.ranges())
                    .map(|i| {
                        let r = schema.range(i).unwrap();
                        owner.map(r.selected, r.bytes)
                    })
                    .collect()
            } else {
                let tensors = &model.image().tensors;
                (0..tensors.maps())
                    .filter_map(|i| {
                        let a = tensors.alias(i).unwrap();
                        let b = tensors.bank(a.bank).unwrap();
                        regions
                            .iter()
                            .any(|r| {
                                [r.address, r.mirror]
                                    .into_iter()
                                    .any(|p| a.va <= p && p < a.va + b.bytes)
                            })
                            .then(|| owner.map(a.va, b.bytes))
                    })
                    .collect()
            };
            let mappings: Vec<_> = states.iter().collect();
            let bank = unsafe { BankBinding::after_activation(schema, &mappings) }.unwrap();
            for slot in [0, ConversationLayout::SLOTS - 1] {
                unsafe { conversation.stage(slot, &vec![7; 2048]) }.unwrap();
                for (direction, count) in [(Direction::Save, 38), (Direction::Restore, 50)] {
                    let plan =
                        unsafe { conversation.plan(&model, slot, &bank, &mappings, direction) }
                            .unwrap();
                    assert_eq!(plan.copy_count(), count);
                    assert_eq!(plan.payload_bytes(), layout.conversation.payload_bytes);
                }
            }
            for (direction, count) in [(Direction::Save, 38), (Direction::Restore, 50)] {
                let plan =
                    unsafe { native.recovery_plan(&model, &bank, 2048, &mappings, direction) }
                        .unwrap();
                assert_eq!(plan.copy_count(), count);
                assert_eq!(plan.payload_bytes(), layout.recovery.space.payload_bytes);
                let mut descriptors: Vec<_> = (0..plan.copy_count())
                    .map(|_| modelos_core::gpu::dma::DmaCopy {
                        source: 0,
                        destination: 0,
                        release: 0,
                        bytes: 0,
                        value: 0,
                    })
                    .collect();
                let recovery = native.recovery_range().unwrap();
                let release = MappedRange::new(
                    &host,
                    recovery.address() - host.virtual_address() + layout.recovery.release,
                    4,
                )
                .unwrap();
                assert_eq!(
                    plan.descriptors(&mut descriptors, release, 1).unwrap(),
                    count
                );
                assert!(descriptors.iter().all(|d| d.bytes != 0));
            }
            assert!(
                unsafe { native.recovery_plan(&model, &bank, 2048, &[], Direction::Save) }.is_err()
            );
            assert_eq!(unsafe { cpu.add(sentinel).read() }, 0xa7);
            assert_eq!(unsafe { cpu.add(conversation_sentinel).read() }, 0x3c);
            drop(bank);
            drop(mappings);
            drop(native);
            drop(composition);
            for state in states {
                owner.retire(state);
            }
            owner.retire(device);
            owner.retire(host);
            unsafe {
                dealloc(cpu, allocation);
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
