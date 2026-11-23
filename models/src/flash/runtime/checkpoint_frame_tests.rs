// SPDX-License-Identifier: MIT
use super::*;
extern crate std;
use modelos_core::memory::{Kind, Range, Tier};
use std::{
    alloc::{alloc, dealloc, Layout},
    vec,
};
#[path = "../../../../tests/support/gpu_program.rs"]
mod support;

#[test]
fn charged_conversation_slots_preserve_payload_and_stage_only_metadata() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = crate::flash::runtime::tests::physical_parts().unwrap();
            let model = Model::parse(&data).unwrap();
            let layout = model.conversation_layout().unwrap();
            assert_eq!(ConversationLayout::SLOTS, 7);
            let (outer, offset) = Layout::from_size_align(4096, 256)
                .unwrap()
                .extend(layout.storage)
                .unwrap();
            let allocation =
                Layout::from_size_align(outer.size().next_multiple_of(4096), 2 << 20).unwrap();
            let cpu = unsafe { alloc(allocation) };
            assert!(!cpu.is_null());
            let frame_cpu = unsafe { cpu.add(offset) };
            unsafe { cpu.write(0x7e) };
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
            let host = owner.map_object(object, 0xdb00000000);
            let mapped =
                MappedRange::new(&host, offset as u64, layout.storage.size() as u64).unwrap();
            // Codec sentinels only. No tensor payload is initialized or emulated.
            for slot in layout.slots {
                unsafe {
                    frame_cpu.add(slot.payload.offset as usize).write(0xa5);
                    frame_cpu
                        .add((slot.payload.offset + slot.payload.bytes - 1) as usize)
                        .write(0x5a);
                }
            }
            assert!(unsafe {
                layout.initialize(
                    core::slice::from_raw_parts_mut(frame_cpu, layout.storage.size() - 1),
                    mapped,
                )
            }
            .is_err());
            let frame = unsafe {
                layout.initialize(
                    core::slice::from_raw_parts_mut(frame_cpu, layout.storage.size()),
                    mapped,
                )
            }
            .unwrap();
            assert_eq!(unsafe { cpu.read() }, 0x7e);
            let mut views = std::vec::Vec::new();
            for index in 0..ConversationLayout::SLOTS {
                let slot = layout.slots[index];
                assert!(unsafe { frame.tokens(index) }.unwrap().is_empty());
                assert_eq!(
                    unsafe { frame_cpu.add(slot.payload.offset as usize).read() },
                    0xa5
                );
                assert_eq!(
                    unsafe {
                        frame_cpu
                            .add((slot.payload.offset + slot.payload.bytes - 1) as usize)
                            .read()
                    },
                    0x5a
                );
                let tokens = vec![index as u32; 2048 + index];
                unsafe { frame.stage(index, &tokens) }.unwrap();
                assert_eq!(unsafe { frame.tokens(index) }.unwrap(), &tokens);
                let payload = frame.payload(index).unwrap();
                assert_eq!(payload.bytes(), layout.payload_bytes);
                assert_eq!(
                    payload.address(),
                    host.virtual_address() + offset as u64 + slot.payload.offset
                );
                assert_eq!(payload.mapping().object(), object);
                assert!(views
                    .iter()
                    .all(|&previous| !modelos_core::gpu::program::overlap(previous, payload)));
                views.push(payload);
            }
            let oversized = vec![0; layout.capacity as usize + 1];
            assert!(unsafe { frame.stage(0, &oversized) }.is_err());
            assert_eq!(unsafe { frame.tokens(0) }.unwrap().len(), 2048);
            assert!(frame.payload(ConversationLayout::SLOTS).is_err());
            assert!(unsafe { frame.tokens(ConversationLayout::SLOTS) }.is_err());
            drop(views);
            owner.retire(host);
            unsafe { dealloc(cpu, allocation) };
        })
        .unwrap()
        .join()
        .unwrap();
}
