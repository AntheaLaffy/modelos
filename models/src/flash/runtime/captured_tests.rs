// SPDX-License-Identifier: MIT
//! Original captured QMD order and the shared row/worker ABI, without a GPU.
extern crate std;
use super::*;
use crate::flash;
use core::{alloc::Layout, cell::UnsafeCell};
use modelos_core::{
    gpu::{entry::DriverWindows, launch::LocalStorage},
    memory::{Kind, Range, Tier},
};
use std::{
    alloc::{alloc_zeroed, dealloc},
    vec,
    vec::Vec,
};
#[path = "../../../../tests/support/gpu_program.rs"]
mod support;
use support::Owner;

#[test]
fn original_window_capture_keeps_its_order_and_reuses_the_current_row_owner() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = flash::runtime::tests::physical_parts_from(
                "/local-nvme/model-disks/g2-prefill-r1/flash-parts.raw",
            )
            .unwrap();
            let mut model = Model::parse(&data).unwrap();
            // This fixture combines preserved original captures with the current
            // native metadata, as a newly built dual-producer Image does.
            model.prompt = flash::Prompt::parse(catalogue::load()).unwrap();
            assert!(!model.composed_draft_declared().unwrap());
            let mut owner = Owner::new();
            let layout = NativeWindowLayout::new(&model, MAX_WINDOW as u32).unwrap();
            let allocation =
                Layout::from_size_align(layout.host.size().next_multiple_of(4096), 4096).unwrap();
            let cpu = unsafe { alloc_zeroed(allocation) };
            assert!(!cpu.is_null());
            unsafe {
                layout.initialize_graphs(
                    &model,
                    core::slice::from_raw_parts_mut(cpu, layout.host.size()),
                )
            }
            .unwrap();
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
            let commands = owner.map_in(Tier::Ram, 0xd700000000, (4 << 20) + (256 << 10));
            let maps: Vec<_> = [&host, &device, &commands].into_iter().collect();
            let slot = FlashSlot::device_less(Some(&model));
            for rows in [1, 8] {
                let tokens: Vec<_> = (0..rows).map(|i| 17 + i).collect();
                let window = unsafe {
                    NativeWindowFrame::initialize(
                        layout,
                        &model,
                        &tokens,
                        31,
                        rows == 1,
                        core::slice::from_raw_parts_mut(cpu, layout.host.size()),
                        modelos_core::memory::state::transfer::MappedRange::new(
                            &host,
                            0,
                            layout.host.size() as u64,
                        ),
                        modelos_core::memory::state::transfer::MappedRange::new(
                            &device,
                            0,
                            layout.device.size() as u64,
                        ),
                    )
                }
                .unwrap();
                unsafe {
                    window.prepare_verdict(
                        Some(false),
                        model.image().description().vocab,
                        [None; MAX_WINDOW],
                    )
                };
                let index = (0..model.image().graphs.count())
                    .find(|&i| {
                        model.image().graphs.get(i).is_ok_and(|t| {
                            t.kind() == modelos_core::image::TEMPLATE_WINDOW && t.rows() == rows
                        })
                    })
                    .unwrap();
                let batch = [Work {
                    handle: modelos_core::Handle { slot: 1 },
                    request: 1,
                    token: 17,
                    position: 31,
                    count: rows,
                }];
                let r = PromptRound {
                    batch: &batch,
                    banked: None,
                    device_plan: false,
                    captured: Some(index),
                    operands: &maps,
                    request: 0,
                    bank: 0,
                    rows,
                    position: 31,
                    inputs: None,
                    window: Some(window),
                    native_tail: None,
                    owned: true,
                    reset: false,
                    copies: [(0, 0, 0); MAX_COPIES],
                    copied: 0,
                    reset_at: 0,
                    phase: Phase::Body,
                    sequence: 1,
                    draft: None,
                    fronts: [const { None }; MAX_WINDOW],
                };
                let mut bytes = vec![0; 4 << 20];
                let mut push = vec![0; 32 << 10];
                let signal = UnsafeCell::new(0);
                let mapped = |offset, n| {
                    modelos_core::memory::state::transfer::MappedRange::new(&commands, offset, n)
                };
                let mut storage = Some(Storage {
                    descriptors: mapped(0, 4 << 20),
                    descriptor_source: None,
                    descriptor_bytes: &mut bytes,
                    push: mapped(4 << 20, (32 << 10) * 4),
                    push_words: &mut push,
                    signal: mapped((4 << 20) + (128 << 10), 4),
                    signal_cpu: &signal,
                    value: 91,
                    windows: DriverWindows {
                        local: 0x5000000000,
                        shared: 0x5800000000,
                    },
                    local: LocalStorage {
                        address: 0x6000000000,
                        bytes: 1 << 30,
                        bytes_per_thread: 2048,
                        tpc_slots: 512,
                    },
                    timing: None,
                    initialize_context: true,
                });
                let [head, _] = unsafe { window.verdict_flags() }.unwrap();
                let program = slot
                    .captured_window(
                        &r,
                        index,
                        &mut storage,
                        Key {
                            program: 1,
                            segment: rows,
                            bindings: 0,
                        },
                        &head,
                    )
                    .unwrap();
                let template = model.image().graphs.get(index).unwrap();
                let mut original: Vec<_> = (0..template.qmds())
                    .map(|i| (template.rank(i).unwrap(), template.qmd(i).unwrap().words))
                    .filter(|(_, q)| q[39] != 0 && q[40] & 0xffff != 0 && q[41] & 0xffff != 0)
                    .collect();
                original.sort_by_key(|(rank, _)| *rank);
                assert_eq!(program.recording().kernels as usize, original.len());
                assert_eq!(program.recording().copies, if rows == 1 { 4 } else { 5 });
                for ((_, expected), q) in
                    original.iter().zip(program.descriptor_bytes().chunks(512))
                {
                    for word in [32, 33, 39, 40, 41, 42, 43] {
                        assert_eq!(
                            u32::from_le_bytes(q[word * 4..word * 4 + 4].try_into().unwrap()),
                            expected[word]
                        );
                    }
                }
                let recorded = (
                    program.descriptor_bytes().to_vec(),
                    program.push_words().to_vec(),
                );
                let changed: Vec<_> = tokens.iter().map(|&t| t + 1).collect();
                let rebound = unsafe {
                    NativeWindowFrame::initialize(
                        layout,
                        &model,
                        &changed,
                        41,
                        rows == 1,
                        core::slice::from_raw_parts_mut(cpu, layout.host.size()),
                        modelos_core::memory::state::transfer::MappedRange::new(
                            &host,
                            0,
                            layout.host.size() as u64,
                        ),
                        modelos_core::memory::state::transfer::MappedRange::new(
                            &device,
                            0,
                            layout.device.size() as u64,
                        ),
                    )
                }
                .unwrap();
                assert_eq!(rebound.inputs().tokens(), changed);
                assert_eq!(program.descriptor_bytes(), recorded.0);
                assert_eq!(program.push_words(), recorded.1);
            }
            owner.retire(commands);
            owner.retire(device);
            owner.retire(host);
            unsafe { dealloc(cpu, allocation) };
        })
        .unwrap()
        .join()
        .unwrap();
}
