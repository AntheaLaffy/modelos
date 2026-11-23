// SPDX-License-Identifier: MIT
//! Source ABI/layout and actual Object/MMU aliases; no device math is run.
use super::*;
extern crate std;
use modelos_core::memory::{Kind, Range, Tier};
use std::{
    alloc::{alloc, dealloc},
    vec,
};
#[path = "../../../../../tests/support/gpu_program.rs"]
mod support;

fn geometry() -> WeightGeometry {
    WeightGeometry {
        layers: 48,
        n: 4096,
        hc: 4,
        lr: 32,
        s: 2,
        hk: 16,
        hv: 32,
        zv: 4096,
        conv: 4,
        experts: 512,
        top_k: 10,
        ff: 1024,
        heads: 32,
        kv_heads: 4,
        head_dim: 256,
        idx_heads: 32,
        idx_dim: 128,
        idx_top_k: 512,
        attention_interval: 4,
        rope_dims: 64,
        eps: 1e-6,
        rope_base: 1e6,
        ple_scale: 1,
        attn_scale: 1,
    }
}

#[test]
fn source_window_ports_use_one_charged_coherent_object_and_original_plan_offsets() {
    std::thread::Builder::new()
        .stack_size(8 << 20)
        .spawn(|| {
            let g = geometry();
            let layout = WindowPortsLayout::new(g, 8, 16, Some(4)).unwrap();
            assert_eq!(layout.pairs, 80);
            // Verifier::init's padded packed i32/u64 ABI, not a new table format.
            assert_eq!(
                layout.plan.map(|s| s.at),
                [0, 16, 340, 660, 984, 1624, 2264, 2592]
            );
            assert_eq!(
                layout.plan.map(|s| s.bytes),
                [16, 324, 320, 320, 640, 640, 324, 128]
            );
            assert_eq!(layout.roles[16].bytes, 5504);
            assert_eq!(layout.roles[17].bytes, 176); // S*(2+max_t)*4+16
            let allocation = Layout::from_size_align(
                (layout.storage.size() + 1024).next_multiple_of(4096),
                4096,
            )
            .unwrap();
            let cpu = unsafe { alloc(allocation) };
            assert!(!cpu.is_null());
            unsafe {
                core::ptr::write_bytes(cpu, 0xa7, allocation.size());
            }
            let mut owner = support::Owner::new();
            let physical = Range {
                address: cpu as u64,
                bytes: allocation.size() as u64,
            };
            owner.memory.add_range(Tier::Ram, physical).unwrap();
            let object = owner
                .memory
                .import(Kind::Tensor, Tier::Ram, physical)
                .unwrap();
            let mapping = owner.map_object(object, 0xee00000000);
            let cache = owner.map(0xef00000000, 2 << 20);
            let staging = owner.map(0xf000000000, 2 << 20);
            let mapped = MappedRange::new(&mapping, 512, layout.storage.size() as u64).unwrap();
            let mut initial = vec![-1; 48 * 512];
            initial[7] = 0;
            initial[513] = 1;
            let storage =
                unsafe { core::slice::from_raw_parts_mut(cpu.add(512), layout.storage.size()) };
            // A shorter supplied subview cannot be expanded into its parent.
            let short = MappedRange::new(&mapping, 512, mapped.bytes() - 1).unwrap();
            assert!(unsafe { layout.initialize(storage, short, &initial) }.is_err());
            assert!(storage.iter().all(|&b| b == 0xa7));
            assert!(
                unsafe { layout.initialize(storage, mapped, &initial[..initial.len() - 1]) }
                    .is_err()
            );
            assert!(storage.iter().all(|&b| b == 0xa7));
            let frame = unsafe { layout.initialize(storage, mapped, &initial) }.unwrap();
            assert_eq!(frame.mapped().mapping().object(), mapping.object());
            let roles = frame.roles();
            assert_eq!(roles.tok.bytes, 32);
            assert_eq!(roles.step.bytes, 128);
            assert_eq!(roles.pos.bytes, 8 * (32 + 4 + 32) * 4);
            assert_eq!(roles.commit.bytes, 56);
            assert_eq!(roles.out.bytes, 48);
            assert_eq!(roles.nf.bytes, 512);
            assert_eq!(roles.ymiss.bytes, 80 * 4096 * 4);
            for (i, role) in roles.iter().enumerate() {
                assert!(
                    role.va >= mapped.address()
                        && role.va + role.bytes <= mapped.address() + mapped.bytes()
                );
                assert_eq!(role.va % 64, 0);
                for before in roles.iter().take(i) {
                    assert!(
                        before.va + before.bytes <= role.va || role.va + role.bytes <= before.va
                    );
                }
                assert_eq!(unsafe { frame.host(*role).unwrap().read() }, 0);
            }
            let residency = frame.residency();
            assert_eq!((residency.layers, residency.experts), (48, 512));
            let table = unsafe {
                core::slice::from_raw_parts(
                    frame
                        .host(Role {
                            va: residency.va,
                            bytes: residency.bytes,
                        })
                        .unwrap()
                        .cast::<i32>(),
                    initial.len(),
                )
            };
            assert_eq!(table, initial);
            let plan = frame
                .plan(
                    modelos_core::model::Cache {
                        va: cache.virtual_address(),
                        blob: 4096,
                        slots: 2,
                    },
                    MappedRange::new(&staging, 0, staging.bytes()).unwrap(),
                    2,
                    128,
                )
                .unwrap();
            assert_eq!(
                plan.arrays.map(|p| p - roles.plan.va),
                [0, 16, 340, 660, 984, 1624, 2264, 2592]
            );
            assert_eq!(plan.staging, staging.virtual_address());
            assert_eq!(plan.cache_base, cache.virtual_address());
            assert_eq!((plan.cap, plan.staging_cap, plan.pcie_num), (80, 16, 128));
            // Typed record fixture: only immutable declarations are copied;
            // this exercises no Image admission or tensor computation.
            let mut template: Live = unsafe { core::mem::zeroed() };
            template.max_tokens = 8;
            template.top_k = 10;
            template.slots.count = 4;
            let live = unsafe { frame.bind_live(&template, plan) }.unwrap();
            assert_eq!(live.roles.tok.va, roles.tok.va);
            assert_eq!(live.plan.arrays, plan.arrays);
            assert_eq!(live.residency.va, residency.va);
            assert_eq!(live.slots.port_va, roles.commit_b.va);
            assert_eq!(live.slots.port_bytes, 176);
            assert_eq!(template.roles.tok.va, 0, "the input stays immutable");
            let at = live as *const Live as usize - cpu as usize;
            assert_eq!(at, 512 + layout.record.at);
            assert!(at + core::mem::size_of::<Live>() <= 512 + layout.storage.size());
            assert!(frame
                .plan(
                    modelos_core::model::Cache {
                        va: cache.virtual_address(),
                        blob: 4096,
                        slots: 2
                    },
                    MappedRange::new(&staging, 0, 4096).unwrap(),
                    2,
                    128
                )
                .is_err());
            assert!(frame
                .host(Role {
                    va: mapped.address() - 1,
                    bytes: 4
                })
                .is_err());
            assert!(frame
                .host(Role {
                    va: mapped.address() + mapped.bytes(),
                    bytes: 4
                })
                .is_err());
            unsafe {
                assert!(core::slice::from_raw_parts(cpu, 512)
                    .iter()
                    .all(|&b| b == 0xa7));
                assert!(core::slice::from_raw_parts(
                    cpu.add(512 + layout.storage.size()),
                    allocation.size() - 512 - layout.storage.size()
                )
                .iter()
                .all(|&b| b == 0xa7));
            }
            owner.retire(staging);
            owner.retire(cache);
            owner.retire(mapping);
            unsafe {
                dealloc(cpu, allocation);
            }
            // Solo source never calls init_slots: its batch commit port is absent.
            let solo = WindowPortsLayout::new(g, 1, 16, None).unwrap();
            assert_eq!(solo.roles[17].bytes, 0);
            let batch_one = WindowPortsLayout::new(g, 8, 16, Some(1)).unwrap();
            assert_eq!(batch_one.roles[17].bytes, 56);
        })
        .unwrap()
        .join()
        .unwrap();
}
