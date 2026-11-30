// SPDX-License-Identifier: MIT
//! Real charged native frames and the common recorder; no GPU arithmetic.
extern crate std;
use super::*;
use crate::flash::{
    self, arch,
    program::Registry,
    runtime::{NativeWindowFrame, NativeWindowLayout},
    vocabulary as V,
};
use core::{alloc::Layout, cell::UnsafeCell};
use modelos_core::{
    gpu::{
        entry::DriverWindows, execution::Key, launch::LocalStorage, page_tables::Mapping,
        program::Storage,
    },
    image::{BankBinding, FileRange, ProgramPayload},
    memory::{state::transfer::MappedRange, Kind, Range, Tier},
    model::graph::Places,
    Error, Handle, Work,
};
use std::{
    alloc::{alloc_zeroed, dealloc},
    vec::Vec,
};
#[path = "../../../tests/support/flash_catalogue.rs"]
mod catalogue;
#[path = "../../../tests/support/flash_registry.rs"]
mod flash_registry;
#[path = "../../../tests/support/gpu_program.rs"]
mod support;
use support::Owner;
struct Base;
impl Places for Base {
    fn weight(&self, _: u32, _: u32) -> modelos_core::Result<(u64, u64)> {
        Err(Error::Invalid)
    }
    fn state(&self, _: u32) -> modelos_core::Result<(u64, u64)> {
        Err(Error::Invalid)
    }
    fn live(&self, _: u32, _: u32) -> modelos_core::Result<(u64, u64)> {
        Err(Error::Invalid)
    }
}
fn full(m: &Mapping) -> MappedRange<'_> {
    MappedRange::new(m, 0, m.bytes()).unwrap()
}
fn state_maps(model: &flash::Model<'_>, owner: &mut support::Owner) -> Vec<Mapping> {
    let schema = model.slot_schema(0).unwrap();
    if schema.ranges() != 0 {
        return (0..schema.ranges())
            .map(|i| {
                let (_, address, bytes) = schema.range(i).unwrap();
                owner.map(address, bytes)
            })
            .collect();
    }
    let raw = model
        .image()
        .part(modelos_core::image::Part::State)
        .unwrap()
        .unwrap();
    let mut regions = Vec::new();
    flash::state::visit_access_regions(raw, |_, r| {
        regions.push(r);
        Ok(())
    })
    .unwrap();
    let t = &model.image().tensors;
    (0..t.maps())
        .filter_map(|i| {
            let a = t.alias(i).unwrap();
            let b = t.bank(a.bank).unwrap();
            regions
                .iter()
                .any(|r| a.va <= r.address && r.address < a.va + b.bytes)
                .then(|| owner.map(a.va, b.bytes))
        })
        .collect()
}
#[test]
fn native_commit_graph_records_every_retained_layer_before_version_publication() {
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(|| {
            let data = flash::runtime::tests::physical_parts().unwrap();
            let mut model = flash::Model::parse(&data).unwrap();
            let cold = catalogue::load();
            model.prompt = flash::Prompt::parse(cold).unwrap();
            let mut owner = support::Owner::new();
            let states = state_maps(&model, &mut owner);
            let state_refs: Vec<_> = states.iter().collect();
            let bank = unsafe {
                BankBinding::after_activation(model.slot_schema(0).unwrap(), &state_refs)
            }
            .unwrap();
            let w = model.prompt().weights();
            let g = w.geometry().unwrap();
            let rot = w.state().unwrap().rotary;
            let mut spans = Vec::new();
            for l in (g.attention_interval - 1..g.layers).step_by(g.attention_interval as usize) {
                let t = w.tensor(l, 25).unwrap();
                spans.push((t.data, u64::from(t.ne0) * 4));
            }
            spans.extend([
                (rot.cos, u64::from(rot.max_pos) * 32 * 4),
                (rot.sin, u64::from(rot.max_pos) * 32 * 4),
            ]);
            let mut aligned: Vec<_> = spans
                .into_iter()
                .map(|(a, n)| (a & !4095, (a + n).next_multiple_of(4096)))
                .collect();
            aligned.sort();
            let mut merged: Vec<(u64, u64)> = Vec::new();
            for (a, b) in aligned {
                if let Some(last) = merged.last_mut().filter(|last| a <= last.1) {
                    last.1 = last.1.max(b)
                } else {
                    merged.push((a, b))
                }
            }
            let weights: Vec<_> = merged
                .into_iter()
                .filter(|&(a, b)| {
                    !states
                        .iter()
                        .any(|m| m.virtual_address() <= a && b <= m.virtual_address() + m.bytes())
                })
                .map(|(a, b)| owner.map(a, b - a))
                .collect();
            let extra: Vec<_> = [CONV_KEY, STEP_KEY, index_key(true), COPY_KEY]
                .iter()
                .map(|k| model.prompt().kernel_role(k).unwrap().unwrap())
                .collect();
            let flash_registry::Modules {
                modules,
                code,
                indices,
                mut templates,
                max_local,
            } = flash_registry::modules_with(&model, &mut owner, &extra);
            let storage_map = owner.map_in(Tier::Ram, 0xc800000000, 4 << 20);
            let windows = DriverWindows {
                shared: 0x5000000000,
                local: 0x5800000000,
            };
            let payload = ProgramPayload::new(
                FileRange {
                    offset: model.image().prompt_offset(),
                    bytes: cold.len() as u64,
                },
                cold,
            )
            .unwrap();
            let (entries, functions) = flash_registry::register_payload(
                &model,
                &indices,
                &modules,
                &code,
                &mut templates,
                storage_map.virtual_address(),
                &windows,
                payload,
            );
            let (_, local_bytes) = LocalStorage::requirements(max_local, 512).unwrap();
            let local_map = owner.map(0x6000000000, local_bytes);
            let local = LocalStorage {
                address: local_map.virtual_address(),
                bytes: local_bytes,
                bytes_per_thread: max_local,
                tpc_slots: 512,
            };
            let layout = NativeWindowLayout::new(&model, 8).unwrap();
            let allocation =
                Layout::from_size_align(layout.host.size().next_multiple_of(4096), 2 << 20)
                    .unwrap();
            let cpu = unsafe { alloc_zeroed(allocation) };
            assert!(!cpu.is_null());
            layout.initialize_graphs(&model, unsafe { core::slice::from_raw_parts_mut(cpu, layout.host.size()) }).unwrap();
            let physical = Range {
                address: cpu as u64,
                bytes: allocation.size() as u64,
            };
            owner.memory.add_range(Tier::Ram, physical).unwrap();
            let object = owner
                .memory
                .import(Kind::Program, Tier::Ram, physical)
                .unwrap();
            let host = owner.map_object(object, 0xc500000000);
            let device = owner.map(0xc600000000, layout.device.size() as u64);
            let mut maps = state_refs.clone();
            maps.extend(weights.iter());
            maps.extend(code.iter());
            maps.extend([&host, &device, &storage_map, &local_map]);
            for position in [0, 4096] {
                for rows in [1, 3, 8] {
                    let tokens: Vec<_> = (0..rows).map(|i| 17 + i).collect();
                    let window = unsafe {
                        NativeWindowFrame::initialize(
                            layout,
                            &model,
                            &tokens,
                            position,
                            false,
                            true,
                            core::slice::from_raw_parts_mut(cpu, layout.host.size()),
                            full(&host),
                            full(&device),
                        )
                    }
                    .unwrap();
                    assert!(unsafe { window.prepare_commit(0, &Base) }.is_err());
                    assert!(unsafe { window.prepare_commit(rows + 1, &Base) }.is_err());
                    for keep in 1..=rows {
                        let places = unsafe { window.prepare_commit(keep, &Base) }.unwrap();
                        let (src, bytes) = places.live(0, V::NATIVE_COMMIT_HOST).unwrap();
                        assert_eq!(bytes, u64::from(rows + 2) * 4);
                        let at = (src - host.virtual_address()) as usize;
                        let records = unsafe {
                            core::slice::from_raw_parts(
                                cpu.add(at).cast::<i32>(),
                                (rows + 2) as usize,
                            )
                        };
                        assert_eq!(&records[..2], &[keep as i32, keep as i32 - 1]);
                        for i in 0..rows {
                            assert_eq!(
                                records[2 + i as usize],
                                if i < keep { (position + i) as i32 } else { -1 }
                            );
                        }
                        let batch = [Work {
                            handle: Handle {
                                slot: 0,
                                generation: 1,
                            },
                            request: 1,
                            position,
                            token: 17,
                            count: rows,
                        }];
                        let mut descriptor_bytes = std::vec![0;1<<20];
                        let mut push_words = std::vec![0;16384/4];
                        let signal = UnsafeCell::new(0);
                        let p = model
                            .compile_graph(
                                window.commit(),
                                0..g.layers,
                                1 << arch::segment::COMMIT,
                                rows,
                                window.inputs().arena().address(),
                                &places,
                                &[],
                                &[],
                                crate::flash::vocabulary::StateBanks::One(&bank),
                                None,
                                Registry {
                                    entries: &entries,
                                    functions: &functions,
                                },
                                Storage {
                                    descriptors: MappedRange::new(&storage_map, 0, 1 << 20)
                                        .unwrap(),
                                    descriptor_source: None,
                                    descriptor_bytes: &mut descriptor_bytes,
                                    push: MappedRange::new(&storage_map, 1 << 20, 16384).unwrap(),
                                    push_words: &mut push_words,
                                    signal: MappedRange::new(&storage_map, (1 << 20) + 16384, 4)
                                        .unwrap(),
                                    signal_cpu: &signal,
                                    value: 91,
                                    windows: DriverWindows {
                                        shared: windows.shared,
                                        local: windows.local,
                                    },
                                    local,
                                    timing: None,
                                    initialize_context: true,
                                },
                                Key {
                                    program: 1,
                                    segment: keep,
                                    bindings: 1,
                                },
                                &batch,
                                &batch,
                                &maps,
                                &[],
                                V::MtpRows::all(rows),
                            )
                            .unwrap_or_else(|e| {
                                panic!("rows{rows} keep{keep} position{position}: {e:?}")
                            });
                        assert_eq!(p.recording().kernels, 86);
                        assert_eq!(p.recording().copies, 0);
                    }
                    // Aliased read/write and absent Mapping ownership fail before a launch.
                    let places = unsafe { window.prepare_commit(1, &Base) }.unwrap();
                    let (a, n) = places.live(0, V::NATIVE_COMMIT_RECORDS).unwrap();
                    let records = flash::program::locate(&maps, a, n).unwrap();
                    let flash::runtime::NativeCommitInputs::Gdn {
                        qkv,
                        convolved,
                        gate,
                        beta,
                        ..
                    } = window.commit_inputs(0).unwrap()
                    else {
                        panic!()
                    };
                    let mut emitted = 0;
                    let mut sink = |_: flash::program::Call<'_>| {
                        emitted += 1;
                        Ok(())
                    };
                    let input = GdnInput {
                        layer: 0,
                        rows,
                        bank: &bank,
                        records,
                        qkv,
                        convolved,
                        gate,
                        beta,
                    };
                    assert!(model
                        .native_gdn_commit_calls(
                            &input,
                            [extra[0], extra[1]],
                            &[qkv],
                            &maps,
                            &mut sink
                        )
                        .is_err());
                    assert_eq!(emitted, 0);
                    let mut emitted = 0;
                    let mut sink = |_: flash::program::Call<'_>| {
                        emitted += 1;
                        Ok(())
                    };
                    let missing: Vec<_> = maps
                        .iter()
                        .copied()
                        .filter(|m| !core::ptr::eq(*m, records.mapping()))
                        .collect();
                    assert!(model
                        .native_gdn_commit_calls(
                            &input,
                            [extra[0], extra[1]],
                            &[],
                            &missing,
                            &mut sink
                        )
                        .is_err());
                    assert_eq!(emitted, 0);
                    let raw = model
                        .image()
                        .part(modelos_core::image::Part::State)
                        .unwrap()
                        .unwrap();
                    let (canonical, n) = flash::state::gdn_layer(raw, 0).unwrap();
                    let state = model.bank_operand(&bank, canonical, n).unwrap();
                    let alias = GdnInput {
                        qkv: state,
                        ..input
                    };
                    let mut emitted = 0;
                    let mut sink = |_: flash::program::Call<'_>| {
                        emitted += 1;
                        Ok(())
                    };
                    assert!(model
                        .native_gdn_commit_calls(
                            &alias,
                            [extra[0], extra[1]],
                            &[],
                            &maps,
                            &mut sink
                        )
                        .is_err());
                    assert_eq!(emitted, 0);
                }
            }
            let solo = unsafe {
                NativeWindowFrame::initialize(
                    layout,
                    &model,
                    &[17],
                    0,
                    true,
                    true,
                    core::slice::from_raw_parts_mut(cpu, layout.host.size()),
                    full(&host),
                    full(&device),
                )
            }
            .unwrap();
            assert!(unsafe { solo.prepare_commit(1, &Base) }.is_err());
            drop(maps);
            drop(bank);
            drop(host);
            unsafe { dealloc(cpu, allocation) };
        })
        .unwrap()
        .join()
        .unwrap();
}
