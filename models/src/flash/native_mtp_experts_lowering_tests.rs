// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use crate::flash::{
    self,
    native_moe::GroupTables,
    program::{self, Call, Registry},
    Model,
};
use core::cell::UnsafeCell;
use modelos_core::{
    gpu::{
        entry::DriverWindows, execution::Key, launch::LocalStorage, page_tables::Mapping,
        program::Storage,
    },
    image::{FileRange, ProgramPayload},
    memory::{state::transfer::MappedRange, Tier},
    Handle, Work,
};
use std::vec::Vec;
#[path = "../../../tests/support/flash_catalogue.rs"]
mod catalogue;
#[path = "../../../tests/support/gpu_program.rs"]
mod support;
use support::Owner;
#[path = "../../../tests/support/flash_registry.rs"]
mod flash_registry;

fn range(m: &Mapping) -> MappedRange<'_> {
    MappedRange::new(m, 0, m.bytes()).unwrap()
}
fn buffers(rows: u32, arena: &Mapping) -> Buffers<'_> {
    let layout = ScratchLayout::new(rows).unwrap();
    let hits = u64::from(layout.hits);
    let blocks = u64::from(rows) * u64::from(EMBEDDING / 32);
    let mut offset = 0;
    let mut take = |bytes| {
        let r = MappedRange::new(arena, offset, bytes).unwrap();
        offset = (offset + bytes).next_multiple_of(256);
        r
    };
    Buffers {
        rows,
        mixed: take(u64::from(rows) * u64::from(EMBEDDING) * 4),
        ids: take(hits * 4),
        tables: GroupTables {
            pointers: take(hits * 8),
            starts: take((hits + 1) * 4),
            counts: take(8),
            tokens: take(hits * 4),
            destinations: take(hits * 4),
        },
        input_blocks: take(blocks * 34),
        input_scales: take(blocks * 4),
        scratch: take(layout.bytes),
        parts: take(hits * u64::from(EMBEDDING) * 4),
    }
}
struct Observed {
    role: u32,
    bytes: Vec<u8>,
    grid: [u32; 3],
    block: [u32; 3],
    shared: u32,
}
fn observe(c: Call<'_>) -> Observed {
    assert!(c.cluster.is_none());
    Observed {
        role: c.index,
        bytes: c.parameters.to_vec(),
        grid: c.grid,
        block: c.block,
        shared: c.shared,
    }
}
fn pointer(c: &Observed, at: u64) -> u64 {
    crate::flash::record::<u64>(&c.bytes, at).unwrap()
}
fn shifted<'a>(r: MappedRange<'a>, extra: u64, bytes: u64) -> MappedRange<'a> {
    MappedRange::new(
        r.mapping(),
        r.address() - r.mapping().virtual_address() + extra,
        bytes,
    )
    .unwrap()
}

#[test]
fn mapped_s2_calls_keep_original_dataflow_and_refuse_unbound_or_aliased_operands() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = flash::runtime::tests::physical_parts().unwrap();
            let mut model = Model::parse(&data).unwrap();
            model.prompt = flash::Prompt::parse(catalogue::load()).unwrap();
            let asset = model.prompt().weights().draft_experts().unwrap();
            let mut owner = Owner::new();
            let pool = owner.map(asset.data, u64::from(asset.ne0));
            let arena = owner.map(0xb800000000, 2 << 20);
            let maps = [&pool, &arena];
            let keys = [RESIDENT_KEY, QUANTIZE_KEY, GU_KEY, SWIGLU_KEY, DOWN_KEY];
            for rows in 1..=8 {
                let p = buffers(rows, &arena);
                let l = ScratchLayout::new(rows).unwrap();
                let mut calls = Vec::new();
                model
                    .native_mtp_experts_calls(&p, &[], &maps, &mut |c| {
                        calls.push(observe(c));
                        Ok(())
                    })
                    .unwrap();
                assert_eq!(calls.len(), 5);
                for (c, key) in calls.iter().zip(keys) {
                    assert_eq!(c.role, model.prompt().kernel_role(key).unwrap().unwrap());
                    assert_eq!(c.shared, 0);
                }
                assert_eq!(pointer(&calls[0], 16), asset.data);
                assert_eq!(pointer(&calls[0], 24), BLOB_BYTES);
                assert_eq!(
                    crate::flash::record::<u32>(&calls[0].bytes, 8).unwrap(),
                    rows * 10
                );
                assert_eq!(pointer(&calls[1], 24), u64::from(rows) * 80);
                assert_eq!(pointer(&calls[2], 32), pointer(&calls[1], 8));
                assert_eq!(pointer(&calls[2], 40), pointer(&calls[1], 16));
                assert_eq!(pointer(&calls[2], 48), pointer(&calls[3], 0));
                assert_eq!(pointer(&calls[3], 8), u64::from(rows) * 10 * u64::from(FF));
                assert_eq!(
                    pointer(&calls[3], 16),
                    p.scratch.address() + l.hidden_offset
                );
                assert_eq!(
                    pointer(&calls[3], 24),
                    p.scratch.address() + l.scales_offset
                );
                assert_eq!(pointer(&calls[4], 32), pointer(&calls[3], 16));
                assert_eq!(pointer(&calls[4], 40), pointer(&calls[3], 24));
                assert_eq!(pointer(&calls[4], 48), p.parts.address());
                assert_eq!(
                    calls.iter().map(|c| c.grid).collect::<Vec<_>>(),
                    [
                        [1, 1, 1],
                        [20 * rows, 1, 1],
                        [40, 10 * rows, 1],
                        [25 * rows, 1, 1],
                        [40, 10 * rows, 1]
                    ]
                );
                assert_eq!(
                    calls.iter().map(|c| c.block).collect::<Vec<_>>(),
                    [
                        [128, 1, 1],
                        [128, 1, 1],
                        [256, 1, 1],
                        [256, 1, 1],
                        [256, 1, 1]
                    ]
                );
                if rows == 1 {
                    for c in super::tests::source().as_array().unwrap() {
                        let index = keys
                            .iter()
                            .position(|k| c["name"].as_str().unwrap().ends_with(k))
                            .unwrap();
                        let mut raw: Vec<u8> =
                            serde_json::from_value(c["parameters"].clone()).unwrap();
                        let pointers: &[usize] = match index {
                            0 => &[0, 5, 6, 7, 8, 9],
                            1 => &[0, 1, 2],
                            2 => &[0, 1, 2, 3, 4, 5, 6],
                            3 => &[0, 2, 3],
                            _ => &[0, 1, 2, 3, 4, 5, 6],
                        };
                        for field in c["layout"].as_array().unwrap() {
                            if pointers.contains(&(field[0].as_u64().unwrap() as usize)) {
                                let at = field[1].as_u64().unwrap() as usize;
                                raw[at..at + 8].copy_from_slice(&calls[index].bytes[at..at + 8]);
                            }
                        }
                        // Preserve all scalar bits and the immutable pool pointer;
                        // relocate only named activation/table/output operands.
                        assert_eq!(raw, calls[index].bytes);
                        assert_eq!(c["grid"], serde_json::json!(calls[index].grid));
                        assert_eq!(c["block"], serde_json::json!(calls[index].block));
                    }
                }
                let mut bad = Vec::new();
                bad.push(Buffers { rows: 0, ..p });
                bad.push(Buffers { rows: 9, ..p });
                bad.push(Buffers {
                    input_scales: shifted(p.input_scales, 0, p.input_scales.bytes() - 1),
                    ..p
                });
                bad.push(Buffers {
                    scratch: shifted(p.scratch, 0, l.bytes - 1),
                    ..p
                });
                bad.push(Buffers {
                    scratch: shifted(p.scratch, 4, l.bytes),
                    ..p
                });
                bad.push(Buffers {
                    tables: GroupTables {
                        counts: shifted(p.tables.counts, 0, 4),
                        ..p.tables
                    },
                    ..p
                });
                bad.push(Buffers {
                    tables: GroupTables {
                        starts: shifted(p.tables.starts, 0, u64::from(rows) * 10 * 4),
                        ..p.tables
                    },
                    ..p
                });
                bad.push(Buffers {
                    tables: GroupTables {
                        tokens: p.tables.destinations,
                        ..p.tables
                    },
                    ..p
                });
                bad.push(Buffers {
                    input_scales: shifted(p.input_blocks, 0, p.input_scales.bytes()),
                    ..p
                });
                bad.push(Buffers {
                    parts: shifted(p.mixed, 0, p.parts.bytes()),
                    ..p
                });
                for q in bad {
                    let mut count = 0;
                    assert!(model
                        .native_mtp_experts_calls(&q, &[], &maps, &mut |_| {
                            count += 1;
                            Ok(())
                        })
                        .is_err());
                    assert_eq!(count, 0);
                }
                for (private, operands) in [
                    (&[p.mixed][..], &maps[..]),
                    (&[][..], &maps[..1]),
                    (&[][..], &maps[1..]),
                ] {
                    let mut count = 0;
                    assert!(model
                        .native_mtp_experts_calls(&p, private, operands, &mut |_| {
                            count += 1;
                            Ok(())
                        })
                        .is_err());
                    assert_eq!(count, 0);
                }
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn resident_s2_compiles_with_original_entries_and_retains_pool_and_frame() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = flash::runtime::tests::physical_parts().unwrap();
            let mut model = Model::parse(&data).unwrap();
            let cold = catalogue::load();
            model.prompt = flash::Prompt::parse(cold).unwrap();
            let asset = model.prompt().weights().draft_experts().unwrap();
            let mut owner = Owner::new();
            let pool = owner.map(asset.data, u64::from(asset.ne0));
            let arena = owner.map(0xb800000000, 2 << 20);
            let extra: Vec<_> = [RESIDENT_KEY, QUANTIZE_KEY, GU_KEY, SWIGLU_KEY, DOWN_KEY]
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
            let frame = owner.map_in(Tier::Ram, 0x4000000000, (1 << 20) + 8192);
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
                frame.virtual_address(),
                &windows,
                payload,
            );
            let (_, n) = LocalStorage::requirements(max_local, 512).unwrap();
            let local_map = owner.map(0x6000000000, n);
            let local = LocalStorage {
                address: local_map.virtual_address(),
                bytes: local_map.bytes(),
                bytes_per_thread: max_local,
                tpc_slots: 512,
            };
            for rows in 1..=8 {
                let mut maps: Vec<_> = code.iter().collect();
                maps.extend([&frame, &local_map, &pool, &arena]);
                let batch = [Work {
                    handle: Handle {
                        slot: 0,
                        generation: 1,
                    },
                    request: 1,
                    position: 7,
                    token: 7,
                    count: rows,
                }];
                let mut descriptor_bytes = std::vec![0;1<<20];
                let mut push_words = std::vec![0;1024];
                let signal = UnsafeCell::new(0);
                let p = buffers(rows, &arena);
                let storage = Storage {
                    descriptors: MappedRange::new(&frame, 0, 1 << 20).unwrap(),
                    descriptor_source: None,
                    descriptor_bytes: &mut descriptor_bytes,
                    push: MappedRange::new(&frame, 1 << 20, 4096).unwrap(),
                    push_words: &mut push_words,
                    signal: MappedRange::new(&frame, (1 << 20) + 4096, 4).unwrap(),
                    signal_cpu: &signal,
                    value: 91,
                    windows: DriverWindows {
                        shared: windows.shared,
                        local: windows.local,
                    },
                    local,
                    timing: None,
                    initialize_context: true,
                };
                let private = [storage.descriptors, storage.push, storage.signal];
                assert_eq!(model.validate_work(&batch).unwrap(), p.rows);
                let registry = Registry {
                    entries: &entries,
                    functions: &functions,
                };
                let program = model
                    .record_sequence(
                        registry,
                        storage,
                        Key {
                            program: 1,
                            segment: rows,
                            bindings: 1,
                        },
                        &batch,
                        &maps,
                        |sequence| {
                            model.native_mtp_experts_calls(&p, &private, &maps, &mut |call| {
                                model.record_call(registry, sequence, call)
                            })
                        },
                    )
                    .unwrap();
                assert_eq!(program.recording().kernels, 5);
                assert!(unsafe { program.submission(&maps) }.is_ok());
                assert!(unsafe { program.submission(&maps[..maps.len() - 1]) }.is_err());
                let without_pool: Vec<_> = maps
                    .iter()
                    .copied()
                    .filter(|m| !core::ptr::eq(*m, &pool))
                    .collect();
                assert!(unsafe { program.submission(&without_pool) }.is_err());
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
