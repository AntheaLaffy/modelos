// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use crate::flash::vocabulary as V;
use modelos_core::{
    memory::{Kind, Range, Tier},
    model::graph::{self, Resolved},
};
use std::{
    alloc::{alloc, dealloc},
    cell::RefCell,
    vec::Vec,
};
#[path = "../../../../tests/support/gpu_program.rs"]
mod support;
use crate::flash;
use support::Owner;
#[path = "../../../../tests/support/flash_registry.rs"]
mod registry;
struct Base;
impl Places for Base {
    fn weight(&self, _: u32, _: u32) -> Result<(u64, u64)> {
        Err(Error::Invalid)
    }
    fn state(&self, _: u32) -> Result<(u64, u64)> {
        Err(Error::Invalid)
    }
    fn live(&self, _: u32, r: u32) -> Result<(u64, u64)> {
        Ok((0xfd00000000 + u64::from(r) * 4096, 4096))
    }
}
#[derive(Default)]
struct Trace(RefCell<Vec<(std::string::String, Vec<Resolved>)>>);
impl Trace {
    fn emit(&self, op: &str, _: u32, _: u32, o: &[Resolved]) -> Result<()> {
        self.0.borrow_mut().push((op.into(), o.to_vec()));
        Ok(())
    }
}
#[test]
fn native_window_records_use_charged_ports_capacity_planes_and_exact_active_rows() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = crate::flash::runtime::tests::physical_parts().unwrap();
            let model = Model::parse(&data).unwrap();
            for capacity in [1, 3, 8] {
                let layout = NativeInputLayout::new(&model, capacity).unwrap();
                assert_eq!(
                    layout.heads,
                    [
                        model.live().shape[0] as u32,
                        model.live().shape[1] as u32,
                        model.live().shape[4] as u32
                    ]
                );
                assert_eq!(layout.planes[0].offset, 0);
                assert_eq!(layout.planes[1].offset, layout.planes[0].bytes);
                assert_eq!(
                    layout.planes[2].offset,
                    layout.planes[0].bytes + layout.planes[1].bytes
                );
                let allocation =
                    Layout::from_size_align(layout.host.size().next_multiple_of(4096), 2 << 20)
                        .unwrap();
                let cpu = unsafe { alloc(allocation) };
                assert!(!cpu.is_null());
                layout.initialize_graph(&model, unsafe { core::slice::from_raw_parts_mut(cpu, layout.host.size()) }).unwrap();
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
                let device = owner.map(0xd400000000, layout.device.size() as u64);
                fn full(m: &modelos_core::gpu::page_tables::Mapping) -> MappedRange<'_> {
                    MappedRange::new(m, 0, m.bytes()).unwrap()
                }
                for rows in [1, 3, 8].into_iter().filter(|&n| n <= capacity) {
                    for position in [0, 3, 4096] {
                        let tokens: Vec<u32> = (0..rows).map(|i| 17 + i).collect();
                        let frame = unsafe {
                            NativeInputFrame::initialize(
                                layout,
                                &model,
                                &tokens,
                                position,
                                core::slice::from_raw_parts_mut(cpu, layout.host.size()),
                                full(&host),
                                full(&device),
                            )
                        }
                        .unwrap();
                        assert_eq!(frame.rows(), rows);
                        let places = frame.places(&Base);
                        let ids = unsafe {
                            core::slice::from_raw_parts(
                                cpu.add(layout.tokens.offset as usize).cast::<i32>(),
                                rows as usize,
                            )
                        };
                        assert_eq!(ids, tokens.iter().map(|&n| n as i32).collect::<Vec<_>>());
                        let steps = unsafe {
                            core::slice::from_raw_parts(
                                cpu.add(layout.steps.offset as usize).cast::<i32>(),
                                rows as usize * 4,
                            )
                        };
                        // CPU fixture models an ordered prelude publication only;
                        // this is no hardware upload/fence receipt.
                        let published = unsafe { frame.positions() }.unwrap();
                        assert_eq!(published.words(), steps);
                        for (plane, heads) in layout.planes.iter().zip(layout.heads) {
                            let words = unsafe {
                                core::slice::from_raw_parts(
                                    cpu.add((layout.positions.offset + plane.offset) as usize)
                                        .cast::<i32>(),
                                    plane.bytes as usize / 4,
                                )
                            };
                            if heads > 0 {
                                for (row, step) in words
                                    .chunks_exact(heads as usize)
                                    .zip(steps.chunks_exact(4))
                                {
                                    assert!(row.iter().all(|&p| p == step[0]));
                                }
                            }
                        }
                        let trace = Trace::default();
                        graph::compose(
                            frame.graph(),
                            &places,
                            0..1,
                            1 << arch::segment::PRELUDE,
                            rows,
                            frame.arena().address(),
                            core::convert::identity,
                            |op, layer, rows, operands| trace.emit(op, layer, rows, operands),
                        )
                        .unwrap();
                        let calls = trace.0.borrow();
                        assert_eq!(calls.len(), 5);
                        for (index, span) in [layout.tokens, layout.steps, layout.positions]
                            .into_iter()
                            .enumerate()
                        {
                            assert_eq!(calls[index].0, "mapped_i32");
                            assert_eq!(
                                calls[index].1[0].value,
                                host.virtual_address() + span.offset
                            );
                            assert_eq!(
                                calls[index].1[1].value,
                                frame.buffer(index as u32).unwrap().address()
                            );
                        }
                        assert_eq!(calls[0].1[1].bytes, u64::from(rows) * 4);
                        assert_eq!(calls[1].1[1].bytes, u64::from(rows) * 16);
                        assert_eq!(calls[2].1[1].bytes, layout.positions.bytes);
                        assert_ne!(calls[0].1[0].value, model.live().roles.tok.va);
                        let pos = frame.buffer(arch::window_input::POSITIONS).unwrap();
                        for (role, plane) in [
                            (V::QSA_QUERY_POSITIONS, 0),
                            (V::QSA_KEY_POSITIONS, 1),
                            (V::QSA_INDEX_POSITIONS, 2),
                        ] {
                            assert_eq!(
                                places.live(3, role).unwrap(),
                                (
                                    pos.address() + layout.planes[plane].offset,
                                    layout.planes[plane].bytes
                                )
                            );
                        }
                        assert_eq!(
                            places.live(3, V::QSA_INDEX_STEPS).unwrap().0,
                            frame.buffer(arch::window_input::STEPS).unwrap().address()
                        );
                        assert_eq!(
                            places.live(47, V::MTP_RESIDUAL).unwrap().0,
                            frame.residual().unwrap().address()
                        );
                        assert_eq!(
                            frame.residual().unwrap().bytes(),
                            u64::from(rows) * 2560 * 4 * 4
                        );
                        for initial_previous in [[-1, -1], [33, 22], [7, crate::flash::ple::EOS]] {
                            let prepared =
                                unsafe { frame.prepare_ple(&model, initial_previous) }.unwrap();
                            assert_eq!(
                                prepared.ple_rows.len(),
                                rows as usize * crate::flash::ple::HEADS
                            );
                            assert_eq!(prepared.ple_output as *mut u8, unsafe {
                                cpu.add(layout.ple.offset as usize)
                            });
                            assert_eq!(prepared.ple_rows.as_ptr(), unsafe {
                                cpu.add(layout.ple_rows.offset as usize).cast::<u32>()
                            });
                            let mut previous = initial_previous;
                            for (&token, ids) in tokens
                                .iter()
                                .zip(prepared.ple_rows.chunks_exact(crate::flash::ple::HEADS))
                            {
                                let mut expected = [0; crate::flash::ple::HEADS];
                                crate::flash::ple::rows(token as i32, previous, &mut expected);
                                assert_eq!(ids, expected);
                                previous = [previous[1], token as i32];
                            }
                            assert_eq!(
                                places.live(1, V::PLE_INPUT).unwrap(),
                                (host.virtual_address() + layout.ple.offset, layout.ple.bytes)
                            );
                        }
                        assert!(matches!(
                            unsafe { frame.prepare_ple(&model, [-2, -1]) },
                            Err(Error::Invalid)
                        ));
                        assert!(matches!(
                            unsafe {
                                frame.prepare_ple(
                                    &model,
                                    [-1, model.image().description().vocab as i32],
                                )
                            },
                            Err(Error::Invalid)
                        ));
                        assert_eq!(places.live(3, V::JOIN_TABLE), Base.live(3, V::JOIN_TABLE));
                    }
                }
                for tokens in [&[][..], &[u32::MAX][..]] {
                    assert!(matches!(
                        unsafe {
                            NativeInputFrame::initialize(
                                layout,
                                &model,
                                tokens,
                                0,
                                core::slice::from_raw_parts_mut(cpu, layout.host.size()),
                                full(&host),
                                full(&device),
                            )
                        },
                        Err(Error::Invalid)
                    ));
                }
                assert!(matches!(
                    unsafe {
                        NativeInputFrame::initialize(
                            layout,
                            &model,
                            &[17],
                            u32::MAX,
                            core::slice::from_raw_parts_mut(cpu, layout.host.size()),
                            full(&host),
                            full(&device),
                        )
                    },
                    Err(Error::Invalid)
                ));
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
fn native_input_copies_compile_without_any_captured_live_mapping() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            use core::cell::UnsafeCell;
            use modelos_core::{
                gpu::{
                    entry::DriverWindows, execution::Key, launch::LocalStorage, program::Storage,
                },
                image::BankBinding,
                resources::Handle,
                Work,
            };
            let data = flash::runtime::tests::physical_parts().unwrap();
            let model = Model::parse(&data).unwrap();
            let mut owner = Owner::new();
            let registry::Modules {
                modules,
                code,
                indices,
                mut templates,
                max_local,
            } = registry::modules(&model, &mut owner);
            let command = owner.map_in(Tier::Ram, 0x4000000000, (1 << 20) + 8192);
            let windows = DriverWindows {
                shared: 0x5000000000,
                local: 0x5800000000,
            };
            let (entries, functions) = registry::register(
                &model,
                &indices,
                &modules,
                &code,
                &mut templates,
                command.virtual_address(),
                &windows,
            );
            let (_, n) = LocalStorage::requirements(max_local, 512).unwrap();
            let local_map = owner.map(0x6000000000, n);
            let local = LocalStorage {
                address: local_map.virtual_address(),
                bytes: local_map.bytes(),
                bytes_per_thread: max_local,
                tpc_slots: 512,
            };
            let layout = NativeInputLayout::new(&model, 8).unwrap();
            let allocation =
                Layout::from_size_align(layout.host.size().next_multiple_of(4096), 2 << 20)
                    .unwrap();
            let cpu = unsafe { alloc(allocation) };
            assert!(!cpu.is_null());
            layout.initialize_graph(&model, unsafe { core::slice::from_raw_parts_mut(cpu, layout.host.size()) }).unwrap();
            let physical = Range {
                address: cpu as u64,
                bytes: allocation.size() as u64,
            };
            owner.memory.add_range(Tier::Ram, physical).unwrap();
            let object = owner
                .memory
                .import(Kind::Program, Tier::Ram, physical)
                .unwrap();
            let host = owner.map_object(object, 0xd300000000);
            let device = owner.map(0xd400000000, layout.device.size() as u64);
            for batch in [false, true] {
                fn full(m: &modelos_core::gpu::page_tables::Mapping) -> MappedRange<'_> {
                    MappedRange::new(m, 0, m.bytes()).unwrap()
                }
                let input = unsafe {
                    let backing = core::slice::from_raw_parts_mut(cpu, layout.host.size());
                    if batch {
                        NativeInputFrame::initialize_positioned(
                            layout,
                            &model,
                            &[17, 18, 19],
                            [29, 8, 0].into_iter(),
                            backing,
                            full(&host),
                            full(&device),
                        )
                    } else {
                        NativeInputFrame::initialize(
                            layout,
                            &model,
                            &[17, 18, 19],
                            29,
                            backing,
                            full(&host),
                            full(&device),
                        )
                    }
                }
                .unwrap();
                if batch {
                    // Three independent conversations, including a fresh
                    // one. Only the prelude publication is emulated here.
                    let steps = unsafe { input.positions() }.unwrap();
                    let row_positions: Vec<_> = steps
                        .words()
                        .chunks_exact(4)
                        .map(|s| (s[0], s[1]))
                        .collect();
                    assert_eq!(row_positions, [(29, 30), (8, 9), (0, 1)]);
                    let mut rejected = [-7; 12];
                    assert!(PositionRows::write_positions(
                        &mut rejected,
                        &[29, 8, u32::MAX],
                        layout.top_k,
                        layout.block
                    )
                    .is_err());
                    assert_eq!(
                        rejected, [-7; 12],
                        "an invalid final row publishes no partial query table"
                    );
                    for (plane, heads) in layout.planes.iter().zip(layout.heads) {
                        let words = unsafe {
                            core::slice::from_raw_parts(
                                cpu.add((layout.positions.offset + plane.offset) as usize)
                                    .cast::<i32>(),
                                plane.bytes as usize / 4,
                            )
                        };
                        for (row, position) in words.chunks_exact(heads as usize).zip([29, 8, 0]) {
                            assert!(row.iter().all(|&p| p == position));
                        }
                    }
                    let previous = [[27, 28], [123, 124], [-1, -1]];
                    let ple = unsafe { input.prepare_ple_rows(&model, &previous) }.unwrap();
                    let mut expected = [0; crate::flash::ple::HEADS];
                    crate::flash::ple::rows(18, [123, 124], &mut expected);
                    assert_eq!(
                        &ple.ple_rows[crate::flash::ple::HEADS..2 * crate::flash::ple::HEADS],
                        expected
                    );
                    crate::flash::ple::rows(18, [28, 17], &mut expected);
                    assert_ne!(
                        &ple.ple_rows[crate::flash::ple::HEADS..2 * crate::flash::ple::HEADS],
                        expected
                    );
                    crate::flash::ple::rows(19, [-1, -1], &mut expected);
                    assert_eq!(&ple.ple_rows[2 * crate::flash::ple::HEADS..], expected);
                    let stable = ple.ple_rows.to_vec();
                    assert!(unsafe { input.prepare_ple_rows(&model, &previous[..2]) }.is_err());
                    assert!(unsafe {
                        input.prepare_ple_rows(&model, &[[27, 28], [123, 124], [-2, -1]])
                    }
                    .is_err());
                    assert_eq!(ple.ple_rows, stable);
                }
                let places = input.places(&Base);
                let mut bytes = std::vec![0;arch::GRAPH_BYTES];
                let n = arch::decode_inputs(&model, 8, &mut bytes).unwrap();
                let graph = Graph::parse(&bytes[..n]).unwrap();
                let bank = BankBinding::new(modelos_core::memory::Bank::identity(), &[]).unwrap();
                let work = Work {
                    handle: Handle {
                        slot: 0,
                        generation: 1,
                    },
                    request: 1,
                    position: 29,
                    token: 17,
                    count: 3,
                };
                let works: Vec<_> = if batch {
                    [29, 8, 0]
                        .into_iter()
                        .enumerate()
                        .map(|(i, position)| Work {
                            handle: Handle {
                                slot: i as u32,
                                generation: 1,
                            },
                            request: i as u32 + 1,
                            position,
                            token: 17 + i as u32,
                            count: 1,
                            ..work
                        })
                        .collect()
                } else {
                    std::vec![work]
                };
                let mut maps: Vec<_> = code.iter().collect();
                maps.extend([&command, &local_map, &host, &device]);
                let mut stage = std::vec![0;1<<20];
                let mut push = std::vec![0;1024];
                let signal = UnsafeCell::new(0);
                let program = model
                    .compile_graph(
                        &graph,
                        0..1,
                        1 << arch::segment::PRELUDE,
                        3,
                        input.arena().address(),
                        &places,
                        &[],
                        &[],
                        crate::flash::vocabulary::StateBanks::One(&bank),
                        None,
                        flash::program::Registry {
                            entries: &entries,
                            functions: &functions,
                        },
                        Storage {
                            descriptors: MappedRange::new(&command, 0, 1 << 20).unwrap(),
                            descriptor_source: None,
                            descriptor_bytes: &mut stage,
                            push: MappedRange::new(&command, 1 << 20, 4096).unwrap(),
                            push_words: &mut push,
                            signal: MappedRange::new(&command, (1 << 20) + 4096, 4).unwrap(),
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
                            segment: 1,
                            bindings: 1,
                        },
                        &works,
                        &works,
                        &maps,
                        &[],
                        crate::flash::vocabulary::MtpRows::all(3),
                    )
                    .unwrap();
                assert_eq!(program.recording().kernels, 3);
                assert_eq!(program.recording().roots, 1);
                assert!(maps
                    .iter()
                    .all(|m| model.live().roles.tok.va < m.virtual_address()
                        || model.live().roles.tok.va >= m.virtual_address() + m.bytes()));
            }
            owner.retire(device);
            owner.retire(host);
            unsafe { dealloc(cpu, allocation) };
        })
        .unwrap()
        .join()
        .unwrap();
}
