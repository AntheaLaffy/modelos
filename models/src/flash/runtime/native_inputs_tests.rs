// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use modelos_core::model::graph::Places;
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
struct InputPlaces<'f, 'a>(&'f NativeInputFrame<'a>);
impl Places for InputPlaces<'_, '_> {
    fn live(&self, layer: u32, role: u32) -> Result<(u64, u64)> {
        match self.0.live(role)? {
            Some(r) => Ok((r.address(), r.bytes())),
            None => Base.live(layer, role),
        }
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
                unsafe { layout.initialize_graph(&model, core::slice::from_raw_parts_mut(cpu, layout.host.size())) }.unwrap();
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
                    MappedRange::new(m, 0, m.bytes())
                }
                for rows in [1, 3, 8, 3, 1, 8].into_iter().filter(|&n| n <= capacity) {
                    for position in [0, 3, 4096] {
                        let tokens: Vec<u32> = (0..rows).map(|i| 17 + i).collect();
                        // The PLE worker owns its output, which row preparation preserves.
                        unsafe { cpu.add(layout.ple.offset as usize).write(0x7b) };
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
                        assert_eq!(unsafe { cpu.add(layout.ple.offset as usize).read() }, 0x7b);
                        let places = InputPlaces(&frame);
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
                            let history = tokens.iter().scan(initial_previous, |previous, &token| {
                                let row = *previous;
                                *previous = [previous[1], token as i32];
                                Some(row)
                            });
                            let prepared = unsafe { frame.prepare_ple_with(&model, history) }.unwrap();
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
                            unsafe { frame.prepare_ple_with(&model, core::iter::repeat([-2, -1]).take(rows as usize)) },
                            Err(Error::Invalid)
                        ));
                        assert!(matches!(
                            unsafe {
                                frame.prepare_ple_with(
                                    &model,
                                    core::iter::repeat([-1, model.image().description().vocab as i32]).take(rows as usize),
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

impl<'a> NativeInputFrame<'a> {
    /// # Safety
    /// The CPU slice/host Mapping are the same exclusive charged RAM; device
    /// is its charged prelude frame, all MMU-fenced. Prior users have drained.
    /// Hold the Objects, mappings and immutable records through every accepted
    /// reader, including cancellation/error. The fixed graph is initialized
    /// before binding; this performs no upload or launch.
    pub unsafe fn initialize(
        layout: NativeInputLayout,
        model: &Model<'_>,
        tokens: &[u32],
        position: u32,
        cpu: &'a mut [u8],
        host: MappedRange<'a>,
        device: MappedRange<'a>,
    ) -> Result<Self> {
        let rows = u32::try_from(tokens.len()).map_err(|_| Error::Capacity)?;
        let end = position.checked_add(rows).ok_or(Error::Invalid)?;
        Self::initialize_positioned(layout, model, tokens, position..end, cpu, host, device)
    }
}
