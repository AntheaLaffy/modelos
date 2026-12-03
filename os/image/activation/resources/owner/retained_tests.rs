use super::*;
/// resume_state allocates the KV's extents, in their split, before the
/// local/metadata loop.
fn requests(layout: &Layout) -> impl Iterator<Item = memory::Result<(u64, u64)>> + '_ {
    let spans = &layout.spans[..layout.count];
    spans
        .iter()
        .filter(|span| is_kv_slot(span.slot))
        .chain(spans.iter().filter(|span| !is_kv_slot(span.slot)))
        .map(|span| Ok((span.bytes, if span.slot == 7 { 4096 } else { ZERO_BYTES })))
}
#[test]
fn park_backup_waits_for_actual_idle_ram_release_and_reuses_its_original_object() {
    unsafe {
        extern crate std;
        use crate::memory::{ObjectMemory, Range};
        use std::{boxed::Box, vec};
        struct Pool {
            saved: Option<ObjectMemory<{ objects::OBJECTS }, { objects::RANGES }>>,
            _backing: Box<[u64]>,
            _serial: std::sync::MutexGuard<'static, ()>,
        }
        impl Drop for Pool {
            fn drop(&mut self) {
                unsafe {
                    objects::with_memory(|m| *m = self.saved.take().unwrap());
                }
            }
        }
        let serial = objects::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let saved = objects::with_memory(|m| {
            core::mem::replace(m, ObjectMemory::new(objects::NAMESPACE))
        });
        let mut backing = vec![0u64; (36 << 20) / 8].into_boxed_slice();
        let base = ((backing.as_mut_ptr() as u64) + ZERO_BYTES - 1) & !(ZERO_BYTES - 1);
        objects::with_memory(|memory| memory.add_range(crate::memory::Tier::Ram, Range {
            address: base,
            bytes: 32 << 20,
        }))
        .unwrap();
        let _pool = Pool {
            saved: Some(saved),
            _backing: backing,
            _serial: serial,
        };
        let source = MemoryRegion::allocate(crate::memory::Kind::Program, 8 << 20, ZERO_BYTES).unwrap();
        let mut victim = Some(MemoryRegion::allocate(crate::memory::Kind::Program, 8 << 20, ZERO_BYTES).unwrap());
        source.pointer().write(0x5a);
        source.pointer().add((8 << 20) - 1).write(0xa5);
        let plan = Layout::new_extents(&[12 << 20], &[6 << 20], 4096).unwrap();
        assert_eq!(plan.backup_request().unwrap(), (20 << 20, ZERO_BYTES));
        let mut backup = None;
        let before = objects::with_memory(|m| m.stats(Tier::Ram));
        assert!(
            !plan.admit_backup(&mut backup).unwrap(),
            "scarce RAM defers park instead of failing its Instance"
        );
        assert!(backup.is_none());
        assert_eq!(objects::with_memory(|m| m.stats(Tier::Ram)), before);
        // Another original user still owns the victim. A refused retirement
        // cannot turn its bytes into an admission or a fabricated save fence.
        let lease = objects::with_memory(|m| m.pin(victim.as_ref().unwrap().object())).unwrap();
        assert!(MemoryRegion::retire_slot(&mut victim).is_err());
        assert!(victim.is_some());
        assert!(!plan.admit_backup(&mut backup).unwrap());
        assert!(objects::with_memory(|m| m.try_unpin(lease)).is_ok());
        MemoryRegion::retire_slot(&mut victim).unwrap();
        assert!(plan.admit_backup(&mut backup).unwrap());
        let id = backup.as_ref().unwrap().object();
        let charged = objects::with_memory(|memory| memory.stats(crate::memory::Tier::Ram).free_bytes);
        assert!(plan.admit_backup(&mut backup).unwrap());
        assert_eq!(backup.as_ref().unwrap().object(), id);
        assert_eq!(objects::with_memory(|memory| memory.stats(crate::memory::Tier::Ram).free_bytes), charged);
        assert_eq!(source.pointer().read(), 0x5a);
        assert_eq!(source.pointer().add((8 << 20) - 1).read(), 0xa5);
        MemoryRegion::retire_slot(&mut backup).unwrap();
        let mut source = Some(source);
        MemoryRegion::retire_slot(&mut source).unwrap();
        assert_eq!(objects::with_memory(|memory| memory.stats(crate::memory::Tier::Ram).free_bytes), 32 << 20);
    }
}
#[test]
fn retained_state_spans_are_the_moves_one_a_state_object_into_the_backup() {
    assert!(matches!(
        Layout::new_extents(&[u64::MAX], &[4096], 0),
        Err(Error::Capacity)
    ));
    let plan = Layout::new_extents(&[ZERO_BYTES + 4096], &[ZERO_BYTES], 0).unwrap();
    assert_eq!((plan.count, plan.copies), (2, 3));
    // Each span is one Move: its state object from 0, into the backup at
    // the span's offset; the spans tile the backup with no gap.
    let spans = &plan.spans[..plan.count];
    assert_eq!(
        (spans[0].slot, spans[0].offset, spans[0].bytes),
        (1, 0, ZERO_BYTES + 4096)
    );
    assert_eq!(
        (spans[1].slot, spans[1].offset, spans[1].bytes),
        (4, ZERO_BYTES + 4096, ZERO_BYTES)
    );
    assert_eq!(plan.bytes, 2 * ZERO_BYTES + 4096);
    // A directly mapped RAM pool stays in its original Object/Mapping;
    // only device-local state moves during a park or a retained wake.
    let ram = Layout::new_extents(&[ZERO_BYTES], &[], 4096).unwrap();
    assert_eq!(
        (ram.count, ram.bytes, ram.copies),
        (2, ZERO_BYTES + 4096, 2)
    );
    assert_eq!((ram.spans[0].slot, ram.spans[1].slot), (1, 7));
    assert_eq!(
        requests(&ram).collect::<alloc::vec::Vec<_>>(),
        alloc::vec![Ok((ZERO_BYTES, ZERO_BYTES)), Ok((4096, 4096))]
    );
}
#[test]
fn a_kv_in_extents_parks_and_restores_one_move_an_extent() {
    use crate::memory::{Location, ObjectMemory, Range};
    let mut memory = ObjectMemory::<32, 32>::new(92);
    for tier in [Tier::Vram, Tier::Ram] {
        memory
            .add_range(
                tier,
                Range {
                    address: ZERO_BYTES,
                    bytes: 64 << 20,
                },
            )
            .unwrap();
    }
    // VRAM free as 8 and 6 MiB holes: a 12 MiB KV in two extents.
    let hole = memory
        .allocate(Kind::Tensor, Tier::Vram, 8 << 20, ZERO_BYTES)
        .unwrap();
    let _neighbour = memory
        .allocate(Kind::Tensor, Tier::Vram, 2 << 20, ZERO_BYTES)
        .unwrap();
    let second = memory
        .allocate(Kind::Tensor, Tier::Vram, 6 << 20, ZERO_BYTES)
        .unwrap();
    let _rest = memory
        .allocate(Kind::Tensor, Tier::Vram, 48 << 20, ZERO_BYTES)
        .unwrap();
    memory.free(hole).unwrap();
    memory.free(second).unwrap();
    let kv =
        KvBacking::reserve(&mut memory, Tier::Vram, 12 << 20, ZERO_BYTES, 8192, 1).unwrap();
    let sizes: alloc::vec::Vec<u64> = kv.extents().iter().map(|e| e.bytes).collect();
    assert_eq!(sizes, [8 << 20, 4 << 20]);
    let local = memory
        .allocate(Kind::Program, Tier::Vram, 2 << 20, ZERO_BYTES)
        .unwrap();
    let metadata = memory
        .allocate(Kind::Tensor, Tier::Ram, 4096, 4096)
        .unwrap();
    let plan = Layout::new_extents(&[2 << 20], &sizes, 4096).unwrap();
    let spans = &plan.spans[..plan.count];
    // The extents tile the KV's part of the backup, in VA order.
    assert_eq!(
        spans
            .iter()
            .map(|s| (s.slot, s.offset, s.bytes))
            .collect::<alloc::vec::Vec<_>>(),
        [
            (1, 0, 2 << 20),
            (4, 2 << 20, 8 << 20),
            (MAPS + 1, 10 << 20, 4 << 20),
            (7, 14 << 20, 4096)
        ]
    );
    // The restore's room check counts the KV's extents first, in their split.
    assert_eq!(
        requests(&plan).collect::<alloc::vec::Vec<_>>(),
        [
            Ok((8 << 20, ZERO_BYTES)),
            Ok((4 << 20, ZERO_BYTES)),
            Ok((2 << 20, ZERO_BYTES)),
            Ok((4096, 4096))
        ]
    );
    let (bytes, alignment) = plan.backup_request().unwrap();
    let backup = memory
        .allocate(Kind::Tensor, Tier::Ram, bytes, alignment)
        .unwrap();
    let at = memory.get(backup).unwrap().location.address;
    let ids = |slot: usize| match slot {
        1 => Some(local),
        7 => Some(metadata),
        4 => Some(kv.extents()[0].id),
        s if s == kv_slot(1) => Some(kv.extents()[1].id),
        _ => None,
    };
    let pins = spans.iter().map(|span| memory.pin(ids(span.slot).unwrap()).unwrap()).collect::<alloc::vec::Vec<_>>();
    let backup_pin = memory.pin(backup).unwrap();
    use crate::gpu::{page_tables::{PageTables, Quiescent}, simulated::Mmu};
    let root = Location { tier: Tier::Ram, address: 0x1000 };
    let mut tables = PageTables::<128>::new_in(root, Range { address: 1 << 36, bytes: 1 << 30 }, Tier::Ram);
    let mut hw = Mmu::default();
    let quiet = unsafe { Quiescent::after_work_fence() };
    let maps = spans.iter().map(|s| ids(s.slot).unwrap()).chain([backup]).enumerate().map(|(i, id)| {
        tables.map(&mut memory, &mut hw, id, (1 << 36) + i as u64 * (32 << 20), &quiet)
            .unwrap().finish(&mut tables, &mut hw).ok().unwrap()
    }).collect::<alloc::vec::Vec<_>>();
    for direction in [Direction::Save, Direction::Restore] {
        let mut moves: [Option<crate::memory::Move>; SPANS] = [const { None }; SPANS];
        let mut copies = alloc::vec![CopyOperands { source: 0, destination: 0, bytes: 0 }; plan.copies];
        unsafe { plan.moves(&memory, |slot| {
            let index = spans.iter().position(|s| s.slot == slot).unwrap();
            Some(MemoryRegion::mapped(&maps[index], 0, spans[index].bytes))
        }, MemoryRegion::mapped(maps.last().unwrap(), 0, bytes), direction, &mut moves, &mut copies) }.unwrap();
        for (span, movement) in spans.iter().zip(&moves) {
            let movement = movement.as_ref().unwrap();
            let state = memory.get(ids(span.slot).unwrap()).unwrap().location;
            let place = Location {
                tier: Tier::Ram,
                address: at + span.offset,
            };
            let (from, to) = match direction {
                Direction::Save => (state, place),
                Direction::Restore => (place, state),
            };
            assert_eq!(
                (
                    movement.object().location,
                    movement.object().bytes,
                    movement.destination()
                ),
                (from, span.bytes, to)
            );
            let (list, count) = movement.list();
            let operands = unsafe { core::slice::from_raw_parts(list as *const CopyOperands, count as usize) };
            assert_eq!(operands.len() as u64, span.bytes.div_ceil(ZERO_BYTES));
            assert_eq!(operands.iter().map(|c| c.bytes as u64).sum::<u64>(), span.bytes);
            let mut offset = 0;
            for copy in operands {
                assert_eq!(copy.bytes as u64, (span.bytes - offset).min(ZERO_BYTES));
                assert_eq!(hw.translate(root, copy.source).unwrap(), Location { address: from.address + offset, ..from });
                assert_eq!(hw.translate(root, copy.destination).unwrap(), Location { address: to.address + offset, ..to });
                offset += copy.bytes as u64;
            }
        }
        assert!(moves[spans.len()..].iter().all(Option::is_none));
    }
    for map in maps.into_iter().rev() {
        tables.unmap(&mut memory, &mut hw, map, &quiet).ok().unwrap()
            .finish(&mut tables, &mut hw).ok().unwrap().release(&mut memory);
    }
    for pin in pins { memory.unpin(pin).unwrap(); }
    memory.unpin(backup_pin).unwrap();
    memory.free(backup).unwrap();
    memory.free(local).unwrap();
    kv.retire(&mut memory).ok().unwrap();
}
