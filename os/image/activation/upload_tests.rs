// SPDX-License-Identifier: MIT
//! Tensor placement and retained upload ownership.
#[path = "../../../tools/native_input.rs"]
pub mod source_input;
use self::source_input::InputHeader;
extern crate std;
use super::*;
use std::{fs::File, io::Read};
mod paths {
    extern crate std;
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../tests/support/paths.rs"
    ));
}

#[test]
fn native_weights_use_two_extents_in_the_recorded_fragmented_vram_and_one_va() {
    use crate::gpu::{
        page_tables::{PageTables, Quiescent},
        simulated::Mmu,
    };
    use crate::memory::state::transfer::MappedRange;
    use crate::memory::{AddressReservations, Location, Range};
    use std::{
        collections::BTreeMap,
        io::{Seek, SeekFrom},
    };
    let mut file = File::open(paths::present(paths::native_image("8b"))).unwrap();
    let lease = paths::image_lease();
    let mut page = [0; 4096];
    file.read_exact(&mut page).unwrap();
    let header =
        source_input::InputHeader::parse(&page, file.metadata().unwrap().len()).unwrap();
    let mut bytes = std::vec![0; header.directory().bytes as usize];
    file.seek(SeekFrom::Start(header.directory().offset))
        .unwrap();
    file.read_exact(&mut bytes).unwrap();
    drop(lease);
    let directory = header.bind(&bytes).unwrap();
    let targets = [
        super::super::large(header.weights().bytes).unwrap(),
        super::super::large(header.rotary().bytes).unwrap(),
    ];
    assert_eq!(targets[0], 0x3d0800000);
    let total = 0x7dc000000u64;
    let free = 0x6f26c5000u64;
    let largest = 0x38ce00000u64;
    let mut memory = memory::ObjectMemory::<128, 256>::new(181);
    memory
        .add_range(
            Tier::Vram,
            Range {
                address: LARGE,
                bytes: total,
            },
        )
        .unwrap();
    memory
        .add_range(
            Tier::Ram,
            Range {
                address: 1 << 30,
                bytes: 4 << 30,
            },
        )
        .unwrap();
    let first = memory
        .allocate(Kind::Tensor, Tier::Vram, largest, LARGE)
        .unwrap();
    let neighbor = memory
        .allocate(Kind::Tensor, Tier::Vram, total - free, 4096)
        .unwrap();
    memory.free(first).unwrap();
    let stats = memory.stats(Tier::Vram);
    assert_eq!((stats.free_bytes, stats.largest_free), (free, largest));
    assert_eq!(
        memory.stats(Tier::Vram),
        stats,
        "the query grants no target or VA"
    );
    let metadata = memory
        .allocate(Kind::Program, Tier::Ram, 4096, 4096)
        .unwrap();
    let command = memory
        .allocate(Kind::Program, Tier::Ram, 4096, 4096)
        .unwrap();
    let (weights, count) = memory::state::kv::reserve_extents(&mut memory, Tier::Vram, Kind::Tensor, targets[0], LARGE).unwrap();
    assert_eq!(count, 2);
    let ids = [weights[0].unwrap(), weights[1].unwrap()];
    assert_eq!(memory.get(ids[0]).unwrap().bytes, largest);
    assert!(ids
        .iter()
        .all(|&id| memory.get(id).unwrap().kind == Kind::Tensor));
    let (rotary, count) = memory::state::kv::reserve_extents(&mut memory, Tier::Vram, Kind::Tensor, targets[1], LARGE).unwrap();
    assert_eq!(count, 1);
    let rotary = rotary[0].unwrap();
    let managed = Range {
        address: 1 << 30,
        bytes: 64 << 30,
    };
    let root = Location {
        tier: Tier::Ram,
        address: 0x1000,
    };
    let mut tables = PageTables::<128>::new_in(root, managed, Tier::Ram);
    let mut addresses = AddressReservations::<128>::new(managed).unwrap();
    let mut hw = Mmu::default();
    let objects = ids.map(|id| memory.get(id).unwrap());
    let mut leases = [None; 2];
    crate::gpu::device::space::reserve_run(
        &mut addresses,
        &mut tables,
        &mut memory,
        &mut hw,
        &objects,
        LARGE,
        &mut leases,
    )
    .unwrap();
    let quiet = unsafe { Quiescent::after_work_fence() };
    let mut maps = std::vec::Vec::new();
    for (id, lease) in ids.into_iter().zip(leases) {
        let lease = lease.unwrap();
        let mapping = tables
            .map(&mut memory, &mut hw, id, lease.range.address, &quiet)
            .unwrap()
            .finish(&mut tables, &mut hw)
            .ok()
            .unwrap();
        assert_eq!(
            memory.free(id),
            Err(memory::Error::Busy),
            "original mapping pin holds its extent"
        );
        maps.push(mapping);
    }
    let rotary_va = addresses.reserve(targets[1], LARGE).unwrap();
    maps.push(
        tables
            .map(
                &mut memory,
                &mut hw,
                rotary,
                rotary_va.range.address,
                &quiet,
            )
            .unwrap()
            .finish(&mut tables, &mut hw)
            .ok()
            .unwrap(),
    );
    let more = [&maps[1]];
    assert_eq!(
        maps[1].virtual_address(),
        maps[0].virtual_address() + maps[0].bytes()
    );
    let parts = [
        MappedPart {
            source: header.weights(),
            mapping: &maps[0],
            more: &more,
        },
        MappedPart {
            source: header.rotary(),
            mapping: &maps[2],
            more: &[],
        },
    ];
    let binding = crate::image::NativeBinding::new(directory, &parts);
    assert_eq!(binding.mappings().count(), 3);
    for i in 0..directory.metadata().tensor_count {
        let tensor = directory.tensor(i).unwrap();
        let range = binding.mapped(tensor).unwrap();
        assert_eq!(range.bytes(), tensor.bytes);
    }
    // An original fenced source piece crosses the target seam. CPU CE
    // completion/data is emulated here; the actual target Copy plans and
    // MMU/PTE walk are the production mechanisms, not a flat fake Mapping.
    let source = memory
        .allocate(Kind::Tensor, Tier::Ram, 12288, 4096)
        .unwrap();
    let source_address = memory.get(source).unwrap().location.address + 4096;
    let source_va = addresses.reserve(12288, 4096).unwrap();
    let source_map = tables.map(&mut memory, &mut hw, source, source_va.range.address, &quiet)
        .unwrap().finish(&mut tables, &mut hw).ok().unwrap();
    let mut targets = maps[..ids.len()].iter().map(|m| MemoryRegion::mapped(m, 0, m.bytes())).collect::<alloc::vec::Vec<_>>();
    let mut moves = target_moves(&memory, &MemoryRegion::mapped(&source_map, 4096, 8192), &mut targets, largest - 4096).unwrap();
    assert_eq!(moves.len(), 2);
    assert_eq!(moves.iter().map(|m| m.0.object().bytes).sum::<u64>(), 8192);
    let input: std::vec::Vec<u8> = (0..8192).map(|i| (i % 251) as u8).collect();
    let mut device_bytes = BTreeMap::new();
    for (movement, copies) in &mut moves {
        let copy = copies.next().unwrap();
        assert_eq!(copy.bytes as u64, movement.object().bytes);
        assert!(copies.next().is_none());
        assert_eq!(hw.translate(root, copy.source).unwrap(), movement.object().location);
        assert_eq!(hw.translate(root, copy.destination).unwrap(), movement.destination());
        let from = (movement.object().location.address - source_address) as usize;
        for i in 0..movement.object().bytes as usize {
            device_bytes.insert(movement.destination().address + i as u64, input[from + i]);
        }
    }
    let range = MappedRange::over(&maps[0], &more, largest - 4096, 8192);
    for (i, byte) in input.iter().enumerate() {
        let physical = hw.translate(root, range.address() + i as u64).unwrap();
        assert_eq!(physical.tier, Tier::Vram);
        assert_eq!(device_bytes[&physical.address], *byte);
    }
    assert_eq!(memory.get(neighbor).unwrap().bytes, total - free);
    tables.unmap(&mut memory, &mut hw, source_map, &quiet).ok().unwrap()
        .finish(&mut tables, &mut hw).ok().unwrap().release(&mut memory);
    memory.free(source).unwrap();
    drop(binding);
    for mapping in maps.into_iter().rev() {
        tables
            .unmap(&mut memory, &mut hw, mapping, &quiet)
            .ok()
            .unwrap()
            .finish(&mut tables, &mut hw)
            .ok()
            .unwrap()
            .release(&mut memory);
    }
    for id in ids.into_iter().chain([rotary, metadata, command, neighbor]) {
        memory.free(id).unwrap();
    }
}


#[test]
fn parts_go_to_vram_while_the_share_leaves_room_and_to_ram_after() {
    let (a, b) = (4 * LARGE, 2 * LARGE);
    // No share: no cap.
    assert_eq!(Upload::part_tiers([a, b], 0), [Tier::Vram, Tier::Vram]);
    // The share holds both, exactly.
    assert_eq!(Upload::part_tiers([a, b], a + b), [Tier::Vram, Tier::Vram]);
    // The second part no longer fits in what the first leaves.
    assert_eq!(Upload::part_tiers([a, b], a + b - 1), [Tier::Vram, Tier::Ram]);
    // A part too big for the share goes to RAM and holds none of it, so a smaller one after it still fits.
    assert_eq!(Upload::part_tiers([a, b], b), [Tier::Ram, Tier::Vram]);
    assert_eq!(Upload::part_tiers([a, b], b - 1), [Tier::Ram, Tier::Ram]);
}
