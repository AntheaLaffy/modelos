// SPDX-License-Identifier: MIT
//! Actual BAR page-table preparation/readback over a CPU hardware substitute.
extern crate std;
use modelos_core::memory::{Error, Range, Tier};
#[path = "support/gpu_bar.rs"]
mod support;
use support::*;
#[test]
fn owner_backing_over_four_gib_skips_retained_large_and_small_mappings() {
    for (tier, base) in [(Tier::Vram, 0), (Tier::Ram, 1 << 56)] {
        let mut memory = memory();
        let mut tables = modelos_core::gpu::page_tables::PageTables::<32>::new_in(
            tables(0).root(), Range { address: base, bytes: 8 << 30 }, Tier::Ram,
        );
        let mut hw = Mmu::default();
        // A retained 64 KiB directory at BAR offset zero, and a large leaf at
        // 4 MiB. Neither half of either PD0 slot may be replaced.
        for (slot, value) in [
            (0x1000 + if base == 0 { 0 } else { 8 }, 0x2014),
            (0x2000, 0x3014),
            (0x3000, 0x4014),
            (0x4000, 0x5014),
            (0x5000, 0x6014),
            (0x6040, 0x7dca50681),
            (0x6048, 0x7e6710681),
            (0x5020, 0x800001),
        ] {
            hw.words.insert(slot, value);
        }
        let retained = hw.words.clone();
        // Firmware leaves PCF bits set in invalid directories and PD0 halves.
        hw.words.extend([(0x4008, 0x10), (0x5010, 0x10), (0x5018, 0x10)]);
        let before = hw.words.clone();
        let vram = Range { address: 0xa00000, bytes: 0x120000000 };
        let pending = unsafe { tables.prepare_bar(&mut hw, tier, vram) }.unwrap();
        assert_eq!(hw.words, before, "preflight writes nothing");
        let pending = match pending.finish(&mut memory, &mut tables, &mut hw) {
            Err((Error::Busy, p)) => p,
            _ => panic!("MMU fence missing"),
        };
        hw.ready = true;
        let window = finish(pending, &mut memory, &mut tables, &mut hw);
        for (at, word) in retained {
            assert_eq!(hw.words.get(&at), Some(&word));
        }
        assert_eq!(window.vram_bytes(), vram.bytes);
        assert_eq!(window.bus(0x380000000000, 0xa00000, 4096), Ok(base + 0x380000200000));
        assert_eq!(
            window.bus(0x380000000000, 0xc00000, 4096),
            Ok(base + 0x380000600000)
        );
        assert_eq!(window.bus(0, 0xbff000, 8192), Err(Error::Invalid));
        assert_eq!(window.max_bytes(0xbff000, 8192), 4096);
        assert_eq!(window.bus(0, 0x900000, 4096), Err(Error::Missing));
        assert_eq!(memory.stats(Tier::Vram).allocated_bytes, 0);
        assert!(hw.words.values().any(|&pte| pte == (0xa00001 | if tier == Tier::Ram { 12 } else { 0 })));
    }
}
#[test]
fn insufficient_bar_capacity_writes_nothing_and_changed_pte_never_finishes() {
    let mut memory = memory();
    let mut tables = tables(4 << 20);
    let mut hw = Mmu::default();
    assert!(matches!(
        unsafe {
            tables.prepare_bar(
                &mut hw, Tier::Vram,
                Range { address: 0, bytes: 6 << 20 },
            )
        },
        Err(Error::NoSpace)
    ));
    assert!(hw.words.is_empty());
    let pending = unsafe {
        tables.prepare_bar(
            &mut hw, Tier::Vram,
            Range { address: 0, bytes: 4 << 20 },
        )
    }
    .unwrap();
    let pending = match pending.finish(&mut memory, &mut tables, &mut hw) {
        Err((Error::Busy, pending)) => pending,
        _ => panic!("missing map fence"),
    };
    hw.ready = true;
    hw.tamper = true;
    assert!(matches!(
        pending.finish(&mut memory, &mut tables, &mut hw),
        Err((Error::Uncertain, _))
    ));
}
#[test]
fn peer_route_requires_the_same_requester_target_and_aperture() {
    let requester = (0x18, 0x5428_c0a9);
    let target = (0x20, 0x2b85_10de);
    let bar = Range { address: 0x380000000000, bytes: 4 << 20 };
    let mut payload: Vec<u8> = [1u32, 1, requester.0, requester.1, target.0, target.1]
        .into_iter().flat_map(u32::to_le_bytes)
        .chain([bar.address, bar.bytes, 0xc000000000, 1 << 42].into_iter().flat_map(u64::to_le_bytes))
        .collect();
    let route = |bytes: &[u8]| modelos_core::platform::acpi::nvme_bar(bytes, requester, target, bar);
    assert_eq!(route(&payload), Some(0xc000000000));
    assert_eq!(route(&payload[..55]), None);
    for at in [0, 4, 8, 12, 16, 20, 24, 32, 40] {
        payload[at] ^= 1;
        assert_eq!(route(&payload), None, "mismatched/unaligned/out-of-aperture field {at}");
        payload[at] ^= 1;
    }
    payload[48..56].fill(0);
    assert_eq!(route(&payload), None);
    payload[48..56].copy_from_slice(&(1u64 << 42).to_le_bytes());
    payload[40..48].copy_from_slice(&0xffff_ffff_ffff_f000u64.to_le_bytes());
    assert_eq!(route(&payload), None);
}
