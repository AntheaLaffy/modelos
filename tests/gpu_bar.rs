// SPDX-License-Identifier: MIT
//! Actual BAR page-table preparation/readback over a CPU hardware substitute.
extern crate std;
use modelos_core::disk::{DmaAddress, PeerDma, Visibility};
use modelos_core::gpu::page_tables::{bar::*, Hardware, PageTables};
use modelos_core::memory::{Error, Location, ObjectMemory, Range, Tier};
use std::{cell::RefCell, collections::BTreeMap, rc::Rc};
#[derive(Default)]
struct Mmu {
    words: BTreeMap<u64, u64>,
    ready: bool,
    tamper: bool,
    next: u64,
}
impl Hardware for Mmu {
    type Fence = u64;
    fn read(&mut self, at: Location) -> Result<u64, Error> {
        let value = *self.words.get(&at.address).unwrap_or(&0);
        Ok(if self.tamper && value & 1 != 0 {
            value ^ 4096
        } else {
            value
        })
    }
    fn write(&mut self, at: Location, value: u64) -> Result<(), Error> {
        self.words.insert(at.address, value);
        Ok(())
    }
    fn flush(&mut self) -> Result<(), Error> {
        Ok(())
    }
    fn invalidate(&mut self, _: Location) -> Result<u64, Error> {
        self.next += 1;
        Ok(self.next)
    }
    fn completed(&mut self, ticket: &u64) -> Result<bool, Error> {
        Ok(self.ready && *ticket != 0 && *ticket <= self.next)
    }
}
fn memory() -> ObjectMemory<64, 64> {
    let mut memory = ObjectMemory::new(81);
    memory
        .add_range(
            Tier::Ram,
            Range {
                address: 0x100000,
                bytes: 0x1000000,
            },
        )
        .unwrap();
    memory
}
fn tables(bytes: u64) -> PageTables<32> {
    PageTables::new_in(
        Location {
            tier: Tier::Ram,
            address: 0x1000,
        },
        Range { address: 0, bytes },
        Tier::Ram,
    )
}
fn finish(
    mut pending: PendingWindow<u64>,
    memory: &mut ObjectMemory<64, 64>,
    tables: &mut PageTables<32>,
    hw: &mut Mmu,
) -> Window {
    for _ in 0..64 {
        match pending.finish(memory, tables, hw) {
            Ok(window) => return window,
            Err((Error::Busy, held)) => pending = held,
            Err((e, _)) => panic!("{e:?}"),
        }
    }
    panic!("bounded readback did not finish")
}
#[test]
fn owner_vram_over_four_gib_skips_retained_large_and_small_mappings() {
    let mut memory = memory();
    let mut tables = tables(8 << 30);
    let mut hw = Mmu::default();
    // A retained 64 KiB directory at BAR offset zero, and a large leaf at
    // 4 MiB. Neither half of either PD0 slot may be replaced.
    for (slot, value) in [
        (0x1000, 0x2014),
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
    let vram = Range {
        address: 0xa00000,
        bytes: 0x120000000,
    };
    let pending = unsafe { tables.prepare_bar(&mut hw, vram) }.unwrap();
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
    assert_eq!(window.bus(0x380000000000, 0xa00000, 4096), Ok(0x380000200000));
    assert_eq!(
        window.bus(0x380000000000, 0xc00000, 4096),
        Ok(0x380000600000)
    );
    assert_eq!(window.bus(0, 0xbff000, 8192), Err(Error::Invalid));
    assert_eq!(window.max_bytes(0xbff000, 8192), 4096);
    assert_eq!(window.bus(0, 0x900000, 4096), Err(Error::Missing));
    assert_eq!(memory.stats(Tier::Vram).allocated_bytes, 0);
}
#[test]
fn insufficient_bar_capacity_writes_nothing_and_changed_pte_never_finishes() {
    let mut memory = memory();
    let mut tables = tables(4 << 20);
    let mut hw = Mmu::default();
    assert!(matches!(
        unsafe {
            tables.prepare_bar(
                &mut hw,
                Range {
                    address: 0,
                    bytes: 6 << 20,
                },
            )
        },
        Err(Error::NoSpace)
    ));
    assert!(hw.words.is_empty());
    let pending = unsafe {
        tables.prepare_bar(
            &mut hw,
            Range {
                address: 0,
                bytes: 4 << 20,
            },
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
#[derive(Default)]
struct Coherence {
    ready: bool,
    before: usize,
    after: usize,
}
struct Port(Rc<RefCell<Coherence>>);
impl Visibility for Port {
    fn before(&mut self, _: u64, _: u32, _: bool) -> modelos_core::Result<bool> {
        let mut c = self.0.borrow_mut();
        c.before += 1;
        Ok(c.ready)
    }
    fn after(&mut self, _: u64, _: u32, _: bool) -> modelos_core::Result<bool> {
        let mut c = self.0.borrow_mut();
        c.after += 1;
        Ok(c.ready)
    }
}
#[test]
fn peer_mapper_keeps_ram_bus_domain_and_requires_both_gpu_visibility_actions() {
    let mut memory = memory();
    let mut tables = tables(4 << 20);
    let mut hw = Mmu { ready: true, ..Mmu::default() };
    let pending = unsafe { tables.prepare_bar(&mut hw, Range { address: 0, bytes: 4 << 20 }) }.unwrap();
    let window = finish(pending, &mut memory, &mut tables, &mut hw);
    let requester = (0x18, 0x5428_c0a9);
    let target = (0x20, 0x2b85_10de);
    let bar = Range { address: 0x380000000000, bytes: 4 << 20 };
    let mut payload: Vec<u8> = [1u32, 1, requester.0, requester.1, target.0, target.1]
        .into_iter().flat_map(u32::to_le_bytes)
        .chain([bar.address, bar.bytes, 0xc000000000, 1 << 42].into_iter().flat_map(u64::to_le_bytes))
        .collect();
    let route = |bytes: &[u8]| modelos_core::platform::acpi::nvme_bar(bytes, requester, target, bar);
    let bus = route(&payload).unwrap();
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
    let coherence = Rc::new(RefCell::new(Coherence::default()));
    let mut peer = unsafe { PeerDma::bind(&window, bus, Port(coherence.clone())) };
    let vram = Location { tier: Tier::Vram, address: 0x3000 };
    let ram = Location { tier: Tier::Ram, address: 0x3000 };
    assert_eq!(peer.bus(ram, 4096, true), Ok(0x3000));
    assert_eq!(peer.bus(vram, 4096, true), Ok(0xc000003000));
    assert_eq!(peer.prepare(vram, 4096, true), Ok(false));
    assert_eq!(peer.finish(vram, 4096, true), Ok(false));
    coherence.borrow_mut().ready = true;
    assert_eq!(peer.prepare(vram, 4096, true), Ok(true));
    assert_eq!(peer.finish(vram, 4096, true), Ok(true));
    assert_eq!((coherence.borrow().before, coherence.borrow().after), (2, 2));
    assert_eq!(peer.prepare(ram, 4096, true), Ok(true));
    assert_eq!((coherence.borrow().before, coherence.borrow().after), (2, 2));
}
