// SPDX-License-Identifier: MIT
//! Full VRAM aperture with actual PageTables preparation and readback; the
//! hardware port is CPU-only. No physical peer DMA qualification is implied.
extern crate std;
use modelos_core::disk::{DmaAddress, PeerDma, Visibility};
use modelos_core::gpu::page_tables::{bar::*, Hardware, PageTables, Quiescent};
use modelos_core::memory::{Error, Kind, Location, ObjectMemory, Range, Tier};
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
unsafe fn resource(vram: u64) -> Resource {
    Resource::inherit(
        0x100,
        0x200,
        0x380000000000,
        0x200000000,
        vram,
        0x800000,
        Location {
            tier: Tier::Ram,
            address: 0x1000,
        },
    )
    .unwrap()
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
fn full_vram_over_four_gib_uses_one_mmu_and_nonidentity_bar_offsets() {
    unsafe {
        let mut memory = memory();
        let root = Location {
            tier: Tier::Ram,
            address: 0x1000,
        };
        let mut tables = PageTables::<32>::new_in(
            root,
            Range {
                address: 0,
                bytes: 0x200000000,
            },
            Tier::Ram,
        )
        .unwrap();
        let mut hw = Mmu::default();
        let bytes = 0x120001000;
        let pending = match tables.map_bar(
            &mut memory,
            &mut hw,
            resource(bytes),
            &Quiescent::after_work_fence(),
        ) {
            Ok(p) => p,
            Err((e, _)) => panic!("{e:?}"),
        };
        let pending = match pending.finish(&mut memory, &mut tables, &mut hw) {
            Err((Error::Busy, p)) => p,
            _ => panic!("MMU fence missing"),
        };
        assert_eq!(memory.stats(Tier::Vram).allocated_bytes, 0);
        assert!(!tables.uncertain());
        hw.ready = true;
        let window = finish(pending, &mut memory, &mut tables, &mut hw);
        assert_eq!(window.vram_bytes(), bytes);
        assert_eq!(window.gpu(), 0x100);
        assert_eq!(window.bus(0x200, 0x100001000, 4096), Ok(0x380100801000)); // BAR mapping VA is 8 MiB, not VRAM PA identity
        assert_eq!(window.bus(0x201, 0, 4096), Err(Error::Stale));
        assert_eq!(window.bus(0x200, bytes - 4096, 8192), Err(Error::Invalid));
    }
}
#[test]
fn wrong_pdb_or_changed_pte_never_yields_a_peer_dma_window() {
    unsafe {
        let mut memory = memory();
        let root = Location {
            tier: Tier::Ram,
            address: 0x1000,
        };
        let mut tables = PageTables::<32>::new_in(
            root,
            Range {
                address: 0,
                bytes: 0x200000000,
            },
            Tier::Ram,
        )
        .unwrap();
        let mut hw = Mmu::default();
        let foreign = Resource::inherit(
            0x100,
            0x200,
            0x380000000000,
            0x200000000,
            0x400000,
            0x800000,
            Location {
                tier: Tier::Ram,
                address: 0x2000,
            },
        )
        .unwrap();
        assert!(matches!(
            tables.map_bar(
                &mut memory,
                &mut hw,
                foreign,
                &Quiescent::after_work_fence()
            ),
            Err((Error::Stale, _))
        ));
        assert!(hw.words.is_empty());
        let pending = match tables.map_bar(
            &mut memory,
            &mut hw,
            resource(0x400000),
            &Quiescent::after_work_fence(),
        ) {
            Ok(p) => p,
            Err((e, _)) => panic!("{e:?}"),
        };
        hw.ready = true;
        hw.tamper = true;
        assert!(matches!(
            pending.finish(&mut memory, &mut tables, &mut hw),
            Err((Error::Uncertain, _))
        ));
        assert!(tables.uncertain());
    }
}
struct Ram;
impl DmaAddress for Ram {
    fn bus(&self, location: Location, bytes: u64, _: bool) -> modelos_core::Result<u64> {
        if location.tier != Tier::Ram || bytes == 0 {
            return Err(modelos_core::Error::Invalid);
        }
        Ok(0x100000000 + location.address)
    }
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
    unsafe {
        let mut memory = memory();
        let mut tables = PageTables::<32>::new_in(
            Location {
                tier: Tier::Ram,
                address: 0x1000,
            },
            Range {
                address: 0,
                bytes: 0x200000000,
            },
            Tier::Ram,
        )
        .unwrap();
        let mut hw = Mmu {
            ready: true,
            ..Mmu::default()
        };
        let pending = match tables.map_bar(
            &mut memory,
            &mut hw,
            resource(0x400000),
            &Quiescent::after_work_fence(),
        ) {
            Ok(p) => p,
            Err((e, _)) => panic!("{e:?}"),
        };
        let window = finish(pending, &mut memory, &mut tables, &mut hw);
        let coherence = Rc::new(RefCell::new(Coherence::default()));
        let mut peer = PeerDma::bind(&window, 0x200, Ram, Port(coherence.clone()))
            .map_err(|e| e.0)
            .unwrap();
        let vram = Location {
            tier: Tier::Vram,
            address: 0x3000,
        };
        let ram = Location {
            tier: Tier::Ram,
            address: 0x3000,
        };
        assert_eq!(peer.bus(ram, 4096, true), Ok(0x100003000));
        assert_eq!(peer.bus(vram, 4096, true), Ok(0x380000803000));
        assert_eq!(peer.prepare(vram, 4096, true), Ok(false));
        assert_eq!(peer.finish(vram, 4096, true), Ok(false));
        coherence.borrow_mut().ready = true;
        assert_eq!(peer.prepare(vram, 4096, true), Ok(true));
        assert_eq!(peer.finish(vram, 4096, true), Ok(true));
        assert_eq!(
            (coherence.borrow().before, coherence.borrow().after),
            (2, 2)
        );
        assert_eq!(peer.prepare(ram, 4096, true), Ok(true));
        assert_eq!(
            (coherence.borrow().before, coherence.borrow().after),
            (2, 2)
        );
    }
}
