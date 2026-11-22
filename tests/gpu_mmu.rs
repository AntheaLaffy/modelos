// SPDX-License-Identifier: MIT
//! CPU fixture using actual ObjectMemory, PageTables and Rust MMIO adapter.
//! Volatile writes emulate a device clearing TRIGGER, not a real GPU fence.
use memory::{Error, Kind, Location, ObjectMemory, Range, Tier};
use modelos_core::gpu::page_tables;
use modelos_core::memory;
use page_tables::{
    mmu::{Mmu, Ram},
    Hardware, PageTables, Quiescent,
};
use std::{
    collections::BTreeMap,
    ptr::{read_volatile, write_volatile},
};
#[derive(Default)]
struct Tables {
    words: BTreeMap<u64, u64>,
    fail_flush: bool,
}
impl Ram for Tables {
    fn read(&mut self, address: u64, words: &mut [u64]) -> Result<(), Error> {
        if address < 4096 || address + words.len() as u64 * 8 > 0x1000000 {
            return Err(Error::Invalid);
        }
        for (i, v) in words.iter_mut().enumerate() {
            *v = *self.words.get(&(address + i as u64 * 8)).unwrap_or(&0);
        }
        Ok(())
    }
    fn write(&mut self, address: u64, words: &[u64]) -> Result<(), Error> {
        if address < 4096 || address + words.len() as u64 * 8 > 0x1000000 {
            return Err(Error::Invalid);
        }
        for (i, v) in words.iter().enumerate() {
            self.words.insert(address + i as u64 * 8, *v);
        }
        Ok(())
    }
    fn flush(&mut self) -> Result<(), Error> {
        if self.fail_flush {
            Err(Error::Uncertain)
        } else {
            Ok(())
        }
    }
}
const INVALIDATE: usize = 0xb830b0 / 4;
#[test]
fn actual_mmu_publication_requires_map_and_unmap_fences() {
    let mut bar = vec![0u32; INVALIDATE + 1];
    let hwbar = bar.as_mut_ptr();
    let mut hw = Mmu::inherit(&mut bar, 32 << 30, Tables::default()).unwrap();
    let root = Location {
        tier: Tier::Ram,
        address: 0x1000,
    };
    let mut m = ObjectMemory::<32, 32>::new(99);
    m.add_range(
        Tier::Ram,
        Range {
            address: 0x20000,
            bytes: 0x800000,
        },
    )
    .unwrap();
    m.add_range(
        Tier::Vram,
        Range {
            address: 0x200000,
            bytes: 0x800000,
        },
    )
    .unwrap();
    let mut pt = PageTables::<16>::new_in(
        root,
        Range {
            address: 0x4000000,
            bytes: 0x2000000,
        },
        Tier::Ram,
    )
    .unwrap();
    let q = unsafe { Quiescent::after_work_fence() };
    let id = m
        .allocate(Kind::Tensor, Tier::Vram, 2 << 20, 2 << 20)
        .unwrap();
    let pending = pt.map(&mut m, &mut hw, id, 0x4000000, &q).unwrap();
    assert_eq!(m.free(id), Err(Error::Busy));
    assert_eq!(unsafe { read_volatile(hwbar.add(0xb830a0 / 4)) }, 0x12);
    let (error, pending) = match pending.finish(&mut pt, &mut hw) {
        Err(e) => e,
        Ok(_) => panic!("published before MMU fence"),
    };
    assert_eq!(error, Error::Busy);
    assert_eq!(hw.invalidate(root), Err(Error::Busy));
    unsafe {
        write_volatile(hwbar.add(INVALIDATE), 0);
    }
    let mapping = pending.finish(&mut pt, &mut hw).ok().unwrap();
    assert_eq!(mapping.object(), id);
    assert_eq!(mapping.granule_bytes(), 2 << 20);
    // The production retirement device owns this same actual Mapping and
    // submits PTE retirement as an empty-batch Step, not a CPU completion flag.
    use modelos_core::{
        gpu::retirement::Unmap,
        resources::{Completion, Op, Posted, Ticket},
        step::{Device, Node, Status, Step},
    };
    struct Predecessor(Option<Ticket>);
    impl Device for Predecessor {
        fn post(
            &mut self,
            ticket: Ticket,
            op: &Op<'_>,
            work: &[modelos_core::Work],
        ) -> modelos_core::Result<Posted> {
            assert!(matches!(op, Op::Network { .. }));
            assert!(work.is_empty());
            self.0 = Some(ticket);
            Ok(Posted::Accepted)
        }
        fn poll(&mut self) -> modelos_core::Result<Option<Completion>> {
            Ok(self.0.take().map(|ticket| Completion {
                ticket,
                result: Ok(()),
                busy_ns: 0,
            }))
        }
    }
    let mut retirement = unsafe { Unmap::after_work_fence(mapping) };
    let nodes = [
        Node {
            device: 0,
            op: Op::Network { frames: &[] },
            after: &[],
        },
        Node {
            device: 1,
            op: retirement.op(),
            after: &[0],
        },
    ];
    let mut step = Step::<2>::new(91, &nodes, &[]).unwrap();
    let mut predecessor = Predecessor(None);
    assert_eq!(
        step.post_ready(&mut [
            &mut predecessor,
            &mut retirement.device(&mut m, &mut pt, &mut hw)
        ]),
        Ok(1)
    );
    assert!(
        retirement
            .device(&mut m, &mut pt, &mut hw)
            .poll()
            .unwrap()
            .is_none(),
        "unmap waits for its caller's predecessor"
    );
    assert_eq!(m.free(id), Err(Error::Busy));
    let prior = predecessor.poll().unwrap().unwrap();
    step.complete(0, prior).unwrap();
    assert_eq!(
        step.post_ready(&mut [
            &mut predecessor,
            &mut retirement.device(&mut m, &mut pt, &mut hw)
        ]),
        Ok(1)
    );
    assert_eq!(m.free(id), Err(Error::Busy));
    assert!(retirement
        .device(&mut m, &mut pt, &mut hw)
        .poll()
        .unwrap()
        .is_none());
    assert!(!retirement.finished());
    assert_ne!(step.status(), Status::Complete);
    assert_eq!(m.free(id), Err(Error::Busy));
    unsafe {
        write_volatile(hwbar.add(INVALIDATE), 0);
    }
    let completion = retirement
        .device(&mut m, &mut pt, &mut hw)
        .poll()
        .unwrap()
        .unwrap();
    assert_eq!(completion.ticket.step, 91);
    assert_eq!(completion.busy_ns, 0);
    assert_eq!(completion.ticket.op, 1);
    step.complete(1, completion).unwrap();
    assert_eq!(step.status(), Status::Complete);
    assert!(retirement.finished());
    assert!(retirement
        .device(&mut m, &mut pt, &mut hw)
        .poll()
        .unwrap()
        .is_none());
    m.free(id).unwrap();
    assert!(hw.completed(&1).unwrap());
    assert_eq!(hw.completed(&0), Err(Error::Stale));
    assert_eq!(hw.completed(&99), Err(Error::Stale));
    let root = Location {
        tier: Tier::Ram,
        address: 0x123456789000,
    };
    let t = hw.replay(root).unwrap();
    assert_eq!(unsafe { read_volatile(hwbar.add(0xb830a4 / 4)) }, 0x12);
    assert_eq!(unsafe { read_volatile(hwbar.add(INVALIDATE)) }, 0x800000d1);
    assert!(!hw.completed(&t).unwrap());
    unsafe {
        write_volatile(hwbar.add(INVALIDATE), 0);
    }
    assert!(hw.completed(&t).unwrap());
    assert_eq!(
        hw.read(Location {
            tier: Tier::Disk,
            address: 0
        }),
        Err(Error::Invalid)
    );
    assert_eq!(
        hw.write(
            Location {
                tier: Tier::Vram,
                address: 32 << 30
            },
            1
        ),
        Err(Error::Invalid)
    );
    assert_eq!(
        hw.write(
            Location {
                tier: Tier::Ram,
                address: 3
            },
            1
        ),
        Err(Error::Invalid)
    );
    drop(hw);
    // Inherited outstanding work is refused, never assigned a fresh ticket.
    bar[INVALIDATE] = 1 << 31;
    assert!(matches!(
        Mmu::inherit(&mut bar, 32 << 30, Tables::default()),
        Err(Error::Busy)
    ));
    bar[INVALIDATE] = 0;
    let mut hw = Mmu::inherit(
        &mut bar,
        32 << 30,
        Tables {
            fail_flush: true,
            ..Tables::default()
        },
    )
    .unwrap();
    assert_eq!(hw.invalidate(root), Err(Error::Uncertain));
    assert_eq!(unsafe { read_volatile(hwbar.add(INVALIDATE)) }, 0);
    println!("PASS actual ObjectMemory/PTE/MMIO map+unmap fences, replay descriptor, stale/busy and flush failure; CPU only");
}

// These ports run the SAME MMU protocol. Actual device MMIO/cache/fences are
// explicitly simulated; no physical handoff, replay, mapping or GPU claim.
use std::{cell::RefCell, rc::Rc};
#[derive(Clone)]
struct Ports(Rc<RefCell<PortState>>);
struct PortState {
    words: Vec<u32>,
    writes: usize,
    fail_after_trigger: bool,
}
impl Ports {
    fn new() -> Self {
        Self(Rc::new(RefCell::new(PortState {
            words: vec![0; INVALIDATE + 1],
            writes: 0,
            fail_after_trigger: false,
        })))
    }
}
impl modelos_core::gpu::gsp::Registers for Ports {
    fn read32(&mut self, offset: u64) -> modelos_core::gpu::Result<u32> {
        self.0
            .borrow()
            .words
            .get(offset as usize / 4)
            .copied()
            .ok_or(modelos_core::gpu::Error::Bounds)
    }
    fn write32(&mut self, offset: u64, value: u32) -> modelos_core::gpu::Result<()> {
        let mut p = self.0.borrow_mut();
        let i = offset as usize / 4;
        if i >= p.words.len() {
            return Err(modelos_core::gpu::Error::Bounds);
        }
        p.words[i] = value;
        p.writes += 1;
        if i == INVALIDATE && p.fail_after_trigger {
            return Err(modelos_core::gpu::Error::Invalid);
        }
        Ok(())
    }
}
#[test]
fn retained_register_owner_is_returned_on_inherited_busy_without_rewriting_it() {
    let ports = Ports::new();
    let same = ports.clone();
    ports.0.borrow_mut().words[INVALIDATE] = 1 << 31;
    let mut tables = Tables::default();
    tables.words.insert(4096, 0x1234);
    let (e, ports, tables) = Mmu::inherit_ports(ports, 32 << 30, tables).err().unwrap();
    assert_eq!(e, Error::Busy);
    assert!(Rc::ptr_eq(&ports.0, &same.0));
    assert_eq!(tables.words[&4096], 0x1234);
    assert_eq!(ports.0.borrow().writes, 0);
    ports.0.borrow_mut().words[INVALIDATE] = 0;
    let mut mmu = Mmu::inherit_ports(ports, 32 << 30, tables).ok().unwrap();
    let ticket = mmu
        .invalidate(Location {
            tier: Tier::Vram,
            address: 0x40000,
        })
        .unwrap();
    assert_eq!(mmu.completed(&ticket), Ok(false));
    same.0.borrow_mut().words[INVALIDATE] = 0;
    assert_eq!(mmu.completed(&ticket), Ok(true));
    assert_eq!(mmu.completed(&0), Err(Error::Stale));
}
#[test]
fn actual_port_error_after_trigger_keeps_mmu_uncertain_even_after_a_later_clear() {
    let ports = Ports::new();
    let same = ports.clone();
    let mut mmu = Mmu::inherit_ports(ports, 32 << 30, Tables::default())
        .ok()
        .unwrap();
    same.0.borrow_mut().fail_after_trigger = true;
    let root = Location {
        tier: Tier::Vram,
        address: 0x40000,
    };
    assert_eq!(mmu.invalidate(root), Err(Error::Uncertain));
    assert!(mmu.uncertain());
    assert_ne!(same.0.borrow().words[INVALIDATE] & 1 << 31, 0);
    same.0.borrow_mut().words[INVALIDATE] = 0;
    assert_eq!(mmu.completed(&1), Err(Error::Uncertain));
    assert_eq!(mmu.invalidate(root), Err(Error::Uncertain));
    assert_eq!(
        mmu.write(
            Location {
                tier: Tier::Ram,
                address: 4096
            },
            7
        ),
        Err(Error::Uncertain)
    );
}
