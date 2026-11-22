// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use std::{cell::RefCell, rc::Rc, vec::Vec};
struct Hardware {
    cap: u64,
    status: u32,
    drained: bool,
    master: bool,
    fail: Option<u64>,
    bad_namespace: bool,
    writes: Vec<(u64, u32)>,
    commands: Vec<Command>,
    sq: *mut Command,
    cq: *mut Completion,
    data: *mut u8,
    submitted: usize,
    completed: usize,
}
struct Port(Rc<RefCell<Hardware>>);
impl Registers for Port {
    fn read32(&mut self, at: u64) -> Result<u32> {
        let h = self.0.borrow();
        match at {
            0 => Ok(h.cap as u32),
            4 => Ok((h.cap >> 32) as u32),
            0x1c => Ok(h.status),
            _ => Err(Error::Invalid),
        }
    }
    fn write32(&mut self, at: u64, value: u32) -> Result<()> {
        let mut h = self.0.borrow_mut();
        h.writes.push((at, value));
        if h.fail == Some(at) {
            return Err(Error::Uncertain);
        }
        if at == 0x14 {
            h.status = value & 1;
        }
        if at == 0x1000 {
            unsafe {
                let command = ptr::read_volatile(h.sq.add(h.submitted % 2));
                h.submitted += 1;
                h.commands.push(command);
                if command.opcode == 6 {
                    for i in 0..4096 {
                        ptr::write_volatile(h.data.add(i), 0);
                    }
                    if command.words[0] == 1 {
                        ptr::write_volatile(h.data.add(77), 2);
                    } else {
                        let blocks = 1024u64.to_le_bytes();
                        for (i, b) in blocks.iter().enumerate() {
                            ptr::write_volatile(h.data.add(i), *b);
                        }
                        ptr::write_volatile(h.data.add(130), if h.bad_namespace { 7 } else { 12 });
                    }
                }
                let phase = if h.completed / 2 % 2 == 0 { 1 } else { 0 };
                ptr::write_volatile(
                    h.cq.add(h.completed % 2),
                    Completion {
                        cid: command.cid,
                        sq_head: value as u16,
                        sq_id: 0,
                        status: phase,
                        ..Completion::default()
                    },
                );
                h.completed += 1;
            }
        }
        Ok(())
    }
}
impl ControllerRegisters for Port {
    fn bus_master(&mut self, on: bool) -> Result<()> {
        self.0.borrow_mut().master = on;
        Ok(())
    }
    fn dma_stopped(&mut self) -> Result<bool> {
        let h = self.0.borrow();
        Ok(!h.master && h.drained)
    }
}
struct Buffers {
    asq: [Command; 2],
    acq: [Completion; 2],
    am: [Slot; 2],
    sq: [Command; 3],
    cq: [Completion; 3],
    m: [Slot; 3],
    data: [u8; 4096],
}
impl Buffers {
    fn new() -> Self {
        Self {
            asq: [Command::default(); 2],
            acq: [Completion::default(); 2],
            am: [Slot::default(); 2],
            sq: [Command::default(); 3],
            cq: [Completion::default(); 3],
            m: [Slot::default(); 3],
            data: [0; 4096],
        }
    }
    unsafe fn bind(&mut self) -> (Controller<'_, Port>, Rc<RefCell<Hardware>>) {
        let hardware = Rc::new(RefCell::new(Hardware {
            cap: (1 << 37) | 31,
            status: 1,
            drained: false,
            master: true,
            fail: None,
            bad_namespace: false,
            writes: Vec::new(),
            commands: Vec::new(),
            sq: self.asq.as_mut_ptr(),
            cq: self.acq.as_mut_ptr(),
            data: self.data.as_mut_ptr(),
            submitted: 0,
            completed: 0,
        }));
        let admin = Queue::bind(
            0,
            DmaRegion {
                cpu: self.asq.as_mut_ptr(),
                bus: 0x10000,
                entries: 2,
            },
            DmaRegion {
                cpu: self.acq.as_mut_ptr(),
                bus: 0x20000,
                entries: 2,
            },
            &mut self.am,
            4,
        )
        .unwrap();
        let io = Queue::bind(
            1,
            DmaRegion {
                cpu: self.sq.as_mut_ptr(),
                bus: 0x30000,
                entries: 3,
            },
            DmaRegion {
                cpu: self.cq.as_mut_ptr(),
                bus: 0x40000,
                entries: 3,
            },
            &mut self.m,
            4,
        )
        .unwrap();
        (
            Controller::bind(
                Port(hardware.clone()),
                admin,
                io,
                DmaRegion {
                    cpu: self.data.as_mut_ptr(),
                    bus: 0x50000,
                    entries: 4096,
                },
                17,
                Access::ExclusiveCache,
            )
            .unwrap(),
            hardware,
        )
    }
}
fn ready(controller: &mut Controller<'_, Port>) {
    for _ in 0..24 {
        if controller.poll() == Ok(Progress::Ready) {
            return;
        }
    }
    panic!("not ready");
}
#[test]
fn identify_queue_creation_and_stop_each_require_their_real_fence() {
    unsafe {
        let mut b = Buffers::new();
        let (mut c, h) = b.bind();
        assert!(c.namespace().is_none());
        assert!(c.io().is_err());
        for _ in 0..256 {
            assert_eq!(c.poll(), Ok(Progress::Pending));
        }
        assert_eq!(c.phase(), "DrainOld");
        assert!(h.borrow().commands.is_empty());
        assert!(!h.borrow().master);
        c = match c.release() {
            Err(held) => held,
            Ok(_) => panic!("released before drain"),
        };
        h.borrow_mut().drained = true;
        ready(&mut c);
        let ns = c.namespace().unwrap();
        assert_eq!(ns.capacity(), 4194304);
        assert_eq!(ns.limit(0, u32::MAX), 16384);
        let hardware = h.borrow();
        assert_eq!(
            hardware
                .commands
                .iter()
                .map(|c| c.opcode)
                .collect::<Vec<_>>(),
            [6, 6, 5, 1]
        );
        assert_eq!(hardware.commands[1].namespace, 17);
        assert_eq!(hardware.commands[2].prp1, 0x40000);
        assert_eq!(hardware.commands[3].prp1, 0x30000);
        assert_eq!(hardware.commands[3].words[0], 1 | (2 << 16));
        assert!(hardware.master);
        drop(hardware);
        let (q, r) = c.io().unwrap();
        q.submit(r, 99, |_| Ok(Command::default())).unwrap();
        h.borrow_mut().drained = false;
        for _ in 0..6 {
            assert_eq!(c.stop(), Ok(Progress::Pending));
        }
        assert_eq!(c.active(), 1);
        assert!(c.io().is_err());
        c = match c.release() {
            Err(held) => held,
            Ok(_) => panic!("RDY=0 is not a DMA drain"),
        };
        h.borrow_mut().drained = true;
        assert_eq!(c.stop(), Ok(Progress::Stopped));
        let (_, _, q, _) = match c.release() {
            Ok(parts) => parts,
            Err(_) => panic!("actual stopped owner remains held"),
        };
        assert_eq!(q.active(), 1); // reset abort is not a successful Move
    }
}
#[test]
fn invalid_namespace_never_exposes_io_and_write_uncertainty_stays_recoverable() {
    unsafe {
        let mut b = Buffers::new();
        let (mut c, h) = b.bind();
        h.borrow_mut().drained = true;
        h.borrow_mut().bad_namespace = true;
        let mut failure = None;
        for _ in 0..24 {
            if let Err(error) = c.poll() {
                failure = Some(error);
                break;
            }
        }
        assert_eq!(failure, Some(Error::Invalid));
        assert!(c.namespace().is_none());
        assert!(c.uncertain());
        assert_eq!(h.borrow().commands.len(), 2);
        assert!(c.io().is_err());
        for _ in 0..8 {
            if c.stop() == Ok(Progress::Stopped) {
                break;
            }
        }
        assert!(c.release().is_ok());
        let mut other = Buffers::new();
        let (mut c, h) = other.bind();
        h.borrow_mut().drained = true;
        h.borrow_mut().fail = Some(0x1000);
        let mut failure = None;
        for _ in 0..24 {
            if let Err(error) = c.poll() {
                failure = Some(error);
                break;
            }
        }
        assert_eq!(failure, Some(Error::Uncertain));
        assert_eq!(c.admin.active(), 1);
        assert!(c.uncertain());
        h.borrow_mut().fail = None;
        for _ in 0..8 {
            if c.stop() == Ok(Progress::Stopped) {
                break;
            }
        }
        assert!(c.release().is_ok());
    }
}
#[test]
fn controller_capabilities_are_checked_before_queue_enable() {
    unsafe {
        let mut b = Buffers::new();
        let (mut c, h) = b.bind();
        h.borrow_mut().drained = true;
        h.borrow_mut().cap = (1 << 37) | (1 << 32) | 31; // device stride differs from retained queues
        let mut failure = None;
        for _ in 0..12 {
            if let Err(error) = c.poll() {
                failure = Some(error);
                break;
            }
        }
        assert_eq!(failure, Some(Error::Invalid));
        assert!(h.borrow().commands.is_empty());
        assert!(!h.borrow().master);
    }
}
