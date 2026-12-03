// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use crate::resources;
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
    fn read32(&mut self, at: u64) -> resources::Result<u32> {
        let h = self.0.borrow();
        match at {
            0 => Ok(h.cap as u32),
            4 => Ok((h.cap >> 32) as u32),
            0x1c => Ok(h.status),
            _ => Err(resources::Error::Invalid),
        }
    }
    fn write32(&mut self, at: u64, value: u32) -> resources::Result<()> {
        let mut h = self.0.borrow_mut();
        h.writes.push((at, value));
        if h.fail == Some(at) {
            return Err(resources::Error::Uncertain);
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
    asq: MemoryRegion<CoherentRam>,
    acq: MemoryRegion<CoherentRam>,
    sq: MemoryRegion<CoherentRam>,
    cq: MemoryRegion<CoherentRam>,
    data: MemoryRegion<CoherentRam>,
}
fn ring<T>(entries: u64) -> MemoryRegion<CoherentRam> {
    unsafe { MemoryRegion::allocate(crate::memory::Kind::Tensor, entries * size_of::<T>() as u64, 4096) }.unwrap()
}
impl Buffers {
    fn new() -> Self {
        Self {
            asq: ring::<Command>(2),
            acq: ring::<Completion>(2),
            sq: ring::<Command>(3),
            cq: ring::<Completion>(3),
            data: ring::<u8>(4096),
        }
    }
    unsafe fn bind<'a>(
        self,
        am: &'a mut [Slot; 2],
        m: &'a mut [Slot; 3],
    ) -> (Controller<'a, Port>, Rc<RefCell<Hardware>>, (u64, u64)) {
        let hardware = Rc::new(RefCell::new(Hardware {
            cap: (1 << 37) | 31,
            status: 1,
            drained: false,
            master: true,
            fail: None,
            bad_namespace: false,
            writes: Vec::new(),
            commands: Vec::new(),
            sq: self.asq.pointer().cast(),
            cq: self.acq.pointer().cast(),
            data: self.data.pointer(),
            submitted: 0,
            completed: 0,
        }));
        let (sq, cq) = (self.sq.physical().address, self.cq.physical().address);
        let admin = Queue::bind(0, self.asq, self.acq, am, 4).unwrap();
        let io = Queue::bind(1, self.sq, self.cq, m, 4).unwrap();
        let controller = Controller::bind(Port(hardware.clone()), admin, io, self.data, 17);
        (controller, hardware, (sq, cq))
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
fn identify_and_queue_creation_wait_for_the_real_dma_drain() {
    unsafe {
        let _pool = crate::platform::objects::HostPool::new(1 << 20);
        let (mut am, mut m) = ([Slot::default(); 2], [Slot::default(); 3]);
        let (mut c, h, (sq, cq)) = Buffers::new().bind(&mut am, &mut m);
        assert!(c.namespace().is_none());
        assert!(c.io().is_err());
        for _ in 0..256 {
            assert_eq!(c.poll(), Ok(Progress::Pending));
        }
        assert_eq!(c.phase(), "DrainOld");
        assert!(h.borrow().commands.is_empty());
        assert!(!h.borrow().master);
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
        assert_eq!(hardware.commands[2].prp1, cq);
        assert_eq!(hardware.commands[3].prp1, sq);
        assert_eq!(hardware.commands[3].words[0], 1 | (2 << 16));
        assert!(hardware.master);
        drop(hardware);
    }
}
