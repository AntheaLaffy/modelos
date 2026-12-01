// SPDX-License-Identifier: MIT
//! Original GSP framing and actual sole Memory pins. Firmware DMA, BAR accesses
//! and coherence/init/MMU proofs are CPU simulations, not physical bootstrap.
use modelos_core::{
    gpu::{
        bootstrap::Ram,
        gsp::{self, Frame, Queue},
        Error,
    },
    memory::{Kind, ObjectMemory, Range, Tier},
    platform::mmio::Registers,
};
#[path = "support/paths.rs"]
mod paths;
use std::{
    cell::{RefCell, UnsafeCell},
    collections::BTreeMap,
    rc::Rc,
};
const TX: u64 = 0x110c00;
const TAIL: u64 = 0x110c04;
const RX: u64 = 0x110c80;
const ACK: u64 = 0x110c84;
#[derive(Default)]
struct State {
    registers: BTreeMap<u64, u32>,
    writes: Vec<(u64, u32)>,
    reads: Vec<u64>,
    fail: bool,
}
#[derive(Clone, Default)]
struct Bar(Rc<RefCell<State>>);
impl Registers for Bar {
    fn read32(&mut self, at: u64) -> modelos_core::resources::Result<u32> {
        let mut state = self.0.borrow_mut();
        state.reads.push(at);
        Ok(*state.registers.get(&at).unwrap_or(&0))
    }
    fn write32(&mut self, at: u64, value: u32) -> modelos_core::resources::Result<()> {
        let mut s = self.0.borrow_mut();
        s.writes.push((at, value));
        s.registers.insert(at, value);
        if s.fail {
            Err(modelos_core::resources::Error::Invalid)
        } else {
            Ok(())
        }
    }
}
fn memory() -> (
    ObjectMemory<8, 16>,
    modelos_core::resources::ObjectId,
    Vec<UnsafeCell<u64>>,
) {
    let mut m = ObjectMemory::new(71);
    m.add_range(
        Tier::Ram,
        Range {
            address: 0x100000,
            bytes: 2 << 20,
        },
    )
    .unwrap();
    let id = m
        .allocate(Kind::Program, Tier::Ram, gsp::RING_BYTES as u64, 4096)
        .unwrap();
    let words = (0..gsp::RING_BYTES / 8)
        .map(|_| UnsafeCell::new(0))
        .collect();
    (m, id, words)
}
unsafe fn bytes(w: &[UnsafeCell<u64>]) -> &[UnsafeCell<u8>] {
    std::slice::from_raw_parts(w.as_ptr().cast(), w.len() * 8)
}
fn read(b: &[UnsafeCell<u8>], at: usize, n: usize) -> Vec<u8> {
    b[at..at + n]
        .iter()
        .map(|c| unsafe { std::ptr::read_volatile(c.get()) })
        .collect()
}
fn inject(b: &[UnsafeCell<u8>], counter: u32, frame: Frame<'_>) {
    for (i, page) in frame.bytes().chunks_exact(gsp::PAGE).enumerate() {
        let at = 0x42000 + ((counter + i as u32) % gsp::SLOTS) as usize * gsp::PAGE;
        for (c, v) in b[at..at + page.len()].iter().zip(page) {
            unsafe { std::ptr::write_volatile(c.get(), *v) }
        }
    }
}
#[test]
fn tx_credit_wrap_rx_partial_capacity_events_and_seen_use_real_ring_memory() {
    let (mut memory, id, words) = memory();
    let lease = memory.pin(id).unwrap();
    let b = unsafe { bytes(&words) };
    let ram = unsafe { Ram::after_mapping(&memory, &lease, b) }.unwrap();
    let bar = Bar::default();
    bar.0
        .borrow_mut()
        .registers
        .extend([(TX, 62), (TAIL, 62), (RX, 62), (ACK, 62)]);
    let mut q = unsafe { Queue::after_ring_init(ram, bar.clone(), 0, 62, 62) }
        .ok()
        .unwrap();
    assert_eq!(q.physical(), 0x100000);
    let payload: Vec<_> = (0..5000).map(|i| (i % 251) as u8).collect();
    let mut scratch = vec![0xa5; 8192];
    let frame = Frame::encode(0x25, &payload, &mut scratch).unwrap();
    assert_eq!(frame.slots(), 2);
    q.post(frame).unwrap();
    assert_eq!(q.cursors(), (64, 62));
    assert_eq!(read(b, 0x2000 + 62 * 4096, 4096), frame.bytes()[..4096]);
    assert_eq!(read(b, 0x2000, 4096), frame.bytes()[4096..]);
    // Busy must leave the complete ring and MMIO write stream unchanged.
    bar.0.borrow_mut().registers.insert(TAIL, 1);
    let before = read(b, 0, gsp::RING_BYTES);
    let writes = bar.0.borrow().writes.len();
    assert_eq!(q.post(frame), Err(Error::Busy));
    assert_eq!(read(b, 0, gsp::RING_BYTES), before);
    assert_eq!(bar.0.borrow().writes.len(), writes);
    bar.0.borrow_mut().registers.insert(TAIL, 64);
    // A fresh DMA event can have different MCTP endpoint/sequence bits and an
    // unsolicited NVDM type. It must be returned, not silently filtered.
    let mut event = frame.bytes().to_vec();
    event[8..12].copy_from_slice(&0xd0040301u32.to_le_bytes());
    event[15] = 0x31;
    let event = Frame::parse(&event).unwrap();
    inject(b, 62, event);
    let mut out = vec![0xa5; 6000];
    assert_eq!(q.receive(&mut out), Ok(None));
    bar.0.borrow_mut().registers.insert(RX, 0xbadf2100);
    assert_eq!(q.receive(&mut out), Ok(None));
    bar.0.borrow_mut().registers.insert(RX, 63);
    assert_eq!(q.receive(&mut out), Ok(None));
    assert!(out.iter().all(|v| *v == 0xa5));
    bar.0.borrow_mut().registers.insert(RX, 64);
    assert_eq!(q.receive(&mut out[..4999]), Err(Error::Bounds));
    assert_eq!(q.cursors(), (64, 62));
    assert!(out.iter().all(|v| *v == 0xa5));
    assert_eq!(
        q.receive(&mut out),
        Ok(Some(gsp::Received {
            kind: 0x31,
            bytes: 5000
        }))
    );
    assert_eq!(&out[..5000], payload);
    assert!(out[5000..].iter().all(|v| *v == 0xa5));
    assert_eq!(q.cursors(), (64, 64));
    assert_eq!(read(b, 0x42000 + 62 * 4096, 4), 0x5345454eu32.to_le_bytes());
    // A stale DMA slot tagged SEEN is not a new reply, even if head advances.
    let stale = read(b, 0x42000 + 62 * 4096, 4096);
    for (c, v) in b[0x42000 + 4096..0x42000 + 8192].iter().zip(stale) {
        unsafe { std::ptr::write_volatile(c.get(), v) }
    }
    bar.0.borrow_mut().registers.insert(RX, 66);
    out.fill(0xa5);
    assert_eq!(q.receive(&mut out), Err(Error::Invalid));
    let observed = q.receive_observation().unwrap();
    assert_eq!((observed.head, observed.tail), (66, 64));
    assert_eq!(observed.header.unwrap()[0], 0x5345454e);
    assert_eq!(q.receive_observation(), Some(observed));
    assert!(out.iter().all(|v| *v == 0xa5));
    assert_eq!(q.cursors(), (64, 64));

    assert_eq!(memory.free(id), Err(modelos_core::memory::Error::Busy));
    let (ram, _) = unsafe { q.after_reset() };
    drop(ram);
    memory.unpin(lease).unwrap();
    memory.free(id).unwrap();
}
