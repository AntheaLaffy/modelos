use super::*;
use crate::{image::checksum::crc, memory::Location, step::Posted};
use std::{cell::RefCell, rc::Rc, vec, vec::Vec};

#[derive(Default)]
struct Wire {
    active: Option<(u64, Location, u32)>,
    reads: Vec<(u64, Location, u32)>,
    ready: bool,
    uncertain: bool,
    error: Option<Error>,
    polls: usize,
}
struct Queue {
    wire: Rc<RefCell<Wire>>,
    bytes: Vec<u8>,
}
impl BlockQueue for Queue {
    fn post(&mut self, offset: u64, to: Location, bytes: u32) -> Result<Posted> {
        let mut wire = self.wire.borrow_mut();
        assert!(wire.active.is_none());
        wire.active = Some((offset, to, bytes));
        wire.reads.push((offset, to, bytes));
        Ok(Posted::Accepted)
    }
    fn poll(&mut self) -> Result<Option<Result<()>>> {
        let mut wire = self.wire.borrow_mut();
        wire.polls += 1;
        if wire.uncertain { return Err(Error::Engine); }
        if !wire.ready { return Ok(None); }
        let (offset, to, bytes) = wire.active.take().unwrap();
        assert_eq!(to.tier, Tier::Ram);
        if wire.error.is_none() {
            unsafe {
                core::ptr::copy_nonoverlapping(
                    self.bytes.as_ptr().add(offset as usize), to.address as *mut u8, bytes as usize,
                );
            }
        }
        wire.ready = false;
        Ok(Some(wire.error.map_or(Ok(()), Err)))
    }
}
fn put(bytes: &mut [u8], at: usize, value: u64, len: usize) {
    bytes[at..at + len].copy_from_slice(&value.to_le_bytes()[..len]);
}
fn disk(block: usize, arena: u64) -> Vec<u8> {
    let mut bytes = vec![0; 64 * block];
    let entries = &mut bytes[2 * block..2 * block + 512];
    entries[..16].copy_from_slice(&[
        0xb5, 0xd9, 0xf9, 0xc8, 0x23, 0x13, 0x19, 0x4b,
        0xa3, 0xa8, 0x4d, 0x4f, 0x53, 0x49, 0x4d, 0x47,
    ]);
    entries[16] = 1;
    put(entries, 32, 10, 8);
    put(entries, 40, 19, 8);
    let entries_crc = crc(entries);
    let header = &mut bytes[block..2 * block];
    header[..8].copy_from_slice(b"EFI PART");
    for (at, value, len) in [(8, 0x10000, 4), (12, 92, 4), (24, 1, 8), (32, 63, 8),
        (40, 8, 8), (48, 50, 8), (56, 1, 8), (72, 2, 8), (80, 4, 4), (84, 128, 4),
        (88, u64::from(entries_crc), 4)] {
        put(header, at, value, len);
    }
    let sum = crc(&header[..92]);
    put(header, 16, sum.into(), 4);
    let catalogue = &mut bytes[10 * block..10 * block + 512];
    catalogue[..8].copy_from_slice(b"MOSGPU01");
    for (at, value, len) in [(8, 5, 4), (16, 2, 4), (20, 1, 4), (24, 512, 4), (28, 40, 4),
        (112, arena, 8), (120, 4096, 8), (128, 4, 4)] {
        put(catalogue, at, value, len);
    }
    for (i, kind) in [1, 4].into_iter().enumerate() {
        let at = 32 + i * 40;
        for (offset, value, len) in [(0, kind, 4), (8, arena + (i as u64 + 1) * 4096, 8),
            (16, 7, 8), (24, (i as u64 + 1) * block as u64 / 512, 8),
            (32, crc(b"payload") as u64, 4)] { put(catalogue, at + offset, value, len); }
    }
    let sum = crc(catalogue);
    put(catalogue, 12, sum.into(), 4);
    for i in [11, 12] { bytes[i * block..i * block + 7].copy_from_slice(b"payload"); }
    bytes
}

#[test]
fn metadata_steps_dma_directly_to_retained_buffers_then_handoff_the_same_queue() {
    for block in [512, 4096] {
        let _pool = objects::HostPool::new(2 << 20);
        unsafe {
            let probe = MemoryRegion::allocate(crate::memory::Kind::Program, 4096, 4096).unwrap();
            let arena = probe.address() + (1 << 20);
            assert!(probe.retire().is_ok());
            let wire = Rc::new(RefCell::new(Wire::default()));
            let bytes = disk(block, arena);
            let capacity = bytes.len() as u64;
            let queue = Queue { wire: wire.clone(), bytes };
            let mut system = System::open(queue, capacity, block as u32, 0);
            let source = system.source_pin.as_ref().unwrap().object();
            assert!(system.take_parts(u32::MAX).is_err());
            for phase in 0..4 {
                assert_eq!(system.poll(phase * 10), Ok(false));
                let expected = match phase {
                    0 | 2 => system.block.as_ref().unwrap().address() + 4096,
                    1 => system.arrays.as_ref().unwrap().address(),
                    _ => system.header.as_ref().unwrap().address(),
                };
                assert_eq!(wire.borrow().active.unwrap().1.address, expected);
                let polls = wire.borrow().polls;
                assert_eq!(system.poll(phase * 10 + 1), Ok(false));
                assert_eq!(wire.borrow().polls, polls + 1, "one bounded owner pass");
                assert!(system.scope.is_none());
                wire.borrow_mut().ready = true;
                assert_eq!(system.poll(phase * 10 + 2), Ok(phase == 3));
            }
            assert!(system.block.is_none() && system.arrays.is_none());
            assert_eq!(system.catalogue().arena(0).unwrap().range.address, arena);
            assert_eq!(wire.borrow().reads.iter().map(|r| r.0).collect::<Vec<_>>(),
                vec![block as u64, 2 * block as u64, 10 * block as u64, 10 * block as u64]);
            let parts = system.take_parts(u32::MAX).unwrap();
            assert_eq!(parts.source.object(), source);
            let mut loads = Initialize::new(parts, 4);
            for _ in 0..16 {
                if loads.poll().unwrap() { break; }
                wire.borrow_mut().ready = true;
            }
            let initialized = loads.finish().ok().unwrap();
            assert_eq!(initialized.tokenizer().unwrap(), b"payload");
            assert_eq!(initialized.next_step_id(), 6);
            assert_eq!(wire.borrow().reads[4..].iter().map(|r| r.0).collect::<Vec<_>>(),
                vec![11 * block as u64, 12 * block as u64]);
        }
    }
}

#[test]
fn failed_reads_retain_the_step_and_original_dma_owners() {
    for failure in 0..3 {
        let _pool = objects::HostPool::new(1 << 20);
        unsafe {
            let wire = Rc::new(RefCell::new(Wire::default()));
            let queue = Queue { wire: wire.clone(), bytes: vec![0; 32768] };
            let mut system = System::open(queue, 32768, 512, 0);
            assert_eq!(system.poll(0), Ok(false));
            let destination = system.block.as_ref().unwrap().object();
            let source = system.source_pin.as_ref().unwrap().object();
            wire.borrow_mut().uncertain = failure == 1;
            if failure == 2 {
                wire.borrow_mut().error = Some(Error::Engine);
                wire.borrow_mut().ready = true;
            }
            assert_eq!(system.poll(5_000_000_000), Err(Error::Engine));
            assert_eq!(wire.borrow().active.is_some(), failure != 2);
            assert_eq!(system.source.as_ref().unwrap().in_flight(), failure != 2);
            assert_eq!(system.step.as_ref().unwrap().step.is_drained(), failure == 2);
            assert!(objects::with_memory(|memory| memory.free(destination)).is_err());
            assert!(objects::with_memory(|memory| memory.free(source)).is_err());
            assert_eq!(system.poll(5_000_000_001), Err(Error::Engine));
            assert!(system.scope.is_none());
            assert_eq!(wire.borrow().reads.len(), 1);
        }
    }
}
