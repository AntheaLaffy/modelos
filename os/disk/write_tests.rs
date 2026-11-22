use super::*;
use crate::memory::{Kind, ObjectMemory, Range, Tier};
struct Queue {
    ram: [u8; 1536],
    disk: [u8; 1536],
    ready: bool,
    pending: bool,
    flush_busy: bool,
    flushes: u32,
    fail: bool,
    uncertain: bool,
    writable: bool,
}
impl Queue {
    fn new() -> Self {
        Self {
            ram: core::array::from_fn(|i| (i % 251) as u8),
            disk: [0; 1536],
            ready: false,
            pending: false,
            flush_busy: false,
            flushes: 0,
            fail: false,
            uncertain: false,
            writable: true,
        }
    }
}
impl BlockQueue for Queue {
    fn max_bytes(&self, _: u64, _: u64, _: u32) -> u32 {
        512
    }
    fn post(&mut self, s: u64, d: u64, n: u32) -> Result<Posted> {
        if self.pending {
            return Ok(Posted::Busy);
        }
        let a = (s - 5120) as usize;
        let b = (d - 4096) as usize;
        let n = n as usize;
        self.ram[b..b + n].copy_from_slice(&self.disk[a..a + n]);
        self.pending = true;
        Ok(Posted::Accepted)
    }
    fn validate_write(&self, d: u64, n: u64) -> Result<()> {
        if !self.writable || d < 5120 || d.checked_add(n).is_none_or(|e| e > 6656) {
            Err(Error::Invalid)
        } else {
            Ok(())
        }
    }
    fn max_write_bytes(&self, _: u64, _: u64, _: u32) -> u32 {
        512
    }
    fn post_write(&mut self, s: u64, d: u64, n: u32) -> Result<Posted> {
        if self.pending {
            return Ok(Posted::Busy);
        }
        let a = (s - 4096) as usize;
        let b = (d - 5120) as usize;
        let n = n as usize;
        self.disk[b..b + n].copy_from_slice(&self.ram[a..a + n]);
        self.pending = true;
        Ok(Posted::Accepted)
    }
    fn post_flush(&mut self) -> Result<Posted> {
        if core::mem::take(&mut self.flush_busy) {
            return Ok(Posted::Busy);
        }
        assert!(!self.pending);
        self.flushes += 1;
        self.pending = true;
        Ok(Posted::Accepted)
    }
    fn poll(&mut self) -> Result<Option<Result<()>>> {
        if self.uncertain {
            return Err(Error::Engine);
        }
        assert!(self.pending);
        if !core::mem::take(&mut self.ready) {
            return Ok(None);
        }
        self.pending = false;
        Ok(Some(if self.fail {
            Err(Error::Engine)
        } else {
            Ok(())
        }))
    }
}
fn memory() -> ObjectMemory<4, 4> {
    let mut m = ObjectMemory::new(31);
    m.add_range(
        Tier::Ram,
        Range {
            address: 4096,
            bytes: 1536,
        },
    )
    .unwrap();
    m.add_range(
        Tier::Disk,
        Range {
            address: 5120,
            bytes: 1536,
        },
    )
    .unwrap();
    m
}
fn finish_data(d: &mut DiskDevice<Queue>) {
    assert!(d.poll().unwrap().is_none()); // first data post
    for _ in 0..3 {
        d.queue.ready = true;
        assert!(d.poll().unwrap().is_none());
    }
}
#[test]
fn write_round_trip_keeps_ram_until_flush_then_restores_through_the_same_queue() {
    let mut m = memory();
    let id = m.allocate(Kind::KvBlock, Tier::Ram, 1536, 1).unwrap();
    let plan = m.begin_move(id, Tier::Disk, 1).unwrap();
    let mut d = DiskDevice::new(Queue::new(), 4096).unwrap();
    let expected = d.queue.ram;
    let ticket = Ticket { step: 3, op: 1 };
    assert_eq!(
        d.post(ticket, &Op::Move { plan: &plan }, &[]),
        Ok(Posted::Accepted)
    );
    d.queue.flush_busy = true;
    finish_data(&mut d);
    assert_eq!(d.queue.disk, expected);
    assert_eq!(d.queue.flushes, 0);
    assert_eq!(m.get(id).unwrap().location.tier, Tier::Ram);
    assert_eq!(m.pin(id).unwrap_err(), crate::memory::Error::Busy);
    assert!(d.poll().unwrap().is_none());
    assert_eq!(d.queue.flushes, 1);
    assert!(d.poll().unwrap().is_none()); // flush has not completed
    d.queue.ready = true;
    let done = d.poll().unwrap().unwrap();
    assert_eq!(done.ticket, ticket);
    assert_eq!(done.result, Ok(()));
    m.commit_move(plan).unwrap();
    assert_eq!(m.get(id).unwrap().location.tier, Tier::Disk);
    d.queue.ram.fill(0);
    let back = m.begin_move(id, Tier::Ram, 1).unwrap();
    assert_eq!(
        d.post(ticket, &Op::Move { plan: &back }, &[]),
        Ok(Posted::Accepted)
    );
    assert!(d.poll().unwrap().is_none());
    for _ in 0..2 {
        d.queue.ready = true;
        assert!(d.poll().unwrap().is_none());
    }
    d.queue.ready = true;
    assert_eq!(d.poll().unwrap().unwrap().result, Ok(()));
    assert_eq!(d.queue.ram, expected);
    assert_eq!(d.queue.flushes, 1);
    m.commit_move(back).unwrap();
}
#[test]
fn immutable_inputs_reject_writes_before_acceptance() {
    let mut m = memory();
    let id = m.allocate(Kind::KvBlock, Tier::Ram, 1536, 1).unwrap();
    let plan = m.begin_move(id, Tier::Disk, 1).unwrap();
    let mut q = Queue::new();
    q.writable = false;
    let mut d = DiskDevice::new(q, 512).unwrap();
    assert_eq!(
        d.post(Ticket { step: 1, op: 0 }, &Op::Move { plan: &plan }, &[]),
        Err(Error::Invalid)
    );
    assert!(!d.queue.pending);
    assert!(d.active.is_none());
    assert_eq!(d.queue.disk, [0; 1536]);
    m.abort_move(plan).unwrap();
    assert_eq!(m.get(id).unwrap().location.tier, Tier::Ram);
}
#[test]
fn failed_flush_is_terminal_but_uncertain_flush_retains_both_extents() {
    for uncertain in [false, true] {
        let mut m = memory();
        let id = m.allocate(Kind::KvBlock, Tier::Ram, 1536, 1).unwrap();
        let plan = m.begin_move(id, Tier::Disk, 1).unwrap();
        let mut d = DiskDevice::new(Queue::new(), 512).unwrap();
        d.post(Ticket { step: 1, op: 0 }, &Op::Move { plan: &plan }, &[])
            .unwrap();
        finish_data(&mut d);
        assert_eq!(d.queue.flushes, 1);
        if uncertain {
            d.queue.uncertain = true;
            assert!(matches!(d.poll(), Err(Error::Quarantined)));
            assert!(d.active.is_some() && d.flight > 0);
            m.quarantine(&plan).unwrap();
            let (e, plan) = m.abort_move(plan).unwrap_err();
            assert_eq!(e, crate::memory::Error::Uncertain);
            assert_eq!(m.pin(id).unwrap_err(), crate::memory::Error::Busy);
            core::mem::forget(plan); // unresolved transport still owns the plan
        } else {
            d.queue.fail = true;
            d.queue.ready = true;
            assert_eq!(d.poll().unwrap().unwrap().result, Err(Error::Engine));
            m.abort_move(plan).unwrap();
            assert_eq!(m.get(id).unwrap().location.tier, Tier::Ram);
        }
    }
}
