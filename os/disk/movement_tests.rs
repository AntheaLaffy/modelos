use super::*;
use crate::{
    disk::CacheQueue,
    memory::{Kind, Range},
    step::Posted,
};
extern crate std;
use std::{boxed::Box, cell::RefCell, rc::Rc};
const BASE: u64 = 2 << 48;
struct Io {
    ram: std::vec::Vec<u8>,
    disk: std::vec::Vec<u8>,
    pending: bool,
    ready: bool,
    flush: bool,
    flushes: u32,
    writes: u32,
    fail: bool,
    unknown: bool,
    writable: bool,
}
#[derive(Clone)]
struct Queue(Rc<RefCell<Io>>);
impl Queue {
    fn new() -> Self {
        Self::with_capacity(4096)
    }
    fn with_capacity(bytes: usize) -> Self {
        Self(Rc::new(RefCell::new(Io {
            ram: (0..bytes).map(|i| (i % 251) as u8).collect(),
            disk: std::vec![0;bytes],
            pending: false,
            ready: false,
            flush: false,
            flushes: 0,
            writes: 0,
            fail: false,
            unknown: false,
            writable: true,
        })))
    }
}
impl BlockQueue for Queue {
    fn validate(&self, s: u64, n: u64) -> Result<()> {
        if n == 0
            || s.checked_add(n)
                .is_none_or(|e| e > self.0.borrow().disk.len() as u64)
        {
            Err(Error::Invalid)
        } else {
            Ok(())
        }
    }
    fn validate_write(&self, s: u64, n: u64) -> Result<()> {
        if !self.0.borrow().writable || (s | n) & 511 != 0 {
            return Err(Error::Invalid);
        }
        self.validate(s, n)
    }
    fn max_bytes(&self, _: u64, _: u64, _: u32) -> u32 {
        512
    }
    fn max_write_bytes(&self, _: u64, _: u64, _: u32) -> u32 {
        512
    }
    fn post_write(&mut self, s: u64, d: u64, n: u32) -> Result<Posted> {
        let mut q = self.0.borrow_mut();
        assert!(!q.pending);
        let n = n as usize;
        let s = (s - 4096) as usize;
        let mut bytes = [0; 512];
        bytes[..n].copy_from_slice(&q.ram[s..s + n]);
        q.disk[d as usize..d as usize + n].copy_from_slice(&bytes[..n]);
        q.writes += 1;
        q.pending = true;
        q.flush = false;
        Ok(Posted::Accepted)
    }
    fn post(&mut self, s: u64, d: u64, n: u32) -> Result<Posted> {
        let mut q = self.0.borrow_mut();
        assert!(!q.pending);
        let n = n as usize;
        let d = (d - 4096) as usize;
        let mut bytes = [0; 512];
        bytes[..n].copy_from_slice(&q.disk[s as usize..s as usize + n]);
        q.ram[d..d + n].copy_from_slice(&bytes[..n]);
        q.pending = true;
        q.flush = false;
        Ok(Posted::Accepted)
    }
    fn post_flush(&mut self) -> Result<Posted> {
        let mut q = self.0.borrow_mut();
        assert!(!q.pending);
        q.pending = true;
        q.flush = true;
        q.flushes += 1;
        Ok(Posted::Accepted)
    }
    fn poll(&mut self) -> Result<Option<Result<()>>> {
        let mut q = self.0.borrow_mut();
        assert!(q.pending);
        if q.unknown {
            return Err(Error::Engine);
        }
        if !core::mem::take(&mut q.ready) {
            return Ok(None);
        }
        q.pending = false;
        Ok(Some(if q.fail { Err(Error::Engine) } else { Ok(()) }))
    }
}
fn memory() -> ObjectMemory<16, 16> {
    let mut m = ObjectMemory::new(33);
    m.add_range(
        Tier::Ram,
        Range {
            address: 4096,
            bytes: 4096,
        },
    )
    .unwrap();
    m.add_range(
        Tier::Disk,
        Range {
            address: BASE,
            bytes: 4096,
        },
    )
    .unwrap();
    m
}
fn job(q: Queue) -> Pin<Box<ObjectMove<CacheQueue<Queue>>>> {
    Box::pin(ObjectMove::new(CacheQueue::new(q, BASE, 4096).unwrap(), 1024).unwrap())
}

#[test]
fn writable_cache_admission_uses_the_original_object_namespace_and_queue() {
    unsafe {
        let mut m = ObjectMemory::<16, 16>::new(33);
        m.add_range(
            Tier::Ram,
            Range {
                address: 4096,
                bytes: 4096,
            },
        )
        .unwrap();
        let q = Queue::new();
        let range = Range {
            address: BASE,
            bytes: 4096,
        };
        let queue = CacheQueue::admit(q.clone(), range, &mut m).ok().unwrap();
        assert_eq!(queue.namespace(), range);
        assert_eq!(m.stats(Tier::Disk).total_bytes, 4096);
        let (error, returned) = CacheQueue::admit(q.clone(), range, &mut m).err().unwrap();
        assert_eq!(error, Error::Invalid);
        assert!(Rc::ptr_eq(&returned.0, &q.0));
        assert_eq!(m.stats(Tier::Disk).total_bytes, 4096);
        assert_eq!(q.0.borrow().writes, 0);
        assert!(!q.0.borrow().pending);
        let id = m.allocate(Kind::Tensor, Tier::Ram, 4096, 4096).unwrap();
        let mut op = Box::pin(ObjectMove::new(queue, 1024).unwrap());
        op.as_mut()
            .begin(&mut m, id, &mut None, Tier::Disk, 4096, Some(range), 73)
            .unwrap();
        assert_eq!(drain(&mut op, &mut m, &q), MoveStatus::Committed);
        assert_eq!(
            m.get(id).unwrap().location,
            memory::Location {
                tier: Tier::Disk,
                address: BASE
            }
        );
        assert_eq!(q.0.borrow().flushes, 1);
        m.free(id).unwrap();
    }
}
fn drain(
    j: &mut Pin<Box<ObjectMove<CacheQueue<Queue>>>>,
    m: &mut ObjectMemory<16, 16>,
    q: &Queue,
) -> MoveStatus {
    for _ in 0..32 {
        q.0.borrow_mut().ready = true;
        let status = unsafe { j.as_mut().poll(m).unwrap() };
        if status != MoveStatus::Pending {
            return status;
        }
    }
    panic!("move did not drain")
}
#[test]
fn flush_publishes_one_object_then_same_generation_restores_at_different_ram_address() {
    unsafe {
        let mut m = memory();
        let id = m.allocate(Kind::KvBlock, Tier::Ram, 1536, 512).unwrap();
        let old = m.get(id).unwrap();
        let q = Queue::new();
        let expected = q.0.borrow().ram[..1536].to_vec();
        let mut j = job(q.clone());
        j.as_mut().begin(&mut m, id, &mut None, Tier::Disk, 512, None, 31).unwrap();
        assert_eq!(j.as_mut().poll(&mut m).unwrap(), MoveStatus::Pending);
        for _ in 0..4 {
            q.0.borrow_mut().ready = true;
            assert_eq!(j.as_mut().poll(&mut m).unwrap(), MoveStatus::Pending);
        }
        assert!(q.0.borrow().flush);
        assert_eq!(q.0.borrow().writes, 3);
        assert_eq!(q.0.borrow().flushes, 1);
        assert_eq!(m.get(id).unwrap(), old);
        assert_eq!(m.pin(id).unwrap_err(), memory::Error::Busy);
        assert_eq!(m.stats(Tier::Ram).free_bytes, 2560);
        assert_eq!(m.stats(Tier::Disk).free_bytes, 2560);
        assert_eq!(j.as_mut().poll(&mut m).unwrap(), MoveStatus::Pending); // flush still pending
        assert_eq!(drain(&mut j, &mut m, &q), MoveStatus::Committed);
        assert!(j.is_drained());
        assert_eq!(m.stats(Tier::Ram).free_bytes, 4096);
        assert_eq!(m.get(id).unwrap().id, old.id);
        let block = m.allocate(Kind::Tensor, Tier::Ram, 1536, 512).unwrap();
        assert_eq!(m.get(block).unwrap().location.address, 4096);
        q.0.borrow_mut().ram[1536..3072].fill(0);
        let mut back = job(q.clone());
        back.as_mut().begin(&mut m, id, &mut None, Tier::Ram, 512, None, 32).unwrap();
        assert_eq!(drain(&mut back, &mut m, &q), MoveStatus::Committed);
        let restored = m.get(id).unwrap();
        assert_eq!(restored.id, old.id);
        assert_eq!(restored.location.address, 5632);
        assert_eq!(restored.version, old.version + 2);
        assert_eq!(&q.0.borrow().ram[1536..3072], expected.as_slice());
        assert_eq!(q.0.borrow().flushes, 1); // reads have their own data fence, no write flush
    }
}
#[test]
fn cancel_and_fenced_failure_abort_only_after_the_real_terminal_fence() {
    unsafe {
        for before_post in [true, false] {
            let mut m = memory();
            let id = m.allocate(Kind::KvBlock, Tier::Ram, 1536, 512).unwrap();
            let q = Queue::new();
            let mut j = job(q.clone());
            j.as_mut().begin(&mut m, id, &mut None, Tier::Disk, 512, None, 1).unwrap();
            if !before_post {
                assert_eq!(j.as_mut().poll(&mut m).unwrap(), MoveStatus::Pending);
            }
            j.as_mut().cancel().unwrap();
            assert_eq!(drain(&mut j, &mut m, &q), MoveStatus::Cancelled);
            assert_eq!(m.get(id).unwrap().location.tier, Tier::Ram);
            assert_eq!(m.stats(Tier::Disk).free_bytes, 4096);
            assert_eq!(q.0.borrow().flushes, if before_post { 0 } else { 1 });
        }
        let mut m = memory();
        let id = m.allocate(Kind::KvBlock, Tier::Ram, 1536, 512).unwrap();
        let q = Queue::new();
        let mut j = job(q.clone());
        j.as_mut().begin(&mut m, id, &mut None, Tier::Disk, 512, None, 3).unwrap();
        j.as_mut().poll(&mut m).unwrap();
        for _ in 0..4 {
            q.0.borrow_mut().ready = true;
            assert_eq!(j.as_mut().poll(&mut m).unwrap(), MoveStatus::Pending);
        }
        assert!(q.0.borrow().flush);
        q.0.borrow_mut().fail = true;
        assert_eq!(drain(&mut j, &mut m, &q), MoveStatus::Failed(Error::Engine));
        assert!(j.is_drained());
        assert_eq!(m.get(id).unwrap().location.tier, Tier::Ram);
        assert_eq!(m.stats(Tier::Disk).free_bytes, 4096);
    }
}
#[test]
fn the_handed_off_frame_pin_covers_flush_and_readback_into_a_different_ram_extent() {
    unsafe {
        let mut m = memory();
        let id = m.allocate(Kind::KvBlock, Tier::Ram, 1536, 512).unwrap();
        let original = m.get(id).unwrap();
        let q = Queue::new();
        let expected = q.0.borrow().ram[..1536].to_vec();
        let mut source = Some(m.pin(id).unwrap());
        let mut j = job(q.clone());
        j.as_mut()
            .begin(
                &mut m,
                id,
                &mut source,
                Tier::Disk,
                512,
                Some(Range {
                    address: BASE,
                    bytes: 4096,
                }),
                21,
            )
            .unwrap();
        assert!(source.is_none());
        assert_eq!(m.pin(id).unwrap_err(), memory::Error::Busy);
        assert_eq!(j.as_mut().poll(&mut m).unwrap(), MoveStatus::Pending);
        for _ in 0..4 {
            q.0.borrow_mut().ready = true;
            assert_eq!(j.as_mut().poll(&mut m).unwrap(), MoveStatus::Pending);
        }
        assert!(q.0.borrow().flush);
        assert_eq!(m.get(id).unwrap(), original);
        assert_eq!(m.free(id), Err(memory::Error::Busy));
        assert_eq!(drain(&mut j, &mut m, &q), MoveStatus::Committed);
        let disk = m.get(id).unwrap();
        assert_eq!(disk.id, original.id);
        assert_eq!(disk.location.address, BASE);
        let block = m.allocate(Kind::Tensor, Tier::Ram, 1536, 512).unwrap();
        assert_eq!(m.get(block).unwrap().location.address, 4096);
        q.0.borrow_mut().ram[1536..3072].fill(0);
        let mut back = job(q.clone());
        let mut disk_pin = Some(m.pin(id).unwrap());
        back.as_mut()
            .begin(&mut m, id, &mut disk_pin, Tier::Ram, 512, None, 22)
            .unwrap();
        assert!(disk_pin.is_none());
        assert_eq!(drain(&mut back, &mut m, &q), MoveStatus::Committed);
        let restored = m.get(id).unwrap();
        assert_eq!(restored.id, original.id);
        assert_eq!(restored.location.address, 5632);
        assert_eq!(restored.version, original.version + 2);
        assert_eq!(&q.0.borrow().ram[1536..3072], expected.as_slice());
        assert_eq!(q.0.borrow().flushes, 1);
        let final_pin = m.pin(id).unwrap();
        assert_eq!(m.pinned(&final_pin).unwrap(), restored);
        m.unpin(final_pin).unwrap();
        m.free(id).unwrap();
        m.free(block).unwrap();
    }
}
// The same original BlockQueue fixture above drives Memory's joined
// radix/ObjectMove owner. Payload/flush completion remain CPU emulation.
use crate::{
    memory::state::prefix::{self as radix, snapshot::{RetiredTransfer, Snapshot}},
    memory::tier::Migration,
    resources::{Completion, Ticket},
};
struct Cached {
    memory: ObjectMemory<16, 16>,
    queue: Queue,
    snapshot: Snapshot,
    owner: memory::ObjectId,
    cache: Box<radix::Cache>,
    entry: Box<radix::Entry>,
    _nodes: Box<[radix::Node; 2]>,
    _key: Box<[u32; 3]>,
}
impl Cached {
    unsafe fn new() -> Self {
        let mut memory = ObjectMemory::new(73);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 4096,
                    bytes: 32768,
                },
            )
            .unwrap();
        memory
            .add_range(
                Tier::Disk,
                Range {
                    address: BASE,
                    bytes: 32768,
                },
            )
            .unwrap();
        let queue = Queue::with_capacity(32768);
        let space = memory::SchemaWorkspace {
            records: 32,
            regions: 32,
            bytes: 32 + core::mem::size_of::<memory::Region>() as u64,
            region_capacity: 1,
            map_capacity: 0,
            map_bytes: 0,
            payload_bytes: 512,
        };
        let frame = crate::memory::state::transfer::frame_layout(space).unwrap();
        let object = memory
            .allocate(Kind::KvBlock, Tier::Ram, frame.bytes, 4096)
            .unwrap();
        let owner = memory.allocate(Kind::Program, Tier::Ram, 512, 512).unwrap();
        let version = memory::Version {

            position: 3,
            history: [8, 9],
            valid: 1,
            reserved: 0,
        };
        let ticket = Ticket { step: 9, op: 0 };
        let schema = [19; 32];
        let mut prefix = [0; 32];
        let save = Snapshot::prepare_save(
            &mut memory,
            object,
            version,
            &schema,
            frame,
            &mut prefix,
        )
        .unwrap();
        queue.0.borrow_mut().ram[..32].copy_from_slice(&prefix);
        let RetiredTransfer::Copied(snapshot) = save
            .finish(
                &mut memory,
                Completion {
                    ticket,
                    result: Ok(()),
                    busy_ns: 0,
                },
            )
            .ok()
            .unwrap()
        else {
            panic!("the original copy must retire successfully");
        };
        let mut cache = Box::new(core::mem::zeroed());
        let mut entry = Box::new(core::mem::zeroed());
        let mut nodes: Box<[radix::Node; 2]> = Box::new(core::mem::zeroed());
        let key = Box::new([7, 8, 9]);
        let mut capacity = [0; 3];
        capacity[Tier::Ram as usize] = 32768;
        capacity[Tier::Disk as usize] = 32768;
        radix::initialize(&mut *cache, &mut nodes[..], 1, capacity).unwrap();
        radix::begin_save(
            &mut *cache,
            &mut *entry,
            &key[..],
            3,
            512,
            radix::Backing {
                handle: 10,
                bytes: frame.bytes,
                tier: Tier::Ram as u32,
            },
        )
        .unwrap();
        radix::finish_save(&mut *entry, true).unwrap();
        Self {
            memory,
            queue,
            snapshot,
            owner,
            cache,
            entry,
            _nodes: nodes,
            _key: key,
        }
    }
    fn operation(&self) -> Pin<Box<Migration<CacheQueue<Queue>>>> {
        Box::pin(
            Migration::new(
                CacheQueue::new(self.queue.clone(), BASE, 32768).unwrap(),
                4 << 20,
            )
            .unwrap(),
        )
    }
    unsafe fn acquire(&mut self) -> Option<radix::PrefixLease> {
        let prompt = [7, 8, 9, 10];
        radix::acquire_prefix(&mut *self.cache, &prompt).unwrap()
    }
    unsafe fn drain(&mut self, op: &mut Pin<Box<Migration<CacheQueue<Queue>>>>) -> MoveStatus {
        for _ in 0..128 {
            self.queue.0.borrow_mut().ready = true;
            let status = op.as_mut().poll(&mut self.memory).unwrap();
            if status != MoveStatus::Pending {
                return status;
            }
        }
        panic!("emulated transport did not drain")
    }
}
#[test]
fn disk_readback_returns_the_same_lookup_reader_after_its_data_fence() {
    unsafe {
        let mut c = Cached::new();
        let mut op = c.operation();
        let mut source = Some(c.memory.pin(c.snapshot.object()).unwrap());
        op.as_mut()
            .begin(
                &mut c.memory,
                &c.snapshot,
                &mut *c.entry,
                &mut source,
                Tier::Disk,
                None,
                4096,
                11,
                91,
                &mut None,
            )
            .unwrap();
        assert_eq!(c.drain(&mut op), MoveStatus::Committed);
        let lease = c.acquire().unwrap();
        let mut reader = Some(lease);
        let version = c.snapshot.version();
        op.as_mut()
            .begin(
                &mut c.memory,
                &c.snapshot,
                &mut *c.entry,
                &mut None,
                Tier::Ram,
                None,
                4096,
                12,
                92,
                &mut reader,
            )
            .unwrap();
        assert!(reader.is_none());
        assert!(c.acquire().is_none());
        assert_eq!(c.entry.readers, 1);
        assert_eq!(op.as_mut().take_reader().err(), Some(Error::State));
        assert_eq!(c.drain(&mut op), MoveStatus::Committed);
        let returned = op.as_mut().take_reader().unwrap().unwrap();
        assert_eq!(c.entry.readers, 1);
        assert_eq!(c.snapshot.version(), version);
        // Flush hides future lookup but the original readback reader survives.
        radix::invalidate_entry(&mut *c.entry).unwrap();
        assert!(c.acquire().is_none());
        returned.release_after_fence();
        assert_eq!(c.entry.readers, 0);
        radix::remove(&mut *c.entry).unwrap();
    }
}
#[test]
fn a_transfer_reports_the_time_the_device_held_it() {
    unsafe {
        // `Completion::busy_ns` is the device's own occupancy: the owner loop reports it and a Step's
        // observation carries it. A zero from a device that held a transfer is a number nobody measured.
        // The clock the completion is measured against is calibrated at boot; a host test states it.
        crate::platform::envelope::set_ticks_per_second(2_500_000_000);
        let mut m = memory();
        let id = m.allocate(Kind::KvBlock, Tier::Ram, 1536, 512).unwrap();
        let object = m.get(id).unwrap();
        let q = Queue::new();
        let mut device =
            DiskDevice::new(CacheQueue::new(q.clone(), BASE, 4096).unwrap(), 512).unwrap();
        let plan = crate::memory::Move::reserved(
            object,
            crate::memory::Location {
                tier: Tier::Disk,
                address: BASE,
            },
        );
        assert_eq!(
            Device::post(
                &mut device,
                Ticket { step: 1, op: 0 },
                &Op::Move { plan: &plan },
                &[]
            )
            .unwrap(),
            Posted::Accepted
        );
        // The first pass issues the command; the transport then holds it. The completion measures
        // across that hold, so its duration cannot be the number the post started at.
        assert_eq!(Device::poll(&mut device).unwrap(), None);
        std::thread::sleep(std::time::Duration::from_millis(2));
        q.0.borrow_mut().ready = true;
        let completion = loop {
            if let Some(completion) = Device::poll(&mut device).unwrap() {
                break completion;
            }
            q.0.borrow_mut().ready = true;
        };
        assert!(
            completion.busy_ns >= 1_000_000,
            "the held transfer's occupancy, not a zero: {}",
            completion.busy_ns
        );
    }
}
