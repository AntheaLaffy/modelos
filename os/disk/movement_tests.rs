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
            .begin_within(&mut m, id, Tier::Disk, 4096, Some(range), 73)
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
#[test]
fn cache_write_authority_refusal_returns_the_queue_without_reserving_memory() {
    let mut m = ObjectMemory::<16, 16>::new(33);
    let q = Queue::new();
    q.0.borrow_mut().writable = false;
    let (error, returned) = CacheQueue::admit(
        q.clone(),
        Range {
            address: BASE,
            bytes: 4096,
        },
        &mut m,
    )
    .err()
    .unwrap();
    assert_eq!(error, Error::Invalid);
    assert!(Rc::ptr_eq(&returned.0, &q.0));
    assert_eq!(m.stats(Tier::Disk).total_bytes, 0);
    assert_eq!(q.0.borrow().writes, 0);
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
        j.as_mut().begin(&mut m, id, Tier::Disk, 512, 31).unwrap();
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
        back.as_mut().begin(&mut m, id, Tier::Ram, 512, 32).unwrap();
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
            j.as_mut().begin(&mut m, id, Tier::Disk, 512, 1).unwrap();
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
        j.as_mut().begin(&mut m, id, Tier::Disk, 512, 3).unwrap();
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
fn unknown_flush_retains_step_and_both_backings() {
    unsafe {
        let mut m = memory();
        let id = m.allocate(Kind::KvBlock, Tier::Ram, 1536, 512).unwrap();
        let q = Queue::new();
        let mut j = job(q.clone());
        j.as_mut().begin(&mut m, id, Tier::Disk, 512, 1).unwrap();
        j.as_mut().poll(&mut m).unwrap();
        for _ in 0..4 {
            q.0.borrow_mut().ready = true;
            j.as_mut().poll(&mut m).unwrap();
        }
        assert!(q.0.borrow().flush);
        q.0.borrow_mut().unknown = true;
        assert_eq!(j.as_mut().poll(&mut m).unwrap(), MoveStatus::Quarantined);
        assert!(!j.is_drained());
        assert_eq!(m.free(id), Err(memory::Error::Busy));
        assert_eq!(m.stats(Tier::Ram).free_bytes, 2560);
        assert_eq!(m.stats(Tier::Disk).free_bytes, 2560);
        assert!(j.plan.is_some() && j.step.is_some());
        core::mem::forget(j); // device reset has not proven a terminal fence
    }
}
#[test]
fn namespace_and_readonly_admission_reject_before_dma_or_published_reservation() {
    unsafe {
        let mut m = memory();
        let id = m.allocate(Kind::KvBlock, Tier::Ram, 1536, 512).unwrap();
        let q = Queue::new();
        let cache = CacheQueue::new(q.clone(), BASE, 4096).unwrap();
        assert_eq!(cache.validate(BASE - 1, 1), Err(Error::Invalid));
        assert_eq!(cache.validate(BASE + 4095, 2), Err(Error::Invalid));
        assert_eq!(cache.validate(BASE, 4096), Ok(()));
        assert_eq!(cache.validate(u64::MAX, 2), Err(Error::Invalid));
        q.0.borrow_mut().writable = false;
        assert!(matches!(
            CacheQueue::new(q.clone(), BASE, 4096),
            Err(Error::Invalid)
        ));
        let mut j = Box::pin(ObjectMove::new(cache, 512).unwrap());
        assert_eq!(
            j.as_mut().begin(&mut m, id, Tier::Disk, 512, 1),
            Err(Error::Invalid)
        );
        assert_eq!(m.stats(Tier::Disk).free_bytes, 4096);
        assert_eq!(q.0.borrow().writes, 0);
        assert!(j.plan.is_none());
    }
}

#[test]
fn disk_destination_is_confined_to_its_writable_namespace_in_the_original_table() {
    unsafe {
        let mut m = memory();
        m.add_range(
            Tier::Disk,
            Range {
                address: 0,
                bytes: 4096,
            },
        )
        .unwrap();
        let source = m
            .import(
                Kind::Program,
                Tier::Disk,
                Range {
                    address: 512,
                    bytes: 512,
                },
            )
            .unwrap();
        let id = m.allocate(Kind::KvBlock, Tier::Ram, 1536, 512).unwrap();
        let q = Queue::new();
        let mut j = job(q.clone());
        j.as_mut()
            .begin_within(
                &mut m,
                id,
                Tier::Disk,
                512,
                Some(Range {
                    address: BASE,
                    bytes: 4096,
                }),
                31,
            )
            .unwrap();
        assert_eq!(drain(&mut j, &mut m, &q), MoveStatus::Committed);
        assert_eq!(m.get(id).unwrap().location.address, BASE);
        assert_eq!(m.get(source).unwrap().location.address, 512);
        let mut back = job(q.clone());
        back.as_mut().begin(&mut m, id, Tier::Ram, 512, 32).unwrap();
        assert_eq!(drain(&mut back, &mut m, &q), MoveStatus::Committed);
        let mut too_small = job(q.clone());
        assert_eq!(
            too_small.as_mut().begin_within(
                &mut m,
                id,
                Tier::Disk,
                512,
                Some(Range {
                    address: BASE + 3584,
                    bytes: 512
                }),
                33
            ),
            Err(Error::Capacity)
        );
        assert!(too_small.plan.is_none());
        assert_eq!(m.get(id).unwrap().location.tier, Tier::Ram);
    }
}

#[test]
fn pinned_frame_admission_preserves_the_pin_on_busy_capacity_and_transport_refusal() {
    unsafe {
        let mut m = memory();
        let id = m.allocate(Kind::KvBlock, Tier::Ram, 1536, 512).unwrap();
        let original = m.get(id).unwrap();
        let mut source = Some(m.pin(id).unwrap());
        let q = Queue::new();
        let mut j = job(q.clone());
        let extra = m.pin(id).unwrap();
        assert_eq!(
            j.as_mut().begin_from_lease(
                &mut m,
                &mut source,
                Tier::Disk,
                512,
                Some(Range {
                    address: BASE,
                    bytes: 4096
                }),
                21
            ),
            Err(Error::State)
        );
        assert_eq!(m.pinned(source.as_ref().unwrap()).unwrap(), original);
        assert_eq!(m.stats(Tier::Disk).free_bytes, 4096);
        m.unpin(extra).unwrap();
        assert_eq!(
            j.as_mut().begin_from_lease(
                &mut m,
                &mut source,
                Tier::Disk,
                512,
                Some(Range {
                    address: BASE + 3584,
                    bytes: 512
                }),
                21
            ),
            Err(Error::Capacity)
        );
        assert_eq!(m.pinned(source.as_ref().unwrap()).unwrap(), original);
        q.0.borrow_mut().writable = false;
        assert_eq!(
            j.as_mut().begin_from_lease(
                &mut m,
                &mut source,
                Tier::Disk,
                512,
                Some(Range {
                    address: BASE,
                    bytes: 4096
                }),
                21
            ),
            Err(Error::Invalid)
        );
        assert_eq!(m.pinned(source.as_ref().unwrap()).unwrap(), original);
        assert_eq!(m.stats(Tier::Disk).free_bytes, 4096);
        assert!(j.is_drained() == false);
        assert_eq!(q.0.borrow().writes, 0);
        assert_eq!(m.free(id), Err(memory::Error::Busy));
        // Exactly one pin remains: a normal ObjectMove cannot bypass it.
        assert!(matches!(
            m.begin_move(id, Tier::Disk, 512),
            Err(memory::Error::Busy)
        ));
        m.unpin(source.take().unwrap()).unwrap();
        m.free(id).unwrap();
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
            .begin_from_lease(
                &mut m,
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
            .begin_from_lease(&mut m, &mut disk_pin, Tier::Ram, 512, None, 22)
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
#[test]
fn an_unknown_flush_after_pin_handoff_retains_the_original_move_owners() {
    unsafe {
        let mut m = memory();
        let id = m.allocate(Kind::KvBlock, Tier::Ram, 1536, 512).unwrap();
        let q = Queue::new();
        let mut j = job(q.clone());
        let mut source = Some(m.pin(id).unwrap());
        j.as_mut()
            .begin_from_lease(
                &mut m,
                &mut source,
                Tier::Disk,
                512,
                Some(Range {
                    address: BASE,
                    bytes: 4096,
                }),
                31,
            )
            .unwrap();
        j.as_mut().poll(&mut m).unwrap();
        for _ in 0..4 {
            q.0.borrow_mut().ready = true;
            j.as_mut().poll(&mut m).unwrap();
        }
        assert!(q.0.borrow().flush);
        q.0.borrow_mut().unknown = true;
        assert_eq!(j.as_mut().poll(&mut m).unwrap(), MoveStatus::Quarantined);
        assert!(source.is_none());
        assert!(!j.is_drained());
        assert!(j.plan.is_some() && j.step.is_some());
        assert_eq!(m.pin(id).unwrap_err(), memory::Error::Busy);
        assert_eq!(m.stats(Tier::Ram).free_bytes, 2560);
        assert_eq!(m.stats(Tier::Disk).free_bytes, 2560);
        core::mem::forget(j); // The test has no actual reset or final flush fence.
    }
}

// The same original BlockQueue fixture above drives Memory's joined
// radix/ObjectMove owner. Payload/flush completion remain CPU emulation.
use crate::{
    memory::state::prefix::{self as radix, snapshot::Snapshot},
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
            epoch: 7,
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
            owner,
            version,
            &schema,
            frame,
            &mut prefix,
            ticket,
        )
        .unwrap();
        queue.0.borrow_mut().ram[..32].copy_from_slice(&prefix);
        let snapshot = save
            .finish(
                &mut memory,
                Completion {
                    ticket,
                    result: Ok(()),
                    busy_ns: 0,
                },
                version,
                version,
            )
            .ok()
            .unwrap();
        let mut cache = Box::new(core::mem::zeroed());
        let mut entry = Box::new(core::mem::zeroed());
        let mut nodes: Box<[radix::Node; 2]> = Box::new(core::mem::zeroed());
        let key = Box::new([7, 8, 9]);
        let identity = radix::Identity {
            image: 7,
            model_generation: 1,
            storage_owner: 1,
            storage_generation: 1,
            layout: 3,
            tokenizer: 7,
            adapter: 0,
            scope: 1,
        };
        let mut capacity = [0; 3];
        capacity[Tier::Ram as usize] = 32768;
        capacity[Tier::Disk as usize] = 32768;
        assert_eq!(
            radix::mos_prefix_cache_init(
                &mut *cache,
                nodes.as_mut_ptr(),
                2,
                &identity,
                capacity.as_ptr()
            ),
            0
        );
        assert_eq!(
            radix::mos_prefix_save_begin(
                &mut *cache,
                &mut *entry,
                &identity,
                key.as_ptr(),
                3,
                12,
                3,
                512,
                radix::Backing {
                    handle: 10,
                    bytes: frame.bytes,
                    tier: Tier::Ram as u32
                }
            ),
            0
        );
        assert_eq!(radix::mos_prefix_save_finish(&mut *entry, 0), 0);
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
    unsafe fn acquire(&mut self) -> (i32, radix::Lease) {
        let mut lease = radix::Lease {
            entry: core::ptr::null_mut(),
            epoch: 0,
        };
        let identity = self.cache.identity;
        let prompt = [7, 8, 9, 10];
        let found =
            radix::mos_prefix_acquire(&mut *self.cache, &identity, prompt.as_ptr(), 4, &mut lease);
        (found, lease)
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
fn cache_radix_and_snapshot_follow_the_same_frame_through_flush_and_different_ram_readback() {
    unsafe {
        let mut c = Cached::new();
        let id = c.snapshot.object();
        let version = c.snapshot.version();
        let original = c.memory.get(id).unwrap();
        let n = original.bytes as usize;
        let expected = c.queue.0.borrow().ram[..n].to_vec();
        let ram_charge = c.cache.used[Tier::Ram as usize];
        let mut source = Some(c.memory.pin(id).unwrap());
        let mut store = c.operation();
        store
            .as_mut()
            .begin(
                &mut c.memory,
                &c.snapshot,
                &mut *c.entry,
                &mut source,
                Tier::Disk,
                Some(Range {
                    address: BASE,
                    bytes: 32768,
                }),
                4096,
                11,
                51,
            )
            .unwrap();
        assert!(source.is_none());
        assert_eq!(c.acquire().0, 0, "moving entries admit no new readers");
        assert_eq!(c.cache.used[Tier::Disk as usize], original.bytes);
        assert_eq!(c.cache.used[Tier::Ram as usize], ram_charge);
        store.as_mut().poll(&mut c.memory).unwrap();
        while !c.queue.0.borrow().flush {
            c.queue.0.borrow_mut().ready = true;
            assert_eq!(
                store.as_mut().poll(&mut c.memory).unwrap(),
                MoveStatus::Pending
            );
        }
        assert_eq!(c.entry.backing.tier, Tier::Ram as u32);
        assert_eq!(c.memory.get(id).unwrap(), original);
        assert_eq!(c.acquire().0, 0);
        assert_eq!(store.status(), Some(MoveStatus::Pending));
        assert_eq!(c.drain(&mut store), MoveStatus::Committed);
        assert!(store.is_drained());
        assert_eq!(c.entry.backing.tier, Tier::Disk as u32);
        assert_eq!(
            c.cache.used[Tier::Ram as usize],
            ram_charge - original.bytes
        );
        let (rc, mut lease) = c.acquire();
        assert_eq!(rc, 1);
        assert_eq!(radix::mos_prefix_release(&mut lease), 0);
        let block = c
            .memory
            .allocate(Kind::Tensor, Tier::Ram, original.bytes, 4096)
            .unwrap();
        assert_eq!(
            c.memory.get(block).unwrap().location.address,
            original.location.address
        );
        c.queue.0.borrow_mut().ram[..n].fill(0);
        let mut no_cpu_pin = None;
        // The one admitted cache queue/metadata services both directions. Reuse
        // follows its real terminal fence; no replacement device is constructed.
        store
            .as_mut()
            .begin(
                &mut c.memory,
                &c.snapshot,
                &mut *c.entry,
                &mut no_cpu_pin,
                Tier::Ram,
                None,
                4096,
                12,
                52,
            )
            .unwrap();
        assert_eq!(c.acquire().0, 0);
        assert_eq!(c.drain(&mut store), MoveStatus::Committed);
        assert!(store.is_drained());
        let restored = c.memory.get(id).unwrap();
        assert_ne!(restored.location.address, original.location.address);
        assert_eq!(restored.id, original.id);
        assert_eq!(restored.version, original.version + 2);
        assert_eq!(
            c.snapshot.version(),
            version,
            "physical migration never changes the saved semantic Version"
        );
        let at = (restored.location.address - 4096) as usize;
        assert_eq!(&c.queue.0.borrow().ram[at..at + n], expected.as_slice());
        assert_eq!(c.entry.backing.tier, Tier::Ram as u32);
        assert_eq!(c.cache.used[Tier::Disk as usize], 0);
        assert_eq!(c.cache.used[Tier::Ram as usize], ram_charge);
        assert_eq!(c.queue.0.borrow().flushes, 1);
        let prefix = c.queue.0.borrow().ram[at..at + 32].to_vec();
        let ticket = Ticket { step: 61, op: 0 };
        let foreign = c.memory.get(block).unwrap().id;
        let (error, snapshot) = c
            .snapshot
            .prepare_restore(&mut c.memory, foreign, &[19; 32], &prefix, ticket)
            .err()
            .unwrap();
        assert_eq!(
            error,
            radix::snapshot::Error::Stale,
            "a foreign logical owner cannot use relocated state"
        );
        let restore = snapshot
            .prepare_restore(&mut c.memory, c.owner, &[19; 32], &prefix, ticket)
            .ok()
            .unwrap();
        let snapshot = restore
            .finish(
                &mut c.memory,
                Completion {
                    ticket,
                    result: Ok(()),
                    busy_ns: 0,
                },
                version,
            )
            .ok()
            .unwrap();
        assert_eq!(snapshot.version(), version);
        assert_eq!(snapshot.object(), id);
    }
}
#[test]
fn cache_move_refusal_and_cancel_restore_both_ledgers_and_the_original_source() {
    unsafe {
        let mut c = Cached::new();
        let id = c.snapshot.object();
        let original = c.memory.get(id).unwrap();
        let used = c.cache.used;
        let mut source = Some(c.memory.pin(id).unwrap());
        let mut op = c.operation();
        let (rc, mut reader) = c.acquire();
        assert_eq!(rc, 1);
        assert_eq!(
            op.as_mut().begin(
                &mut c.memory,
                &c.snapshot,
                &mut *c.entry,
                &mut source,
                Tier::Disk,
                Some(Range {
                    address: BASE,
                    bytes: 32768
                }),
                4096,
                11,
                71
            ),
            Err(Error::State)
        );
        assert_eq!(c.memory.pinned(source.as_ref().unwrap()).unwrap(), original);
        assert_eq!(c.cache.used, used);
        assert_eq!(radix::mos_prefix_release(&mut reader), 0);
        assert_eq!(
            op.as_mut().begin(
                &mut c.memory,
                &c.snapshot,
                &mut *c.entry,
                &mut source,
                Tier::Disk,
                Some(Range {
                    address: BASE,
                    bytes: 512
                }),
                4096,
                11,
                71
            ),
            Err(Error::Capacity)
        );
        assert_eq!(c.cache.used, used);
        assert_eq!(c.memory.pinned(source.as_ref().unwrap()).unwrap(), original);
        c.queue.0.borrow_mut().writable = false;
        assert_eq!(
            op.as_mut().begin(
                &mut c.memory,
                &c.snapshot,
                &mut *c.entry,
                &mut source,
                Tier::Disk,
                Some(Range {
                    address: BASE,
                    bytes: 32768
                }),
                4096,
                11,
                71
            ),
            Err(Error::Invalid)
        );
        assert_eq!(c.cache.used, used);
        assert_eq!(c.memory.pinned(source.as_ref().unwrap()).unwrap(), original);
        c.queue.0.borrow_mut().writable = true;
        op.as_mut()
            .begin(
                &mut c.memory,
                &c.snapshot,
                &mut *c.entry,
                &mut source,
                Tier::Disk,
                Some(Range {
                    address: BASE,
                    bytes: 32768,
                }),
                4096,
                11,
                71,
            )
            .unwrap();
        op.as_mut().poll(&mut c.memory).unwrap();
        op.as_mut().cancel().unwrap();
        assert_eq!(c.acquire().0, 0);
        assert_eq!(c.drain(&mut op), MoveStatus::Cancelled);
        assert!(op.is_drained());
        assert_eq!(c.cache.used, used);
        assert_eq!(c.entry.backing.tier, Tier::Ram as u32);
        assert_eq!(c.memory.get(id).unwrap(), original);
        assert_eq!(c.queue.0.borrow().flushes, 1);
        let (rc, mut lease) = c.acquire();
        assert_eq!(rc, 1);
        assert_eq!(radix::mos_prefix_release(&mut lease), 0);
    }
}
#[test]
fn unknown_cache_flush_keeps_the_radix_hidden_and_both_original_extents_owned() {
    unsafe {
        let mut c = Cached::new();
        let id = c.snapshot.object();
        let original = c.memory.get(id).unwrap();
        let used = c.cache.used;
        let mut source = Some(c.memory.pin(id).unwrap());
        let mut op = c.operation();
        op.as_mut()
            .begin(
                &mut c.memory,
                &c.snapshot,
                &mut *c.entry,
                &mut source,
                Tier::Disk,
                Some(Range {
                    address: BASE,
                    bytes: 32768,
                }),
                4096,
                11,
                81,
            )
            .unwrap();
        op.as_mut().poll(&mut c.memory).unwrap();
        while !c.queue.0.borrow().flush {
            c.queue.0.borrow_mut().ready = true;
            op.as_mut().poll(&mut c.memory).unwrap();
        }
        c.queue.0.borrow_mut().unknown = true;
        assert_eq!(
            op.as_mut().poll(&mut c.memory).unwrap(),
            MoveStatus::Quarantined
        );
        assert!(!op.is_drained());
        assert!(source.is_none());
        assert_eq!(c.acquire().0, 0);
        let mut no_pin = None;
        assert_eq!(
            op.as_mut().begin(
                &mut c.memory,
                &c.snapshot,
                &mut *c.entry,
                &mut no_pin,
                Tier::Ram,
                None,
                4096,
                12,
                82
            ),
            Err(Error::State)
        );
        assert_eq!(c.memory.pin(id).unwrap_err(), memory::Error::Busy);
        assert_eq!(c.memory.get(id).unwrap(), original);
        assert_eq!(c.cache.used[Tier::Ram as usize], used[Tier::Ram as usize]);
        assert_eq!(c.cache.used[Tier::Disk as usize], original.bytes);
        core::mem::forget(op);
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
            )
            .unwrap();
        assert_eq!(c.drain(&mut op), MoveStatus::Committed);
        let (found, lease) = c.acquire();
        assert_eq!(found, 1);
        let old = lease.epoch;
        let mut reader = Some(lease);
        let version = c.snapshot.version();
        op.as_mut()
            .begin_for_read(&mut c.memory, &c.snapshot, &mut reader, None, 4096, 12, 92)
            .unwrap();
        assert!(reader.is_none());
        assert_eq!(c.acquire().0, 0);
        assert_eq!(op.as_mut().take_reader().err(), Some(Error::State));
        assert_eq!(c.drain(&mut op), MoveStatus::Committed);
        let mut returned = op.as_mut().take_reader().unwrap().unwrap();
        assert_eq!(returned.entry, &mut *c.entry as *mut _);
        assert_eq!(returned.epoch, c.entry.epoch);
        assert_ne!(returned.epoch, old);
        assert_eq!(c.entry.readers, 1);
        assert_eq!(c.snapshot.version(), version);
        // Flush hides future lookup but the original readback reader survives.
        radix::invalidate_entry(&mut *c.entry).unwrap();
        assert_eq!(c.acquire().0, 0);
        assert_eq!(radix::mos_prefix_release(&mut returned), 0);
        assert_eq!(radix::mos_prefix_remove(&mut *c.entry), 0);
    }
}
#[test]
fn readback_refusal_and_cancellation_preserve_the_original_reader_epoch() {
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
                101,
            )
            .unwrap();
        assert_eq!(c.drain(&mut op), MoveStatus::Committed);
        let (_, lease) = c.acquire();
        let old = lease.epoch;
        let mut reader = Some(lease);
        let (_, mut other) = c.acquire();
        assert_eq!(
            op.as_mut().begin_for_read(
                &mut c.memory,
                &c.snapshot,
                &mut reader,
                None,
                4096,
                12,
                102
            ),
            Err(Error::State)
        );
        assert_eq!(c.entry.readers, 2);
        assert_eq!(reader.as_ref().unwrap().epoch, old);
        assert_eq!(radix::mos_prefix_release(&mut other), 0);
        let used = c.cache.used;
        assert_eq!(
            op.as_mut().begin_for_read(
                &mut c.memory,
                &c.snapshot,
                &mut reader,
                Some(Range {
                    address: 4096,
                    bytes: 512
                }),
                4096,
                12,
                102
            ),
            Err(Error::Capacity)
        );
        assert_eq!(c.cache.used, used);
        assert_eq!(c.entry.readers, 1);
        assert_eq!(reader.as_ref().unwrap().epoch, old);
        op.as_mut()
            .begin_for_read(&mut c.memory, &c.snapshot, &mut reader, None, 4096, 12, 103)
            .unwrap();
        op.as_mut().cancel().unwrap();
        assert_eq!(c.drain(&mut op), MoveStatus::Cancelled);
        let mut returned = op.as_mut().take_reader().unwrap().unwrap();
        assert_eq!(returned.epoch, old);
        assert_eq!(c.entry.readers, 1);
        assert_eq!(c.entry.backing.tier, Tier::Disk as u32);
        assert_eq!(radix::mos_prefix_release(&mut returned), 0);
    }
}
#[test]
fn uncertain_readback_keeps_the_lookup_reader_and_both_backings() {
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
                111,
            )
            .unwrap();
        assert_eq!(c.drain(&mut op), MoveStatus::Committed);
        let (_, lease) = c.acquire();
        let mut reader = Some(lease);
        op.as_mut()
            .begin_for_read(&mut c.memory, &c.snapshot, &mut reader, None, 4096, 12, 112)
            .unwrap();
        op.as_mut().poll(&mut c.memory).unwrap();
        op.as_mut().poll(&mut c.memory).unwrap();
        assert!(c.queue.0.borrow().pending);
        c.queue.0.borrow_mut().unknown = true;
        assert_eq!(
            op.as_mut().poll(&mut c.memory).unwrap(),
            MoveStatus::Quarantined
        );
        assert!(reader.is_none());
        assert_eq!(op.as_mut().take_reader().err(), Some(Error::State));
        assert!(!op.is_drained());
        assert_eq!(c.acquire().0, 0);
        assert_eq!(
            c.memory.pin(c.snapshot.object()).err(),
            Some(memory::Error::Busy)
        );
        core::mem::forget(op); // No actual device reset or known final fence.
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
