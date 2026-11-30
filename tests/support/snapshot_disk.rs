// SPDX-License-Identifier: MIT
//! Full model frames through the original Snapshot/radix/Move protocol.
//! RAM, disk, DMA payload visibility and flush completions are CPU emulation.
use super::support::Owner;
use modelos_core::{
    disk::{BlockQueue, CacheQueue, MoveStatus},
    memory::{
        self,
        state::prefix::{self as radix, snapshot::Snapshot},
        tier::Migration,
        Range, Tier,
    },
    resources::Posted,
    Error, Result,
};
use std::{
    cell::RefCell,
    collections::{BTreeMap, VecDeque},
    rc::Rc,
};
const BASE: u64 = 2 << 48;
const CHUNK: u32 = 4 << 20;
#[derive(Clone, Copy)]
enum Command {
    Read(u64, u64, u32),
    Write(u64, u64, u32),
    Flush,
}
struct Io {
    ram: BTreeMap<u64, Vec<u8>>,
    disk: Vec<u8>,
    commands: VecDeque<Command>,
    flush_ready: bool,
    writes: u32,
    reads: u32,
    flushes: u32,
    peak: usize,
}
#[derive(Clone)]
struct Queue(Rc<RefCell<Io>>);
impl Queue {
    fn post(&mut self, c: Command) -> Result<Posted> {
        let mut q = self.0.borrow_mut();
        if q.commands.len() == 8 {
            return Ok(Posted::Busy);
        }
        q.commands.push_back(c);
        q.peak = q.peak.max(q.commands.len());
        Ok(Posted::Accepted)
    }
    fn ram(q: &Io, address: u64, bytes: u32) -> (u64, usize) {
        let (&base, data) = q
            .ram
            .range(..=address)
            .next_back()
            .expect("admitted RAM backing");
        let at = (address - base) as usize;
        assert!(at + bytes as usize <= data.len());
        (base, at)
    }
}
impl BlockQueue for Queue {
    fn max_in_flight(&self) -> usize {
        8
    }
    fn validate(&self, a: u64, n: u64) -> Result<()> {
        if n != 0
            && a.checked_add(n)
                .is_some_and(|e| e <= self.0.borrow().disk.len() as u64)
        {
            Ok(())
        } else {
            Err(Error::Invalid)
        }
    }
    fn validate_write(&self, a: u64, n: u64) -> Result<()> {
        if (a | n) & 511 != 0 {
            return Err(Error::Invalid);
        }
        self.validate(a, n)
    }
    fn max_bytes(&self, _: u64, _: u64, n: u32) -> u32 {
        n.min(CHUNK)
    }
    fn max_write_bytes(&self, _: u64, _: u64, n: u32) -> u32 {
        n.min(CHUNK)
    }
    fn post(&mut self, s: u64, d: u64, n: u32) -> Result<Posted> {
        Queue::post(self, Command::Read(s, d, n))
    }
    fn post_write(&mut self, s: u64, d: u64, n: u32) -> Result<Posted> {
        Queue::post(self, Command::Write(s, d, n))
    }
    fn post_flush(&mut self) -> Result<Posted> {
        Queue::post(self, Command::Flush)
    }
    fn poll(&mut self) -> Result<Option<Result<()>>> {
        let mut q = self.0.borrow_mut();
        let Some(c) = q.commands.front().copied() else {
            return Ok(None);
        };
        if matches!(c, Command::Flush) && !q.flush_ready {
            return Ok(None);
        }
        q.commands.pop_front();
        match c {
            Command::Write(s, d, n) => {
                let (base, at) = Self::ram(&q, s, n);
                let v = q.ram[&base][at..at + n as usize].to_vec();
                q.disk[d as usize..d as usize + n as usize].copy_from_slice(&v);
                q.writes += 1;
            }
            Command::Read(s, d, n) => {
                let (base, at) = Self::ram(&q, d, n);
                let v = q.disk[s as usize..s as usize + n as usize].to_vec();
                q.ram.get_mut(&base).unwrap()[at..at + n as usize].copy_from_slice(&v);
                q.reads += 1;
            }
            Command::Flush => q.flushes += 1,
        }
        Ok(Some(Ok(())))
    }
}

/// Caller has emulated the SAVE's final data fence. The actual original
/// GPU Mapping is retired before Move; its replacement is a fresh mapping.
pub fn roundtrip(
    owner: &mut Owner,
    snapshot: Snapshot,
    mapping: modelos_core::gpu::page_tables::Mapping,
    mut bytes: Vec<u8>,
) -> (Snapshot, modelos_core::gpu::page_tables::Mapping, Vec<u8>) {
    unsafe {
        let id = snapshot.object();
        assert_eq!(mapping.object(), id);
        let original = owner.memory.get(id).unwrap();
        let version = snapshot.version();
        let old_va = mapping.virtual_address();
        bytes.resize(original.bytes as usize, 0);
        owner.unmap(mapping);
        let q = Queue(Rc::new(RefCell::new(Io {
            ram: BTreeMap::from([(original.location.address, bytes)]),
            disk: vec![0; original.bytes as usize],
            commands: VecDeque::new(),
            flush_ready: false,
            writes: 0,
            reads: 0,
            flushes: 0,
            peak: 0,
        })));
        let mut cache: Box<radix::Cache> = Box::new(core::mem::zeroed());
        let mut entry: Box<radix::Entry> = Box::new(core::mem::zeroed());
        let mut nodes: [radix::Node; 2] = core::mem::zeroed();
        let key = [10u32, 11, 12];
        let identity = radix::Identity {
            image: 4,
            model_generation: 1,
            storage_owner: 1,
            storage_generation: 1,
            layout: 4,
            tokenizer: 4,
            adapter: 0,
            scope: 7,
        };
        let metadata = 12
            + core::mem::size_of::<radix::Entry>() as u64
            + core::mem::size_of::<radix::Cache>() as u64
            + core::mem::size_of_val(&nodes) as u64;
        let mut capacity = [0; memory::TIERS];
        capacity[Tier::Ram as usize] = original.bytes + metadata;
        capacity[Tier::Disk as usize] = original.bytes;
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
                version.position,
                snapshot.frame().space.payload_bytes,
                radix::Backing {
                    handle: 1,
                    bytes: original.bytes,
                    tier: Tier::Ram as u32
                }
            ),
            0
        );
        assert_eq!(radix::mos_prefix_save_finish(&mut *entry, 0), 0);
        let queue = CacheQueue::admit(
            q.clone(),
            Range {
                address: BASE,
                bytes: original.bytes,
            },
            &mut owner.memory,
        )
        .ok()
        .unwrap();
        let mut movement = Box::pin(Migration::new(queue, CHUNK).unwrap());
        let mut pin = Some(owner.memory.pin(id).unwrap());
        movement
            .as_mut()
            .begin(
                &mut owner.memory,
                &snapshot,
                &mut *entry,
                &mut pin,
                Tier::Disk,
                Some(Range {
                    address: BASE,
                    bytes: original.bytes,
                }),
                4096,
                2,
                71,
            )
            .unwrap();
        assert!(pin.is_none());
        let ticks = original.bytes.div_ceil(CHUNK as u64) as usize * 2 + 32;
        for _ in 0..ticks {
            assert_eq!(
                movement.as_mut().poll(&mut owner.memory).unwrap(),
                MoveStatus::Pending
            );
            if matches!(q.0.borrow().commands.front(), Some(Command::Flush)) {
                break;
            }
        }
        assert!(matches!(
            q.0.borrow().commands.front(),
            Some(Command::Flush)
        ));
        assert_eq!(owner.memory.get(id).unwrap().location, original.location);
        assert_eq!(entry.backing.tier, Tier::Ram as u32);
        assert_eq!(cache.used[Tier::Disk as usize], original.bytes);
        let prompt = [10u32, 11, 12, 13];
        let mut lease = radix::Lease {
            entry: core::ptr::null_mut(),
            epoch: 0,
        };
        assert_eq!(
            radix::mos_prefix_acquire(&mut *cache, &identity, prompt.as_ptr(), 4, &mut lease),
            0
        );
        q.0.borrow_mut().flush_ready = true;
        let mut status = MoveStatus::Pending;
        for _ in 0..ticks {
            status = movement.as_mut().poll(&mut owner.memory).unwrap();
            if status != MoveStatus::Pending {
                break;
            }
        }
        assert_eq!(status, MoveStatus::Committed);
        assert_eq!(owner.memory.get(id).unwrap().location.tier, Tier::Disk);
        assert_eq!(entry.backing.tier, Tier::Disk as u32);
        assert_eq!(cache.used[Tier::Ram as usize], metadata);
        assert_eq!(snapshot.version(), version);
        let expected =
            q.0.borrow_mut()
                .ram
                .remove(&original.location.address)
                .unwrap();
        let write_mismatches = expected
            .iter()
            .zip(&q.0.borrow().disk)
            .filter(|(a, b)| a != b)
            .count();
        let destination = original.location.address + original.bytes + 4096;
        q.0.borrow_mut()
            .ram
            .insert(destination, vec![0xcc; original.bytes as usize]);
        assert_eq!(
            radix::mos_prefix_acquire(&mut *cache, &identity, prompt.as_ptr(), 4, &mut lease),
            1
        );
        let mut reader = Some(lease);
        movement
            .as_mut()
            .begin_for_read(
                &mut owner.memory,
                &snapshot,
                &mut reader,
                Some(Range {
                    address: destination,
                    bytes: original.bytes,
                }),
                4096,
                3,
                72,
            )
            .unwrap();
        assert!(reader.is_none());
        assert_eq!(owner.memory.pin(id).err(), Some(memory::Error::Busy));
        for _ in 0..ticks {
            status = movement.as_mut().poll(&mut owner.memory).unwrap();
            if status != MoveStatus::Pending {
                break;
            }
        }
        assert_eq!(status, MoveStatus::Committed);
        let observed = q.0.borrow_mut().ram.remove(&destination).unwrap();
        let read_mismatches = expected
            .iter()
            .zip(&observed)
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(owner.memory.get(id).unwrap().location.address, destination);
        assert_eq!(entry.backing.tier, Tier::Ram as u32);
        assert_eq!(cache.used[Tier::Disk as usize], 0);
        assert_eq!(snapshot.version(), version);
        let mut lease = movement.as_mut().take_reader().unwrap().unwrap();
        assert_eq!(lease.entry, &mut *entry as *mut _);
        assert_eq!(lease.epoch, entry.epoch);
        assert_eq!(radix::mos_prefix_release(&mut lease), 0);
        assert_eq!(radix::mos_prefix_remove(&mut *entry), 0);
        let new_mapping = owner.map_object(id, old_va + (1 << 32));
        assert_ne!(new_mapping.virtual_address(), old_va);
        let io = q.0.borrow();
        println!("hybrid_frame_Move bytes={} writes={} reads={} flushes={} peak_in_flight={} write_byte_differences={write_mismatches} read_byte_differences={read_mismatches}; SAME Snapshot/Migration/CacheQueue/ObjectMemory, changed RAM/GPU placement; payload/DMA/flush EMULATED, no physical disk/GPU/cache-hit claim",original.bytes,io.writes,io.reads,io.flushes,io.peak);
        (snapshot, new_mapping, observed)
    }
}
