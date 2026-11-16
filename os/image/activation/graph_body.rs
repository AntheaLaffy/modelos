// SPDX-License-Identifier: MIT
//! A graph Image's parts into pinned RAM through the SAME reader and
//! DiskDevice/Move/Step the native body uses.
//!
//! The parts differ from a native Image's: this one names its banks in its
//! own directory rather than in a header, and its plan is
//! `destination_offset` into an address space the banks share, not a private
//! buffer per bank. Its tensors also overlap each other — 1,439 of 2,073
//! spans alias a neighbour, because packed quantization shares bytes — so a
//! buffer per bank would both duplicate those bytes and exhaust the 341-slot
//! object table. Each bank class therefore gets ONE arena, and each load is
//! one `Move` into it at the plan's own destination offset.
//!
//! Two kinds are counted and left for the device that owns them: a zero fill
//! ("an Op, never borrowed captured live memory") is written here with no
//! device posted, and a weight-sourced bank is a logical offset into the
//! weight source disk, which is a second admitted device.
use super::GraphParts;
use crate::{
    engine::{Device, Node, Op, Status, Step},
    image::{
        graph_loads::{GraphBank, GraphLoad, GraphLoads, GraphSource},
        FileRange, ModelSource,
    },
    memory::{Move, ObjectId, Tier},
    platform::objects::{self, RamBuffer},
    Error, Result,
};
use core::{
    mem::{align_of, size_of, MaybeUninit},
    ptr,
};

/// One arena's retained backing, its extent, and its Step bookkeeping.
struct Arena {
    buffer: Option<RamBuffer>,
    /// Bytes the plan's destinations reach, which is what the arena holds.
    bytes: u64,
    loads: u32,
    zeroed: u32,
}

/// One load's retained owners, from its plan to its drained Step.
struct Read {
    bank: GraphBank,
    bytes: u64,
    /// Which arena the destination lives in, and where inside it.
    arena: usize,
    destination: u64,
    source: FileRange,
    plan: MaybeUninit<Move>,
    leading: usize,
    logical: usize,
    transfer: u64,
    step: u64,
    /// Written here rather than read: no device is posted for it.
    zero: bool,
}

/// A bank after its exact disk Step, as a slice of its arena.
pub struct LoadedBank {
    pub bank: GraphBank,
    pub object: ObjectId,
    pub bytes: &'static [u8],
}

/// One retained graph body activation.
#[must_use = "Retain original body/reader/Step owners through actual drainage or reset"]
pub struct GraphBody {
    disk: super::Source,
    source: &'static crate::memory::Lease,
    segment: ModelSource,
    metadata: Option<RamBuffer>,
    /// The metadata disk's admitted extent, which the plan is bounded by.
    disk_object: ObjectId,
    arenas: [Arena; 3],
    reads: *mut Read,
    count: usize,
    current: usize,
    next: u64,
    step: Option<Step<'static, 1, 0>>,
    failed: Option<Error>,
    /// Loads the plan names from the weight source.
    weight: u32,
    done: bool,
    started: u64,
}

const PROGRAM: usize = 0;
const TENSOR: usize = 1;
const CONTROL: usize = 2;

impl GraphBody {
    /// Plan and start every load the Image's directory names.
    ///
    /// # Safety
    /// Serialized owner after the metadata reads and direct-map setup. Every
    /// source and destination is private and stays pinned through all
    /// accepted DMA and later GPU readers. Step ids continue from the
    /// metadata owner's.
    pub unsafe fn new(parts: GraphParts, now: u64) -> core::result::Result<Self, (Error, Self)> {
        let next = parts.next_step;
        let mut body = Self {
            disk: parts.disk,
            source: parts.source,
            segment: parts.segment,
            metadata: None,
            disk_object: parts.disk_object,
            arenas: [
                Arena { buffer: None, bytes: 0, loads: 0, zeroed: 0 },
                Arena { buffer: None, bytes: 0, loads: 0, zeroed: 0 },
                Arena { buffer: None, bytes: 0, loads: 0, zeroed: 0 },
            ],
            reads: ptr::null_mut(),
            count: 0,
            current: 0,
            next,
            step: None,
            failed: None,
            weight: 0,
            done: false,
            started: now,
        };
        match body.prepare(&parts.directory) {
            Ok(()) => Ok(body),
            Err(e) => {
                body.failed = Some(e);
                Err((e, body))
            }
        }
    }

    unsafe fn prepare(&mut self, directory: &crate::image::Directory<'static>) -> Result<()> {
        if !matches!(self.segment, ModelSource::Graph { .. }) {
            return Err(Error::Invalid);
        }
        // The plan compares the two segment ends against the metadata disk's
        // own length, and the source disk's length against the capacity the
        // Image's catalogue declares for it. The first is this activation's
        // admitted extent; the second is the declaration, because nothing
        // has brought the weight source up yet.
        let metadata = objects::with_memory(|m| m.get(self.disk_object).map(|o| o.bytes))
            .map_err(|_| Error::Stale)?;
        let catalogue = directory
            .part(crate::image::Part::Catalogue)
            .map_err(|_| Error::Invalid)?
            .ok_or(Error::Invalid)?;
        let declared = crate::image::Sources::parse(catalogue)
            .map_err(|_| Error::Invalid)?
            .capacity();
        let loads = GraphLoads::new(self.segment, directory, metadata, declared)
            .map_err(|_| Error::Invalid)?;
        let planned = loads.load_count();
        if planned == 0 {
            return Err(Error::Invalid);
        }
        // Each arena's size is the furthest destination its class reaches.
        // The plan's destinations are the Image's own layout, so this is a
        // measurement of that layout, never a guessed capacity.
        for index in 0..planned {
            let load: GraphLoad = loads.load(index).map_err(|_| Error::Invalid)?;
            if let GraphSource::LogicalDisk { .. } = load.source {
                self.weight = self.weight.checked_add(1).ok_or(Error::Capacity)?;
                continue;
            }
            let class = class(load.bank);
            let end = load
                .destination_offset
                .checked_add(load.bytes)
                .ok_or(Error::Capacity)?;
            self.arenas[class].bytes = self.arenas[class].bytes.max(end);
            self.arenas[class].loads += 1;
        }
        for arena in self.arenas.iter_mut() {
            if arena.bytes == 0 {
                continue;
            }
            // Page aligned, as the native body's backing is: the same
            // mappings serve a GPU later, and a 4K leaf is the minimum.
            let bytes = arena
                .bytes
                .checked_add(4095)
                .map(|n| n & !4095)
                .ok_or(Error::Capacity)?;
            arena.buffer = Some(RamBuffer::allocate(4, bytes, 4096).map_err(|_| Error::Capacity)?);
        }
        // One `Read` per load this body will actually post.
        self.count = usize::try_from(
            planned
                .checked_sub(self.weight)
                .ok_or(Error::Capacity)?,
        )
        .map_err(|_| Error::Capacity)?;
        if self.count == 0 {
            return Err(Error::Invalid);
        }
        let bytes = self
            .count
            .checked_mul(size_of::<Read>())
            .filter(|n| *n > 0 && *n <= isize::MAX as usize)
            .ok_or(Error::Capacity)?;
        self.metadata = Some(
            RamBuffer::allocate(4, bytes as u64, align_of::<Read>() as u64)
                .map_err(|_| Error::Capacity)?,
        );
        self.reads = self.metadata.as_ref().unwrap().pointer().cast::<Read>();
        let mut count = 0usize;
        // Zero fills first, then reads: 491 of the Image's zero spans are
        // followed by a payload span they overlap, and every zero byte lies
        // inside a payload span's union (zero bytes uncovered by payload:
        // measured 0). So the payload read is what those bytes finally hold,
        // and applying zeros during this pass would erase them.
        for index in 0..planned {
            let load: GraphLoad = loads.load(index).map_err(|_| Error::Invalid)?;
            let (source, zero) = match load.source {
                GraphSource::Disk { range, .. } => (range, false),
                // "Zero fill is an Op, never borrowed captured live memory":
                // the bytes are written here, and no device is posted.
                GraphSource::Zero => (
                    FileRange {
                        offset: 0,
                        bytes: load.bytes,
                    },
                    true,
                ),
                GraphSource::LogicalDisk { .. } => continue,
            };
            if load.bytes == 0 {
                return Err(Error::Invalid);
            }
            let class = class(load.bank);
            self.reads.add(count).write(Read {
                bank: load.bank,
                bytes: load.bytes,
                arena: class,
                destination: load.destination_offset,
                source,
                plan: MaybeUninit::uninit(),
                leading: 0,
                logical: 0,
                transfer: 0,
                step: 0,
                zero,
            });
            let read = &mut *self.reads.add(count);
            if zero {
                // Written at the end of `prepare`, after every arena exists.
                // The destination's own bytes, inside the arena, so an
                // overlapping payload span reads zeros exactly where the
                // Image says the span is zero.
                if read.destination + read.bytes > self.arenas[class].bytes {
                    return Err(Error::State);
                }
                count += 1;
                continue;
            }
            let first = source.offset & !511;
            read.leading = (source.offset - first) as usize;
            read.logical = usize::try_from(source.bytes).map_err(|_| Error::Capacity)?;
            read.transfer = source
                .bytes
                .checked_add(read.leading as u64)
                .and_then(|n| n.checked_add(511))
                .map(|n| n & !511)
                .filter(|n| *n <= isize::MAX as u64)
                .ok_or(Error::Capacity)?;
            let target = self.arenas[class].buffer.as_ref().ok_or(Error::State)?;
            let plan = objects::with_memory(|m| {
                m.copy_range(
                    self.source,
                    target.lease()?,
                    first,
                    read.destination,
                    read.transfer,
                )
            })
            .map_err(|_| Error::Invalid)?;
            read.plan.write(plan);
            read.step = self.next;
            self.next = self.next.checked_add(1).ok_or(Error::Capacity)?;
            count += 1;
        }
        self.count = count;
        // Zero fills now, before any Step is posted: a read overwrites its
        // own bytes last, and every zero byte is inside a read's span.
        for index in 0..count {
            let read = &*self.reads.add(index);
            if !read.zero {
                continue;
            }
            let arena = self.arenas[read.arena].buffer.as_ref().ok_or(Error::State)?;
            if read.destination + read.bytes > self.arenas[read.arena].bytes {
                return Err(Error::State);
            }
            core::ptr::write_bytes(
                arena.pointer().add(read.destination as usize),
                0,
                read.bytes as usize,
            );
            self.arenas[read.arena].zeroed += 1;
        }
        Ok(())
    }

    /// One bounded Step action per owner pass.
    pub fn poll(&mut self, now: u64) -> Result<bool> {
        if let Some(e) = self.failed {
            return Err(e);
        }
        if self.done {
            return Ok(true);
        }
        if now.saturating_sub(self.started) > 10_000_000_000 {
            self.failed = Some(Error::Quarantined);
            if let Some(s) = self.step.as_mut() {
                s.quarantine();
            }
            return Err(Error::Quarantined);
        }
        let result = unsafe { self.advance() };
        if let Err(e) = result {
            self.failed = Some(e);
            if let Some(s) = self.step.as_mut() {
                if !s.is_drained() {
                    s.quarantine();
                }
            }
        }
        result
    }

    unsafe fn advance(&mut self) -> Result<bool> {
        while self.current < self.count {
            let read = &*self.reads.add(self.current);
            if !read.zero {
                break;
            }
            // Filled in `prepare`; only its identity is owed here.
            self.current += 1;
        }
        if self.current == self.count {
            self.done = true;
            return Ok(true);
        }
        let read = &*self.reads.add(self.current);
        let plan: &'static Move = &*read.plan.as_ptr();
        if self.step.is_none() {
            self.step = Some(Step::new(
                read.step,
                &[Node {
                    device: 0,
                    op: Op::Move { plan },
                    after: &[],
                }],
                &[],
            )?);
        }
        let step = self.step.as_mut().unwrap();
        if let Some(completion) = self.disk.poll()? {
            step.complete(0, completion)?;
        }
        if step.status() != Status::Complete {
            step.post_ready(&mut [&mut self.disk])?;
            return Ok(false);
        }
        let node = step.drained_node(0)?;
        if step.id() != read.step
            || !step.batch().is_empty()
            || node.device != 0
            || !matches!(node.op, Op::Move { plan: p } if ptr::eq(p, plan))
        {
            return Err(Error::Stale);
        }
        let arena = self.arenas[read.arena].buffer.as_ref().ok_or(Error::State)?;
        objects::with_memory(|m| {
            let o = m.get(arena.object())?;
            let target = plan
                .destination()
                .address
                .checked_sub(o.location.address)
                .ok_or(crate::memory::Error::Stale)?;
            // The plan's destination is the arena's own address plus the
            // Image's destination offset, and its transfer is the whole
            // aligned span the plan asked for.
            if o.location.tier != Tier::Ram
                || target != read.destination
                || plan.object().bytes != read.transfer
                || read.destination + read.transfer > self.arenas[read.arena].bytes
            {
                return Err(crate::memory::Error::Stale);
            }
            Ok(())
        })
        .map_err(|_| Error::Stale)?;
        self.step = None;
        self.current += 1;
        Ok(false)
    }

    pub fn load_count(&self) -> usize {
        self.count
    }
    pub fn completed(&self) -> usize {
        self.current
    }
    /// Loads this body filled here rather than read from the disk.
    pub fn zero_loads(&self) -> u32 {
        self.arenas.iter().map(|a| a.zeroed).sum()
    }
    pub fn bytes_read(&self) -> u64 {
        (0..self.current)
            .map(|i| unsafe { (*self.reads.add(i)).logical as u64 })
            .sum()
    }
    /// Loads the plan names from the weight source. Nonzero means the bytes
    /// are there and this body left them for their own device.
    pub fn weight_loads(&self) -> u32 {
        self.weight
    }
    pub fn failed(&self) -> Option<Error> {
        self.failed
    }
    /// One arena's extent, for a caller that maps it.
    pub fn arena(&self, class: usize) -> Result<(ObjectId, u64)> {
        let arena = self.arenas.get(class).ok_or(Error::Invalid)?;
        Ok((
            arena.buffer.as_ref().ok_or(Error::State)?.object(),
            arena.bytes,
        ))
    }
    /// The bank at `index`, once every Step before it drained.
    pub fn bank(&self, index: usize) -> Result<LoadedBank> {
        if index >= self.current {
            return Err(Error::State);
        }
        let read = unsafe { &*self.reads.add(index) };
        let arena = self.arenas[read.arena].buffer.as_ref().ok_or(Error::State)?;
        Ok(LoadedBank {
            bank: read.bank,
            object: arena.object(),
            bytes: unsafe {
                core::slice::from_raw_parts(
                    arena.pointer().add(read.destination as usize),
                    read.bytes as usize,
                )
            },
        })
    }
}

fn class(bank: GraphBank) -> usize {
    match bank {
        GraphBank::Program(_) => PROGRAM,
        GraphBank::Tensor(_) => TENSOR,
        GraphBank::Control(_) => CONTROL,
    }
}