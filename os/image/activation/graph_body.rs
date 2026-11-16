// SPDX-License-Identifier: MIT
//! A graph Image's parts into pinned RAM through the SAME reader and
//! DiskDevice/Move/Step the native body uses. The parts differ — a graph
//! Image names its banks in its own directory rather than in a header — so
//! this reads `GraphLoads`' plan, and reads nothing the Image did not name.
//!
//! One boundary is explicit: a load whose bytes are not inside the
//! initializer part (`Zero`, or a tensor that comes from the weight source)
//! is refused here rather than half-read, because a zero fill is an Op this
//! owner does not post and the source disk is a second admitted device.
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

/// One load's retained owners, from its plan to its drained Step.
struct Read {
    bank: GraphBank,
    bytes: u64,
    source: FileRange,
    buffer: Option<RamBuffer>,
    plan: MaybeUninit<Move>,
    leading: usize,
    logical: usize,
    transfer: u64,
    step: u64,
    /// Written here rather than read: no device is posted for it.
    zero: bool,
}

/// A graph bank after its exact disk Step.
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
    reads: *mut Read,
    count: usize,
    current: usize,
    next: u64,
    step: Option<Step<'static, 1, 0>>,
    failed: Option<Error>,
    /// Which check refused, for a boot log that localizes without a debugger.
    site: u8,
    /// Loads whose bytes come from the weight source, which is not up.
    weight: u32,
    done: bool,
    started: u64,
}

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
            reads: ptr::null_mut(),
            count: 0,
            current: 0,
            next,
            step: None,
            failed: None,
            site: 0,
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
        // The plan re-checks the directory against both segments and the
        // source disk's own capacity, so a disagreement refuses here.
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
        self.count = usize::try_from(loads.load_count()).map_err(|_| Error::Capacity)?;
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
        // `self.count` is the plan's load count, which sizes the array; the
        // loop resets it to the number of `Read`s this body actually posts.
        let planned = self.count as u32;
        let mut count = 0usize;
        for index in 0..planned {
            let load: GraphLoad = loads.load(index).map_err(|_| Error::Invalid)?;
            let (source, zero) = match load.source {
                GraphSource::Disk { range, .. } => (range, false),
                // "Zero fill is an Op, never borrowed captured live memory":
                // the bytes are written here, and no device is posted for it.
                GraphSource::Zero => (
                    FileRange {
                        offset: 0,
                        bytes: load.bytes,
                    },
                    true,
                ),
                // A weight-sourced bank is a logical offset into the weight
                // source disk, so reading it from THIS disk's lease would
                // read the wrong bytes. Counted, and left for that device.
                GraphSource::LogicalDisk { .. } => {
                    self.weight = self.weight.checked_add(1).ok_or(Error::Capacity)?;
                    continue;
                }
            };
            self.reads.add(count).write(Read {
                bank: load.bank,
                bytes: load.bytes,
                source,
                buffer: None,
                plan: MaybeUninit::uninit(),
                leading: 0,
                logical: 0,
                transfer: 0,
                step: 0,
                zero,
            });
            let read = &mut *self.reads.add(count);
            if source.bytes == 0 {
                return Err(Error::Invalid);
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
            let alignment = 2u64 << 20;
            let backing = read
                .transfer
                .checked_add(alignment - 1)
                .map(|n| n & !(alignment - 1))
                .ok_or(Error::Capacity)?;
            read.buffer =
                Some(RamBuffer::allocate(4, backing, alignment).map_err(|_| Error::Capacity)?);
            if zero {
                // The whole backing, not just the logical bytes: a reader of
                // the aligned span must find no stale bytes either side.
                let buffer = read.buffer.as_ref().unwrap();
                core::ptr::write_bytes(buffer.pointer(), 0, backing as usize);
                count += 1;
                continue;
            }
            let target = read.buffer.as_ref().unwrap();
            let plan = objects::with_memory(|m| {
                m.copy_range(self.source, target.lease()?, first, 0, read.transfer)
            })
            .map_err(|_| Error::Invalid)?;
            read.plan.write(plan);
            read.step = self.next;
            self.next = self.next.checked_add(1).ok_or(Error::Capacity)?;
            count += 1;
        }
        self.count = count;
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
        if self.current == self.count {
            self.done = true;
            return Ok(true);
        }
        let read = &*self.reads.add(self.current);
        if read.zero {
            // Filled in `prepare`; only its identity is owed here.
            self.current += 1;
            return Ok(false);
        }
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
        let buffer = read.buffer.as_ref().ok_or(Error::State)?;
        objects::with_memory(|m| {
            let o = m.get(buffer.object())?;
            if o.location.tier != Tier::Ram
                || o.location.address != plan.destination().address
                || o.bytes < read.transfer
                || plan.object().bytes != read.transfer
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
    pub fn zero_loads(&self) -> usize {
        (0..self.current)
            .filter(|i| unsafe { (*self.reads.add(*i)).zero })
            .count()
    }
    pub fn bytes_read(&self) -> u64 {
        (0..self.current)
            .map(|i| unsafe { (*self.reads.add(i)).logical as u64 })
            .sum()
    }
    /// Loads the plan names from the weight source. Nonzero means the bytes
    /// are there and this owner refused them, not that the Image is malformed.
    pub fn weight_loads(&self) -> u32 {
        self.weight
    }
    pub fn failed(&self) -> Option<Error> {
        self.failed
    }
    /// The bank at `index`, once its Step drained.
    pub fn bank(&self, index: usize) -> Result<LoadedBank> {
        if index >= self.current {
            return Err(Error::State);
        }
        let read = unsafe { &*self.reads.add(index) };
        let owner = read.buffer.as_ref().ok_or(Error::State)?;
        Ok(LoadedBank {
            bank: read.bank,
            object: owner.object(),
            bytes: unsafe {
                core::slice::from_raw_parts(owner.pointer().add(read.leading), read.logical)
            },
        })
    }
}
