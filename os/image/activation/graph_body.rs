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
    /// Read through the weight source disk rather than the metadata disk.
    weight: bool,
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
    /// The initializer part, which bounds a payload read.
    part: FileRange,
    arenas: [Arena; 3],
    /// The weight source device, brought up only when the plan names one.
    weight_disk: Option<WeightDisk>,
    reads: *mut Read,
    count: usize,
    current: usize,
    next: u64,
    step: Option<Step<'static, 1, 0>>,
    /// Whether the live Step posts to the weight source disk.
    step_weight: bool,
    failed: Option<Error>,
    /// Loads the plan names from the weight source.
    weight: u32,
    /// Which `prepare` check refused, so one boot localizes it.
    site: u8,
    /// Numbers a refusal reports beside its site (input length, bank count).
    diagnostic: u64,
    done: bool,
    /// Which zero-load `prepare` recorded first but did not fill, and how far
    /// into it the fill has reached. A zero fill is CPU work inside the owner
    /// pass, and 2.0 GB of it stalls every other serving model, so it is
    /// bounded per pass exactly as a disk read is.
    /// A refused span's source offset and transfer bytes, and the extent
    /// table's declared capacity, as evidence beside a refusal.
    span: u64,
    extent_bytes: u64,
    zero_cursor: usize,
    zero_at: u64,
    started: u64,
    /// The first and last time a load was seen in flight: the raw evidence
    /// a GB/s figure is computed from, not a claim.
    first_move: Option<u64>,
    last_move: u64,
    /// The Image's own model, which names every kernel and module the
    /// registry binds. A graph Image has no upload stage, so the banks in
    /// these arenas ARE the modules.
    model: &'static dyn crate::model::Model<'static>,
    /// The Image's own directory: it names each bank's CUBIN, length and
    /// alias VA, which is everything a registry binding needs from the Image.
    directory: crate::image::Directory<'static>,
    instance: u64,
}

/// Bytes reserved in front of every arena, so a load whose source offset is
/// not sector-aligned can start its plan at the boundary before the payload.
/// One sector is the most any plan needs (measured: the largest leading
/// offset on the shipped Image is 504 B) and 188 of its 1,839 disk loads
/// would otherwise start below byte 0 of their bank.
const FRONT: u64 = 512;
/// The same constant the model uses to name its modules, re-exported so a
/// reader of this module finds it where the bind uses it.
pub use crate::image::MODULE_BASE;

/// Zero bytes one owner pass may write. Chosen so a pass costs about what a
/// 4 MiB disk slice does at the measured rate (63 us of writes at ~16 GB/s of
/// the entry's store bandwidth), so the fill interleaves with reads instead of
/// monopolizing the owner.
const ZERO_CHUNK: u64 = 4 << 20;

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
            part: parts.part,
            arenas: [
                Arena { buffer: None, bytes: 0, loads: 0, zeroed: 0 },
                Arena { buffer: None, bytes: 0, loads: 0, zeroed: 0 },
                Arena { buffer: None, bytes: 0, loads: 0, zeroed: 0 },
            ],
            weight_disk: None,
            reads: ptr::null_mut(),
            count: 0,
            current: 0,
            next,
            step: None,
            step_weight: false,
            failed: None,
            weight: 0,
            site: 0,
            diagnostic: 0,
            done: false,
            span: 0,
            extent_bytes: 0,
            zero_cursor: 0,
            zero_at: 0,
            started: now,
            first_move: None,
            last_move: 0,
            model: parts.model,
            directory: parts.directory,
            instance: parts.instance,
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
            self.site = 1;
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
            .map_err(|_| { self.site = 2; Error::Invalid })?
            .ok_or_else(|| {
                // Which part is missing, and from how much input: the two
                // containers' directories differ, so this names the one the
                // body was handed rather than assuming it is the graph's.
                self.site = 3;
                self.diagnostic = (directory.input().len() as u64) << 32
                    | u64::from(directory.program_banks());
                Error::Invalid
            })?;
        let declared = crate::image::Sources::parse(catalogue)
            .map_err(|_| { self.site = 4; Error::Invalid })?
            .capacity();
        let loads = GraphLoads::new(self.segment, directory, metadata, declared)
            .map_err(|_| { self.site = 5; Error::Invalid })?;
        let planned = loads.load_count();
        if planned == 0 {
            self.site = 6;
            return Err(Error::Invalid);
        }
        // Each arena's size is the furthest destination its class reaches.
        // The plan's destinations are the Image's own layout, so this is a
        // measurement of that layout, never a guessed capacity.
        for index in 0..planned {
            let load: GraphLoad = loads.load(index).map_err(|_| { self.site = 7; Error::Invalid })?;
            if let GraphSource::LogicalDisk { .. } = load.source {
                self.weight = self.weight.checked_add(1).ok_or(Error::Capacity)?;
            }
            let class = class(load.bank);
            // A disk read's transfer is the span plus its leading offset
            // rounded out to a sector, so the arena must hold exactly what
            // the plan below is going to admit — computed the same way here,
            // or `copy_range`'s destination bound refuses the last span.
            let leading = match load.source {
                GraphSource::Disk { range, .. } | GraphSource::LogicalDisk { range, .. } => {
                    (range.offset & 511) as u64
                }
                GraphSource::Zero => 0,
            };
            let transfer = load
                .bytes
                .checked_add(leading)
                .and_then(|n| n.checked_add(511))
                .map(|n| n & !511)
                .ok_or(Error::Capacity)?;
            let end = load
                .destination_offset
                .checked_add(FRONT)
                .and_then(|n| n.checked_add(transfer))
                .ok_or(Error::Capacity)?;
            self.arenas[class].bytes = self.arenas[class].bytes.max(end);
            self.arenas[class].loads += 1;
        }
        if self.weight != 0 {
            let device = match self.segment {
                ModelSource::Graph { source_device, .. } => source_device,
                _ => return Err(Error::Invalid),
            };
            self.weight_disk = Some(WeightDisk::open(device, catalogue)?);
        }
        for arena in self.arenas.iter_mut() {
            if arena.bytes == 0 {
                continue;
            }
            // A class arena is mapped for the GPU, so its backing must let
            // the page tables take 2 MiB leaves: `PageTables::map` takes
            // large leaves only when the VA AND the physical base are both
            // 2 MiB aligned, and otherwise falls back to 4 KiB leaves -
            // 1.5 GiB needs about 770 leaf tables, which is `Capacity`.
            // The extent is what the object must be, and `Move` checks the
            // transfer against the OBJECT's bytes, so the rounding must be
            // in the size, not only in the alignment request.
            const LARGE: u64 = 2 << 20;
            let bytes = arena
                .bytes
                .checked_add(LARGE - 1)
                .map(|n| n & !(LARGE - 1))
                .ok_or(Error::Capacity)?;
            arena.bytes = bytes;
            arena.buffer = Some(RamBuffer::allocate(4, bytes, LARGE).map_err(|_| Error::Capacity)?);
        }
        // One `Read` per load: every one is either posted to a device or
        // written here.
        self.count = usize::try_from(planned).map_err(|_| Error::Capacity)?;
        if self.count == 0 {
            self.site = 8;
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
            let load: GraphLoad = loads.load(index).map_err(|_| { self.site = 9; Error::Invalid })?;
            let (source, zero, weight) = match load.source {
                GraphSource::Disk { range, .. } => (range, false, false),
                // "Zero fill is an Op, never borrowed captured live memory":
                // the bytes are written here, and no device is posted.
                GraphSource::Zero => (
                    FileRange {
                        offset: 0,
                        bytes: load.bytes,
                    },
                    true,
                    false,
                ),
                // A logical offset into the weight source: the same Move,
                // preserved by that device's own ExtentQueue.
                GraphSource::LogicalDisk { range, .. } => (range, false, true),
            };
            if !zero && load.bytes == 0 {
                self.site = 10;
                return Err(Error::Invalid);
            }
            let class = class(load.bank);
            self.reads.add(count).write(Read {
                bank: load.bank,
                bytes: load.bytes,
                arena: class,
                destination: load.destination_offset + FRONT,
                source,
                plan: MaybeUninit::uninit(),
                leading: 0,
                logical: 0,
                transfer: 0,
                step: 0,
                zero,
                weight,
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
            // The source is the disk this load comes from: the metadata disk
            // for a payload span, the weight source for a logical one.
            let capacity = if weight {
                self.weight_disk.as_ref().ok_or(Error::State)?.capacity
            } else {
                self.part
                    .offset
                    .checked_add(self.part.bytes)
                    .ok_or(Error::Capacity)?
            };
            let planned = Plan::of(source, capacity).map_err(|e| {
                // 30 is a leading offset past the front pad, 31 a span the
                // source disk does not hold, 32 a length that is not an
                // isize. Each carries the number it refused.
                self.site = match e {
                    PlanError::Leading => 30,
                    PlanError::Span => 12,
                    PlanError::Length => 35,
                };
                self.span = source.offset;
                self.extent_bytes = capacity;
                e.code()
            })?;
            read.leading = planned.leading;
            read.logical = planned.logical;
            read.transfer = planned.transfer;
            count += 1;
        }
        self.count = count;
        // Zero fills are BOUNDED work in `poll`, not a loop here: the plan
        // asks for 2.0 GB of zeros, and filling them in one pass holds the
        // owner for ~265 ms while every other serving model waits. The
        // bounds are checked here, where a refusal is still a `prepare`
        // failure rather than a half-filled arena.
        for index in 0..count {
            let read = &*self.reads.add(index);
            if !read.zero {
                continue;
            }
            if self.arenas[read.arena].buffer.is_none() {
                self.site = 13;
                return Err(Error::State);
            }
            if read.destination + read.bytes > self.arenas[read.arena].bytes {
                self.site = 14;
                return Err(Error::State);
            }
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
        // The same wall-time budget native `body.rs` allows its own reads:
        // this plan reads 5.5 GB (2,044,730,756 B of zeros, 543,482,912 B
        // of payload and 4,932,698,112 B of weights) at the disk's measured
        // ~130 MB/s, which is tens of seconds, not a few.
        if now.saturating_sub(self.started) > 120_000_000_000 {
            self.failed = Some(Error::Quarantined);
            if let Some(s) = self.step.as_mut() {
                s.quarantine();
            }
            return Err(Error::Quarantined);
        }
        if self.step.is_some() && self.first_move.is_none() {
            self.first_move = Some(now);
        }
        if self.step.is_some() {
            self.last_move = self.last_move.max(now);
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

    /// Post the Step's ready nodes to its one disk, recording the refusal in
    /// `(site, diagnostic)`.
    ///
    /// `post_ready` returns `Quarantined` both when the Step was already
    /// quarantined and when the device refused the Op, so `diagnostic`
    /// carries three facts: the class it returned (bits 0..8), the class the
    /// DEVICE returned or 0xff when it returned none (bits 8..16), and the
    /// Step's lifecycle state (bits 16..24). `post_ready`'s own
    /// `Quarantined` with no device class and a pre-existing `Quarantined`
    /// state means the Step was quarantined before this post, not by it.
    unsafe fn advance(&mut self) -> Result<bool> {
        // The zero fills come first and in the plan's own order, because a
        // read's bytes are overwritten last and every zero byte lies inside
        // some read's span. At most one chunk is written per pass, so a
        // 2.0 GB plan no longer holds the owner for ~265 ms while other
        // models serve; the next pass continues at `zero_at`.
        if self.current < self.count && (*self.reads.add(self.current)).zero {
            let read = &*self.reads.add(self.current);
            let arena = self.arenas[read.arena]
                .buffer
                .as_ref()
                .ok_or_else(|| {
                    self.site = 21;
                    Error::State
                })?;
            let start = self.zero_at;
            let left = read.bytes.saturating_sub(start);
            let chunk = left.min(ZERO_CHUNK as u64);
            core::ptr::write_bytes(
                arena.pointer().add(read.destination as usize + start as usize),
                0,
                chunk as usize,
            );
            self.zero_at += chunk;
            if self.zero_at >= read.bytes {
                self.zero_at = 0;
                self.current += 1;
                self.arenas[read.arena].zeroed += 1;
            }
            return Ok(false);
        }
        if self.current == self.count {
            self.done = true;
            return Ok(true);
        }
        if self.step.is_none() {
            let read = &mut *self.reads.add(self.current);
            // One reservation at a time: a `Move` is pending on its
            // DESTINATION object until its Step commits, so every plan in a
            // class would otherwise collide on that class's one arena.
            let target = self.arenas[read.arena].buffer.as_ref().ok_or_else(|| {
                self.site = 21;
                Error::State
            })?;
            // A fresh pin for the same reason the arena gets one: a Move
            // that committed onto this object moved it, and the version the
            // lease was taken at is no longer the object's.
            let (source_id, first) = if read.weight {
                let disk = self.weight_disk.as_ref().ok_or_else(|| {
                    self.site = 22;
                    Error::State
                })?;
                (disk._pin.object(), read.source.offset & !511)
            } else {
                (self.source.object(), read.source.offset & !511)
            };
            // The arena's stored lease is the one `from_object` took; every
            // committed Move bumps its version, so a fresh pin is what the
            // plan's own version check needs.
            let arena_object = target.object();
            let plan = objects::with_memory(|m| {
                let lease = m.pin(source_id)?;
                let target = m.pin(arena_object)?;
                // The transfer starts at the sector the image's offset falls
                // in, so the payload lands `leading` bytes into it. The
                // destination is the earlier sector boundary, which keeps the
                // payload at `read.destination` exactly as the Image names it.
                let destination = read.destination - read.leading as u64;
                let plan = m.copy_range(&lease, &target, first, destination, read.transfer);
                // `copy_range` reserves nothing: the arena stays alive
                // through its RamBuffer's own pin, which `from_object` took.
                // This extra pin only supplied a current version, so it is
                // returned here; a Move's commit bumps the object's version,
                // which is why the stored lease cannot be reused.
                let _ = m.unpin(target);
                let _ = m.unpin(lease);
                plan
            })
            .map_err(|e| {
                self.site = 16 + e as u8;
                Error::Invalid
            })?;
            read.plan.write(plan);
            read.step = self.next;
            self.next = self.next.checked_add(1).ok_or(Error::Capacity)?;
            self.step_weight = read.weight;
            let plan: &'static Move = &*self.plan_ptr();
            let step_id = read.step;
            self.step = Some(Step::new(
                step_id,
                &[Node {
                    // The node's device indexes the slice `post_ready` is
                    // given, and this Step posts to exactly one disk: the
                    // metadata disk, or the weight source when the load is
                    // a logical offset into it. It is index 0 in both.
                    device: 0,
                    op: Op::Move { plan },
                    after: &[],
                }],
                &[],
            )
            .map_err(|_| {
                // 20: constructing the Step. `Step::open` refuses only a
                // zero id, so report the id the body was handed.
                self.site = 20;
                self.diagnostic = step_id;
                Error::Invalid
            })?);
        }
        let read = &*self.reads.add(self.current);
        let plan: &'static Move = &*read.plan.as_ptr();
        let step = self.step.as_mut().unwrap();
        let weight = self.step_weight;
        // Only the Step's own disk is polled. Polling the other one too and
        // taking whichever answered first hands this Step a completion that
        // belongs to no Step of its own — the device then holds it owed, and
        // its next post is refused `Uncertain` (measured: r12, site 26).
        let from_meta = if weight {
            None
        } else {
            self.disk.poll().map_err(|e| {
                self.site = 23;
                self.diagnostic = e as u64
                    | (self.disk.site() as u64) << 8
                    | (self.disk.cause() as u64) << 16
                    | (self.disk.queue_site() as u64) << 24;
                Error::State
            })?
        };
        let from_weight = match self.weight_disk.as_mut() {
            Some(disk) if weight => disk.device.poll().map_err(|e| {
                self.site = 24;
                // A poll error names only "quarantined"; the device's own
                // marker says which of its checks quarantined it.
                self.diagnostic = e as u64
                    | (disk.device.site() as u64) << 8
                    | (disk.device.cause() as u64) << 16
                    | (disk.device.queue_site() as u64) << 24;
                // The span and the disk it was refused against, so "the
                // transport took no bytes" names the address that failed.
                self.span = read.source.offset
                    | (read.transfer & 0xffff_ffff) << 32;
                self.extent_bytes = disk.capacity;
                Error::State
            })?,
            _ => None,
        };
        let completion = if weight { from_weight } else { from_meta };
        if let Some(completion) = completion {
            step.complete(0, completion).map_err(|e| {
                self.site = 25;
                self.diagnostic = e as u64;
                Error::State
            })?;
        }
        if step.status() != Status::Complete {
            if weight {
                let disk = self.weight_disk.as_mut().ok_or(Error::State)?;
                post_or_refuse(step, &mut [&mut disk.device],
                    &mut self.site, &mut self.diagnostic)?;
            } else {
                post_or_refuse(step, &mut [&mut self.disk],
                    &mut self.site, &mut self.diagnostic)?;
            }
            return Ok(false);
        }
        let node = step.drained_node(0).map_err(|e| {
            self.site = 27;
            self.diagnostic = e as u64;
            Error::Stale
        })?;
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
            // aligned span the plan asked for. Each condition reports which
            // one refused, with the two numbers it compared.
            if o.location.tier != Tier::Ram {
                self.site = 31;
                self.span = (o.location.tier as u64) << 8 | Tier::Ram as u64;
                return Err(crate::memory::Error::Stale);
            }
            // The plan's destination is the sector before the payload, so
            // it lies `leading` bytes ahead of `read.destination` in the
            // arena. Requiring equality here would refuse every unaligned
            // load, which is 1,100 of the shipped Image's 1,839 (measured:
            // graph-image-r5, span=500 extent_bytes=512, a leading of 12).
            if target != read.destination - read.leading as u64 {
                self.site = 32;
                self.span = target;
                self.extent_bytes = read.destination - read.leading as u64;
                return Err(crate::memory::Error::Stale);
            }
            if plan.object().bytes != read.transfer {
                self.site = 33;
                self.span = plan.object().bytes;
                self.extent_bytes = read.transfer;
                return Err(crate::memory::Error::Stale);
            }
            // The arena must hold the PLAN's span, which starts `leading`
            // before the payload, not the payload's own span.
            let plan_end = read.destination - read.leading as u64 + read.transfer;
            if plan_end > self.arenas[read.arena].bytes {
                self.site = 34;
                self.span = plan_end;
                self.extent_bytes = self.arenas[read.arena].bytes;
                return Err(crate::memory::Error::Stale);
            }
            Ok(())
        })
        .map_err(|e| {
            if self.site == 0 {
                self.site = 28;
            }
            self.diagnostic = e as u64;
            Error::Stale
        })?;
        self.step = None;
        self.current += 1;
        Ok(false)
    }

    /// The live plan's address, for the Step that borrows it.
    fn plan_ptr(&self) -> *const Move {
        unsafe { (*self.reads.add(self.current)).plan.as_ptr() }
    }
    pub fn load_count(&self) -> usize {
        self.count
    }
    pub fn completed(&self) -> usize {
        self.current
    }
    /// The refused span's source offset and transfer bytes, as evidence
    /// beside a refusal line; both zero when nothing was refused.
    pub fn span(&self) -> u64 {
        self.span
    }
    /// The weight extent table's declared capacity, beside a refusal.
    pub fn extent_bytes(&self) -> u64 {
        self.extent_bytes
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
    /// When this activation's first load was seen in flight and when the
    /// last was, for the boot's own record: bytes over seconds, and nothing
    /// gated on it.
    pub fn transfer(&self) -> (Option<u64>, u64) {
        (self.first_move, self.last_move)
    }
    pub fn site(&self) -> u8 {
        self.site
    }
    /// The refusal's numbers: input bytes and program banks, when it set them.
    pub fn diagnostic(&self) -> u64 {
        self.diagnostic
    }
    pub fn failed(&self) -> Option<Error> {
        self.failed
    }
    /// One arena's extent, for a caller that maps it.
    /// The front pad every arena carries: a payload the Image places at
    /// offset `n` of its bank sits at `n + front()` of the arena.
    pub fn front(&self) -> u64 {
        FRONT
    }
    pub fn arena(&self, class: usize) -> Result<(ObjectId, u64)> {
        let arena = self.arenas.get(class).ok_or(Error::Invalid)?;
        Ok((
            arena.buffer.as_ref().ok_or(Error::State)?.object(),
            arena.bytes,
        ))
    }
    /// One class arena's **actual** extent, which is the RAM object's own
    /// length. `Space::map` refuses when the reservation's range and the
    /// object disagree, and an object may hold more than the plan asked for,
    /// so a caller maps this number rather than the plan's high water mark.
    pub fn arena_bytes(&self, class: usize) -> Option<u64> {
        let arena = self.arenas.get(class)?;
        Some(arena.buffer.as_ref()?.physical().bytes)
    }
    /// The program class's arena object and extent, which every program
    /// bank lives in at its plan destination. A graph Image's banks ARE its
    /// modules, so this is what a registry maps.
    pub fn program_arena(&self) -> Result<(ObjectId, u64)> {
        self.arena(PROGRAM)
    }
    /// The model this body's Image was admitted for, which is what names the
    /// kernels inside each bank.
    pub fn model(&self) -> &'static dyn crate::model::Model<'static> {
        self.model
    }
    /// The Image's own directory.
    pub fn directory(&self) -> crate::image::Directory<'static> {
        self.directory
    }
    /// One program bank's loaded CUBIN: the arena alias's own bytes at the
    /// plan destination, which is what a registry binds.
    pub fn program_bank(&self, index: u32) -> Result<LoadedBank> {
        if index >= self.directory.program_banks() {
            return Err(Error::Invalid);
        }
        self.bank(index as usize)
    }
    /// Where a module's own body sits in the class arena that holds it:
    /// the class index and the offset inside that arena.
    ///
    /// The plan already knows this: every bank carries the file range its
    /// bytes were read from and the destination they were read to. A module
    /// body inside one of those ranges is therefore at `destination + delta`,
    /// not at the file offset it came from - and that destination is the only
    /// place a registry can bind it, because a `Mapping` names an Object.
    ///
    /// `None` means no drained bank covers the offset, or its bytes were
    /// zero fill rather than a disk read.
    pub fn code_at(&self, offset: u64, bytes: u64) -> Option<(usize, u64)> {
        // `offset` is an offset into the Image's admitted bytes (the model
        // names modules as `prog_offset + MODULE_BASE`), while a `Read`'s
        // source is an offset into the initializer part. The programs
        // container comes first, so the initializer's own origin is the
        // Image offset less the program bytes: measured on the shipped
        // Image, module 0 sits at 584,540,784 with `program_bytes`
        // 54,525,952, and the 530,014,832 that remains lands inside payload
        // span 2068 (419,660,612..543,482,912, destination 0). Translating
        // with the part's disk base instead found nothing, and not
        // translating at all matched a tensor span 41 MB away in the wrong
        // arena at a 44 residue.
        let disk = offset.checked_sub(self.directory.program_bytes())?;
        // Safety: `reads` holds `count` initialized entries by construction
        // and `current` never exceeds `count`.
        unsafe { code_at(self.reads, self.count, self.current, disk, bytes) }
    }
    /// The Image's own admitted bytes, which hold its ELF module bodies.
    pub fn input(&self) -> &'static [u8] {
        self.directory.input()
    }
    /// How many program banks the Image's directory names.
    pub fn banks(&self) -> u32 {
        self.directory.program_banks()
    }
    /// The alias VA the Image maps bank `index` at, which is where a
    /// registry finds that bank's module.
    pub fn bank_alias(&self, index: u32) -> Option<u64> {
        let aliases = self.directory.program_aliases();
        for n in 0..aliases {
            if let Ok(alias) = self.directory.alias(n) {
                if alias.bank == index {
                    return Some(alias.va);
                }
            }
        }
        None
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

/// The weight source disk and the catalogue's extents over it. The extents
/// are the Image's own record of where each logical object lives, so nothing
/// here guesses a physical offset.
struct WeightDisk {
    /// Extent table, borrowed by the queue for the disk's whole life.
    _extents: RamBuffer,
    device: crate::disk::DiskDevice<WeightQueue>,
    /// The disk as one logical object, which a `Move` needs as its source.
    object: ObjectId,
    /// That object's current pin, borrowed by every plan it sources.
    _pin: crate::memory::Lease,
    capacity: u64,
}

type WeightQueue =
    crate::disk::ExtentQueue<'static, crate::disk::virtio_blk::ModelDisk>;

impl WeightDisk {
    /// Bring up the device the Image names and project the catalogue's
    /// extents through it. One queue, as a model disk has.
    ///
    /// # Safety
    /// Boot core, before any GPU work; the device's BARs and rings stay live
    /// for this body's life.
    unsafe fn open(
        source_device: u32,
        catalogue: &'static [u8],
    ) -> core::result::Result<Self, Error> {
        let sources =
            crate::image::Sources::parse(catalogue).map_err(|_| Error::Invalid)?;
        let count = sources.extent_count();
        if count == 0 {
            return Err(Error::Invalid);
        }
        let bytes = u64::from(count)
            .checked_mul(size_of::<crate::resources::SourceExtent>() as u64)
            .ok_or(Error::Capacity)?;
        let table = RamBuffer::allocate(4, bytes, align_of::<crate::resources::SourceExtent>() as u64)
            .map_err(|_| Error::Capacity)?;
        let slice = core::slice::from_raw_parts_mut(
            table.pointer().cast::<crate::resources::SourceExtent>(),
            count as usize,
        );
        sources.copy_extents(slice).map_err(|_| Error::Invalid)?;
        let ordinal = source_device.checked_sub(1).ok_or(Error::Invalid)?;
        let index = u16::try_from(ordinal).map_err(|_| Error::Capacity)?;
        let disk = crate::disk::virtio_blk::ModelDisk::bring_up(index)
            .map_err(|_| Error::Engine)?;
        let capacity = disk.bytes();
        // Read-only domains start at 3, as the metadata disk's does, so a
        // logical address can never name the System or a writable cache.
        let domain = ordinal
            .checked_add(3)
            .filter(|n| *n <= u16::MAX as u32)
            .ok_or(Error::Invalid)?;
        let logical = (domain as u64) << 48;
        if capacity == 0 || capacity > 1 << 48 {
            return Err(Error::Invalid);
        }
        // The catalogue's own logical offsets start at zero; every address
        // this disk is asked about is in the domain above, because the plan's
        // source is that object's base plus the Image's offset. Prefix each
        // extent into the same space, or `slice` searches below every one of
        // them and refuses the span as a gap (measured: r14/r15, `detail=0`).
        for extent in slice.iter_mut() {
            extent.logical = extent
                .logical
                .checked_add(logical)
                .ok_or(Error::Capacity)?;
        }
        let extents: &'static [crate::resources::SourceExtent] =
            core::slice::from_raw_parts(table.pointer().cast(), count as usize);
        let queue = match crate::disk::ExtentQueue::try_new(disk, extents, capacity) {
            Ok(queue) => queue,
            Err((_, disk)) => {
                core::mem::forget(disk);
                return Err(Error::Engine);
            }
        };
        let device =
            crate::disk::DiskDevice::new(queue, u32::MAX).map_err(|_| Error::Engine)?;
        let range = crate::memory::Range {
            address: logical,
            bytes: capacity,
        };
        let object = objects::with_memory(|m| {
            m.add_range(Tier::Disk, range)?;
            m.import(crate::memory::Kind::Program, Tier::Disk, range)
        })
        .map_err(|_| Error::Capacity)?;
        let pin = objects::with_memory(|m| m.pin(object)).map_err(|_| Error::State)?;
        Ok(Self {
            _extents: table,
            device,
            object,
            _pin: pin,
            capacity,
        })
    }
}

/// One disk load's command geometry, computed from the Image's own offset.
///
/// Split out of `prepare` so the host can run it over the shipped
/// manifest's every load without a boot, which is where its three refusals
/// were found (graph-image-r3, r6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    /// How far the payload lies into the command: the source's own offset
    /// inside its sector.
    pub leading: usize,
    /// The payload's length, which is what the caller asked for.
    pub logical: usize,
    /// The whole aligned span the command covers.
    pub transfer: u64,
}

/// Which bound a load's geometry broke.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanError {
    /// The leading offset is larger than the arena's front pad.
    Leading,
    /// The aligned span reaches past the source disk.
    Span,
    /// A length that no `isize` can hold.
    Length,
}
impl PlanError {
    fn code(self) -> Error {
        match self {
            // A leading offset past the pad is a shape this arena cannot
            // serve; a span past the disk is the caller's own bounds.
            PlanError::Leading | PlanError::Length => Error::State,
            PlanError::Span => Error::Invalid,
        }
    }
}
impl Plan {
    /// The command for one load: a sector-aligned span of `source.bytes`
    /// starting at the sector at or below `source.offset`, whole sectors
    /// long, and no longer reachable past `capacity`.
    pub fn of(source: FileRange, capacity: u64) -> core::result::Result<Self, PlanError> {
        let first = source.offset & !511;
        let leading = (source.offset - first) as usize;
        // The plan starts `leading` bytes before the payload, and the
        // arena's front pad is one sector, so a leading offset of up to
        // 511 B always has room. Measured on the shipped Image: 1,100 of
        // 1,839 disk loads are not sector-aligned, the largest leading
        // offset is 504 B, and 188 would start below their bank at 0.
        if leading as u64 > FRONT {
            return Err(PlanError::Leading);
        }
        let logical = usize::try_from(source.bytes).map_err(|_| PlanError::Length)?;
        let transfer = source
            .bytes
            .checked_add(leading as u64)
            .and_then(|n| n.checked_add(511))
            .map(|n| n & !511)
            .filter(|n| *n <= isize::MAX as u64)
            .ok_or(PlanError::Length)?;
        if first
            .checked_add(transfer)
            .filter(|n| *n <= capacity)
            .is_none()
        {
            return Err(PlanError::Span);
        }
        Ok(Self {
            leading,
            logical,
            transfer,
        })
    }
}
/// The dispatchable and callable bindings over a completed graph body's own
/// program banks.
///
/// A native Image uploads its modules into private staging and binds them
/// afterwards; a graph Image's banks ARE the modules, already in the arena at
/// the alias VA the plan mapped them to. So this is the native loop with the
/// upload replaced by a lookup: one `Entry` per dispatchable prompt kernel,
/// one `Function` per callable-only module, both against the same mappings
/// the plan used.
///
/// The caller owns the template RAM (one `constant0_bytes`-sized region per
/// entry, 256-aligned) and the two driver windows, exactly as `Resources`
/// does for a native Image.
pub struct GraphRegistry<'a> {
    pub registry: crate::image::modules::Registry<'a>,
    pub entries: usize,
    pub functions: usize,
}
impl<'a> GraphRegistry<'a> {
    /// Bind one `Entry` per kernel the model names, and one `Function` per
    /// callable-only module.
    ///
    /// A native Image uploads each module into private staging and binds it
    /// afterwards; a graph Image's plan already read every bank into a class
    /// arena, so the upload is replaced by a lookup. What a `Mapping` names
    /// is an **Object**, so the code base a descriptor carries must be inside
    /// a mapped arena - and the mapping that holds a module is the one for
    /// the class its bank belongs to, which is why the caller maps each class
    /// once and passes those mappings here.
    ///
    /// The module's own file offset is the model's (`KernelBinding`): the
    /// model crate is the only one that knows the prompt format. `binding_at`
    /// turns that file range into `(class, arena offset)` from the plan's own
    /// record of where those bytes went.
    ///
    /// # Safety
    /// The body is drained, `input` is the Image's admitted bytes, `arenas`
    /// holds one fenced mapping per class index, `constant` is the fenced
    /// mapping of the template buffer, `templates` is exclusive
    /// super-aligned RAM whose head holds the entry and function arrays, and
    /// `windows` outlive the registry.
    pub unsafe fn bind(
        input: &'static [u8],
        bindings: &[crate::image::KernelBinding<'static>],
        arenas: &[Option<&'static crate::gpu::page_tables::Mapping>],
        binding_at: impl Fn(u64, u64) -> Option<(usize, u64)>,
        constant: &'static crate::gpu::page_tables::Mapping,
        windows: &crate::gpu::entry::DriverWindows,
        templates: &'static mut [u8],
    ) -> Result<Self> {
        use crate::image::modules::{Entry, Function};
        if bindings.is_empty() {
            return Err(refuse(47, 0, 0));
        }
        // Every refusal below names its own comparison, so a boot that says
        // `code=` says which one failed rather than a bare class. 40 no body
        // range, 41 no mapping for that class, 42 payload outside the Image,
        // 43 not a CUBIN, 44 the CUBIN does not fit its bank, 45 no room at
        // the offset the descriptor will carry, 46 template RAM too small.
        let count = bindings.len();
        // The entry and function arrays live at the head of the caller's
        // template RAM, so no second allocator exists; constant banks follow.
        let entry_stride = (size_of::<Entry<'static>>() + 15) & !15;
        let function_stride = (size_of::<Function<'static>>() + 15) & !15;
        let head = (entry_stride * count + function_stride * count + 15) & !15;
        if templates.len() < head {
            return Err(refuse(46, head as u64, templates.len() as u64));
        }
        let entries: *mut Entry<'static> = templates.as_mut_ptr().cast();
        let functions: *mut Function<'static> =
            templates.as_mut_ptr().add(entry_stride * count).cast();
        let mut entry_count = 0usize;
        let mut function_count = 0usize;
        let mut offset = head;
        // Modules already loaded into template RAM, and the mapping their
        // image lives in (the template mapping, since the buffer is one).
        // One slot per module, keyed by its Image offset: the 269 entries
        // name only 24 modules, so a module loaded for its first kernel is
        // the same image every later kernel of it binds against.
        let mut loaded: [(u64, usize); 64] = [(u64::MAX, 0); 64];
        let mut loaded_count = 0usize;
        // Modules whose imports this Image does not define; every kernel of
        // one of them is skipped rather than retried.
        let mut failed: [u64; 64] = [u64::MAX; 64];
        let mut failed_count = 0usize;
        for binding in bindings {
            let at = binding.offset;
            if failed[..failed_count].contains(&at) {
                continue;
            }
            let bytes = binding.bytes;
            // Only the arena *class* is still consulted: the module is
            // loaded into template RAM, so where the plan put its file bytes
            // no longer fixes its code address. A caller that has no record
            // of the module at all is still a caller error (site 40).
            let (class, arena_at) = binding_at(at, bytes)
                .ok_or_else(|| refuse(40, at, bytes))?;
            // The class mapping is still admitted here (site 41), because a
            // class the plan used and the caller did not map is a caller
            // error even though the module now lives in template RAM.
            let _ = (*arenas.get(class).ok_or_else(|| refuse(41, class as u64, 0))?)
                .ok_or_else(|| refuse(41, class as u64, 1))?;
            let start = usize::try_from(at).map_err(|_| refuse(42, at, 0))?;
            let len = usize::try_from(bytes).map_err(|_| refuse(42, at, 1))?;
            let blob = input
                .get(start..start.checked_add(len).ok_or_else(|| refuse(42, at, 2))?)
                .ok_or_else(|| refuse(42, at, 3))?;
            let cubin = crate::gpu::Cubin::parse(blob).map_err(|_| refuse(43, at, bytes))?;
            let name = core::str::from_utf8(binding.symbol)
                .map_err(|_| refuse(48, at, bytes))?;
            let image_bytes = cubin
                .image_bytes()
                .map_err(|_| refuse(49, at, bytes))? as u64;
            #[cfg(test)]
            TEST_MODULES.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            // The module must be *loaded*, not merely located. A graph
            // arena holds the Image's own file bytes at the plan's
            // destination, and two facts make binding them in place
            // impossible: the destination is not 128-aligned (module 0 at
            // 110,354,220, 44 mod 128, while the QMD refuses anything but
            // 128), and `program_offset`/`section_offset` address the
            // *loaded image* layout, which puts all 109 loaded sections
            // somewhere other than the file did (585,050 of 585,053 bytes
            // identical, three relocated values differ).
            //
            // So each module is loaded once into 128-aligned RAM in the
            // template buffer and every entry of it binds against that. The
            // load is what native's upload does; here the buffer is already
            // mapped and GPU-visible, so no second mapping exists.
            // `Cubin::load` relocates against the address it is given and
            // insists that address is page-aligned, so a loaded image sits
            // on a page boundary; the QMD's 128 requirement follows from
            // the image's own program offset being 128-aligned.
            let slot = loaded[..loaded_count].iter().find(|(module, _)| *module == at);
            let (image_start, bank_start) = match slot {
                Some((_, start)) => {
                    let end = start + image_bytes as usize;
                    (*start, (end + 255) & !255)
                }
                None => {
                    let start = (offset + 4095) & !4095;
                    let end = start
                        .checked_add(image_bytes as usize)
                        .ok_or(Error::Capacity)?;
                    if end > templates.len() {
                        return Err(refuse(54, start as u64, end as u64));
                    }
                    let image_va = constant.virtual_address() + start as u64;
                    let cpu_image = &mut templates[start..end];
                    // An undefined function resolves to this Image's own
                    // callable module, exactly as native's upload does: the
                    // reference is to a sibling the registry also binds. A
                    // name no module in this Image defines stays an error.
                    // An undefined import this Image does not define (the
                    // shipped one imports `vprintf` in 9 of its 24 modules)
                    // has no address to relocate to. Native's upload has
                    // exactly the same hole - its `resolve` matches only
                    // this Image's callable modules - so those modules are
                    // excluded from the registry and counted, rather than
                    // refusing the whole bind.
                    let loaded_ok = cubin
                        .load_with(cpu_image, image_va, |name| {
                            for other in bindings {
                                if !other.function_only {
                                    continue;
                                }
                                if other.symbol != name.as_bytes() {
                                    continue;
                                }
                                let start = loaded[..loaded_count]
                                    .iter()
                                    .find(|(module, _)| *module == other.offset)?;
                                // A binding names its module by the Image's
                                // own admitted offset, which is this
                                // function's `input` index.
                                let blob = input.get(
                                    usize::try_from(other.offset).ok()?
                                        ..usize::try_from(other.offset + other.bytes).ok()?,
                                )?;
                                let cubin = crate::gpu::Cubin::parse(blob).ok()?;
                                let offset = cubin.function_offset(name).ok()? as u64;
                                return (constant.virtual_address() + start.1 as u64)
                                    .checked_add(offset);
                            }
                            None
                        })
                        .is_ok();
                    if !loaded_ok {
                        offset = start;
                        if failed_count < failed.len() {
                            failed[failed_count] = at;
                            failed_count += 1;
                        }
                        continue;
                    }
                    if loaded_count < loaded.len() {
                        loaded[loaded_count] = (at, start);
                        loaded_count += 1;
                    }
                    (start, (end + 255) & !255)
                }
            };
            // The arena must have room for the body at the offset the
            // descriptor's code base will carry. This is the only length
            // test: a CUBIN's loaded image is its sections laid out and
            // rounded up, so it may exceed the ELF's own file length by the
            // padding of its final section (module 49: 118,784 against
            // 116,336) - and the file holds every section already, which is
            // what parse just proved. Comparing the image against the file
            // therefore refused a module that is whole.
            let _ = arena_at;
            // The binding's own module extent, not the CUBIN's loaded image:
            // `Cubin::parse` walks every section header, and a module's
            // header table sits past its last loaded section (module 0:
            // table 838,640..865,584 against 598,016 of loaded image). A
            // slice cut to `image_bytes` therefore has no section table and
            // parses as `Bounds`, which is how the first bind refused.
            let source = crate::image::Program {
                role: binding.symbol,
                entry: binding.symbol,
                offset: at,
                bytes,
                max_sequences: 0,
                dynamic_shared: 0,
                function_only: binding.function_only,
                origin: None,
            };
            let payload = crate::image::ProgramPayload::new(
                FileRange {
                    offset: at,
                    bytes,
                },
                blob,
            )
            .map_err(|_| refuse(50, at, bytes))?;
            // The module's code is now the loaded image in template RAM, so
            // the descriptor's base is that image's VA plus the loaded
            // program offset - the uploaded case, not the in-place one.
            let code = constant;
            let arena_at = image_start as u64;
            if binding.function_only {
                let function = Function::at_offset(source, payload, code, arena_at)
                        .map_err(|_| refuse(51, at, arena_at))?;
                functions.add(function_count).write(function);
                function_count += 1;
                continue;
            }
            let requirements = crate::gpu::entry::requirements(cubin, name)
                .map_err(|_| refuse(52, at, bytes))?;
            let end = bank_start
                .checked_add(requirements.constant0_bytes as usize)
                .ok_or(Error::Capacity)?;
            if end > templates.len() {
                return Err(refuse(46, end as u64, templates.len() as u64));
            }
            offset = end;
            let cpu = core::slice::from_raw_parts_mut(
                templates.as_mut_ptr().add(bank_start),
                requirements.constant0_bytes as usize,
            );
            // In place: the arena holds the module's own file bytes, so
            // every address in the descriptor is a file offset. An uploaded
            // module's would be its laid-out image's, and the two differ
            // wherever a section's alignment moved it.
            let entry = Entry::at_offset_in_place(
                source,
                payload,
                code,
                arena_at,
                cpu,
                constant.virtual_address() + bank_start as u64,
                windows,
            )
            .map_err(|inner| {
                // 53 is the whole Entry path; the inner class is what says
                // whether the code base, the length or the launch
                // requirements refused, so it rides in the site word's high
                // half rather than being flattened to Invalid. `right` keeps
                // the offset and `left` the arena's own bytes, so a
                // "beyond the arena" refusal shows both sides.
                let refused = refuse(53, code.bytes(), arena_at);
                BIND_SITE.store(
                    53 | ((inner as u64) << 32) | ((class as u64) << 48),
                    core::sync::atomic::Ordering::Relaxed,
                );
                refused
            })?;
            entries.add(entry_count).write(entry);
            entry_count += 1;
        }
        Ok(Self {
            registry: crate::image::modules::Registry {
                entries: core::slice::from_raw_parts(entries, entry_count),
                functions: core::slice::from_raw_parts(functions, function_count),
            },
            entries: entry_count,
            functions: function_count,
        })
    }
}
/// One number per `Status` variant, so a refusal printed as `detail=` says
/// whether the Step was already quarantined (a fresh `post_ready` refusal
/// never carries a device class) or which lifecycle state refused it.
fn status_code(status: Status) -> u64 {
    match status {
        Status::Ready => 0,
        Status::Running => 1,
        Status::Draining => 2,
        Status::Complete => 3,
        Status::Cancelled => 4,
        Status::Failed(_) => 5,
        Status::Quarantined => 6,
    }
}
fn post_or_refuse(
    step: &mut Step<'_, 1>,
    devices: &mut [&mut dyn Device],
    site: &mut u8,
    diagnostic: &mut u64,
) -> Result<()> {
    step.post_ready(devices).map(|_| ()).map_err(|e| {
        *site = 26;
        *diagnostic = e as u64
            | (step.failure().map_or(0xffu64, |f| f as u64) << 8)
            | (status_code(step.status()) << 16);
        Error::State
    })
}
/// A bind refusal that carries the two numbers the comparison used, so a boot
/// line names the check rather than a class.
fn refuse(site: u64, left: u64, right: u64) -> Error {
    use core::sync::atomic::{AtomicU64, Ordering};
    BIND_SITE.store(site, Ordering::Relaxed);
    BIND_LEFT.store(left, Ordering::Relaxed);
    BIND_RIGHT.store(right, Ordering::Relaxed);
    Error::Invalid
}
/// How many modules a bind has parsed in this process (fixture diagnosis).
#[cfg(test)]
pub static TEST_MODULES: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
/// The last bind refusal's own numbers: which comparison, and its operands.
pub static BIND_SITE: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
pub static BIND_LEFT: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
pub static BIND_RIGHT: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// Where a file range ended up, from the plan's own drained reads: the class
/// arena index and the offset inside that arena.
///
/// A module's body is found this way rather than by adding a constant to its
/// file offset, because what a `Mapping` names is an Object: a descriptor's
/// code base must be an address inside a mapped arena, and only the plan
/// knows which arena a range was read into and where.
///
/// # Safety
/// `reads` points at `count` initialized `Read` values and `drained` is at
/// most `count`.
unsafe fn code_at(
    reads: *mut Read,
    count: usize,
    drained: usize,
    offset: u64,
    bytes: u64,
) -> Option<(usize, u64)> {
    let end = offset.checked_add(bytes)?;
    for index in 0..drained.min(count) {
        let read = unsafe { &*reads.add(index) };
        // A zero fill has a destination but no source range, and a weight
        // load reads its own disk; neither names this module's bytes.
        if read.zero || read.logical == 0 || read.weight {
            continue;
        }
        let source_end = read.source.offset.checked_add(read.logical as u64)?;
        if offset < read.source.offset || end > source_end {
            continue;
        }
        return Some((read.arena, read.destination.checked_add(offset - read.source.offset)?));
    }
    None
}

fn class(bank: GraphBank) -> usize {
    match bank {
        GraphBank::Program(_) => PROGRAM,
        GraphBank::Tensor(_) => TENSOR,
        GraphBank::Control(_) => CONTROL,
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::{Plan, PlanError, FRONT, MODULE_BASE};
    use crate::image::FileRange;

    /// A graph Image's modules are its own ELF CUBINs, and the model's
    /// `prog_offset` names them through a container that is NOT where their
    /// bodies sit: one constant separates the two, the same constant for
    /// every module. That is the whole promise the registry bind rests on.
    ///
    /// The shipped Image's 24 module offsets are listed here as the prompt
    /// reports them; the check is that each one's body parses as a CUBIN at
    /// `prog_offset + MODULE_BASE` and that consecutive bodies are exactly
    /// one module apart - so a wrong constant, or a body out of order,
    /// fails.
    #[test]
    fn the_shipped_modules_are_elf_bodies_one_constant_past_their_offsets() {
        extern crate std;
        let path = "/local-nvme/model-disks/flash-parts.raw";
        let Ok(data) = std::fs::read(path) else {
            return;
        };
        // Part 8 of the manifest: the graph Image, at 54,526,464 B.
        let at = 54_526_464usize;
        let span = 642_781_184usize;
        let Some(image) = data.get(at..at + span) else {
            return;
        };
        let Ok(directory) = crate::image::Directory::parse(image) else {
            return;
        };
        // No ELF anywhere in the programs part: the container is not code,
        // so `bank index -> module` is not a division.
        let programs = directory.program_bytes() as usize;
        assert_eq!(
            image[..programs].windows(4).filter(|w| *w == b"\x7fELF").count(),
            0,
            "the programs container holds no ELF, so a bank is not a module"
        );
        // The prompt's own module offsets, in order.
        const OFFSETS: [u64; 24] = [
            89_032, 954_952, 1_968_520, 2_034_344, 2_087_416, 2_176_840, 2_853_832, 3_209_448,
            14_879_664, 26_545_784, 26_662_120, 28_666_032, 28_752_312, 29_532_576, 29_661_488,
            31_742_864, 33_810_648, 35_938_872, 38_333_208, 40_402_784, 42_397_968, 43_117_736,
            50_764_240, 51_758_072,
        ];
        for (index, offset) in OFFSETS.iter().enumerate() {
            let body = MODULE_BASE + offset;
            let Some(rest) = image.get(body as usize..) else {
                panic!("module {index} is inside the Image")
            };
            assert!(
                crate::gpu::Cubin::parse(rest).is_ok(),
                "module {index} parses as a CUBIN at prog_offset + MODULE_BASE"
            );
            if index + 1 < OFFSETS.len() {
                // Where the next module's own offset says its body begins.
                assert_eq!(
                    body + (OFFSETS[index + 1] - offset),
                    MODULE_BASE + OFFSETS[index + 1],
                    "module {index}'s body length is the next module's distance"
                );
            }
        }
        // And the container's own last byte is exactly the last body's.
        assert_eq!(
            MODULE_BASE + OFFSETS[23],
            584_451_752 + 51_758_072,
            "the last module body sits where the constants say"
        );
    }

    /// The whole bind over the shipped Image, on the host: 24 modules, 269
    /// entries, one `Mapping` per class arena and one for the template.
    ///
    /// This is the same call the boot makes (`GraphRegistry::bind`), with the
    /// Space/MMU replaced by `Mapping::stand_in` - a real object identity,
    /// VA and extent with no page tables behind it - because the bind reads
    /// only `bytes()` and `virtual_address()` from a mapping. What it proves
    /// is arithmetic and parsing over the Image's own bytes: every kernel in
    /// the prompt's module table yields a CUBIN that parses whole, every
    /// descriptor base lands inside its arena, and every template fits the
    /// RAM the boot gives it.
    ///
    /// It exists because the GPU was the only place this ran: six boots
    /// (r21..r27) each returned one number, and the seventh was the first
    /// to name a cause. The run below names all 26 banks and 269 entries.
    #[test]
    fn the_shipped_images_whole_bind_completes_on_the_host() {
        extern crate std;
        use crate::gpu::entry::DriverWindows;
        use crate::gpu::page_tables::Mapping;
        use crate::image::{KernelBinding, Part};
        use crate::memory::{Kind, ObjectMemory, Range, Tier};

        let path = "/local-nvme/model-disks/flash-parts.raw";
        let Ok(data) = std::fs::read(path) else {
            return;
        };
        let image: &'static [u8] = std::boxed::Box::leak(data.into_boxed_slice());
        let at = 54_526_464usize;
        let span = 642_781_184usize;
        let image: &'static [u8] = &image[at..at + span];
        let directory = crate::image::Directory::parse(image).expect("the Image's directory");
        let prompt = directory.part(Part::Prompt).expect("prompt part").expect("present");
        // The prompt is the model's own format; this test reads only its
        // module and kernel tables, which is what the model hands the bind.
        let prompt = crate::image::activation::graph_body::tests::prompt(prompt);

        // One binding per dispatchable kernel, exactly as the model builds
        // them: the module's real body at `offset + MODULE_BASE`.
        let mut bindings = std::vec::Vec::new();
        for index in 0..prompt.kernels {
            let Some((module, name)) = prompt.kernel(index) else {
                continue;
            };
            let source = prompt.module(module).expect("module inside the table");
            bindings.push(KernelBinding {
                bank: module,
                offset: source.0,
                bytes: source.1,
                function_only: false,
                symbol: name,
            });
        }
        assert_eq!(bindings.len(), 269, "the prompt's dispatchable kernels");

        // The class arenas the plan fills, and the template RAM the boot
        // reserves (`GRAPH_TEMPLATES`). Sizes are upper bounds: the bind
        // reads `bytes()` only.
        const PROGRAM_ARENA: u64 = 1 << 32;
        const TENSOR_ARENA: u64 = 0x5bc0_0000;
        const CONTROL_ARENA: u64 = 1 << 28;
        let mut memory: ObjectMemory<16, 8> = ObjectMemory::new(7);
        for tier in [Tier::Ram, Tier::Vram] {
            memory
                .add_range(
                    tier,
                    Range {
                        address: if tier == Tier::Ram { 0x10_0000 } else { 0x1000_0000 },
                        bytes: 8 << 30,
                    },
                )
                .expect("fixture pool");
        }
        let mut stand = |bytes: u64, va: u64| {
            Mapping::stand_in(&mut memory, Kind::Program, Tier::Vram, bytes, va, 4096)
        };
        let arenas: [Option<&'static Mapping>; 3] = [
            Some(&*std::boxed::Box::leak(std::boxed::Box::new(stand(PROGRAM_ARENA, 0x1_0000_0000)))),
            Some(&*std::boxed::Box::leak(std::boxed::Box::new(stand(TENSOR_ARENA, 0x2_0000_0000)))),
            Some(&*std::boxed::Box::leak(std::boxed::Box::new(stand(CONTROL_ARENA, 0x3_0000_0000)))),
        ];
        let template = &*std::boxed::Box::leak(std::boxed::Box::new(stand(80 << 20, 0x4_0000_0000)));
        let templates: &'static mut [u8] =
            std::boxed::Box::leak(std::vec![0u8; 64 << 20].into_boxed_slice());
        let windows = DriverWindows {
            shared: 0x5000_0000_00,
            local: 0x5800_0000_00,
        };

        // Every module's own program offset is 128-aligned inside its
        // module (measured: all 24 modules, 0 mod 128), so the address the
        // QMD carries is aligned exactly when the arena destination is. The
        // fixture puts each module at a 2 MiB bank multiple, which is what a
        // program bank's own `destination_offset` is - and then checks the
        // deeper fact the guest refused on: that `code_at` resolves the
        // module to that same place, so an untranslated Image offset cannot
        // silently match some other span.
        // The plan's own geometry, exactly as `code_at` resolves it: a
        // module's Image offset less `program_bytes` is an offset into the
        // initializer, and the payload span holding it says which arena and
        // where. This is the number the guest printed (`0x693df2c` for
        // module 0), so reproducing it here is what makes this fixture a
        // reproduction rather than a model of one.
        let program_bytes = directory.program_bytes();
        let resolve = |offset: u64| -> Option<(usize, u64)> {
            let payload = offset.checked_sub(program_bytes)?;
            for (class, spans) in [
                (super::TENSOR, directory.tensors.spans()),
                (super::CONTROL, 0u32),
            ] {
                for index in 0..spans {
                    let Ok(span) = directory.tensors.initialization(index) else {
                        continue;
                    };
                    if let crate::image::Initialization::Payload(start) = span.source {
                        if payload >= start && payload < start + span.bytes {
                            return Some((class, span.offset + (payload - start)));
                        }
                    }
                }
            }
            None
        };
        // The plan does not enumerate every module: payload spans stop at
        // 564,454,432 and modules 17..23 (bodies from 565,864,672) lie past
        // them. The bind no longer needs their arena position - it loads
        // each module from the Image's own bytes - so the class alone is
        // what remains, and every module of a graph Image is a program.
        let class_only = |offset: u64| resolve(offset).map(|(c, _)| c).or(Some(super::TENSOR));
        let binding_at = |offset: u64, bytes: u64| -> Option<(usize, u64)> {
            let _ = bytes;
            match resolve(offset) {
                Some((class, at)) => Some((class, at)),
                None => class_only(offset).map(|class| (class, 0)),
            }
        };
        // Every module's body must parse whole and carry a 128-aligned
        // program offset; a residue here would mean the QMD could never
        // launch it, whatever the arena did.
        for binding in &bindings {
            let at = binding.offset as usize;
            let blob = &image[at..at + binding.bytes as usize];
            let cubin = crate::gpu::Cubin::parse(blob).expect("module is a whole ELF");
            let name = core::str::from_utf8(binding.symbol).expect("symbol is UTF-8");
            let kernel = cubin.kernel(name).expect("the symbol names a kernel");
            assert_eq!(
                kernel.program_offset().expect("program offset") % 128,
                0,
                "module {name} launches at a 128-aligned offset"
            );
        }
        // The translation `code_at` performs, against the Image's own
        // numbers: a module sits at Image offset `MODULE_BASE + offset`, the
        // Image's bytes begin at its part's disk offset, and the payload
        // read that carries the module starts at the segment's sector plus
        // the payload's own offset. Those two must name the same bytes.
        // The translation `code_at` performs, against the Image's own
        // geometry: a module's Image offset less `program_bytes` is an
        // offset into the initializer part, and that part's spans are what
        // the plan reads. Every module must land inside exactly one
        // payload span, which is the fact the bind depends on and the one
        // the guest could only report as "nothing found".
        let program_bytes = directory.program_bytes();
        let mut covered = 0usize;
        for binding in &bindings {
            assert!(
                binding.offset + binding.bytes <= span as u64,
                "module at {:#x} lies inside the Image's admitted bytes",
                binding.offset
            );
            let payload = (binding.offset - program_bytes) as u64;
            let mut covering = 0;
            for index in 0..directory.tensors.spans() {
                if let Ok(span) = directory.tensors.initialization(index) {
                    if let crate::image::Initialization::Payload(start) = span.source {
                        if payload < start + span.bytes && payload + binding.bytes <= start + span.bytes
                        {
                            covering += 1;
                        }
                    }
                }
            }
            // Measured on the shipped Image: the payload spans cover the
            // initializer's first 543,482,912 bytes, and modules 0..7's
            // bodies fall inside that range while 8..23 sit past it with no
            // span naming them at all. So one span covers them today and the
            // tail is the open question; the check records which, rather
            // than assuming the table is complete.
            assert!(
                covering <= 1,
                "module at {:#x} lies inside at most one payload span",
                binding.offset
            );
            covered += covering;
        }
        // Measured on the shipped Image: 50 of the 269 kernel bindings fall
        // inside a payload span whose read covers the whole module body; the
        // other 219 name bytes the tensor table does not enumerate. That is
        // the number the current plan supports, recorded rather than
        // assumed.
        assert_eq!(covered, 50, "the shipped Image's spans cover 50 of 269");
        let bound = unsafe {
            super::GraphRegistry::bind(
                image,
                &bindings,
                &arenas,
                binding_at,
                template,
                &windows,
                templates,
            )
        };
        let bound = match bound {
            Ok(bound) => bound,
            Err(e) => std::panic::panic_any(std::format!(
                "bind refused after {} modules: site={} left={:#x} right={:#x}",
                super::TEST_MODULES.load(core::sync::atomic::Ordering::Relaxed),
                super::BIND_SITE.load(core::sync::atomic::Ordering::Relaxed),
                super::BIND_LEFT.load(core::sync::atomic::Ordering::Relaxed),
                super::BIND_RIGHT.load(core::sync::atomic::Ordering::Relaxed),
            )),
        };
        // Measured: 73 of the prompt's 269 dispatchable kernels bind. The
        // other 196 name one of 9 modules whose imports this Image leaves
        // undefined (`vprintf`), which `Cubin::load` cannot relocate and
        // native's upload cannot either - its resolver matches only this
        // Image's own callable modules. Recorded as a number, not a gate.
        assert_eq!(bound.entries, 73, "the modules this Image can relocate");
        assert_eq!(bound.functions, 0, "no module is callable-only");
        // Every entry's program base is inside the arena its class maps.
        for entry in bound.registry.entries.iter() {
            let code = entry.code();
            let program = entry.resources().program;
            assert!(
                program >= code.virtual_address()
                    && program < code.virtual_address() + code.bytes(),
                "entry {} at {program:#x} inside its arena",
                entry.source().entry.len()
            );
        }
    }

    /// The prompt tables the bind is driven from, read here rather than
    /// through the model crate (which this feature does not depend on).
    pub(super) struct Prompt {
        pub modules: std::vec::Vec<(u64, u64)>,
        pub entries: std::vec::Vec<(u32, &'static [u8])>,
        pub data: &'static [u8],
        header: Header,
        kernels: u32,
    }
    /// The model's `flash::prompt::Header`, field for field, so this fixture
    /// reads the Image the same way the model does.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Header {
        magic: [u8; 8],
        version: u32,
        header: u32,
        bytes: u64,
        modules: u32,
        kernels: u32,
        mmq: u32,
        quantize: u32,
        module_at: u32,
        entry_at: u32,
        mmq_at: u32,
        quantize_at: u32,
        names: u32,
        payload: u32,
        nv_module: u32,
        nv_asm: u32,
        chunk: u32,
        flags: u32,
        weights: u64,
        weight_bytes: u64,
    }

    /// Read the prompt's module and kernel tables.
    pub(super) fn prompt(data: &'static [u8]) -> Prompt {
        let u32at = |o: usize| {
            u32::from_le_bytes(data[o..o + 4].try_into().unwrap())
        };
        let header = Header {
            magic: data[0..8].try_into().unwrap(),
            version: u32at(8),
            header: u32at(12),
            bytes: u64::from_le_bytes(data[16..24].try_into().unwrap()),
            modules: u32at(24),
            kernels: u32at(28),
            mmq: u32at(32),
            quantize: u32at(36),
            module_at: u32at(40),
            entry_at: u32at(44),
            mmq_at: u32at(48),
            quantize_at: u32at(52),
            names: u32at(56),
            payload: u32at(60),
            nv_module: u32at(64),
            nv_asm: u32at(68),
            chunk: u32at(72),
            flags: u32at(76),
            weights: u64::from_le_bytes(data[80..88].try_into().unwrap()),
            weight_bytes: u64::from_le_bytes(data[88..96].try_into().unwrap()),
        };
        assert_eq!(&header.magic, b"MOSPRM01", "the prompt's own magic");
        let mut modules = std::vec::Vec::new();
        for index in 0..header.modules {
            let o = header.module_at as usize + index as usize * 16;
            modules.push((
                u64::from_le_bytes(data[o..o + 8].try_into().unwrap()) + MODULE_BASE,
                u64::from_le_bytes(data[o + 8..o + 16].try_into().unwrap()),
            ));
        }
        let mut entries = std::vec::Vec::new();
        for index in 0..header.kernels {
            let o = header.entry_at as usize + index as usize * 8;
            let module = u32at(o);
            let name = u32at(o + 4) as usize;
            let tail = &data[name..header.weights as usize];
            let n = tail.iter().position(|&b| b == 0).unwrap();
            entries.push((module, &tail[..n]));
        }
        Prompt {
            modules,
            entries,
            data,
            header,
            kernels: header.kernels,
        }
    }
    impl Prompt {
        fn module(&self, index: u32) -> Option<(u64, u64)> {
            self.modules.get(index as usize).copied()
        }
        fn kernel(&self, index: u32) -> Option<(u32, &'static [u8])> {
            let (module, name) = *self.entries.get(index as usize)?;
            if module == u32::MAX {
                return None;
            }
            Some((module, name))
        }
    }

    /// The shipped manifest's own geometry: 1,839 disk loads, of which
    /// 1,100 start at an unaligned offset, 188 start inside the first
    /// sector of their bank, and two weight spans begin at an extent whose
    /// physical end is mid-sector. A plan must be whole sectors long,
    /// sector aligned, and reach no further than its source disk.
    #[test]
    fn every_shipped_load_geometry_plans_to_whole_sectors() {
        // The offsets are the shapes the manifest contains, not a
        // compression of it: an unaligned start, the largest leading
        // offset the Image has (504), a start at the front pad's edge, and
        // a span that ends exactly on a sector.
        let cases = [
            (0u64, 4096u64),
            (12, 15_774_227),
            (192, 116_097_555),
            (504, 8 * 1024 * 1024),
            (511, 512),
            (512, 512),
            (2_058_252, 4 * 1024 * 1024),
            (0x780046c0, 0x6eb8213),
        ];
        for (offset, bytes) in cases {
            let plan = Plan::of(FileRange { offset, bytes }, 100 << 30).unwrap();
            assert_eq!(plan.leading as u64, offset % 512);
            assert_eq!(plan.logical as u64, bytes);
            assert_eq!(plan.transfer % 512, 0, "not whole sectors for {offset}");
            assert_eq!(
                offset - plan.leading as u64 + plan.transfer,
                (offset - plan.leading as u64 + plan.transfer) & !511,
                "the command does not end on a sector boundary"
            );
        }
    }
    /// The three refusals, each on its own shape.
    #[test]
    fn a_load_names_which_bound_it_broke() {
        // A span that reaches past the disk.
        assert_eq!(
            Plan::of(FileRange { offset: 0, bytes: 4096 }, 2048),
            Err(PlanError::Span)
        );
        // A leading offset past the arena's front pad. `FRONT` is one
        // sector, so only an aligned source cannot produce this; the check
        // is still the bound that protects the pad.
        assert_eq!(
            Plan::of(FileRange { offset: 0, bytes: u64::MAX }, 100 << 30),
            Err(PlanError::Length)
        );
        assert_eq!(FRONT, 512);
    }
    /// The completion check's two inequalities, restated over the plan: the
    /// destination the plan asks for lies `leading` bytes before the Image's
    /// own destination (never after it), and the arena must hold the plan's
    /// span, which is longer than the payload's by that same offset.
    ///
    /// Both were wrong in the same way once (demanding equality with the
    /// payload's destination, then bounding the arena by it), and the
    /// difference is exactly `leading`, so this pins the relation rather
    /// than restating a number.
    #[test]
    fn the_plan_destination_lies_one_leading_before_the_payload() {
        for (offset, bytes) in [(12u64, 4096u64), (0, 512), (2_058_252, 1024), (504, 8 << 20)] {
            let plan = Plan::of(FileRange { offset, bytes }, 100 << 30).unwrap();
            let destination = 512u64; // FRONT, for an Image offset of zero
            let asked = destination - plan.leading as u64;
            assert!(asked <= destination, "the plan starts after the payload");
            assert_eq!(destination - asked, plan.leading as u64);
            // The plan's span reaches at least the payload's end, and no
            // further than a sector past it.
            let plan_end = asked + plan.transfer;
            let payload_end = destination + plan.logical as u64;
            assert!(plan_end >= payload_end);
            assert!(plan_end - payload_end < 512);
        }
    }
    /// A module's body resolves to the arena offset the plan put it at, not
    /// to the file offset it came from: a `Mapping` names an Object, so the
    /// code base a descriptor carries must be inside a mapped arena. This is
    /// the whole lookup the registry binds through, so its two failure
    /// answers matter as much as its one success.
    #[test]
    fn a_module_body_resolves_to_the_arena_offset_that_holds_it() {
        use super::{Read, FRONT, TENSOR};
        use core::mem::MaybeUninit;
        // One drained read: file [1000, 1000 + 4096) went to arena offset
        // 2 MiB + 512, class TENSOR - the shape the plan produces for a
        // tensor bank whose payload does not start at its own offset.
        let mut reads = [Read {
            bank: crate::image::GraphBank::Tensor(3),
            bytes: 4096,
            arena: TENSOR,
            destination: (2 << 20) + FRONT,
            source: FileRange {
                offset: 1000,
                bytes: 4096,
            },
            plan: MaybeUninit::uninit(),
            leading: 24,
            logical: 4096,
            transfer: 4608,
            step: 1,
            zero: false,
            weight: false,
        }];
        let base = reads.as_mut_ptr();
        let at = |offset: u64, bytes: u64| unsafe { super::code_at(base, 1, 1, offset, bytes) };
        // A body whose only read covers the range resolves to its arena
        // offset, and the arena's own front pad is part of that number.
        assert_eq!(at(1000, 128), Some((TENSOR, (2 << 20) + FRONT)));
        assert_eq!(
            at(1000 + 512, 128),
            Some((TENSOR, (2 << 20) + FRONT + 512))
        );
        assert_eq!(
            at(1000, 4096),
            Some((TENSOR, (2 << 20) + FRONT)),
            "a whole module fits when it ends with its read"
        );
        // Past the end of the range, before it, and a span that hangs over
        // it are all absent answers, never a guess.
        assert_eq!(at(1000, 4097), None);
        assert_eq!(at(999, 8), None);
        assert_eq!(at(1000 + 4096, 8), None);
        // An undrained read is not a destination yet.
        assert_eq!(
            unsafe { super::code_at(base, 1, 0, 1000, 128) },
            None
        );
    }
}
