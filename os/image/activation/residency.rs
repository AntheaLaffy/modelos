// SPDX-License-Identifier: MIT
//! An activation's RAM-tier parts, mapped for the GPU in place: no copy, no
//! second allocator. A part is a range of an existing RAM Object whose owner
//! keeps it, mapped at the VA the Image declares for it. A graph Image's banks
//! share one class arena and each appears at its own alias VA, which is where
//! the model's recorded launches address it. This owner holds the
//! reservations, MMU tickets and mappings on the same `Allocation` slots the
//! other activation stages use, in one charged frame sized by the part count.
use super::retirement::Allocation;
use crate::{
    gpu::{device::space::Space, page_tables::Mapping},
    memory::{self, ObjectId},
    memory::{CoherentRam, MemoryRegion},
    Error, Result,
};
use core::mem::{align_of, size_of};

/// One part: `bytes` of `object`, starting `offset` bytes into it, to appear
/// at `va`. A part with `va` 0 has no declared address: the broker places it
/// (a staging view, such as the RAM copy of a graph Image's VRAM-tier banks).
#[derive(Clone, Copy)]
pub struct Part {
    pub object: ObjectId,
    pub offset: u64,
    pub bytes: u64,
    pub va: u64,
}
impl Part {
    /// Large aligned backing can keep its original small tail. In particular,
    /// a broker-placed bank must request an aligned VA for its large body;
    /// its byte length need not be a multiple of the large leaf size.
    pub(crate) fn alignment(self) -> u64 {
        if self.va & ((2 << 20) - 1) == 0 && self.bytes >= 2 << 20 {
            2 << 20
        } else {
            4096
        }
    }
}

#[must_use = "Retain the mappings through every reader, then retire them"]
pub struct Residency {
    _frame: Option<MemoryRegion<CoherentRam>>,
    parts: *mut Part,
    slots: *mut Allocation,
    refs: *mut &'static Mapping,
    count: usize,
    mapped: usize,
    mmu_error: Option<memory::Error>,
    failed: Option<Error>,
}
fn place(at: usize, count: usize, size: usize, align: usize) -> Result<(usize, usize)> {
    let start = at.checked_add(align - 1).ok_or(Error::Capacity)? & !(align - 1);
    let end = count
        .checked_mul(size)
        .and_then(|n| n.checked_add(start))
        .ok_or(Error::Capacity)?;
    Ok((start, end))
}
impl Residency {
    /// Charge one frame for `count` parts and describe each with `part`.
    /// Nothing is reserved or mapped yet; `poll` does that, one part at a time.
    /// # Safety
    /// Every part's Object stays allocated and pinned by its own owner until
    /// this Residency's mappings have been retired.
    pub unsafe fn new(count: usize, mut part: impl FnMut(usize) -> Result<Part>) -> Result<Self> {
        if count == 0 {
            return Err(Error::Invalid);
        }
        let (parts, end) = place(0, count, size_of::<Part>(), align_of::<Part>())?;
        let (slots, end) = place(
            end,
            count,
            size_of::<Allocation>(),
            align_of::<Allocation>(),
        )?;
        let (refs, end) = place(end, count, size_of::<&Mapping>(), align_of::<&Mapping>())?;
        let align = align_of::<Part>()
            .max(align_of::<Allocation>())
            .max(align_of::<&Mapping>());
        let frame = MemoryRegion::allocate(4, end as u64, align as u64).map_err(|error| {
            unsafe {
                use crate::log::{role_hex, write_str};
                write_str(c"ROLE_GRAPH_RESIDENCY_FRAME memory_error=".as_ptr().cast());
                role_hex(error as u64);
                write_str(c" bytes=".as_ptr().cast());
                role_hex(end as u64);
                write_str(c" parts=".as_ptr().cast());
                role_hex(count as u64);
                write_str(c" objects=".as_ptr().cast());
                role_hex(crate::platform::objects::with_memory(|m| m.objects().count()) as u64);
                write_str(c" ram_free=".as_ptr().cast());
                role_hex(crate::platform::objects::with_memory(|m| {
                    m.stats(memory::Tier::Ram).free_bytes
                }));
                write_str(c"; original_allocation_refused\n".as_ptr().cast());
            }
            Error::Capacity
        })?;
        let base = frame.pointer();
        let this = Self {
            parts: base.add(parts).cast(),
            slots: base.add(slots).cast(),
            refs: base.add(refs).cast(),
            _frame: Some(frame),
            count,
            mapped: 0,
            mmu_error: None,
            failed: None,
        };
        for i in 0..count {
            this.slots.add(i).write(Allocation::new());
        }
        for i in 0..count {
            let p = part(i)?;
            if p.bytes == 0 {
                return Err(Error::Invalid);
            }
            this.parts.add(i).write(p);
        }
        Ok(this)
    }
    /// Reserve and map the next part at its VA, or progress its MMU fence.
    /// A part whose map fenced lets the next part's map post in the same
    /// call: the MMU takes one invalidate at a time. True once every part is
    /// mapped.
    pub fn poll(&mut self, space: &mut Space<'_>) -> Result<bool> {
        if let Some(e) = self.failed {
            return Err(e);
        }
        while self.mapped < self.count {
            let part = unsafe { *self.parts.add(self.mapped) };
            let slot = unsafe { &mut *self.slots.add(self.mapped) };
            if let Some(p) = slot.pending.take() {
                match p.finish(space) {
                    Ok(m) => {
                        slot.mapped = Some(m);
                        // The slot is in this owner's charged frame, which the
                        // activation retains for the mappings' whole life.
                        let mapping = slot.mapped.as_ref().ok_or(Error::State)?.mapping();
                        unsafe {
                            self.refs
                                .add(self.mapped)
                                .write(&*(mapping as *const Mapping))
                        };
                        self.mapped += 1;
                        continue;
                    }
                    Err((memory::Error::Busy, p)) => {
                        slot.pending = Some(p);
                        return Ok(false);
                    }
                    Err((e, p)) => {
                        slot.pending = Some(p);
                        return Err(self.fail(e));
                    }
                }
            }
            // The part appears at the VA the Image declares, not one the broker
            // picks: its launches address it there. A staging part has none.
            let align = part.alignment();
            let reserved = if part.va == 0 {
                space.reserve_part(part.object, part.offset, part.bytes, align)
            } else {
                space.reserve_at(
                    memory::Range {
                        address: part.va,
                        bytes: part.bytes,
                    },
                    align,
                )
            };
            let reservation = match reserved {
                Ok(r) => r,
                Err(e) => return Err(self.fail(e)),
            };
            match unsafe { space.map_part(part.object, part.offset, reservation) } {
                Ok(p) => slot.pending = Some(p),
                Err((e, r)) => {
                    slot.reservation = Some(r);
                    return Err(self.fail(e));
                }
            }
            return Ok(false);
        }
        Ok(true)
    }
    fn fail(&mut self, e: memory::Error) -> Error {
        self.mmu_error = Some(e);
        self.failed = Some(Error::Engine);
        Error::Engine
    }
    /// Retire each original Mapping/VA through its actual MMU Step, then
    /// release this owner frame. The Body and VRAM owners remain charged until
    /// this returns true; callers have already detached all model readers.
    pub(crate) unsafe fn retire(
        &mut self,
        space: &mut Space<'_>,
        next: &mut u64,
        last: &mut Option<super::retirement::Retirement>,
    ) -> Result<bool> {
        if self.mapped != 0 {
            let slot = &mut *self.slots.add(self.mapped - 1);
            if slot.retire(space, next, last)? {
                self.mapped -= 1;
            }
            return Ok(false);
        }
        super::retirement::buffer(&mut self._frame)?;
        Ok(true)
    }
    /// Retire the mappings of parts `keep..` through their MMU Steps, newest
    /// first and one a call as `retire` goes, while the first `keep` stay
    /// mapped for their readers: a live pool giving chunks back. True once
    /// only those remain, which are then this owner's whole count.
    /// # Safety
    /// The model stopped naming parts `keep..`, and no Step that could read
    /// them is in flight.
    pub(crate) unsafe fn retire_to(
        &mut self,
        keep: usize,
        space: &mut Space<'_>,
        next: &mut u64,
        last: &mut Option<super::retirement::Retirement>,
    ) -> Result<bool> {
        if self.mapped > keep {
            let slot = &mut *self.slots.add(self.mapped - 1);
            if slot.retire(space, next, last)? {
                self.mapped -= 1;
            }
            return Ok(false);
        }
        self.count = self.count.min(keep);
        Ok(true)
    }
    pub(crate) fn conflicts(&self, directory: &crate::image::Directory<'_>) -> bool {
        let overlaps = |va: u64, bytes: u64| {
            va != 0
                && (0..self.count).any(|i| {
                    let p = unsafe { &*self.parts.add(i) };
                    p.va != 0
                        && va < p.va.saturating_add(p.bytes)
                        && p.va < va.saturating_add(bytes)
                })
        };
        for index in 0..directory.program_aliases() {
            if let Ok(alias) = directory.alias(index) {
                if directory
                    .bank(alias.bank)
                    .is_ok_and(|bank| overlaps(alias.va, bank.bytes))
                {
                    return true;
                }
            }
        }
        for tensors in [&directory.tensors, directory.controls()] {
            for bank in 0..tensors.banks() {
                if let Ok(bank) = tensors.bank(bank) {
                    for index in 0..bank.aliases {
                        if tensors
                            .alias(bank.alias + index)
                            .is_ok_and(|alias| overlaps(alias.va, bank.bytes))
                        {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }
    /// Part `index`'s fenced mapping.
    pub fn mapping(&self, index: usize) -> Result<&'static Mapping> {
        if index >= self.mapped {
            return Err(Error::State);
        }
        Ok(unsafe { *self.refs.add(index) })
    }
    /// Every part's fenced mapping, in part order, once all are mapped.
    pub fn mappings(&self) -> Result<&'static [&'static Mapping]> {
        if let Some(error) = self.failed {
            return Err(error);
        }
        if self.mapped != self.count {
            return Err(Error::State);
        }
        Ok(unsafe { core::slice::from_raw_parts(self.refs, self.count) })
    }
    /// Bind model views only after all MMU fences. A refused binding keeps
    /// this same owner for retirement and cannot expose mappings to upload.
    pub(crate) fn bind(
        &mut self,
        bind: impl FnOnce(&'static [&'static Mapping]) -> Result<()>,
    ) -> Result<()> {
        let result = bind(self.mappings()?);
        if let Err(error) = result {
            self.failed = Some(error);
        }
        result
    }
    pub fn count(&self) -> usize {
        self.count
    }
    /// How many parts are mapped: on a failure, the index of the one refused.
    pub fn progress(&self) -> usize {
        self.mapped
    }
    pub fn mmu_error(&self) -> Option<memory::Error> {
        self.mmu_error
    }
}
