// SPDX-License-Identifier: MIT
//! An activation's RAM-tier parts, mapped for the GPU in place: no copy, no
//! second allocator. A part is a range of an existing RAM Object whose owner
//! keeps it, mapped at the VA the Image declares for it. A graph Image's banks
//! have individual backing and appear at their alias VAs, which is where
//! the model's recorded launches address it. This owner holds the
//! reservations, MMU tickets and mappings on the same `Allocation` slots the
//! other activation stages use, in one charged frame sized by the part count.
use super::{region, retirement::Allocation};
use crate::{
    gpu::{
        device::{slots::SlotStep, space::Space},
        page_tables::Mapping,
    },
    resources::SlotBatch,
    memory::{self, ObjectId},
    memory::{CoherentRam, MemoryRegion},
    Error, Result,
};
use core::mem::{align_of, size_of};

/// Bank aliases and their original backing stay with the Body that loaded
/// them, including its optional RAM-tier pool. Park and admission waits move
/// that one Body; pressure retires its mappings before freeing source arenas.
pub(crate) struct Banks {
    pub residency: Option<core::result::Result<Residency, Error>>,
    pub banks: [Option<crate::memory::ObjectId>; 16],
    pub cache: [Option<crate::memory::ObjectId>; crate::model::MAX_CACHE_CHUNKS],
    pub programs: Option<crate::memory::ObjectId>,
    /// The model's RAM tier pool, mapped for the GPU in place once the
    /// Instance is retained (`map_pool`), and whether its addresses are
    /// the model's: the walk's PCIe share reads missed Experts there
    /// (`docs/algorithms.md` F4). A fast park keeps both, as it keeps the
    /// pool; pressure takes the addresses back and retires the maps before
    /// the body releases the model's reader, which retires the pool.
    pub pool: Option<Residency>,
    pub pool_published: bool,
    pub pool_settled: bool,
    pub rebind: bool,
}
impl Banks {
    pub(crate) const EMPTY: Self = Self {
        residency: None,
        banks: [None; 16],
        cache: [None; crate::model::MAX_CACHE_CHUNKS],
        programs: None,
        pool: None,
        pool_published: false,
        pool_settled: false,
        rebind: false,
    };
    pub(crate) fn is_empty(&self) -> bool {
        self.residency.is_none()
            && self.banks.iter().all(Option::is_none)
            && self.cache.iter().all(Option::is_none)
            && self.programs.is_none()
            && self.pool.is_none()
    }
    pub(crate) unsafe fn retire(
        &mut self,
        space: &mut crate::gpu::device::space::Space<'_>,
    ) -> Result<bool> {
        if let Some(pool) = self.pool.as_mut() {
            if self.pool_published {
                return Err(Error::State);
            }
            if !pool.retire(space)? {
                return Ok(false);
            }
            self.pool = None;
        }
        if let Some(Ok(residency)) = self.residency.as_mut() {
            if !residency.retire(space)? {
                return Ok(false);
            }
            self.residency = None;
        }
        for slot in self
            .banks
            .iter_mut()
            .chain(self.cache.iter_mut())
            .chain(core::iter::once(&mut self.programs))
        {
            if let Some(object) = *slot {
                space.free(object).map_err(|_| Error::Engine)?;
                *slot = None;
            }
        }
        *self = Self::EMPTY;
        Ok(true)
    }
}

/// Cold activation and wake borrow the same directory-ordered tensor aliases.
pub(crate) unsafe fn bind_tensors(
    body: &super::body::Body,
    mappings: &'static [&'static Mapping],
    program_vram: bool,
) -> Result<()> {
    let directory = body.directory();
    let first = directory.program_aliases() as usize + usize::from(program_vram);
    let end = first + directory.tensors.maps() as usize;
    body.model().bind_tensors(crate::image::TensorBinding::after_residency(
        directory.tensors,
        mappings.get(first..end).ok_or(Error::Invalid)?,
    ))
}

/// A tensor/control bank's first alias, in the residency's class order.
pub(crate) fn bank_mapping<'a>(body: &super::body::Body, mappings: &[&'a Mapping], slot: usize) -> &'a Mapping {
    let directory = body.directory();
    let mut at = directory.program_aliases() as usize + usize::from(body.banks.programs.is_some());
    let mut current = 1;
    for tensors in [&directory.tensors, directory.controls()] {
        for b in 0..tensors.banks() {
            let bank = tensors.bank(b).unwrap();
            if current == slot { return mappings[at]; }
            current += 1;
            at += bank.aliases as usize;
        }
    }
    unreachable!()
}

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
    map: SlotStep,
    failed: Option<Error>,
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
        let (parts, end) = region(0, count, size_of::<Part>(), align_of::<Part>())?;
        let (slots, end) = region(
            end,
            count,
            size_of::<Allocation>(),
            align_of::<Allocation>(),
        )?;
        let (refs, end) = region(end, count, size_of::<&Mapping>(), align_of::<&Mapping>())?;
        let align = align_of::<Part>()
            .max(align_of::<Allocation>())
            .max(align_of::<&Mapping>());
        let frame = MemoryRegion::allocate(crate::memory::Kind::Program, end as u64, align as u64).map_err(|error| {
            let (objects, ram_free) = unsafe {
                crate::platform::objects::with_memory(|m| {
                    (m.objects().count() as u64, m.stats(memory::Tier::Ram).free_bytes)
                })
            };
            crate::log::note(
                b"ROLE_GRAPH_RESIDENCY_FRAME memory_error=",
                &[(b"", error as u64), (b" bytes=", end as u64), (b" parts=", count as u64), (b" objects=", objects), (b" ram_free=", ram_free)],
            );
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
            map: SlotStep::default(),
            failed: None,
        };
        for i in 0..count {
            this.slots.add(i).write(Allocation::new());
        }
        for i in 0..count {
            this.parts.add(i).write(part(i)?);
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
                    Err((_, p)) => {
                        slot.pending = Some(p);
                        return Err(self.fail());
                    }
                }
            }
            // The part appears at the VA the Image declares, not one the broker
            // picks: its launches address it there. A staging part has none.
            let align = part.alignment();
            let reserved = if part.va == 0 {
                space.reserve_object_view(part.object, align, Some((part.offset, part.bytes)))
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
                Err(_) => return Err(self.fail()),
            };
            match unsafe { space.map_part(part.object, part.offset, reservation) } {
                Ok(p) => slot.pending = Some(p),
                Err((_, r)) => {
                    slot.reservation = Some(r);
                    return Err(self.fail());
                }
            }
            return Ok(false);
        }
        Ok(true)
    }
    fn fail(&mut self) -> Error {
        self.failed = Some(Error::Engine);
        Error::Engine
    }
    /// Retire each original Mapping/VA through its actual MMU Step, then
    /// release this owner frame. The Body and VRAM owners remain charged until
    /// this returns true; callers have already detached all model readers.
    pub(crate) unsafe fn retire(
        &mut self,
        space: &mut Space<'_>,
    ) -> Result<bool> {
        if !self.retire_to(0, space)? {
            return Ok(false);
        }
        super::retirement::buffer(&mut self._frame)?;
        Ok(true)
    }
    /// Retire the mappings of parts `keep..` as one batch under one MMU
    /// fence (`SlotStep::unmap`), while the first `keep` stay mapped
    /// for their readers: a live pool giving chunks back. True once only
    /// those remain, which are then this owner's whole count.
    /// # Safety
    /// The model stopped naming parts `keep..`, and no Step that could read
    /// them is in flight.
    pub(crate) unsafe fn retire_to(
        &mut self,
        keep: usize,
        space: &mut Space<'_>,
    ) -> Result<bool> {
        if self.mapped > keep {
            if !self.map.unmap(SlotBatch::new(self.slots, keep, self.mapped), space)? {
                return Ok(false);
            }
            self.mapped = keep;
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
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part(va: u64, bytes: u64) -> Part {
        Part {
            object: ObjectId { namespace: 1, slot: 0 },
            offset: 0,
            bytes,
            va,
        }
    }

    #[test]
    fn large_aligned_parts_ask_for_large_alignment_and_all_others_for_small() {
        const LARGE: u64 = 2 << 20;
        assert_eq!(part(LARGE, LARGE).alignment(), LARGE);
        // Its tail need not be a multiple of the leaf size.
        assert_eq!(part(4 * LARGE, LARGE + 4096).alignment(), LARGE);
        assert_eq!(part(LARGE, LARGE - 4096).alignment(), 4096);
        assert_eq!(part(LARGE + 4096, 2 * LARGE).alignment(), 4096);
        // A broker-placed part has va 0, which is aligned: only its size decides.
        assert_eq!(part(0, LARGE).alignment(), LARGE);
        assert_eq!(part(0, 4096).alignment(), 4096);
    }

    #[test]
    fn a_residency_needs_at_least_one_part() {
        let made = unsafe { Residency::new(0, |_| Ok(part(0, 4096))) };
        assert!(matches!(made, Err(Error::Invalid)));
    }

    const MIB: usize = 1 << 20;

    #[test]
    fn a_new_residency_charges_its_parts_and_maps_none_of_them() {
        let _pool = crate::platform::objects::HostPool::new(MIB);
        let residency = unsafe { Residency::new(3, |i| Ok(part(4096 * (i as u64 + 1), 4096))) }
            .ok()
            .unwrap();
        assert_eq!((residency.count(), residency.progress()), (3, 0));
        assert!(matches!(residency.mappings(), Err(Error::State)));
    }

    #[test]
    fn a_binding_before_every_part_is_mapped_is_refused_without_running() {
        let _pool = crate::platform::objects::HostPool::new(MIB);
        let mut residency = unsafe { Residency::new(1, |_| Ok(part(4096, 4096))) }
            .ok()
            .unwrap();
        let mut ran = false;
        let result = residency.bind(|_| {
            ran = true;
            Ok(())
        });
        assert!(matches!(result, Err(Error::State)));
        assert!(!ran);
        // The refusal is not a failure of the owner: it stays pollable.
        assert!(residency.failed.is_none());
    }

    mod paths {
        extern crate std;
        include!(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/support/paths.rs"));
    }

    #[test]
    fn parts_conflict_with_exactly_the_alias_ranges_a_directory_declares() {
        extern crate std;
        use std::io::{Read, Seek, SeekFrom};
        let mut file = std::fs::File::open(paths::present(paths::flash_parts())).unwrap();
        let lease = paths::image_lease();
        let mut header = [0u8; 512];
        file.read_exact(&mut header).unwrap();
        let u64at = |at: usize| u64::from_le_bytes(header[at..at + 8].try_into().unwrap());
        let mut input = alloc::vec![0u8; u64at(56) as usize];
        file.seek(SeekFrom::Start(u64at(48))).unwrap();
        file.read_exact(&mut input).unwrap();
        drop(lease);
        let directory = crate::image::Directory::parse(&input).unwrap();
        let alias = directory.alias(0).unwrap();
        let bytes = directory.bank(alias.bank).unwrap().bytes;
        assert!(alias.va != 0 && bytes > 0);

        let _pool = crate::platform::objects::HostPool::new(MIB);
        let at = |va: u64, bytes: u64| unsafe { Residency::new(1, |_| Ok(part(va, bytes))) }.ok().unwrap();
        assert!(at(alias.va, bytes).conflicts(&directory));
        assert!(at(alias.va + bytes - 1, 1).conflicts(&directory));
        assert!(at(alias.va.saturating_sub(4096), 4096 + 1).conflicts(&directory));
        // A broker-placed part (va 0) and one far past every alias do not.
        assert!(!at(0, bytes).conflicts(&directory));
        assert!(!at(1 << 62, 4096).conflicts(&directory));
    }
}

impl super::body::Body {
    /// Place this Body's declared bank aliases before its first disk read.
    /// Extent Images need no aliases here; their targets are reserved by Upload.
    /// The callback asks the engine to reclaim (false) or finish reclaiming
    /// (true) without moving any accepted bank owner out of this Body.
    pub(crate) unsafe fn place(
        &mut self,
        space: &mut Space<'_>,
        tokens: u32,
        compute_units: Option<u32>,
        mut reclaim: impl FnMut(bool) -> bool,
    ) -> Result<bool> {
        use crate::image;
        use crate::memory::tier::{bank_groups as vram_groups, holds_all,
            place_in_share, share_room, within_room};
        if self.banks.rebind || self.banks.residency.as_ref()
            .is_some_and(|r| r.as_ref().is_ok_and(|r| r.mappings().is_ok())) {
            return Ok(true);
        }
        let mut banks = core::mem::replace(&mut self.banks, Banks::EMPTY);
        let result = (|| {
            if banks.residency.is_none() {
                // Every tensor and control bank, at each alias VA the Image
                // declares for it; part `i` is the `i`-th alias in class
                // order. A bank sits `BANK_ALIGN` into its own RAM Object.
                let directory = self.directory();
                let classes = [(1usize, &directory.tensors), (2usize, directory.controls())];
                // A RAM staging copy is mapped whole for each bank placed in
                // VRAM-tier (`image::staged_banks`): the activation's Upload
                // copies it up.
                let stages = image::staged_banks(&directory).count();
                // Program banks first: a template's QMDs address code in them
                // at their alias VAs, so each is mapped there in place.
                let programs = directory.program_aliases() as usize;
                let program_arena = self.arena(0);
                // The model's in-place cache, chunk by chunk from the VA its
                // code reads; then each staged bank's Object whole, as staging.
                let mut count = programs + stages;
                for (_, tensors) in classes.iter() {
                    for b in 0..tensors.banks() {
                        count += tensors.bank(b).map_or(0, |bank| bank.aliases as usize);
                    }
                }
                // The VRAM-tier banks (tier 1, the capture's device
                // allocations) go to VRAM, group by group, as far as VRAM
                // goes while it still holds what this Instance asks for next
                // (its Code and its Resources' local memory, which its own
                // launches size). A group that does not fit stays in the
                // bank's own RAM Object, mapped in place, like the RAM-tier banks (tier 0, the
                // capture's host-mapped memory such as the Live ports). The
                // Objects stay whole as the VRAM banks' initial content: the
                // activation's Upload copies it up, and the model puts its
                // session state back from it at each Request's start.
                let remaining = self.remaining_device_requests(tokens, compute_units)?;
                let reserve = remaining.iter().try_fold(256u64 << 20, |sum, ask| {
                    sum.checked_add(ask.bytes).ok_or(Error::Capacity)
                })?;
                // Each Instance has its own VRAM budget (design.md 6, quote
                // 186): what this activation places beyond its remaining
                // demand stays inside the share a policy wrote for it
                // (`registry::vram_share`, 0 for none), and a neighbour keeps
                // the rest. An idle neighbour's VRAM is reclaimable: before
                // any dense group within the share settles in RAM, an idle
                // neighbour parks (the pressure the native Upload asks) and
                // residency waits for it. With no idle neighbour left, the
                // groups go as far as VRAM reaches now.
                let room = core::cell::Cell::new(share_room(
                    crate::engine::owner::registry::vram_share(self.instance).unwrap_or(0),
                    reserve,
                ));
                if let Ok((sizes, groups)) = vram_groups(&classes, |_, _, _, _| {}) {
                    let wanted = within_room(&sizes[..groups], room.get());
                    if !holds_all(&sizes[..wanted], reserve, remaining)
                        && reclaim(false)
                    {
                        return Ok(false);
                    }
                }
                // A neighbour's park still under way returns its VRAM only
                // once it finishes: residency waits, so the groups and the
                // cache are sized from everything the park frees (R7 and R10
                // placed while 12 of the 26 GB had come back: 3 of 50 chunks).
                if reclaim(true)
                {
                    return Ok(false);
                }
                let groups = vram_groups(&classes, |_, _, _, _| {}).map(|(sizes, groups)| {
                    for (g, &bytes) in sizes.iter().enumerate().take(groups) {
                        let Some(id) = place_in_share(space, bytes, reserve, remaining, &room)
                        else {
                            break;
                        };
                        banks.banks[g] = Some(id);
                    }
                    groups
                });
                // Program/dense backing is charged first. Expert VRAM is
                // then sized by its own free/largest extents minus reserve;
                // one RAM staging chunk is reused after each exact CE fence.
                // The program banks before the cache: every launch of every
                // window fetches its code from them, and a RAM mapping is
                // GPU-uncached (`page_tables::pte`, REGULAR_RW_ATOMIC_UNCACHED),
                // so code in RAM costs each launch its fetches across PCIe (a
                // one-row round: 1,954 launches in 78 to 98 ms of GPU time).
                // The arena whole is the VRAM copy's initial content, mapped
                // as staging; the activation's Upload copies each bank up
                // after the cache's chunks.
                let program_banks = self.directory().program_banks() as usize;
                if groups.is_ok()
                    && program_banks != 0
                    && program_banks < super::upload::MAX_PROGRAM_BANKS
                {
                    if let Some(bytes) = self.arena_bytes(0) {
                        let bytes = bytes.next_multiple_of(2 << 20);
                        if let Some(id) = place_in_share(space, bytes, reserve, remaining, &room) {
                            banks.programs = Some(id);
                        }
                    }
                }
                let mut cache_vram = [None; crate::model::MAX_CACHE_CHUNKS];
                let placed = if groups.is_ok() {
                    self.resident.place(&mut cache_vram, |bytes| {
                        place_in_share(space, bytes, reserve, remaining, &room)
                    })
                } else {
                    Ok((0, 0))
                };
                banks.cache = cache_vram;
                let program_vram = banks.programs;
                let program_staged = usize::from(program_vram.is_some());
                let prepared = groups
                    .and(placed)
                    // Leave RAM for descriptors and later activation stages.
                    .and_then(|(staged, _)| {
                        self.resident.prepare_with_ram(staged, 4 << 30, self.model().cache_ram())
                    });
                let cache_parts = self.resident.mapping_count();
                let count = count + cache_parts + program_staged;
                let vram = banks.banks;
                banks.residency = Some(prepared.and_then(|_| {
                    Residency::new(count, |index| {
                        if index + stages >= count {
                            let (control, bank) = image::staged_banks(&directory)
                                .nth(index + stages - count)
                                .ok_or(crate::Error::State)?;
                            let slot = self.bank_slot(control, bank);
                            let (object, _) = self.arena(slot)?;
                            let bytes = self.arena_bytes(slot).ok_or(crate::Error::State)?;
                            return Ok(Part {
                                object,
                                offset: 0,
                                bytes,
                                va: 0,
                            });
                        }
                        if index + cache_parts + stages >= count {
                            let part = index + cache_parts + stages - count;
                            return self.resident.mapping(
                                part, self.model().cache().ok_or(crate::Error::State)?.va, &cache_vram,
                            );
                        }
                        if index < programs {
                            let alias = directory
                                .alias(index as u32)
                                .map_err(|_| crate::Error::Invalid)?;
                            let (object, _) = program_arena?;
                            return Ok(Part {
                                object: program_vram.unwrap_or(object),
                                offset: image::program_base(&directory, alias.bank)
                                    .map_err(|_| crate::Error::Invalid)?,
                                bytes: directory
                                    .bank(alias.bank)
                                    .map_err(|_| crate::Error::Invalid)?
                                    .bytes,
                                va: alias.va,
                            });
                        }
                        // The program arena whole, as its VRAM copy's staging.
                        if index < programs + program_staged {
                            let (object, _) = program_arena?;
                            let bytes = self.arena_bytes(0).ok_or(crate::Error::State)?;
                            return Ok(Part {
                                object,
                                offset: 0,
                                bytes,
                                va: 0,
                            });
                        }
                        let mut i = index - programs - program_staged;
                        for (n, (_, tensors)) in classes.iter().enumerate() {
                            for b in 0..tensors.banks() {
                                let bank = tensors.bank(b).map_err(|_| crate::Error::Invalid)?;
                                if i < bank.aliases as usize {
                                    let alias = tensors
                                        .alias(bank.alias + i as u32)
                                        .map_err(|_| crate::Error::Invalid)?;
                                    if bank.tier == 1 {
                                        let mut at = None;
                                        vram_groups(&classes, |c, k, group, offset| {
                                            if c == n && k == b {
                                                at = Some((group, offset));
                                            }
                                        })?;
                                        let (group, offset) = at.ok_or(crate::Error::Invalid)?;
                                        if let Some(object) = vram[group] {
                                            return Ok(Part {
                                                object,
                                                offset,
                                                bytes: bank.bytes,
                                                va: alias.va,
                                            });
                                        }
                                    }
                                    let slot = self.bank_slot(n == 1, b);
                                    self.allocate_arena(slot)?;
                                    let (object, _) = self.arena(slot)?;
                                    return Ok(Part {
                                        object,
                                        offset: image::BANK_ALIGN,
                                        bytes: bank.bytes,
                                        va: alias.va,
                                    });
                                }
                                i -= bank.aliases as usize;
                            }
                        }
                        Err(crate::Error::Invalid)
                    })
                }));

            }
            let residency = match banks.residency.as_mut().unwrap() {
                Ok(residency) => residency,
                Err(error) => return Err(*error),
            };
            if !residency.poll(space)? { return Ok(false); }
            residency.bind(|mappings| {
                self.bind_cache(&banks.cache, mappings)?;
                bind_tensors(self, mappings, banks.programs.is_some())
            })?;
            crate::log::note(b"ROLE_GRAPH_RESIDENCY mapped parts=", &[
                (b"", residency.count() as u64),
                (b" cache_vram_chunks=", self.resident.vram() as u64),
                (b" of=", self.resident.active() as u64),
                (b" vram_free=", crate::platform::objects::with_memory(|m| m.stats(crate::memory::Tier::Vram).free_bytes)),
            ]);
            Ok(true)
        })();
        self.banks = banks;
        result
    }
}
