// SPDX-License-Identifier: MIT
//! Original immutable tensors -> fenced GPU mappings through the SAME private
//! Space, inherited Channel, CAB5 builder, GpuDevice and whole activation Step.
use crate::memory::{CoherentRam, MemoryRegion};
use super::body::Body;
use super::{region, retirement::Allocation};
use crate::{
    gpu::device::{channels::Taken, slots::SlotStep, space::Space},
    resources::SlotBatch,
    gpu::{
        program::CopyOperands,
        execution::GpuDevice,
        page_tables::Mapping,
    },
    image::MappedPart,
    memory::{self, Kind, ObjectId, Tier},
    platform::objects,
    Error, Result,
};
use core::{
    mem::{align_of, size_of},
    ptr,
};
// Weights and rotary each keep one VA range over original target extents,
// plus their source mappings and command RAM.
// These are format roles, never Request, prompt, model or module capacities.

pub(crate) const MAX_TARGETS: usize = 2 * memory::state::kv::KV_EXTENTS;
const LARGE: u64 = 2 << 20;
/// Intersections of one fenced staging piece with the original target
/// extents. Both the source and target are pinned by the caller's Move.
fn target_spans<'a, 'm: 'a>(
    source: MemoryRegion<&'m Mapping>,
    targets: &'a [&'m Mapping],
    destination: u64,
) -> impl Iterator<Item = (MemoryRegion<&'m Mapping>, MemoryRegion<&'m Mapping>)> + 'a {
    let end = destination + source.bytes();
    let mut base = 0;
    targets.iter().filter_map(move |mapping| {
        let target_end = base + mapping.bytes();
        let start = destination.max(base);
        let stop = end.min(target_end);
        let offset = start - base;
        base = target_end;
        if start >= stop { return None; }
        Some((
            MemoryRegion::mapped(source.mapping(), source.address() - source.mapping().virtual_address()
                + start - destination, stop - start),
            MemoryRegion::mapped(mapping, offset, stop - start),
        ))
    })
}

/// The cursor of the graph's deferred expert payload in the same uploader.
struct CacheStream {
    mappings: &'static [&'static Mapping],
    chunk: usize,
    cursor: u32,
    landed: u32,
    node: Option<u16>,
    /// Whether the model wrote its first round's tables into the banks'
    /// RAM copies (`Model::initial_content`).
    initial: bool,
    /// Bank COPY lists bound at construction, submitted after initial content.
    banks: alloc::vec::Vec<memory::Move>,
    read: usize,
    source: Option<super::residency::Residency>,
}

pub(crate) const MAX_PROGRAM_BANKS: usize = 64;

/// Retained program and bank content, copied with the same Object Moves as
/// streamed reads. Only banks whose Image retains staging reach this path.
unsafe fn bank_moves(body: &Body, mappings: &[&Mapping]) -> Result<alloc::vec::Vec<(memory::Move, impl Iterator<Item = CopyOperands>)>> {
    let directory = body.directory();
    let mut moves = alloc::vec::Vec::new();
    moves.try_reserve_exact(directory.program_banks() as usize
        + directory.tensors.banks() as usize + directory.controls().banks() as usize)
        .map_err(|_| Error::Capacity)?;
    let mut programs = [false; MAX_PROGRAM_BANKS];
    let mut copy = |source: Option<&Mapping>, offset: u64, target: &Mapping, bytes: u64| {
        if !objects::with_memory(|m| m.get(target.object())).is_ok_and(|o| o.location.tier == Tier::Vram) { return; }
        let source = MemoryRegion::mapped(source.unwrap(), offset, bytes);
        let mut target = MemoryRegion::mapped(target, 0, bytes);
        moves.push((objects::with_memory(|m| m.copy_range(&source, &mut target)),
            CopyOperands::chunks(source.address(), target.address(), bytes, u32::MAX as u64)));
    };
    for a in 0..directory.program_aliases() {
        let alias = directory.alias(a)?;
        let copied = programs.get_mut(alias.bank as usize).ok_or(Error::Capacity)?;
        if *copied { continue; }
        *copied = true;
        copy(mappings.get(directory.program_aliases() as usize).copied(), crate::image::program_base(&directory, alias.bank)?, mappings[a as usize], directory.bank(alias.bank)?.bytes);
    }
    for (control, tensors) in [(false, &directory.tensors), (true, directory.controls())] {
        for b in 0..tensors.banks() {
            let bank = tensors.bank(b);
            if bank.tier != 1 || bank.aliases == 0 || bank.keep_staging == 0 { continue; }
            let slot = body.bank_slot(control, b);
            let target = super::residency::bank_mapping(body, mappings, slot);
            copy(crate::image::staging(&directory, mappings, control, b), crate::image::BANK_ALIGN, target, bank.bytes);
        }
    }
    Ok(moves)
}

/// Retains all accepted work and every partial allocation/map on failure.
/// No Drop resets channels, frees backing or publishes initialized tensors.
#[must_use = "Retain tensor upload owners through all actual piece Steps or reset"]
pub struct Upload<'c> {
    cache: Option<CacheStream>,
    ranges: [crate::image::FileRange; 2],
    source_count: usize,
    weights_count: usize,
    pub(super) target_counts: [usize; 2],
    source_appended: usize,
    copied: usize,
    map_count: usize,
    metadata: Option<MemoryRegion<CoherentRam>>,
    command: Option<MemoryRegion<CoherentRam>>,
    slots: *mut Allocation,
    refs: *mut &'static Mapping,
    /// Next unused operand in this upload's charged descriptor storage.
    copies: *mut CopyOperands,
    taken: Option<Taken<'c>>,
    device: Option<GpuDevice<'static, 'c>>,
    mapped: usize,
    id: u64,
    pub(crate) queue: u32,
    pub(crate) rm_handle: u32,
    pub(crate) compute: Option<crate::gpu::bootstrap::topology::Compute>,
    failed: Option<Error>,
    pub(crate) map_waiting: Option<Tier>,
    map: SlotStep,
    first_post: Option<u64>,
    posted: bool,
    bytes_uploaded: u64,
    disk_outstanding_at_posts: usize,
    /// A native upload's piece copies, one Memory Move per source/target intersection (its RAM
    /// backing into its VRAM target), nodes of the body's Step. The
    /// capacity is the piece count, so a Move never moves while its node
    /// borrows it.
    moves: alloc::vec::Vec<memory::Move>,
    /// Each Move's node in the body's Step.
    nodes: alloc::vec::Vec<u16>,
    /// The fence the next stage continues after, once every Move fenced.
    fence: Option<u64>,
}
impl<'c> Upload<'c> {
    /// A zero target ask borrows Body's fenced RAM pieces. Other targets
    /// need their aligned extents allocated before taking a channel;
    /// admission and allocation use these same asks.
    pub(crate) fn room_asks(body: &Body) -> Result<[(Tier, memory::Ask); 2]> {
        let bytes = [
            super::large(body.source(0).bytes)?,
            super::large(body.source(1).bytes)?,
        ];
        let share = unsafe { crate::engine::owner::registry::vram_share(body.instance) }.unwrap_or(0);
        Ok(Self::part_targets(bytes, share,
            core::array::from_fn(|i| body.source(i as u32).offset % 512 == 0)))
    }
    /// Where each device part, the weights and then the rotary table, goes
    /// under the Instance's VRAM `share`: VRAM while the part fits in what the
    /// share leaves after the parts before it (`memory::tier::share_room`, the
    /// rule native KV and graph residency read), else RAM, which the GPU
    /// reads through the same mapping. No share (0): VRAM, as before.
    fn part_targets(bytes: [u64; 2], share: u64, aligned: [bool; 2]) -> [(Tier, memory::Ask); 2] {
        let mut held = 0u64;
        core::array::from_fn(|i| {
            let tier = if bytes[i] > crate::memory::tier::share_room(share, held) {
                Tier::Ram
            } else {
                held = held.saturating_add(bytes[i]);
                Tier::Vram
            };
            (tier, memory::Ask::kv(if tier == Tier::Ram && aligned[i] { 0 } else { bytes[i] }, LARGE))
        })
    }
    /// Reserve and map source and target resources while Body reads. CE work
    /// waits for each exact disk Step fence. Consume one actual
    /// inherited channel exactly once. Failure returns its
    /// SAME owner, including allocations made before refusal.
    /// # Safety
    /// Serialized activation into fresh exclusive source/target VA leases.
    /// No accepted user may access those ranges before their MMU/data fences.
    /// Retain Body, Space, prior mappings and this owner through all readers.
    pub unsafe fn new(
        body: &Body,
        taken: Taken<'c>,
        space: &mut Space<'_>,
    ) -> core::result::Result<Self, (Error, Option<Self>, Option<Taken<'c>>)> {
        let id = match body.next_step_id() {
            Ok(id) => id,
            Err(error) => return Err((error, None, Some(taken))),
        };
        let mappings = body.banks.residency.as_ref()
            .and_then(|r| r.as_ref().ok()).and_then(|r| r.mappings().ok());
        let resident = body.banks.rebind;
        let banks = match mappings {
            Some(mappings) if !resident => match bank_moves(body, mappings) {
                Ok(banks) => banks,
                Err(error) => return Err((error, None, Some(taken))),
            },
            _ => alloc::vec::Vec::new(),
        };
        let bank_copies = banks.iter().map(|(movement, _)|
            movement.object().bytes.div_ceil(u32::MAX as u64).saturating_sub(1) as usize).sum::<usize>();
        // Format projection supplies the same uploader with either bounded
        // source pieces or mapped banks and the optional streamed cache.
        let (ranges, source_count, weights_count, map_count, moves, cache) =
            if let Some(mappings) = mappings {
                (
                    [crate::image::FileRange {
                        offset: 0,
                        bytes: 0,
                    }; 2],
                    0,
                    0,
                    1,
                    if resident {
                        0
                    } else {
                        body.resident.vram() + banks.len() + body.count
                    },
                    Some(CacheStream {
                        mappings,
                        chunk: if resident { body.resident.active() } else { 0 },
                        cursor: 0,
                        landed: 0,
                        node: None,
                        initial: resident,
                        banks: alloc::vec::Vec::new(),
                        read: if resident { body.count } else { 0 },
                        source: None,
                    }),
                )
            } else {
                let asks = match Self::room_asks(body) {
                    Ok(asks) => asks,
                    Err(error) => return Err((error, None, Some(taken))),
                };
                let pieces = [body.piece_count(0), body.piece_count(1)];
                let copies = core::array::from_fn::<_, 2, _>(|i| if asks[i].1.bytes == 0 { 0 } else { pieces[i] });
                let weights = copies[0];
                let sources = copies.iter().sum::<usize>();
                (
                    [
                        body.source(0),
                        body.source(1),
                    ],
                    sources,
                    weights,
                    sources + MAX_TARGETS.max(pieces.iter().sum()) + 1,
                    sources + MAX_TARGETS,
                    None,
                )
            };
        let queue = taken.id;
        let rm_handle = taken.rm_handle;
        let compute = taken.compute;
        let mut this = Self {
            cache,
            ranges,
            source_count,
            weights_count,
            target_counts: [0; 2],
            source_appended: 0,
            copied: 0,
            map_count,
            metadata: None,
            command: None,
            slots: ptr::null_mut(),
            refs: ptr::null_mut(),
            copies: ptr::null_mut(),
            taken: Some(taken),
            device: None,
            mapped: 0,
            id,
            queue,
            rm_handle,
            compute,
            failed: None,
            map_waiting: None,
            map: SlotStep::default(),
            first_post: None,
            posted: false,
            bytes_uploaded: 0,
            disk_outstanding_at_posts: 0,
            moves: alloc::vec::Vec::new(),
            nodes: alloc::vec::Vec::new(),
            fence: None,
        };
        let result = (|| {
            this.moves.try_reserve_exact(moves).map_err(|_| Error::Capacity)?;
            this.nodes.try_reserve_exact(moves).map_err(|_| Error::Capacity)?;

            let external = this.cache.as_ref().map_or(&[][..], |cache| cache.mappings);
            let mut batch = 1;
            let count = if this.cache.is_some() {
                let mut count = this.moves.capacity();
                for load in body.loads(&body.directory())?.iter() {
                    let load = load?;
                    if load.source == crate::image::loading::LoadSource::Zero {
                        let copies = crate::gpu::program::zero_copies(0, 0, load.bytes, 4).count();
                        count += copies;
                        batch = batch.max(copies);
                    }
                }
                for chunk in &body.resident.layout()[..body.resident.vram()] {
                    count += chunk.bytes.div_ceil(u32::MAX as u64).saturating_sub(1) as usize;
                }
                count + bank_copies
            } else {
                let mut count = 0usize;
                let directory = body.directory();
                for load in body.loads(&directory)?.iter() {
                    let load = load?;
                    count = count.checked_add(usize::try_from(load.bytes.div_ceil(u32::MAX as u64))
                        .map_err(|_| Error::Capacity)?).ok_or(Error::Capacity)?;
                }
                // Every target boundary may split one additional source copy.
                count + MAX_TARGETS
            };
            let words = crate::gpu::dma::batch_words(if this.cache.is_some() { batch } else { count })
                .map_err(|_| Error::Capacity)?;
            let command_bytes = words
                .checked_mul(4)
                .and_then(|n| n.checked_add(8))
                .and_then(|n| n.checked_add(4095))
                .map(|n| n & !4095)
                .ok_or(Error::Capacity)?;
            let regions = [
                (this.map_count, size_of::<Allocation>(), align_of::<Allocation>()),
                (this.map_count + external.len(), size_of::<&Mapping>(), align_of::<&Mapping>()),
                (count, size_of::<CopyOperands>(), align_of::<CopyOperands>()),
            ];
            let mut offsets = [0; 3];
            let (mut end, mut alignment) = (0, 1);
            for (offset, (count, bytes, align)) in offsets.iter_mut().zip(regions) {
                (*offset, end) = region(end, count, bytes, align)?;
                alignment = alignment.max(align);
            }
            let [slots, refs, copies] = offsets;
            this.metadata = Some(
                MemoryRegion::allocate(
                    crate::memory::Kind::Program,
                    end as u64,
                    alignment as u64,
                )
                .map_err(|_| Error::Capacity)?,
            );
            let base = this.metadata.as_ref().unwrap().pointer();
            this.slots = base.add(slots).cast();
            this.refs = base.add(refs).cast();
            this.copies = base.add(copies).cast();
            for i in 0..this.map_count {
                this.slots.add(i).write(Allocation::default());
            }
            this.command =
                Some(MemoryRegion::allocate(crate::memory::Kind::Program, command_bytes as u64, 4096).map_err(|_| Error::Capacity)?);
            // The seed follows the largest encoded batch, before its release word.
            this.command.as_ref().unwrap().pointer().add(command_bytes - 8).cast::<u32>().write(0);
            // RAM tensors borrow the original fenced disk staging; only VRAM
            // tensors need a distinct target and a COPY.
            let mut at = 0;
            if this.cache.is_none() {
                for (i, (tier, ask)) in Self::room_asks(body)?.into_iter().enumerate() {
                    let mut found = alloc::vec::Vec::new();
                    found.try_reserve_exact(body.piece_count(i as u32).max(memory::state::kv::KV_EXTENTS))
                        .map_err(|_| Error::Capacity)?;
                    if ask.bytes == 0 {
                        for piece in 0..body.piece_count(i as u32) {
                            found.push(body.piece(i as u32, piece)?.0);
                        }
                    } else {
                        let (ids, count) = objects::with_memory(|memory| {
                            memory::state::kv::reserve_extents(memory, tier, Kind::Tensor, ask.bytes, LARGE)
                        }).map_err(|_| Error::Capacity)?;
                        found.extend(ids.into_iter().take(count).map(Option::unwrap));
                    }
                    this.target_counts[i] = found.len();
                    for (j, &id) in found.iter().enumerate() {
                        let slot = &mut *this.slots.add(at + j);
                        if ask.bytes == 0 { slot.id = Some(id); } else { slot.adopt(id); }
                    }
                    let mut reservations = alloc::vec::Vec::new();
                    reservations.try_reserve_exact(found.len()).map_err(|_| Error::Capacity)?;
                    reservations.resize_with(found.len(), || None);
                    space.reserve_run(&found, LARGE, &mut reservations).map_err(|_| Error::Capacity)?;
                    for (j, reservation) in reservations.into_iter().enumerate() {
                        (*this.slots.add(at + j)).reservation = reservation;
                    }
                    at += found.len();
                }
            }
            for (i, mapping) in external.iter().enumerate() {
                this.refs.add(1 + i).write(*mapping);
            }
            let command = this.command.as_ref().ok_or(Error::State)?;
            (*this.slots.add(at)).id = Some(command.object());
            (*this.slots.add(at)).reservation = Some(
                space
                    .reserve_object(command.object(), 4096)
                    .map_err(|_| Error::Capacity)?,
            );
            this.map_count = at + 1 + this.source_count;

            if let Some(cache) = this.cache.as_mut() {
                cache.banks.try_reserve_exact(banks.len()).map_err(|_| Error::Capacity)?;
            }
            for movement in banks {
                let movement = this.bind_copies(movement);
                this.cache.as_mut().unwrap().banks.push(movement);
            }
            Ok(())
        })();
        match result {
            Ok(()) => Ok(this),
            Err(error) => {
                this.failed = Some(error);
                Err((error, Some(this), None))
            }
        }
    }

    /// Bind each known COPY list once into this upload's charged storage.
    unsafe fn bind_copies(&mut self, (movement, copies): (memory::Move, impl Iterator<Item = CopyOperands>)) -> memory::Move {
        let mut count = 0;
        for copy in copies {
            self.copies.add(count).write(copy);
            count += 1;
        }
        let movement = movement.listed(self.copies as u64, count as u32);
        self.copies = self.copies.add(count);
        movement
    }
    pub(crate) fn cache_mappings(&self) -> Result<&'static [&'static Mapping]> {
        let count = self.cache.as_ref().ok_or(Error::State)?.mappings.len() + 1;
        Ok(unsafe { core::slice::from_raw_parts(self.refs, count) })
    }
    /// Initialized tensor mappings after the original disk/MMU/COPY fences.
    /// Code/modules/KV/inputs/Instance Binding are still separate activation work.
    pub fn tensor_parts(&self) -> [MappedPart<'static>; 2] {
        unsafe {
            core::array::from_fn(|part| {
                let start = if part == 0 { 0 } else { self.target_counts[0] };
                let count = self.target_counts[part];
                MappedPart {
                    source: self.ranges[part],
                    mapping: (*self.slots.add(start)).mapped.as_ref().unwrap().mapping(),
                    more: core::slice::from_raw_parts(self.refs.add(start + 1), count - 1),
                }
            })
        }
    }
    fn base_maps(&self) -> usize {
        self.target_counts.iter().sum::<usize>() + 1
    }
    /// The final original completed Step, after every prior piece drained,
    /// for composing the remaining activation.
    /// The fence the next stage continues after: a native upload's own id
    /// once its Moves fenced in the body's Step, a cache upload's last Step.
    pub fn completed_step(&self) -> Result<u64> {
        self.fence.ok_or(Error::State)
    }
    /// Retire original allocation/mapping owners after the model detached.
    /// # Safety
    /// All old compiler/CPU views and accepted work have drained; retain this
    /// original frame and every refused owner through uncertainty or reset.
    pub(crate) unsafe fn retire(
        &mut self,
        space: &mut Space<'_>,
    ) -> Result<bool> {
        if let Some(source) = self.cache.as_mut().and_then(|c| c.source.as_mut()) {
            if !source.retire(space)? { return Ok(false); }
            self.cache.as_mut().unwrap().source = None;
        }
        self.fence = None;
        if !self.map.unmap(SlotBatch::new(self.slots, 0, self.mapped), space)? {
            return Ok(false);
        }
        self.mapped = 0;
        MemoryRegion::retire_slot(&mut self.command).map_err(|_| Error::Engine)?;
        MemoryRegion::retire_slot(&mut self.metadata).map_err(|_| Error::Engine)?;
        Ok(true)
    }
}

impl Upload<'static> {
    /// A growth's wake over the weights it kept mapped. Its body may keep
    /// the RAM copy and its fenced source mappings, or have dropped both;
    /// neither policy copies the already resident weights. The channel's
    /// copy engine joins the body's fresh Step over this upload's targets
    /// and command, as a wake's Upload does (`Body::attach_gpu`), and Code
    /// and Resources follow it there; the fence is that Step's. A refusal
    /// before the channel is taken hands it back; after, this owner keeps
    /// it, as on its other failures.
    /// # Safety
    /// The serialized owner; no reader of an earlier Step of it remains.
    #[cfg_attr(not(feature = "kernel"), allow(dead_code))]
    pub(crate) unsafe fn rejoin(
        &mut self,
        body: &mut Body,
        taken: Taken<'static>,
    ) -> core::result::Result<(), (Error, Option<Taken<'static>>)> {
        let id = match body.next_step_id() {
            Ok(id) => id,
            Err(error) => return Err((error, Some(taken))),
        };
        self.id = id;
        self.taken = Some(taken);
        let live = core::slice::from_raw_parts(self.refs, self.mapped);
        let mover = match self.mover(live, self.base_maps() - 1) {
            Ok(mover) => mover,
            Err(error) => return Err((error, self.taken.take())),
        };
        if let Err(mover) = body.attach_gpu(mover) {
            self.device = mover.into_device().ok();
            return Err((Error::State, None));
        }
        self.fence = Some(id);
        Ok(())
    }
    unsafe fn feed_reads(&mut self, body: &mut Body, space: &mut Space<'_>) -> Result<bool> {
        loop {
            let cache = self.cache.as_mut().unwrap();
            let index = cache.read;
            if index == body.count { return Ok(true); }
            let read = &mut *body.reads.add(index);
            if read.zero {
                if index != body.current { return Ok(false); }
                if cache.node.is_none() {
                    let target = if let Ok((object, bytes)) = body.arena(read.arena) {
                        let mapping = if let Some(mapping) = cache.mappings.iter().copied().find(|m| m.object() == object) { mapping } else {
                            if cache.source.is_none() {
                                cache.source = Some(super::residency::Residency::new(1, |_| Ok(super::residency::Part { object, offset: 0, bytes, va: 0 }))?);
                            }
                            let residency = cache.source.as_mut().unwrap();
                            if !residency.poll(space)? { return Ok(false); }
                            residency.mappings()?[0]
                        };
                        mapping.virtual_address() + read.destination - mapping.object_offset()
                    } else {
                        super::residency::bank_mapping(body, cache.mappings, read.arena).virtual_address()
                            + read.destination - crate::image::BANK_ALIGN
                    };
                    let seed = (*self.refs).virtual_address() + self.command.as_ref().unwrap().bytes() - 8;
                    let movement = self.bind_copies((memory::Move::EMPTY,
                        crate::gpu::program::zero_copies(seed, target, read.source.bytes, 4)));
                    let node = self.append_move(body, movement)?;
                    self.cache.as_mut().unwrap().node = Some(node);
                    return Ok(false);
                }
            } else {
                let Some((slot, offset)) = body.streamed_read(index) else { cache.read += 1; continue; };
                let Some(source) = body.read_source(index) else { return Ok(false); };
                if cache.source.is_none() {
                    cache.source = Some(super::residency::Residency::new(1, |_| Ok(super::residency::Part {
                        object: source.object(), offset: 0,
                        bytes: source.owner.bytes(), va: 0,
                    }))?);
                }
                let residency = cache.source.as_mut().unwrap();
                if cache.node.is_none() {
                    if !residency.poll(space)? { return Ok(false); }
                    let target = super::residency::bank_mapping(body, cache.mappings, slot);
                    let staging = residency.mappings()?[0];
                    let (source, mut target) = target_spans(
                        MemoryRegion::mapped(staging, source.offset(), source.payload.bytes()),
                        &[target], offset).next().unwrap();
                    let movement = objects::with_memory(|m| m.copy_range(&source, &mut target));
                    let movement = self.bind_copies((movement,
                        CopyOperands::chunks(source.address(), target.address(), source.bytes(), u32::MAX as u64)));
                    let node = self.append_move(body, movement)?;
                    self.cache.as_mut().unwrap().node = Some(node);
                    body.step_pass()?;
                    return Ok(false);
                }
            }
            let cache = self.cache.as_mut().unwrap();
            if !body.gpu_node_done(cache.node.unwrap()) { return Ok(false); }
            if let Some(source) = cache.source.as_mut() {
                if !source.retire(space)? { return Ok(false); }
            }
            cache.source = None;
            cache.node = None;
            if read.zero { read.finished = true; } else { body.release_read(index)?; }
            cache.read += 1;
        }
    }
    /// Append cache reads and bank Moves to the body's same activation Step.
    unsafe fn feed_cache(&mut self, body: &mut Body) -> Result<bool> {
        loop {
            let cache = self.cache.as_mut().ok_or(Error::State)?;
            let chunk = cache.chunk;
            if chunk >= body.resident.active() {
                break;
            }
            if cache.node.is_none()
                && !body.fill_cache_chunk(chunk, &mut cache.cursor, &mut cache.landed)?
            {
                return Ok(false);
            }
            if chunk < body.resident.vram() {
                let node = match cache.node {
                    Some(node) => node,
                    None => {
                        let movement = body.resident.movement(
                            chunk, body.model().cache().ok_or(Error::State)?.va, self.cache_mappings()?,
                        );
                        let movement = self.bind_copies(movement);
                        let node = self.append_move(body, movement)?;
                        self.cache.as_mut().ok_or(Error::State)?.node = Some(node);
                        body.step_pass()?;
                        node
                    }
                };
                let step = &body.step.as_ref().ok_or(Error::State)?.step;
                if let Some(error) = step.failure() {
                    return Err(error);
                }
                if matches!(
                    step.status(),
                    crate::resources::Status::Cancelled | crate::resources::Status::Draining
                ) {
                    return Err(Error::State);
                }
                if !body.gpu_node_done(node) {
                    return Ok(false);
                }
            }
            let cache = self.cache.as_mut().ok_or(Error::State)?;
            cache.chunk += 1;
            cache.cursor = 0;
            cache.landed = 0;
            cache.node = None;
        }
        // Every chunk is in. The model writes what its first round reads
        // into the banks' RAM copies, then each bank placed in VRAM goes up
        // from its staging, all Moves of the same Step.
        let cache = self.cache.as_mut().ok_or(Error::State)?;
        if !cache.initial {
            body.model().cache_filled(body.resident.slots());
            body.model().initial_content(cache.mappings)?;
            cache.initial = true;
        }
        for movement in core::mem::take(&mut self.cache.as_mut().unwrap().banks) {
            self.append_move(body, movement)?;
        }
        Ok(true)
    }
    /// One already bound Move, retained at its stable address for the Step.
    unsafe fn append_move(&mut self, body: &mut Body, movement: memory::Move) -> Result<u16> {
        if self.moves.len() == self.moves.capacity() {
            return Err(Error::Capacity);
        }
        self.moves.push(movement);
        let plan: &'static memory::Move = &*self.moves.as_ptr().add(self.moves.len() - 1);
        let node = body.append_gpu(plan)?;
        self.nodes.push(node);
        Ok(node)
    }
    /// Each mapped source piece supplies original Memory Moves from its RAM backing into its
    /// VRAM target, a node of the body's Step: the Image's loads and these
    /// copies are one Step of disk and DMA Ops, the copies on the channel's
    /// copy engine (`gpu::device::mover`). A staging piece crossing a target
    /// extent becomes one Move per intersection. Targets and command map first;
    /// source maps overlap disk reads and COPY waits for each load's fence.
    pub fn poll(&mut self, body: &mut Body, space: &mut Space<'_>, now: u64) -> Result<bool> {
        if let Some(e) = self.failed {
            return Err(e);
        }
        if self.fence.is_some() {
            return Ok(true);
        }
        let result = (|| unsafe {
            let push_at = if self.cache.is_some() {
                if self.mapped == 0 {
                    if self.map.map(SlotBatch::new(self.slots, 0, 1), space)? {
                        self.refs
                            .write((*self.slots).mapped.as_ref().unwrap().mapping());
                        self.mapped = 1;
                    }
                    return Ok(false);
                }
                0
            } else {
                if self.mapped < self.base_maps() + self.source_count {
                    if body.disk_in_flight() { body.step_pass()?; }
                    self.map_next(body, space)?;
                }
                if self.mapped < self.base_maps() {
                    return Ok(false);
                }
                self.base_maps() - 1
            };
            let live = if self.cache.is_some() {
                self.cache_mappings()?
            } else {
                core::slice::from_raw_parts(self.refs, self.mapped)
            };
            if body.gpu.is_none() {
                let mover = self.mover(live, push_at)?;
                if let Err(mover) = body.attach_gpu(mover) {
                    self.device = mover.into_device().ok();
                    return Err(Error::State);
                }
                if self.cache.is_some() {
                    self.first_post.get_or_insert(now);
                }
            }
            if self.cache.is_some() {
                body.step_pass()?;
                if !self.feed_reads(body, space)? || body.current != body.count || !self.feed_cache(body)? {
                    return Ok(false);
                }
            } else {
                while self.source_appended + self.base_maps() < self.mapped {
                    let index = self.source_appended;
                    let kind = u32::from(index >= self.weights_count);
                    let piece = index - if kind == 0 { 0 } else { self.weights_count };
                    let Some(part) = body.piece(kind, piece)?.1 else { break };
                    let target = kind as usize;
                    let start = if target == 0 { 0 } else { self.target_counts[0] };
                    let targets = core::slice::from_raw_parts(self.refs.add(start), self.target_counts[target]);
                    let source = (*self.slots.add(self.base_maps() + index)).mapped.as_ref().unwrap().mapping();
                    for (source, mut target) in target_spans(
                        MemoryRegion::mapped(source, part.offset(), part.source.bytes),
                        targets, part.source.offset - self.ranges[target].offset,
                    ) {
                        let movement = objects::with_memory(|m| m.copy_range(&source, &mut target));
                        if movement.object().location == movement.destination() { continue; }
                        let movement = self.bind_copies((movement,
                            CopyOperands::chunks(source.address(), target.address(), source.bytes(), u32::MAX as u64)));
                        self.append_move(body, movement)?;
                    }
                    self.source_appended += 1;
                }
            }
            body.step_pass()?;
            if !self.posted && body.gpu.as_ref().is_some_and(|gpu| gpu.in_flight()) {
                self.posted = true;
                self.first_post.get_or_insert(now);
                self.disk_outstanding_at_posts += usize::from(body.disk_in_flight());
            }
            while self.copied < self.moves.len() && body.gpu_node_done(self.nodes[self.copied]) {
                self.bytes_uploaded += self.moves[self.copied].object().bytes;
                self.copied += 1;
            }
            if self.source_appended < self.source_count || self.copied < self.moves.len() {
                return Ok(false);
            }
            // The channel's copy engine stays in the body's Step: Code appends
            // its module upload there and takes the device back after it.
            self.fence = Some(self.id);
            if self.cache.is_some() {
                return Ok(true);
            }
            crate::log::note(
                b"ROLE_NATIVE_UPLOAD dma_complete instance=",
                &[
                    (b"", body.instance),
                    (b" bytes=", self.bytes_uploaded),
                    (b" first_post_ns=", self.first_post.unwrap_or(now)),
                    (b" last_fenced_ns=", now),
                    (b" elapsed_ns=", now.saturating_sub(self.first_post.unwrap_or(now))),
                    (b" disk_outstanding_at_posts=", self.disk_outstanding_at_posts as u64),
                ],
            );
            Ok(true)
        })();
        if let Err(e) = result {
            self.failed = Some(e);
        }
        result
    }
    /// Map all reserved sources and targets in one MMU batch beside disk I/O. The
    /// fixed slot range also retains any partial batch across owner passes.
    unsafe fn map_next(&mut self, body: &Body, space: &mut Space<'_>) -> Result<()> {
        for index in self.mapped.saturating_sub(self.base_maps())..self.source_count {
            let slot = &mut *self.slots.add(self.base_maps() + index);
            if slot.id.is_none() {
                let kind = u32::from(index >= self.weights_count);
                let piece = index - if kind == 0 { 0 } else { self.weights_count };
                slot.id = Some(body.piece(kind, piece)?.0);
            }
            if slot.reservation.is_none() && slot.pending.is_none() && slot.mapped.is_none() {
                match space.reserve_object(slot.id.unwrap(), 2 << 20) {
                    Ok(reservation) => slot.reservation = Some(reservation),
                    Err(error) => {
                        super::resources::mapping_progress(&mut self.map_waiting, Err(error.into()))?;
                        return Ok(());
                    }
                }
            }
        }
        let result = self.map.map(SlotBatch::new(self.slots, self.mapped, self.map_count), space);
        if super::resources::mapping_progress(&mut self.map_waiting, result)? {
            while self.mapped < self.map_count {
                let Some(mapped) = (*self.slots.add(self.mapped)).mapped.as_ref() else { break };
                self.refs.add(self.mapped).write(mapped.mapping());
                self.mapped += 1;
            }
        }
        Ok(())
    }
    /// The channel's copy engine over this upload's command buffer (mapped
    /// at `live[push_at]`).
    unsafe fn mover(
        &mut self,
        live: &'static [&'static Mapping],
        push_at: usize,
    ) -> Result<crate::gpu::device::mover::Mover<'static, 'static>> {
        let command = self.command.as_ref().ok_or(Error::State)?;
        let mapping = live.get(push_at).ok_or(Error::State)?;
        let Taken { channel, .. } = self.taken.take().ok_or(Error::State)?;
        Ok(crate::gpu::device::mover::Mover::over_command(
            command,
            GpuDevice::new(channel),
            mapping,
        ))
    }
}

#[cfg(test)]
#[path = "upload_tests.rs"]
mod pressure_tests;
