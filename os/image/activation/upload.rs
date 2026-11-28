// SPDX-License-Identifier: MIT
//! Original immutable tensor payloads -> real VRAM through the SAME private
//! Space, inherited Channel, CAB5 builder, GpuDevice and whole activation Step.
use super::body::{LoadedPart, Placed};
use super::retirement::Allocation;
use crate::{
    gpu::device::{channels::Taken, space::Space},
    gpu::{
        dma::DmaCopy,
        execution::{Flight, GpuDevice, Key},
        page_tables::Mapping,
    },
    image::{MappedPart, NativePart},
    memory::{self, Kind, ObjectId, Tier},
    platform::objects::{self, RamBuffer},
    Error, Result,
};
use core::{
    cell::UnsafeCell,
    mem::{align_of, size_of},
    ptr,
};
// Weights and rotary each keep one VA range over original target extents,
// plus their source mappings and command RAM.
// These are format roles, never Request, prompt, model or module capacities.

pub(crate) const MAX_TARGETS: usize = 2 * memory::state::kv::KV_EXTENTS;
const LARGE: u64 = 2 << 20;
fn target_objects<const O: usize, const R: usize>(
    memory: &mut memory::ObjectMemory<O, R>,
    tier: Tier,
    bytes: u64,
) -> memory::Result<([Option<ObjectId>; memory::state::kv::KV_EXTENTS], usize)> {
    super::retirement::allocate_extents(memory, tier, Kind::Tensor, bytes, LARGE)
}
/// Intersections of one fenced staging piece with the original target
/// extents. Both the source and target are pinned by the caller's Move.
fn target_moves<const O: usize, const R: usize>(
    memory: &mut memory::ObjectMemory<O, R>,
    source: ObjectId,
    source_offset: u64,
    targets: &[ObjectId],
    destination: u64,
    bytes: u64,
) -> memory::Result<alloc::vec::Vec<memory::Move>> {
    let end = destination
        .checked_add(bytes)
        .ok_or(memory::Error::Invalid)?;
    let mut base = 0u64;
    let mut done = 0u64;
    let mut moves = alloc::vec::Vec::new();
    moves
        .try_reserve_exact(targets.len())
        .map_err(|_| memory::Error::Capacity)?;
    for &id in targets {
        let target_end = base
            .checked_add(memory.get(id)?.bytes)
            .ok_or(memory::Error::Invalid)?;
        let start = destination.max(base);
        let stop = end.min(target_end);
        if start < stop {
            let from = memory.pin(source)?;
            let to = match memory.pin(id) {
                Ok(to) => to,
                Err(error) => {
                    let _ = memory.unpin(from);
                    return Err(error);
                }
            };
            let movement = unsafe {
                memory.copy_range(
                    &from,
                    &to,
                    source_offset + start - destination,
                    start - base,
                    stop - start,
                )
            };
            let _ = memory.unpin(to);
            let _ = memory.unpin(from);
            moves.push(movement?);
            done += stop - start;
        }
        base = target_end;
    }
    if done != bytes {
        return Err(memory::Error::Invalid);
    }
    Ok(moves)
}

fn layout(at: usize, n: usize, a: usize) -> Result<(usize, usize)> {
    let start = at
        .checked_add(a - 1)
        .map(|v| v & !(a - 1))
        .ok_or(Error::Capacity)?;
    Ok((
        start,
        start
            .checked_add(n)
            .filter(|n| *n <= isize::MAX as usize)
            .ok_or(Error::Capacity)?,
    ))
}
/// The cursor of the graph's deferred expert payload in the same uploader.
struct CacheStream {
    mappings: &'static [&'static Mapping],
    stream: Option<crate::memory::tier::resident::Stream>,
    /// Whether the model wrote its first round's tables into the banks'
    /// RAM copies (`Model::initial_content`).
    initial: bool,
    /// The next bank to copy up (`bank_copy`).
    bank: usize,
}

/// The resident tier borrows the activation's existing transports for one tick.
struct ResidentTransfer<'a> {
    upload: &'a mut Upload<'static>,
    body: &'a mut Placed,
}
impl crate::memory::tier::resident::StreamIo for ResidentTransfer<'_> {
    unsafe fn fill(&mut self, chunk: usize, cursor: &mut u32, landed: &mut u32) -> Result<bool> {
        self.body.fill_cache_chunk(chunk, cursor, landed)
    }
    unsafe fn copy(&mut self, chunk: usize) -> Result<u16> {
        let movement = self.body.cache_movement(chunk, self.upload.maps()?)?;
        let node = self.upload.append_move(self.body, movement)?;
        self.body.step_pass()?;
        Ok(node)
    }
    fn copied(&mut self, chunk: usize, node: u16) -> Result<bool> {
        let step = self.body.activation_step().ok_or(Error::State)?;
        if let Some(error) = step.failure() {
            return Err(error);
        }
        if matches!(
            step.status(),
            crate::resources::Status::Cancelled | crate::resources::Status::Draining
        ) {
            return Err(Error::State);
        }
        if !self.body.gpu_node_done(node) {
            return Ok(false);
        }
        self.upload.bytes_uploaded = self
            .upload
            .bytes_uploaded
            .checked_add(self.body.cache_target_chunk(chunk).ok_or(Error::State)?.0)
            .ok_or(Error::Capacity)?;
        self.upload.copied += 1;
        Ok(true)
    }
}

/// The `index`-th bank the activation placed in VRAM, as one copy from its
/// RAM staging (the class arena holding its initial content, mapped whole)
/// to its alias: the program banks once each, then the VRAM-tier (tier 1)
/// tensor and control banks. `None` past the last.
/// The most program banks the activation places in VRAM: `bank_copy` marks
/// each one it copied up in a table this long.
pub(crate) const MAX_PROGRAM_BANKS: usize = 64;

/// Where a graph Image's tensor parts start in its residency mappings:
/// after the program aliases and, when the program arena went to VRAM, that
/// arena's staging part. Each bank's aliases follow in class order
/// (`graph_residency`), the order `bind_graph_tensors` binds them in.
unsafe fn first_tensor_part(body: &Placed, mappings: &[&Mapping]) -> usize {
    let programs = body.directory().program_aliases() as usize;
    let staged = body.arena(0).ok().is_some_and(|(object, _)| {
        mappings
            .get(programs)
            .is_some_and(|m| m.object() == object && m.object_offset() == 0)
    });
    programs + usize::from(staged)
}

/// A mapping onto VRAM.
unsafe fn maps_vram(m: &Mapping) -> bool {
    crate::platform::objects::with_memory(|memory| memory.get(m.object()))
        .is_ok_and(|object| object.location.tier == Tier::Vram)
}

unsafe fn bank_copy(
    body: &Placed,
    mappings: &[&Mapping],
    index: usize,
) -> Result<Option<(u64, u64, u64)>> {
    let directory = body.directory();
    let in_vram = |va: u64| {
        mappings
            .iter()
            .find(|m| m.virtual_address() == va)
            .is_some_and(|m| {
                crate::platform::objects::with_memory(|memory| memory.get(m.object()))
                    .is_ok_and(|object| object.location.tier == Tier::Vram)
            })
    };
    let staging = |class: usize| -> Result<u64> {
        let (object, bytes) = body.arena(class)?;
        mappings
            .iter()
            .find(|m| m.object() == object && m.object_offset() == 0 && m.bytes() >= bytes)
            .map(|m| m.virtual_address())
            .ok_or(Error::State)
    };
    let mut seen = 0usize;
    let mut banks = [false; MAX_PROGRAM_BANKS];
    for a in 0..directory.program_aliases() {
        let alias = directory.alias(a).map_err(|_| Error::Invalid)?;
        let b = alias.bank as usize;
        if *banks.get(b).ok_or(Error::Capacity)? || !in_vram(alias.va) {
            continue;
        }
        banks[b] = true;
        if seen == index {
            let base =
                crate::image::program_base(&directory, alias.bank).map_err(|_| Error::Invalid)?;
            let bytes = directory
                .bank(alias.bank)
                .map_err(|_| Error::Invalid)?
                .bytes;
            return Ok(Some((
                staging(0)?.checked_add(base).ok_or(Error::Capacity)?,
                alias.va,
                bytes,
            )));
        }
        seen += 1;
    }
    // A tensor bank's mapping is found by its position, not by VA: a native
    // Image declares no VA for its banks (alias VA 0, the broker placed
    // them), so the VA lookup found none of its 54 tier-1 banks (R3's census)
    // and the dense groups residency placed in VRAM were never filled from
    // their staging: layer 0 read zero weights and its QKV went NaN.
    let mut at = first_tensor_part(body, mappings);
    for (class, tensors) in [(1usize, &directory.tensors), (2usize, directory.controls())] {
        for b in 0..tensors.banks() {
            let bank = tensors.bank(b).map_err(|_| Error::Invalid)?;
            let first = at;
            at += bank.aliases as usize;
            if bank.tier != 1 || bank.aliases == 0 {
                continue;
            }
            let Some(&m) = mappings.get(first) else {
                continue;
            };
            if !maps_vram(m) {
                continue;
            }
            if seen == index {
                let base = crate::image::bank_base(tensors, b).map_err(|_| Error::Invalid)?;
                return Ok(Some((
                    staging(class)?.checked_add(base).ok_or(Error::Capacity)?,
                    m.virtual_address(),
                    bank.bytes,
                )));
            }
            seen += 1;
        }
    }
    Ok(None)
}

/// Retains all accepted work and every partial allocation/map on failure.
/// No Drop resets channels, frees backing or publishes initialized tensors.
#[must_use = "Retain tensor upload owners through all actual piece Steps or reset"]
pub struct Upload<'c> {
    cache: Option<CacheStream>,
    owner: (ObjectId, ObjectId, u64),
    ranges: [crate::image::FileRange; 2],
    sources: *mut LoadedPart,
    source_count: usize,
    weights_count: usize,
    target_counts: [usize; 2],
    source_appended: usize,
    copied: usize,
    map_count: usize,
    metadata: Option<RamBuffer>,
    command: Option<RamBuffer>,
    slots: *mut Allocation,
    refs: *mut &'static Mapping,
    copies: *mut DmaCopy,
    flights: *mut Flight,
    copy_count: usize,
    depth: usize,
    taken: Option<Taken<'c>>,
    device: Option<GpuDevice<'static, 'c>>,
    mapped: usize,
    id: u64,
    queue: u32,
    rm_handle: u32,
    compute: Option<crate::gpu::bootstrap::topology::Compute>,
    failed: Option<Error>,
    mmu_error: Option<memory::Error>,
    map_waiting: Option<Tier>,
    done: bool,
    started: u64,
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
    /// Pieces appended to the body's Step.
    appended: usize,
    /// The fence the next stage continues after, once every Move fenced.
    fence: Option<u64>,
}
/// A shortage is reclaimable only if peer eviction can satisfy the same
/// original target plan while its source Body and system owners stay held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Admission {
    Fits,
    Reclaim(Tier),
    Retain(Tier),
}
impl Admission {
    pub(crate) fn tier(self) -> Option<Tier> {
        match self {
            Self::Fits => None,
            Self::Reclaim(t) | Self::Retain(t) => Some(t),
        }
    }
    pub(crate) fn possible(self) -> bool {
        matches!(self, Self::Reclaim(_))
    }
    pub(crate) fn reclaim(self, run: impl FnOnce(Tier) -> bool) -> bool {
        match self {
            Self::Reclaim(tier) => run(tier),
            _ => false,
        }
    }
}
impl<'c> Upload<'c> {
    /// The two aligned native target parts; each may span physical extents. The owner
    /// uses their existing alignment/extent to ask idle Images for room before
    /// taking a channel or leaving a partly admitted upload on refusal.
    pub(crate) fn device_bytes(body: &Placed) -> Result<[u64; 2]> {
        Self::aligned_device_bytes(
            body.source(NativePart::Weights).bytes,
            body.source(NativePart::Rotary).bytes,
        )
    }
    fn aligned_device_bytes(weights: u64, rotary: u64) -> Result<[u64; 2]> {
        let bytes = |n: u64| {
            n.checked_add((2 << 20) - 1)
                .map(|bytes| bytes & !((2 << 20) - 1))
                .ok_or(Error::Capacity)
        };
        Ok([bytes(weights)?, bytes(rotary)?])
    }
    #[cfg(test)]
    fn needs_room_bytes(bytes: [u64; 2], stats: memory::Stats) -> Result<bool> {
        let total = bytes[0].checked_add(bytes[1]).ok_or(Error::Capacity)?;
        Ok(total > stats.free_bytes || bytes.into_iter().max().unwrap_or(0) > stats.largest_free)
    }
    pub(crate) fn admission(body: &Placed) -> Result<Admission> {
        let asks = Self::room_asks(body)?;
        unsafe {
            objects::with_memory(|memory| {
                Self::admission_in(memory, body.instance(), asks.into_iter())
            })
        }
    }
    pub(crate) fn admission_in<
        const O: usize,
        const R: usize,
        I: Iterator<Item = (Tier, memory::Ask)> + Clone,
    >(
        memory: &memory::ObjectMemory<O, R>,
        instance: u64,
        asks: I,
    ) -> Result<Admission> {
        let ram = memory
            .needs_room_for_tiered_asks(
                2,
                asks.clone().filter(|(tier, _)| *tier == Tier::Ram).map(Ok),
            )
            .map_err(|_| Error::Capacity)?;
        let tier = if ram {
            Tier::Ram
        } else if memory
            .needs_room_for_tiered_asks(2, asks.clone().map(Ok))
            .map_err(|_| Error::Capacity)?
        {
            Tier::Vram
        } else {
            return Ok(Admission::Fits);
        };
        if memory
            .needs_room_after_peers(instance, 2, asks.map(Ok))
            .map_err(|_| Error::Capacity)?
        {
            Ok(Admission::Retain(tier))
        } else {
            Ok(Admission::Reclaim(tier))
        }
    }
    pub(crate) fn room_asks(body: &Placed) -> Result<[(Tier, memory::Ask); 2]> {
        let bytes = Self::device_bytes(body)?;
        Ok(Self::target_asks(bytes, Self::share(body)))
    }
    pub(crate) fn target_asks(bytes: [u64; 2], share: u64) -> [(Tier, memory::Ask); 2] {
        let tiers = Self::part_tiers(bytes, share);
        core::array::from_fn(|n| (tiers[n], memory::Ask::kv(bytes[n], LARGE)))
    }
    /// Only an unposted map refusal with a quiet original Body may pause.
    pub(crate) fn resume_admission(&mut self, now: u64) {
        if self.map_waiting.is_some() && self.failed.is_none() {
            self.started = now;
        }
    }
    /// The Instance's VRAM share (`registry::vram_share`, design.md 6, quote
    /// 186); 0, no cap, when the registry names none.
    fn share(body: &Placed) -> u64 {
        unsafe { crate::engine::owner::registry::vram_share(body.instance()) }.unwrap_or(0)
    }
    /// Where each device part, the weights and then the rotary table, goes
    /// under the Instance's VRAM `share`: VRAM while the part fits in what the
    /// share leaves after the parts before it (`memory::tier::share_room`, the
    /// rule native KV and graph residency read), else RAM, which the GPU
    /// reads through the same mapping. No share (0): VRAM, as before.
    fn part_tiers(bytes: [u64; 2], share: u64) -> [Tier; 2] {
        let mut held = 0u64;
        bytes.map(|part| {
            if part > crate::memory::tier::share_room(share, held) {
                Tier::Ram
            } else {
                held = held.saturating_add(part);
                Tier::Vram
            }
        })
    }
    #[cfg(test)]
    fn target_demand<const O: usize, const R: usize>(
        memory: &memory::ObjectMemory<O, R>,
        bytes: [u64; 2],
        tiers: [Tier; 2],
    ) -> Result<bool> {
        // The two device parts share records with preceding RAM metadata and
        // commands. Count each piece by the same split used by target_objects.
        memory
            .needs_room_for_tiered_asks(
                2,
                bytes
                    .into_iter()
                    .zip(tiers)
                    .map(|(bytes, tier)| Ok((tier, memory::Ask::kv(bytes, LARGE)))),
            )
            .map_err(|_| Error::Capacity)
    }
    /// Pressure may have returned every Body buffer to the Image. Its same
    /// admitted header still names the exact two target allocations, before
    /// rebuilding Body or consuming the retained placement channel.
    #[cfg(test)]
    pub(crate) fn needs_room_for(
        header: crate::image::NativeHeader,
        stats: memory::Stats,
    ) -> Result<bool> {
        Self::needs_room_bytes(
            Self::aligned_device_bytes(header.weights().bytes, header.rotary().bytes)?,
            stats,
        )
    }
    /// Reserve target resources while Body reads. Source mappings and CE work
    /// are admitted only after each exact disk Step fences. Consume one actual
    /// inherited channel exactly once. Failure returns its
    /// SAME owner, including allocations made before refusal.
    /// # Safety
    /// Serialized activation into fresh exclusive source/target VA leases.
    /// No accepted user may access those ranges before their MMU/data fences.
    /// Retain Body, Space, prior mappings and this owner through all readers.
    pub unsafe fn new(
        body: &Placed,
        taken: Taken<'c>,
        space: &mut Space<'_>,
        now: u64,
    ) -> core::result::Result<Self, (Error, Option<Self>, Option<Taken<'c>>)> {
        let (weights_count, rotary_count) = match (
            body.piece_count(NativePart::Weights),
            body.piece_count(NativePart::Rotary),
        ) {
            (Ok(w), Ok(r)) if w != 0 && r != 0 => (w, r),
            _ => return Err((Error::State, None, Some(taken))),
        };
        let source_count = match weights_count.checked_add(rotary_count) {
            Some(n) => n,
            None => return Err((Error::Capacity, None, Some(taken))),
        };
        let map_count = match source_count.checked_add(MAX_TARGETS + 1) {
            Some(n) => n,
            None => return Err((Error::Capacity, None, Some(taken))),
        };
        let ranges = [
            body.source(NativePart::Weights),
            body.source(NativePart::Rotary),
        ];
        let id = match body.next_step_id() {
            Ok(id)
                if id != 0
                    && id
                        .checked_add(source_count as u64)
                        .is_some_and(|end| end < u64::MAX) =>
            {
                id
            }
            _ => return Err((Error::Capacity, None, Some(taken))),
        };
        let owner = match body.upload_identity() {
            Ok(owner) => owner,
            Err(e) => return Err((e, None, Some(taken))),
        };
        let depth = taken.channel.depth();
        let queue = taken.id;
        let rm_handle = taken.rm_handle;
        let compute = taken.compute;
        let mut this = Self {
            cache: None,
            owner,
            ranges,
            sources: ptr::null_mut(),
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
            flights: ptr::null_mut(),
            copy_count: 0,
            depth,
            taken: Some(taken),
            device: None,
            mapped: 0,
            id,
            queue,
            rm_handle,
            compute,
            failed: None,
            mmu_error: None,
            map_waiting: None,
            done: false,
            started: now,
            first_post: None,
            posted: false,
            bytes_uploaded: 0,
            disk_outstanding_at_posts: 0,
            moves: alloc::vec::Vec::new(),
            nodes: alloc::vec::Vec::new(),
            appended: 0,
            fence: None,
        };
        if this
            .moves
            .try_reserve_exact(source_count + MAX_TARGETS)
            .is_err()
            || this
                .nodes
                .try_reserve_exact(source_count + MAX_TARGETS)
                .is_err()
        {
            return Err((Error::Capacity, Some(this), None));
        }
        match this.prepare(body, space) {
            Ok(()) => Ok(this),
            Err(e) => {
                this.failed = Some(e);
                Err((e, Some(this), None))
            }
        }
    }
    unsafe fn prepare(&mut self, body: &Placed, space: &mut Space<'_>) -> Result<()> {
        let mut count = 0usize;
        for kind in [NativePart::Weights, NativePart::Rotary] {
            let mut next = body.source(kind).offset;
            for i in 0..body.piece_count(kind)? {
                let source =
                    crate::image::loading::StagingRanges::new(kind, body.source(kind))?.get(i)?;
                if source.offset != next || source.bytes == 0 {
                    return Err(Error::Invalid);
                }
                next = next.checked_add(source.bytes).ok_or(Error::Capacity)?;
                count = count
                    .checked_add(
                        usize::try_from(source.bytes.div_ceil(u32::MAX as u64))
                            .map_err(|_| Error::Capacity)?,
                    )
                    .ok_or(Error::Capacity)?;
            }
            if next
                != body
                    .source(kind)
                    .offset
                    .checked_add(body.source(kind).bytes)
                    .ok_or(Error::Capacity)?
            {
                return Err(Error::Invalid);
            }
        }
        // Every target boundary may split one additional source copy.
        count = count.checked_add(MAX_TARGETS).ok_or(Error::Capacity)?;
        let words = count
            .checked_mul(11)
            .and_then(|n| n.checked_add(6))
            .filter(|n| *n < (1 << 21))
            .ok_or(Error::Capacity)?;
        let command_bytes = words
            .checked_mul(4)
            .and_then(|n| n.checked_add(4))
            .and_then(|n| n.checked_add(4095))
            .map(|n| n & !4095)
            .ok_or(Error::Capacity)?;
        let (slots, end) = layout(
            0,
            self.map_count
                .checked_mul(size_of::<Allocation>())
                .ok_or(Error::Capacity)?,
            align_of::<Allocation>(),
        )?;
        let (refs, end) = layout(
            end,
            self.map_count
                .checked_mul(size_of::<&Mapping>())
                .ok_or(Error::Capacity)?,
            align_of::<&Mapping>(),
        )?;
        let (copies, end) = layout(
            end,
            count
                .checked_mul(size_of::<DmaCopy>())
                .ok_or(Error::Capacity)?,
            align_of::<DmaCopy>(),
        )?;
        let (flights, end) = layout(
            end,
            self.depth
                .checked_mul(size_of::<Flight>())
                .ok_or(Error::Capacity)?,
            align_of::<Flight>(),
        )?;
        let (sources, end) = layout(
            end,
            self.source_count
                .checked_mul(size_of::<LoadedPart>())
                .ok_or(Error::Capacity)?,
            align_of::<LoadedPart>(),
        )?;
        self.metadata = Some(
            RamBuffer::allocate(
                4,
                end as u64,
                align_of::<Allocation>().max(align_of::<Flight>()) as u64,
            )
            .map_err(|_| Error::Capacity)?,
        );
        let base = self.metadata.as_ref().unwrap().pointer();
        self.slots = base.add(slots).cast();
        self.refs = base.add(refs).cast();
        self.copies = base.add(copies).cast();
        self.flights = base.add(flights).cast();
        self.sources = base.add(sources).cast();
        self.copy_count = count;
        for i in 0..self.map_count {
            self.slots.add(i).write(Allocation::new());
        }
        for i in 0..self.depth {
            self.flights.add(i).write(Flight::FREE);
        }
        self.command =
            Some(RamBuffer::allocate(4, command_bytes as u64, 4096).map_err(|_| Error::Capacity)?);
        // Distinct original RAM Objects and newly charged device Objects.
        // Never fabricate a Mapping or infer a GPU alias from a physical/CPU
        // pointer. A part beyond the Instance's VRAM share is charged in RAM
        // (`part_tiers`) and the GPU reads it there.
        let parts = Self::device_bytes(body)?;
        let share = Self::share(body);
        let tiers = Self::part_tiers(parts, share);
        let mut at = 0;
        for i in 0..2 {
            if tiers[i] == Tier::Ram {
                crate::log::note(
                    b"ROLE_NATIVE_UPLOAD_RAM instance=",
                    &[
                        (b"", body.instance()),
                        (b" part=", i as u64),
                        (b" bytes=", parts[i]),
                        (b" share=", share),
                    ],
                );
            }
            let (ids, count) =
                objects::with_memory(|memory| target_objects(memory, tiers[i], parts[i])).map_err(
                    |error| {
                        self.mmu_error = Some(error);
                        Error::Capacity
                    },
                )?;
            self.target_counts[i] = count;
            let mut found = [ids[0].ok_or(Error::State)?; memory::state::kv::KV_EXTENTS];
            for (j, id) in ids.into_iter().take(count).enumerate() {
                found[j] = id.ok_or(Error::State)?;
                (*self.slots.add(at + j)).adopt(found[j])?;
            }
            let mut reservations =
                core::array::from_fn::<_, { memory::state::kv::KV_EXTENTS }, _>(|_| None);
            space
                .reserve_run(&found[..count], LARGE, &mut reservations)
                .map_err(|error| {
                    self.mmu_error = Some(error);
                    Error::Capacity
                })?;
            for (j, reservation) in reservations.into_iter().take(count).enumerate() {
                (*self.slots.add(at + j)).reservation = reservation;
            }
            at += count;
        }
        let command = self.command.as_ref().ok_or(Error::State)?;
        (*self.slots.add(at)).id = Some(command.object());
        (*self.slots.add(at)).reservation = Some(
            space
                .reserve_object(command.object(), 4096)
                .map_err(|error| {
                    self.mmu_error = Some(error);
                    Error::Capacity
                })?,
        );
        self.map_count = at + 1 + self.source_count;
        Ok(())
    }
    /// Deferred graph payload uses the same inherited channel, command
    /// builder, GpuDevice and Upload retirement owner as immutable tensors.
    /// A `resident` cache and banks stayed in VRAM through a park: nothing
    /// is copied, and the upload only brings the channel's copy engine into
    /// the body's new Step for the stages after it.
    pub unsafe fn new_cache(
        body: &Placed,
        mappings: &'static [&'static Mapping],
        taken: Taken<'c>,
        space: &mut Space<'_>,
        now: u64,
        resident: bool,
    ) -> core::result::Result<Self, (Error, Option<Self>, Option<Taken<'c>>)> {
        let (owner, id) = match (body.upload_identity(), body.next_step_id()) {
            (Ok(owner), Ok(id)) if id != 0 => (owner, id),
            _ => return Err((Error::State, None, Some(taken))),
        };
        // One Move a VRAM chunk and one a VRAM bank, the capacity fixed so
        // a Move never moves while its node borrows it.
        let mut banks = 0usize;
        loop {
            match bank_copy(body, mappings, banks) {
                Ok(Some(_)) => banks += 1,
                Ok(None) => break,
                Err(e) => return Err((e, None, Some(taken))),
            }
        }
        let moves = if resident {
            0
        } else {
            body.cache_vram_chunks() + banks
        };
        let mut this = Self {
            cache: Some(if resident {
                CacheStream {
                    mappings,
                    stream: Some(body.cache_stream(true)),
                    initial: true,
                    bank: banks,
                }
            } else {
                CacheStream {
                    mappings,
                    stream: Some(body.cache_stream(false)),
                    initial: false,
                    bank: 0,
                }
            }),
            owner,
            ranges: [crate::image::FileRange {
                offset: 0,
                bytes: 0,
            }; 2],
            sources: ptr::null_mut(),
            source_count: 0,
            weights_count: 0,
            target_counts: [0; 2],
            source_appended: 0,
            copied: 0,
            map_count: 1,
            metadata: None,
            command: None,
            slots: ptr::null_mut(),
            refs: ptr::null_mut(),
            copies: ptr::null_mut(),
            flights: ptr::null_mut(),
            copy_count: 1,
            depth: taken.channel.depth(),
            queue: taken.id,
            rm_handle: taken.rm_handle,
            compute: taken.compute,
            taken: Some(taken),
            device: None,
            mapped: 0,
            id,
            failed: None,
            mmu_error: None,
            map_waiting: None,
            done: false,
            started: now,
            first_post: None,
            posted: false,
            bytes_uploaded: 0,
            disk_outstanding_at_posts: 0,
            moves: alloc::vec::Vec::new(),
            nodes: alloc::vec::Vec::new(),
            appended: 0,
            fence: None,
        };
        if this.moves.try_reserve_exact(moves).is_err()
            || this.nodes.try_reserve_exact(moves).is_err()
        {
            this.failed = Some(Error::Capacity);
            return Err((Error::Capacity, Some(this), None));
        }
        let result = this.prepare_cache(space);
        match result {
            Ok(()) => Ok(this),
            Err(e) => {
                this.failed = Some(e);
                Err((e, Some(this), None))
            }
        }
    }
    unsafe fn prepare_cache(&mut self, space: &mut Space<'_>) -> Result<()> {
        let external = self.cache.as_ref().ok_or(Error::State)?.mappings;
        let (slots, end) = layout(0, size_of::<Allocation>(), align_of::<Allocation>())?;
        let (refs, end) = layout(
            end,
            (external.len() + 1)
                .checked_mul(size_of::<&Mapping>())
                .ok_or(Error::Capacity)?,
            align_of::<&Mapping>(),
        )?;
        let (copies, end) = layout(end, size_of::<DmaCopy>(), align_of::<DmaCopy>())?;
        let (flights, end) = layout(
            end,
            self.depth
                .checked_mul(size_of::<Flight>())
                .ok_or(Error::Capacity)?,
            align_of::<Flight>(),
        )?;
        self.metadata = Some(
            RamBuffer::allocate(
                4,
                end as u64,
                align_of::<Allocation>().max(align_of::<Flight>()) as u64,
            )
            .map_err(|_| Error::Capacity)?,
        );
        let base = self.metadata.as_ref().unwrap().pointer();
        self.slots = base.add(slots).cast();
        self.refs = base.add(refs).cast();
        self.copies = base.add(copies).cast();
        self.flights = base.add(flights).cast();
        self.slots.write(Allocation::new());
        for i in 0..self.depth {
            self.flights.add(i).write(Flight::FREE);
        }
        for (i, mapping) in external.iter().enumerate() {
            self.refs.add(1 + i).write(*mapping);
        }
        self.command = Some(RamBuffer::allocate(4, 4096, 4096).map_err(|_| Error::Capacity)?);
        let id = self.command.as_ref().unwrap().object();
        let slot = &mut *self.slots;
        slot.id = Some(id);
        slot.reservation = Some(space.reserve_object(id, 4096).map_err(|e| {
            self.mmu_error = Some(e);
            Error::Capacity
        })?);
        Ok(())
    }
    /// The banks copied up so far.
    pub(crate) fn banks_copied(&self) -> usize {
        self.cache.as_ref().map_or(0, |cache| cache.bank)
    }
    /// The graph Image's VRAM-tier banks against this upload's residency
    /// mappings, as `bank_copy` reads them (by position): how many banks
    /// there are, how many have their first alias's mapping, how many of
    /// those map VRAM, and the first such mapping's VA.
    /// # Safety
    /// The residency's mappings stay retained, as for `bank_copy`.
    pub(crate) unsafe fn bank_census(&self, body: &Placed) -> Result<[u64; 4]> {
        let mappings = self.cache.as_ref().ok_or(Error::State)?.mappings;
        let directory = body.directory();
        let mut census = [0u64; 4];
        let mut at = first_tensor_part(body, mappings);
        for (_, tensors) in [(1usize, &directory.tensors), (2usize, directory.controls())] {
            for b in 0..tensors.banks() {
                let bank = tensors.bank(b).map_err(|_| Error::Invalid)?;
                let first = at;
                at += bank.aliases as usize;
                if bank.tier != 1 {
                    continue;
                }
                census[0] += 1;
                if let Some(&m) = mappings.get(first).filter(|_| bank.aliases != 0) {
                    census[1] += 1;
                    if census[3] == 0 {
                        census[3] = m.virtual_address();
                    }
                    if maps_vram(m) {
                        census[2] += 1;
                    }
                }
            }
        }
        Ok(census)
    }
    /// The command mapping, then the residency's mappings.
    unsafe fn maps(&self) -> Result<&'static [&'static Mapping]> {
        Ok(core::slice::from_raw_parts(
            self.refs,
            self.cache.as_ref().ok_or(Error::State)?.mappings.len() + 1,
        ))
    }
    pub(crate) fn cache_mappings(&self) -> Result<&'static [&'static Mapping]> {
        if !self.done || self.failed.is_some() {
            return Err(Error::State);
        }
        let count = self.cache.as_ref().ok_or(Error::State)?.mappings.len() + 1;
        Ok(unsafe { core::slice::from_raw_parts(self.refs, count) })
    }
    /// Exact initialized VRAM payload mappings only after every piece CE Step.
    /// Code/modules/KV/inputs/Instance Binding are still separate activation work.
    pub fn tensor_parts(&self) -> Result<[MappedPart<'static>; 2]> {
        if !self.done || self.failed.is_some() {
            return Err(Error::State);
        }
        unsafe {
            let parts = core::array::from_fn(|part| {
                let start = if part == 0 { 0 } else { self.target_counts[0] };
                let count = self.target_counts[part];
                MappedPart {
                    source: self.ranges[part],
                    mapping: (*self.slots.add(start)).mapped.as_ref().unwrap().mapping(),
                    more: core::slice::from_raw_parts(self.refs.add(start + 1), count - 1),
                }
            });
            Ok(parts)
        }
    }
    fn base_maps(&self) -> usize {
        self.target_counts.iter().sum::<usize>() + 1
    }
    /// Exact hardware-fence failure, separate from the Step-level error.
    /// As Resources, an unposted page-table Capacity refusal retains the
    /// exact reservation and asks the original RAM reclaim path for records.
    pub(crate) fn map_waiting(&self) -> Option<Tier> {
        self.map_waiting
    }
    fn mapping_progress(
        &mut self,
        result: core::result::Result<bool, (memory::Error, bool)>,
    ) -> Result<bool> {
        let waiting = self.map_waiting.is_some();
        let result = super::resources::mapping_progress(
            &mut self.map_waiting,
            result.map_err(|(error, finish)| (error, finish, self.mapped)),
        );
        if self.map_waiting.is_some() && !waiting {
            unsafe {
                let slot = &*self.slots.add(self.mapped);
                super::retirement::refusal(
                    c"upload_map_wait",
                    memory::Error::Capacity,
                    slot.id,
                    slot.id
                        .and_then(|id| objects::with_memory(|m| m.get(id)).ok())
                        .map_or(0, |object| object.bytes),
                );
            }
        }
        match result {
            Ok(done) => {
                self.mmu_error = None;
                Ok(done)
            }
            Err((error, _, _)) => {
                self.mmu_error = Some(error);
                Err(Error::Engine)
            }
        }
    }
    pub fn mmu_error(&self) -> Option<memory::Error> {
        self.mmu_error
    }
    /// Current map index for a retained hardware refusal diagnostic.
    pub fn map_index(&self) -> usize {
        self.mapped
    }
    /// Explicit original OS queue identity; not an RM handle or model ordinal.
    pub fn queue_id(&self) -> u32 {
        self.queue
    }
    /// The final original completed Step, after every prior piece drained,
    /// for composing the remaining activation.
    /// The fence the next stage continues after: a native upload's own id
    /// once its Moves fenced in the body's Step, a cache upload's last Step.
    pub fn completed_step(&self) -> Result<u64> {
        if !self.done {
            return Err(Error::State);
        }
        self.fence.ok_or(Error::State)
    }
    /// The channel's queue, handle, compute and depth, for a stage that
    /// joins the body's Step instead of taking the channel.
    pub(crate) fn channel_facts(
        &self,
    ) -> (
        u32,
        u32,
        Option<crate::gpu::bootstrap::topology::Compute>,
        usize,
    ) {
        (self.queue, self.rm_handle, self.compute, self.depth)
    }
    /// Return the same inherited Channel only after all actual accepted work.
    pub fn take_channel(&mut self) -> Result<Taken<'c>> {
        if !self.done || self.failed.is_some() {
            return Err(Error::State);
        }
        if self.cache.is_some() && self.device.is_none() {
            return self.taken.take().ok_or(Error::State);
        }
        let device = self.device.take().ok_or(Error::State)?;
        let rm_handle = self.rm_handle;
        let compute = self.compute;
        match device.into_channel() {
            Ok(channel) => Ok(Taken {
                id: self.queue,
                rm_handle,
                compute,
                channel,
            }),
            Err(d) => {
                self.device = Some(d);
                Err(Error::State)
            }
        }
    }
    /// Retire original allocation/mapping owners after the model detached.
    /// # Safety
    /// All old compiler/CPU views and accepted work have drained; retain this
    /// original frame and every refused owner through uncertainty or reset.
    pub(crate) unsafe fn retire(
        &mut self,
        space: &mut Space<'_>,
        next: &mut u64,
        last: &mut Option<super::retirement::Retirement>,
    ) -> Result<bool> {
        if self.device.is_some() || self.taken.is_some() {
            return Err(Error::State);
        }
        self.done = false;
        if !super::retirement::allocations(self.slots, &mut self.mapped, space, next, last)? {
            return Ok(false);
        }
        super::retirement::buffer(&mut self.command)?;
        super::retirement::buffer(&mut self.metadata)?;
        Ok(true)
    }
    /// Whether this native upload still maps a copy source (a piece of the
    /// body's staging), which only its copy engine read; once it is done
    /// every copy fenced.
    #[cfg_attr(not(feature = "kernel"), allow(dead_code))]
    pub(crate) fn sources_mapped(&self) -> bool {
        self.cache.is_none() && self.done && self.mapped > self.base_maps()
    }
    /// Retire its last copy-source mapping, one MMU Step at a time while
    /// its Instance keeps running (no Step of the model reads those VAs),
    /// so the body may free the staging (`Body::drop_copy`); the targets
    /// and the command stay mapped. Ok(true) once none is left.
    /// # Safety
    /// The serialized owner, with the upload's copies fenced (`done`).
    #[cfg_attr(not(feature = "kernel"), allow(dead_code))]
    pub(crate) unsafe fn release_source(
        &mut self,
        space: &mut Space<'_>,
        next: &mut u64,
        last: &mut Option<super::retirement::Retirement>,
    ) -> Result<bool> {
        if !self.sources_mapped() {
            return Ok(true);
        }
        if (*self.slots.add(self.mapped - 1)).retire(space, next, last)? {
            self.mapped -= 1;
        }
        Ok(!self.sources_mapped())
    }
}

#[cfg(test)]
impl Upload<'static> {
    /// Fenced placement owners over the host test's simulated MMU.
    pub(crate) unsafe fn parked_fixture(
        body: &Placed,
        mappings: alloc::vec::Vec<crate::gpu::device::space::Mapped>,
        command: RamBuffer,
        queue: u32,
        depth: usize,
    ) -> Self {
        let mapped = mappings.len();
        let slots = alloc::boxed::Box::leak(
            mappings
                .into_iter()
                .map(|mapping| {
                    let mut slot = Allocation::new();
                    slot.id = Some(mapping.mapping().object());
                    slot.mapped = Some(mapping);
                    slot
                })
                .collect::<alloc::vec::Vec<_>>()
                .into_boxed_slice(),
        );
        let refs = alloc::boxed::Box::leak(
            slots
                .iter()
                .map(|slot| &*(slot.mapped.as_ref().unwrap().mapping() as *const Mapping))
                .collect::<alloc::vec::Vec<_>>()
                .into_boxed_slice(),
        );
        let copies = alloc::boxed::Box::leak(
            alloc::vec![DmaCopy {
                source: 0,
                destination: 0,
                release: 0,
                bytes: 0,
                value: 0,
            }]
            .into_boxed_slice(),
        );
        let flights = alloc::boxed::Box::leak(
            (0..depth)
                .map(|_| Flight::FREE)
                .collect::<alloc::vec::Vec<_>>()
                .into_boxed_slice(),
        );
        Self {
            cache: None,
            owner: body.upload_identity().unwrap(),
            ranges: [
                body.source(NativePart::Weights),
                body.source(NativePart::Rotary),
            ],
            sources: ptr::null_mut(),
            source_count: mapped - 3,
            weights_count: usize::from(mapped > 3),
            target_counts: [1, 1],
            source_appended: mapped - 3,
            copied: 0,
            map_count: mapped,
            metadata: None,
            command: Some(command),
            slots: slots.as_mut_ptr(),
            refs: refs.as_mut_ptr(),
            copies: copies.as_mut_ptr(),
            flights: flights.as_mut_ptr(),
            copy_count: 1,
            depth,
            taken: None,
            device: None,
            mapped,
            id: 1,
            queue,
            rm_handle: 77,
            compute: None,
            failed: None,
            mmu_error: None,
            map_waiting: None,
            done: true,
            started: 0,
            first_post: None,
            posted: false,
            bytes_uploaded: 0,
            disk_outstanding_at_posts: 0,
            moves: alloc::vec::Vec::new(),
            nodes: alloc::vec::Vec::new(),
            appended: 0,
            fence: Some(1),
        }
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
        body: &mut Placed,
        taken: Taken<'static>,
    ) -> core::result::Result<(), (Error, Option<Taken<'static>>)> {
        if !self.done
            || self.failed.is_some()
            || self.cache.is_some()
            || self.device.is_some()
            || self.taken.is_some()
            || body.gpu_attached()
            || body.upload_identity().ok() != Some(self.owner)
        {
            return Err((Error::State, Some(taken)));
        }
        let id = match body.next_step_id() {
            Ok(id) if id != 0 => id,
            Ok(_) => return Err((Error::Capacity, Some(taken))),
            Err(error) => return Err((error, Some(taken))),
        };
        self.id = id;
        for i in 0..self.depth {
            self.flights.add(i).write(Flight::FREE);
        }
        self.taken = Some(taken);
        let live = match self.live() {
            Ok(live) => live,
            Err(error) => return Err((error, self.taken.take())),
        };
        let mover = match self.mover(live, self.base_maps() - 1) {
            Ok(mover) => mover,
            Err(error) => return Err((error, self.taken.take())),
        };
        if let Err(mover) = body.attach_gpu(mover) {
            self.device = mover.into_device().ok();
            return Err((Error::State, None));
        }
        if let Err(error) = body.set_gpu_live(live) {
            return Err((error, None));
        }
        self.fence = Some(id);
        Ok(())
    }
    pub fn poll_cache(
        &mut self,
        body: &mut Placed,
        space: &mut Space<'_>,
        now: u64,
    ) -> Result<bool> {
        if body.upload_identity()? != self.owner || self.cache.is_none() {
            return Err(Error::Stale);
        }
        if let Some(error) = self.failed {
            return Err(error);
        }
        if self.done {
            return Ok(true);
        }
        let result = if now.saturating_sub(self.started) > 120_000_000_000 {
            Err(Error::Quarantined)
        } else {
            unsafe { self.advance_cache(body, space, now) }
        };
        if let Err(error) = result {
            self.failed = Some(error);
        }
        result
    }
    /// A graph Image's cache and banks into VRAM as nodes of the body's
    /// Step (design: "Activating a model is itself a Step of disk and DMA
    /// Ops"): each chunk's reads on the weight lanes, its copy from the one
    /// staging chunk on the channel's copy engine, then each bank's copy.
    unsafe fn advance_cache(
        &mut self,
        body: &mut Placed,
        space: &mut Space<'_>,
        now: u64,
    ) -> Result<bool> {
        if self.mapped == 0 {
            let slot = &mut *self.slots;
            if let Some(pending) = slot.pending.take() {
                match pending.finish(space) {
                    Ok(mapped) => {
                        slot.mapped = Some(mapped);
                        self.refs
                            .write(slot.mapped.as_ref().ok_or(Error::State)?.mapping());
                        self.mapped = 1;
                    }
                    Err((memory::Error::Busy, pending)) => slot.pending = Some(pending),
                    Err((error, pending)) => {
                        slot.pending = Some(pending);
                        self.mmu_error = Some(error);
                        return Err(Error::Engine);
                    }
                }
            } else {
                let reservation = slot.reservation.take().ok_or(Error::State)?;
                match space.map(slot.id.ok_or(Error::State)?, reservation) {
                    Ok(pending) => slot.pending = Some(pending),
                    Err((error, reservation)) => {
                        slot.reservation = Some(reservation);
                        self.mmu_error = Some(error);
                        return Err(Error::Engine);
                    }
                }
            }
            return Ok(false);
        }
        let live = self.maps()?;
        if !body.gpu_attached() {
            let mover = self.mover(live, 0)?;
            if let Err(mover) = body.attach_gpu(mover) {
                self.device = mover.into_device().ok();
                return Err(Error::State);
            }
            self.first_post.get_or_insert(now);
        }
        body.set_gpu_live(live)?;
        body.step_pass()?;
        // The tier owns fill/upload progress and staging reuse. This adapter
        // only lends the same Body reader, Move storage and activation Step.
        let mut stream = self
            .cache
            .as_mut()
            .ok_or(Error::State)?
            .stream
            .take()
            .ok_or(Error::State)?;
        let progress = stream.advance(&mut ResidentTransfer { upload: self, body });
        self.cache.as_mut().ok_or(Error::State)?.stream = Some(stream);
        if !progress? {
            return Ok(false);
        }
        // Every chunk is in. The model writes what its first round reads
        // into the banks' RAM copies, then each bank placed in VRAM goes up
        // from its staging, all Moves of the same Step.
        let cache = self.cache.as_mut().ok_or(Error::State)?;
        if !cache.initial {
            body.cache_complete();
            body.model().initial_content(cache.mappings)?;
            cache.initial = true;
        }
        loop {
            let (bank, mappings) = match self.cache.as_ref() {
                Some(cache) => (cache.bank, cache.mappings),
                None => return Err(Error::State),
            };
            let Some(copy) = bank_copy(body, mappings, bank)? else {
                break;
            };
            let movement = self.va_move(copy)?;
            self.append_move(body, movement)?;
            self.cache.as_mut().ok_or(Error::State)?.bank += 1;
        }
        body.step_pass()?;
        while self.copied < self.appended && body.gpu_node_done(self.nodes[self.copied]) {
            self.bytes_uploaded = self
                .bytes_uploaded
                .checked_add(self.moves[self.copied].object().bytes)
                .ok_or(Error::Capacity)?;
            self.copied += 1;
        }
        if self.copied < self.appended {
            return Ok(false);
        }
        // The copy engine stays in the body's Step: Code appends its module
        // upload there.
        self.fence = Some(self.id);
        self.done = true;
        Ok(true)
    }
    /// One Move of this upload, a node of the body's Step on the copy engine.
    unsafe fn append_move(&mut self, body: &mut Placed, movement: memory::Move) -> Result<u16> {
        if self.moves.len() == self.moves.capacity() {
            return Err(Error::Capacity);
        }
        self.moves.push(movement);
        let plan: &'static memory::Move = &*self.moves.as_ptr().add(self.moves.len() - 1);
        let node = body.append_gpu(plan)?;
        self.nodes.push(node);
        self.appended += 1;
        Ok(node)
    }
    /// A copy between two VAs this upload maps, as a Memory Move between
    /// the objects those mappings name.
    unsafe fn va_move(
        &self,
        (source, destination, bytes): (u64, u64, u64),
    ) -> Result<memory::Move> {
        let live = self.maps()?;
        let at = |va: u64| {
            live.iter()
                .find(|m| {
                    va >= m.virtual_address()
                        && (va - m.virtual_address())
                            .checked_add(bytes)
                            .is_some_and(|end| end <= m.bytes())
                })
                .map(|m| (m.object(), m.object_offset() + (va - m.virtual_address())))
                .ok_or(Error::State)
        };
        let ((from, from_offset), (to, to_offset)) = (at(source)?, at(destination)?);
        objects::with_memory(|m| {
            let source = m.pin(from)?;
            let target = m.pin(to)?;
            let movement = m.copy_range(&source, &target, from_offset, to_offset, bytes);
            let _ = m.unpin(target);
            let _ = m.unpin(source);
            movement
        })
        .map_err(|_| Error::Invalid)
    }
    pub fn poll(&mut self, body: &mut Placed, space: &mut Space<'_>, now: u64) -> Result<bool> {
        if body.upload_identity()? != self.owner {
            return Err(Error::Stale);
        }
        if let Some(e) = self.failed {
            return Err(e);
        }
        if self.done {
            return Ok(true);
        }
        if now.saturating_sub(self.started) > 120_000_000_000 {
            self.failed = Some(Error::Quarantined);
            return Err(Error::Quarantined);
        }
        let result = unsafe { self.advance(body, space, now) };
        if let Err(e) = result {
            self.failed = Some(e);
        }
        result
    }
    /// Each mapped source piece supplies original Memory Moves from its RAM backing into its
    /// VRAM target, a node of the body's Step: the Image's loads and these
    /// copies are one Step of disk and DMA Ops, the copies on the channel's
    /// copy engine (`gpu::device::mover`). A staging piece crossing a target
    /// extent becomes one Move per intersection. Targets and command map first;
    /// each source maps once its own load fenced.
    unsafe fn advance(
        &mut self,
        body: &mut Placed,
        space: &mut Space<'_>,
        now: u64,
    ) -> Result<bool> {
        if self.mapped < self.base_maps() + self.source_count {
            self.map_next(body, space)?;
        }
        if self.mapped < self.base_maps() {
            return Ok(false);
        }
        let live = self.live()?;
        if !body.gpu_attached() {
            let mover = self.mover(live, self.base_maps() - 1)?;
            if let Err(mover) = body.attach_gpu(mover) {
                self.device = mover.into_device().ok();
                return Err(Error::State);
            }
        }
        body.set_gpu_live(live)?;
        while self.source_appended + self.base_maps() < self.mapped {
            for movement in self.piece_moves(self.source_appended)? {
                self.append_move(body, movement)?;
            }
            self.source_appended += 1;
        }
        body.step_pass()?;
        if !self.posted && body.gpu_in_flight() {
            self.posted = true;
            self.first_post.get_or_insert(now);
            self.disk_outstanding_at_posts += usize::from(body.disk_in_flight());
        }
        while self.copied < self.appended && body.gpu_node_done(self.nodes[self.copied]) {
            self.bytes_uploaded = self
                .bytes_uploaded
                .checked_add(self.moves[self.copied].object().bytes)
                .ok_or(Error::Capacity)?;
            self.copied += 1;
        }
        if self.source_appended < self.source_count || self.copied < self.appended {
            return Ok(false);
        }
        // The channel's copy engine stays in the body's Step: Code appends
        // its module upload there and takes the device back after it.
        self.fence = Some(self.id);
        self.done = true;
        crate::log::write_str(c"ROLE_NATIVE_UPLOAD dma_complete instance=".as_ptr().cast());
        crate::log::role_hex(body.instance());
        crate::log::write_str(c" bytes=".as_ptr().cast());
        crate::log::role_hex(self.bytes_uploaded);
        crate::log::write_str(c" first_post_ns=".as_ptr().cast());
        crate::log::role_hex(self.first_post.unwrap_or(now));
        crate::log::write_str(c" last_fenced_ns=".as_ptr().cast());
        crate::log::role_hex(now);
        crate::log::write_str(c" elapsed_ns=".as_ptr().cast());
        crate::log::role_hex(now.saturating_sub(self.first_post.unwrap_or(now)));
        crate::log::write_str(c" disk_outstanding_at_posts=".as_ptr().cast());
        crate::log::role_hex(self.disk_outstanding_at_posts as u64);
        crate::log::write_str(c"; one_step_with_the_loads\n".as_ptr().cast());
        Ok(true)
    }
    /// One mapping action a pass: the targets and command first, then each
    /// source once its own load fenced.
    unsafe fn map_next(&mut self, body: &Placed, space: &mut Space<'_>) -> Result<bool> {
        if self.mapped >= self.base_maps() {
            let index = self.mapped - self.base_maps();
            let slot = &mut *self.slots.add(self.mapped);
            if slot.id.is_none() {
                let (kind, piece) = if index < self.weights_count {
                    (NativePart::Weights, index)
                } else {
                    (NativePart::Rotary, index - self.weights_count)
                };
                let Some(part) = body.fenced_part(kind, piece)? else {
                    return Ok(false);
                };
                slot.id = Some(part.object());
                self.sources.add(index).write(part);
            }
            // A refused reservation leaves the same source owner in place.
            // Retry that reservation rather than treating id=Some as mapped.
            if slot.reservation.is_none() && slot.pending.is_none() && slot.mapped.is_none() {
                match space.reserve_object(slot.id.ok_or(Error::State)?, 2 << 20) {
                    Ok(reservation) => slot.reservation = Some(reservation),
                    Err(error) => return self.mapping_progress(Err((error, false))),
                }
            }
        }
        let slot = &mut *self.slots.add(self.mapped);
        let result = slot.map_step(space);
        if self.mapping_progress(result)? {
            self.mapped += 1;
        }
        Ok(true)
    }
    /// Every mapping so far, in slot order: targets, command, sources.
    unsafe fn live(&self) -> Result<&'static [&'static Mapping]> {
        for i in 0..self.mapped {
            let mapping: &'static Mapping = (*self.slots.add(i))
                .mapped
                .as_ref()
                .ok_or(Error::State)?
                .mapping();
            self.refs.add(i).write(mapping);
        }
        Ok(core::slice::from_raw_parts(self.refs, self.mapped))
    }
    /// The channel's copy engine over this upload's command buffer (mapped
    /// at `live[push_at]`), copies and flights.
    unsafe fn mover(
        &mut self,
        live: &'static [&'static Mapping],
        push_at: usize,
    ) -> Result<crate::gpu::device::mover::Mover<'static, 'static>> {
        let command = self.command.as_ref().ok_or(Error::State)?;
        let signal_offset = command.physical().bytes - 4;
        let signal = &*command
            .pointer()
            .add(signal_offset as usize)
            .cast::<UnsafeCell<u32>>();
        let commands = core::slice::from_raw_parts_mut(
            command.pointer().cast::<u32>(),
            signal_offset as usize / 4,
        );
        let copies = core::slice::from_raw_parts_mut(self.copies, self.copy_count);
        let push = live.get(push_at).ok_or(Error::State)?.virtual_address();
        let key = Key {
            program: self.id,
            segment: 0,
            bindings: self.id,
        };
        let Taken {
            id,
            rm_handle,
            compute,
            channel,
        } = self.taken.take().ok_or(Error::State)?;
        let device = match GpuDevice::new(
            channel,
            &[],
            core::slice::from_raw_parts_mut(self.flights, self.depth),
        ) {
            Ok(device) => device,
            Err((e, channel)) => {
                self.taken = Some(Taken {
                    id,
                    rm_handle,
                    compute,
                    channel,
                });
                return Err(e);
            }
        };
        match crate::gpu::device::mover::Mover::new(
            device,
            live,
            commands,
            push,
            signal,
            push + signal_offset,
            copies,
            key,
            u32::MAX as u64,
        ) {
            Ok(mover) => Ok(mover),
            Err((e, device)) => {
                self.device = Some(device);
                Err(e)
            }
        }
    }
    /// Piece `index` as a Memory Move: from its RAM backing at the piece's
    /// own offset into its VRAM target at the staged destination.
    unsafe fn piece_moves(&self, index: usize) -> Result<alloc::vec::Vec<memory::Move>> {
        let part = &*self.sources.add(index);
        let target = usize::from(index >= self.weights_count);
        let base =
            crate::image::loading::StagingRanges::destination(self.ranges[target], part.source)?;
        let source = (*self.slots.add(self.base_maps() + index))
            .id
            .ok_or(Error::State)?;
        let start = if target == 0 {
            0
        } else {
            self.target_counts[0]
        };
        let count = self.target_counts[target];
        let mut ids = [source; memory::state::kv::KV_EXTENTS];
        for (i, id) in ids.iter_mut().enumerate().take(count) {
            *id = (*self.slots.add(start + i)).id.ok_or(Error::State)?;
        }
        objects::with_memory(|memory| {
            target_moves(
                memory,
                source,
                part.offset(),
                &ids[..count],
                base,
                part.source.bytes,
            )
        })
        .map_err(|_| Error::Invalid)
    }
}

#[cfg(test)]
mod pressure_tests {
    extern crate std;
    use super::*;
    use std::{fs::File, io::Read};
    mod paths {
        extern crate std;
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/support/paths.rs"
        ));
    }

    #[test]
    fn upload_map_record_refusal_reclaims_then_maps_the_same_target_and_va() {
        let _host = objects::HostPool::new(0);
        use crate::gpu::page_tables::{PageTables, Quiescent};
        use crate::gpu::simulated::Mmu;
        use crate::memory::{Location, Range};
        let mut memory = memory::ObjectMemory::<8, 32>::new(614);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 0x100000,
                    bytes: 32 << 20,
                },
            )
            .unwrap();
        memory
            .add_range(
                Tier::Vram,
                Range {
                    address: 2 << 20,
                    bytes: 1 << 30,
                },
            )
            .unwrap();
        let target = memory
            .allocate(Kind::Tensor, Tier::Vram, 16 << 20, 2 << 20)
            .unwrap();
        let peers: std::vec::Vec<_> = (0..6)
            .map(|_| {
                memory
                    .allocate(Kind::Tensor, Tier::Ram, 4096, 4096)
                    .unwrap()
            })
            .collect();
        let original = memory.get(target).unwrap();
        let root = Location {
            tier: Tier::Ram,
            address: 0x80000,
        };
        let va = 0x40000000;
        let mut tables = PageTables::<16>::new(
            root,
            Range {
                address: va,
                bytes: 1 << 30,
            },
        )
        .unwrap();
        let mut hw = Mmu::default();
        let quiet = unsafe { Quiescent::after_work_fence() };
        let before = (
            memory.stats(Tier::Ram),
            memory.stats(Tier::Vram),
            memory.occupancy(),
        );
        let refusal = tables
            .map(&mut memory, &mut hw, target, va, &quiet)
            .err()
            .unwrap();
        assert_eq!(refusal, memory::Error::Capacity);
        assert!(!tables.uncertain());
        assert!(
            hw.words.is_empty(),
            "no parent pointer or PTE was published"
        );
        assert_eq!(
            (
                memory.stats(Tier::Ram),
                memory.stats(Tier::Vram),
                memory.occupancy()
            ),
            before,
            "the prepared directory grants were all returned"
        );
        assert_eq!(memory.get(target).unwrap(), original);
        let mut allocation = Allocation::new();
        allocation.id = Some(target);
        // Only the Upload admission/mapping control is exercised; no channel,
        // executable module or simulated model completion is granted here.
        let mut upload = Upload {
            cache: None,
            owner: (target, target, 1),
            ranges: [crate::image::FileRange {
                offset: 0,
                bytes: 4096,
            }; 2],
            sources: ptr::null_mut(),
            source_count: 0,
            weights_count: 0,
            target_counts: [1, 0],
            source_appended: 0,
            copied: 0,
            map_count: 1,
            metadata: None,
            command: None,
            slots: &mut allocation,
            refs: ptr::null_mut(),
            copies: ptr::null_mut(),
            flights: ptr::null_mut(),
            copy_count: 0,
            depth: 0,
            taken: None,
            device: None,
            mapped: 0,
            id: 101,
            queue: 3,
            rm_handle: 4,
            compute: None,
            failed: None,
            mmu_error: None,
            map_waiting: None,
            done: false,
            started: 0,
            first_post: None,
            posted: false,
            bytes_uploaded: 0,
            disk_outstanding_at_posts: 0,
            moves: alloc::vec::Vec::new(),
            nodes: alloc::vec::Vec::new(),
            appended: 0,
            fence: None,
        };
        let result = upload.mapping_progress(Err((refusal, false)));
        assert_eq!(
            result,
            Ok(false),
            "an unposted Upload map refusal waits instead of failing its Instance"
        );
        assert_eq!(upload.map_waiting(), Some(Tier::Ram));
        assert_eq!(upload.map_index(), 0);
        assert!(upload.failed.is_none());
        assert_eq!(allocation.id, Some(target));
        // The original reclaim path can release optional neighbours; keep one
        // peer to prove the target retry does not rebuild every live owner.
        let kept = peers[0];
        for peer in peers.into_iter().skip(1) {
            memory.free(peer).unwrap();
        }
        let pending = tables
            .map(&mut memory, &mut hw, target, va, &quiet)
            .ok()
            .unwrap();
        assert_eq!(upload.mapping_progress(Ok(false)), Ok(false));
        assert_eq!(upload.map_waiting(), None);
        assert_eq!(memory.free(target), Err(memory::Error::Busy));
        let mapping = pending.finish(&mut tables, &mut hw).ok().unwrap();
        assert_eq!(upload.mapping_progress(Ok(true)), Ok(true));
        assert_eq!(mapping.object(), target);
        assert_eq!(mapping.virtual_address(), va);
        assert_eq!(memory.get(target).unwrap(), original);
        assert!(memory.get(kept).is_ok());
        assert_eq!(hw.translate(root, va).unwrap(), original.location);
        // Host MMU simulation only: this is not an executable model's Ready
        // binding, physical GPU DMA, or a completed client response.
        for error in [
            memory::Error::Invalid,
            memory::Error::Busy,
            memory::Error::Uncertain,
            memory::Error::NoSpace,
        ] {
            assert_eq!(
                upload.mapping_progress(Err((error, false))),
                Err(Error::Engine)
            );
            assert_eq!(upload.mmu_error(), Some(error));
        }
        assert_eq!(
            upload.mapping_progress(Err((memory::Error::Capacity, true))),
            Err(Error::Engine),
            "a refused accepted-map finish remains an error"
        );
    }
    #[test]
    fn native_weights_use_two_extents_in_the_recorded_fragmented_vram_and_one_va() {
        use crate::gpu::{
            page_tables::{PageTables, Quiescent},
            simulated::Mmu,
        };
        use crate::memory::state::transfer::MappedRange;
        use crate::memory::{AddressReservations, Location, Range};
        use std::{
            collections::BTreeMap,
            io::{Seek, SeekFrom},
        };
        let mut file = File::open(paths::present(paths::native_image("8b"))).unwrap();
        let mut page = [0; 4096];
        file.read_exact(&mut page).unwrap();
        let header =
            crate::image::NativeHeader::parse(&page, file.metadata().unwrap().len()).unwrap();
        let mut bytes = std::vec![0; header.directory().bytes as usize];
        file.seek(SeekFrom::Start(header.directory().offset))
            .unwrap();
        file.read_exact(&mut bytes).unwrap();
        let directory = header.bind(&bytes).unwrap();
        let targets =
            Upload::aligned_device_bytes(header.weights().bytes, header.rotary().bytes).unwrap();
        assert_eq!(targets[0], 0x3d0800000);
        let total = 0x7dc000000u64;
        let free = 0x6f26c5000u64;
        let largest = 0x38ce00000u64;
        let mut memory = memory::ObjectMemory::<128, 256>::new(181);
        memory
            .add_range(
                Tier::Vram,
                Range {
                    address: LARGE,
                    bytes: total,
                },
            )
            .unwrap();
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 1 << 30,
                    bytes: 4 << 30,
                },
            )
            .unwrap();
        let first = memory
            .allocate(Kind::Tensor, Tier::Vram, largest, LARGE)
            .unwrap();
        let neighbor = memory
            .allocate(Kind::Tensor, Tier::Vram, total - free, 4096)
            .unwrap();
        memory.free(first).unwrap();
        let stats = memory.stats(Tier::Vram);
        assert_eq!((stats.free_bytes, stats.largest_free), (free, largest));
        assert!(
            Upload::needs_room_bytes(targets, stats).unwrap(),
            "the former one-extent preflight waits"
        );
        assert!(
            !Upload::target_demand(&memory, targets, [Tier::Vram; 2]).unwrap(),
            "the same split as allocation fits"
        );
        assert_eq!(
            memory.stats(Tier::Vram),
            stats,
            "the query grants no target or VA"
        );
        let metadata = memory
            .allocate(Kind::Program, Tier::Ram, 4096, 4096)
            .unwrap();
        let command = memory
            .allocate(Kind::Program, Tier::Ram, 4096, 4096)
            .unwrap();
        let (weights, count) = target_objects(&mut memory, Tier::Vram, targets[0]).unwrap();
        assert_eq!(count, 2);
        let ids = [weights[0].unwrap(), weights[1].unwrap()];
        assert_eq!(memory.get(ids[0]).unwrap().bytes, largest);
        assert!(ids
            .iter()
            .all(|&id| memory.get(id).unwrap().kind == Kind::Tensor));
        let (rotary, count) = target_objects(&mut memory, Tier::Vram, targets[1]).unwrap();
        assert_eq!(count, 1);
        let rotary = rotary[0].unwrap();
        let managed = Range {
            address: 1 << 30,
            bytes: 64 << 30,
        };
        let root = Location {
            tier: Tier::Ram,
            address: 0x1000,
        };
        let mut tables = PageTables::<128>::new_in(root, managed, Tier::Ram).unwrap();
        let mut addresses = AddressReservations::<128>::new(managed).unwrap();
        let mut hw = Mmu::default();
        let objects = ids.map(|id| memory.get(id).unwrap());
        let mut leases = [None; 2];
        crate::gpu::device::space::reserve_run(
            &mut addresses,
            &mut tables,
            &mut memory,
            &mut hw,
            &objects,
            LARGE,
            &mut leases,
        )
        .unwrap();
        let quiet = unsafe { Quiescent::after_work_fence() };
        let mut maps = std::vec::Vec::new();
        for (id, lease) in ids.into_iter().zip(leases) {
            let lease = lease.unwrap();
            let mapping = tables
                .map(&mut memory, &mut hw, id, lease.range.address, &quiet)
                .unwrap()
                .finish(&mut tables, &mut hw)
                .ok()
                .unwrap();
            assert_eq!(
                memory.free(id),
                Err(memory::Error::Busy),
                "original mapping pin holds its extent"
            );
            maps.push(mapping);
        }
        let rotary_va = addresses.reserve(targets[1], LARGE).unwrap();
        maps.push(
            tables
                .map(
                    &mut memory,
                    &mut hw,
                    rotary,
                    rotary_va.range.address,
                    &quiet,
                )
                .unwrap()
                .finish(&mut tables, &mut hw)
                .ok()
                .unwrap(),
        );
        let more = [&maps[1]];
        assert_eq!(
            maps[1].virtual_address(),
            maps[0].virtual_address() + maps[0].bytes()
        );
        let parts = [
            MappedPart {
                source: header.weights(),
                mapping: &maps[0],
                more: &more,
            },
            MappedPart {
                source: header.rotary(),
                mapping: &maps[2],
                more: &[],
            },
        ];
        let binding = crate::image::NativeBinding::new(directory, &parts).unwrap();
        assert_eq!(binding.mappings().count(), 3);
        for i in 0..directory.metadata().tensor_count {
            let tensor = directory.tensor(i).unwrap();
            let range = binding.mapped_named(tensor.name).unwrap();
            assert_eq!(range.bytes(), tensor.bytes);
        }
        // An original fenced source piece crosses the target seam. CPU CE
        // completion/data is emulated here; the actual target Copy plans and
        // MMU/PTE walk are the production mechanisms, not a flat fake Mapping.
        let source = memory
            .allocate(Kind::Tensor, Tier::Ram, 8192, 4096)
            .unwrap();
        let source_address = memory.get(source).unwrap().location.address;
        let moves = target_moves(&mut memory, source, 0, &ids, largest - 4096, 8192).unwrap();
        assert_eq!(moves.len(), 2);
        assert_eq!(moves.iter().map(|m| m.object().bytes).sum::<u64>(), 8192);
        let input: std::vec::Vec<u8> = (0..8192).map(|i| (i % 251) as u8).collect();
        let mut device_bytes = BTreeMap::new();
        for movement in &moves {
            let from = (movement.object().location.address - source_address) as usize;
            for i in 0..movement.object().bytes as usize {
                device_bytes.insert(movement.destination().address + i as u64, input[from + i]);
            }
        }
        let range = MappedRange::over(&maps[0], &more, largest - 4096, 8192).unwrap();
        for (i, byte) in input.iter().enumerate() {
            let physical = hw.translate(root, range.address() + i as u64).unwrap();
            assert_eq!(physical.tier, Tier::Vram);
            assert_eq!(device_bytes[&physical.address], *byte);
        }
        assert_eq!(memory.get(neighbor).unwrap().bytes, total - free);
        memory.free(source).unwrap();
        drop(binding);
        for mapping in maps.into_iter().rev() {
            tables
                .unmap(&mut memory, &mut hw, mapping, &quiet)
                .ok()
                .unwrap()
                .finish(&mut memory, &mut tables, &mut hw)
                .ok()
                .unwrap();
        }
        for id in ids.into_iter().chain([rotary, metadata, command, neighbor]) {
            memory.free(id).unwrap();
        }
    }

    #[test]
    fn split_targets_count_shared_records_and_return_unposted_pieces_on_refusal() {
        use crate::memory::Range;
        let mut memory = memory::ObjectMemory::<8, 32>::new(182);
        for tier in [Tier::Ram, Tier::Vram] {
            memory
                .add_range(
                    tier,
                    Range {
                        address: LARGE,
                        bytes: 16 << 20,
                    },
                )
                .unwrap();
        }
        let first = memory
            .allocate(Kind::Tensor, Tier::Vram, 8 << 20, LARGE)
            .unwrap();
        let middle = memory
            .allocate(Kind::Tensor, Tier::Vram, LARGE, LARGE)
            .unwrap();
        memory.free(first).unwrap();
        let retained: std::vec::Vec<_> = (0..3)
            .map(|_| {
                memory
                    .allocate(Kind::Program, Tier::Ram, 4096, 4096)
                    .unwrap()
            })
            .collect();
        assert_eq!(memory.occupancy().1, 4);
        assert!(
            Upload::target_demand(&memory, [10 << 20, LARGE], [Tier::Vram, Tier::Ram]).unwrap(),
            "two metadata records, two weights pieces and rotary share one table"
        );
        memory.free(retained[0]).unwrap();
        assert!(
            !Upload::target_demand(&memory, [10 << 20, LARGE], [Tier::Vram, Tier::Ram]).unwrap()
        );
        // The original split must roll back every fresh piece when aggregate
        // room is still insufficient. A neighbor and its record stay intact.
        let before = (memory.stats(Tier::Vram), memory.occupancy());
        assert!(target_objects(&mut memory, Tier::Vram, 16 << 20).is_err());
        assert_eq!((memory.stats(Tier::Vram), memory.occupancy()), before);
        memory.free(middle).unwrap();
        for id in &retained[1..] {
            memory.free(*id).unwrap();
        }
    }

    #[test]
    fn aligned_upload_demand_owns_no_target_and_clears_after_real_reclaim() {
        let mut memory = memory::ObjectMemory::<16, 16>::new(94);
        memory
            .add_range(
                Tier::Vram,
                memory::Range {
                    address: 2 << 20,
                    bytes: 10 << 20,
                },
            )
            .unwrap();
        let live = memory
            .allocate(Kind::Tensor, Tier::Vram, 1 << 20, 1 << 20)
            .unwrap();
        let bytes = [8 << 20, 1 << 20];
        let before = memory.stats(Tier::Vram);
        assert!(
            !Upload::needs_room_bytes(bytes, before).unwrap(),
            "raw largest and total miss alignment padding"
        );
        assert!(Upload::target_demand(&memory, bytes, [Tier::Vram; 2]).unwrap());
        assert_eq!(
            memory.stats(Tier::Vram),
            before,
            "demand owns no targets, channel or VA"
        );
        memory.free(live).unwrap();
        assert!(!Upload::target_demand(&memory, bytes, [Tier::Vram; 2]).unwrap());
        let targets = bytes.map(|n| {
            memory
                .allocate(Kind::Tensor, Tier::Vram, n, 2 << 20)
                .unwrap()
        });
        for id in targets {
            memory.free(id).unwrap();
        }
        assert_eq!(memory.stats(Tier::Vram).free_bytes, 10 << 20);
    }

    #[test]
    fn weights_beyond_the_share_stay_in_ram() {
        let mib = 1u64 << 20;
        let parts = [64 * mib, 2 * mib];
        // No share, or a share that holds both: both in VRAM, as before.
        assert_eq!(Upload::part_tiers(parts, 0), [Tier::Vram, Tier::Vram]);
        assert_eq!(
            Upload::part_tiers(parts, 66 * mib),
            [Tier::Vram, Tier::Vram]
        );
        // The weights do not fit the share; the rotary table still does.
        assert_eq!(Upload::part_tiers(parts, 32 * mib), [Tier::Ram, Tier::Vram]);
        // The weights fit and leave too little for the rotary table.
        assert_eq!(Upload::part_tiers(parts, 65 * mib), [Tier::Vram, Tier::Ram]);
        // A part in RAM asks VRAM for no room, and RAM for its bytes.
        let mut memory = memory::ObjectMemory::<16, 16>::new(95);
        for (tier, bytes) in [(Tier::Vram, 32 * mib), (Tier::Ram, 128 * mib)] {
            memory
                .add_range(
                    tier,
                    memory::Range {
                        address: 2 << 20,
                        bytes,
                    },
                )
                .unwrap();
        }
        assert!(Upload::target_demand(&memory, parts, [Tier::Vram; 2]).unwrap());
        assert!(!Upload::target_demand(&memory, parts, [Tier::Ram, Tier::Vram]).unwrap());
        let held = memory
            .allocate(Kind::Tensor, Tier::Ram, 96 * mib, 2 << 20)
            .unwrap();
        assert!(
            Upload::target_demand(&memory, parts, [Tier::Ram, Tier::Vram]).unwrap(),
            "the weights' RAM is short too"
        );
        memory.free(held).unwrap();
    }

    #[test]
    fn upload_preflight_counts_ram_metadata_and_commands_before_taking_a_channel() {
        let mut memory = memory::ObjectMemory::<8, 16>::new(100);
        for tier in [Tier::Ram, Tier::Vram] {
            memory
                .add_range(
                    tier,
                    memory::Range {
                        address: 2 << 20,
                        bytes: 64 << 20,
                    },
                )
                .unwrap();
        }
        let mut retained = alloc::vec::Vec::new();
        for _ in 0..5 {
            retained.push(
                memory
                    .allocate(Kind::Tensor, Tier::Ram, 4096, 4096)
                    .unwrap(),
            );
        }
        let before = memory.stats(Tier::Vram);
        assert!(Upload::target_demand(&memory, [2 << 20, 2 << 20], [Tier::Vram; 2]).unwrap());
        assert_eq!(memory.occupancy(), (5, 3));
        assert_eq!(memory.stats(Tier::Vram), before);
        memory.free(retained.pop().unwrap()).unwrap();
        assert!(!Upload::target_demand(&memory, [2 << 20, 2 << 20], [Tier::Vram; 2]).unwrap());
        for id in retained {
            memory.free(id).unwrap();
        }
    }

    #[test]
    fn cold_wake_checks_retained_header_without_rebuilding_body_or_taking_channel() {
        // Read only the SAME original 8B Image's metadata. There is no Body,
        // upload, payload read, placement channel or new physical backing.
        let mut file = File::open(paths::present(paths::native_image("8b"))).unwrap();
        let mut page = [0; 4096];
        file.read_exact(&mut page).unwrap();
        let header =
            crate::image::NativeHeader::parse(&page, file.metadata().unwrap().len()).unwrap();
        let bytes =
            Upload::aligned_device_bytes(header.weights().bytes, header.rotary().bytes).unwrap();
        assert!(bytes[0] > 12 << 30);
        let mut memory = memory::ObjectMemory::<16, 16>::new(93);
        memory
            .add_range(
                Tier::Vram,
                memory::Range {
                    address: 2 << 20,
                    bytes: 32 << 30,
                },
            )
            .unwrap();
        let other = memory
            .allocate(Kind::Tensor, Tier::Vram, 20 << 30, 2 << 20)
            .unwrap();
        assert!(Upload::needs_room_for(header,memory.stats(Tier::Vram)).unwrap(),
            "a fully evicted Instance still asks an idle victim for room before reconstructing Body");
        assert_eq!(
            memory.allocate(Kind::Tensor, Tier::Vram, bytes[0], 2 << 20),
            Err(memory::Error::NoSpace)
        );
        memory.free(other).unwrap();
        assert!(!Upload::needs_room_for(header, memory.stats(Tier::Vram)).unwrap());
        let weights = memory
            .allocate(Kind::Tensor, Tier::Vram, bytes[0], 2 << 20)
            .unwrap();
        let rotary = memory
            .allocate(Kind::Tensor, Tier::Vram, bytes[1], 2 << 20)
            .unwrap();
        memory.free(rotary).unwrap();
        memory.free(weights).unwrap();
        let mut blocks = [None; 4];
        for block in &mut blocks {
            *block = Some(
                memory
                    .allocate(Kind::Tensor, Tier::Vram, 8 << 30, 2 << 20)
                    .unwrap(),
            );
        }
        memory.free(blocks[0].take().unwrap()).unwrap();
        memory.free(blocks[2].take().unwrap()).unwrap();
        let stats = memory.stats(Tier::Vram);
        assert!(stats.free_bytes >= bytes[0] + bytes[1]);
        assert!(
            Upload::needs_room_for(header, stats).unwrap(),
            "fragmented free bytes also need pressure"
        );
        for block in blocks.into_iter().flatten() {
            memory.free(block).unwrap();
        }
        assert!(!Upload::needs_room_for(header, memory.stats(Tier::Vram)).unwrap());
    }
}
