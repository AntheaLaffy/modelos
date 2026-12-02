// SPDX-License-Identifier: MIT
//! Image-owned retained state over original allocations, CE and whole Steps.
//! No independent tier, allocator, model runtime or completion authority.
//! A KV in several extents parks and restores one Move an extent, each into
//! the KV's part of the backup at that extent's offset in the KV.
use super::*;
use crate::gpu::device::slots::SlotDevice;
use crate::memory::state::transfer::Direction;

/// State spans: shader-local storage, each KV extent and native metadata.
pub(super) const SPANS: usize = KV_EXTENTS + LOCAL_EXTENTS + 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Phase {
    Active,
    Saving,
    Parked,
    RestoreMap,
    RestoreCopy,
}
#[derive(Clone, Copy, Debug, Default)]
struct Span {
    slot: usize,
    offset: u64,
    bytes: u64,
}
#[derive(Clone, Copy, Debug)]
pub(super) struct Layout {
    spans: [Span; SPANS],
    count: usize,
    pub bytes: u64,
    pub copies: usize,
}
impl Layout {
    /// `kv` holds the KV's extent sizes in VA order (none for a RAM KV,
    /// which stays in place): they tile the KV's part of the backup.
    pub fn new_extents(local: &[u64], kv: &[u64], metadata: u64) -> Result<Self> {
        if kv.len() > KV_EXTENTS || local.len() > LOCAL_EXTENTS {
            return Err(Error::Capacity);
        }
        let mut plan = Self {
            spans: [Span::default(); SPANS],
            count: 0,
            bytes: 0,
            copies: 0,
        };
        let extents = kv.iter().enumerate().map(|(k, &bytes)| (kv_slot(k), bytes));
        for (slot, bytes) in local
            .iter()
            .enumerate()
            .map(|(k, &bytes)| (local_slot(k), bytes))
            .chain(extents)
            .chain([(7, metadata)])
        {
            if bytes == 0 {
                continue;
            }
            plan.spans[plan.count] = Span {
                slot,
                offset: plan.bytes,
                bytes,
            };
            plan.count += 1;
            plan.bytes = plan.bytes.checked_add(bytes).ok_or(Error::Capacity)?;
            plan.copies = plan
                .copies
                .checked_add(
                    usize::try_from(bytes.div_ceil(ZERO_BYTES)).map_err(|_| Error::Capacity)?,
                )
                .ok_or(Error::Capacity)?;
        }
        Ok(plan)
    }
    fn backup_request(&self) -> Result<(u64, u64)> {
        let bytes = self
            .bytes
            .checked_add(ZERO_BYTES - 1)
            .map(|b| b & !(ZERO_BYTES - 1))
            .ok_or(Error::Capacity)?;
        Ok((bytes, ZERO_BYTES))
    }
    /// One Move a span, between its state Object (`state`, by slot) and its
    /// place in the backup: a KV in several extents moves one Move an
    /// extent, each at that extent's offset in the KV's part of the backup.
    /// # Safety
    /// As for `ObjectMemory::copy_range`.
    pub(super) unsafe fn moves<'a, const O: usize, const R: usize>(
        &self,
        memory: &memory::ObjectMemory<O, R>,
        state: impl Fn(usize) -> Option<MemoryRegion<&'a memory::Lease>>,
        mut backup: MemoryRegion<&memory::Lease>,
        direction: Direction,
        out: &mut [Option<crate::memory::Move>],
    ) -> memory::Result<()> {
        for (index, span) in self.spans[..self.count].iter().enumerate() {
            let mut owner = state(span.slot).ok_or(memory::Error::Invalid)?;
            let mut state = owner.slice_mut(0, span.bytes)?;
            let mut backup = backup.slice_mut(span.offset, span.bytes)?;
            *out.get_mut(index).ok_or(memory::Error::Capacity)? = Some(match direction {
                Direction::Save => memory.copy_range(&state, &mut backup)?,
                Direction::Restore => memory.copy_range(&backup, &mut state)?,
            });
        }
        Ok(())
    }
    /// A missing RAM extent is pressure, not a lost state or a completed park.
    /// No state/command owner is changed until this actual allocation succeeds.
    unsafe fn admit_backup(&self, backup: &mut Option<MemoryRegion<CoherentRam>>) -> Result<bool> {
        if backup.is_some() {
            return Ok(true);
        }
        let (bytes, alignment) = self.backup_request()?;
        match MemoryRegion::allocate(4, bytes, alignment) {
            Ok(buffer) => {
                *backup = Some(buffer);
                Ok(true)
            }
            Err(memory::Error::NoSpace | memory::Error::Capacity) => Ok(false),
            Err(_) => Err(Error::Engine),
        }
    }
}
impl<'c> Resources<'c> {
    /// A VRAM KV laid out with a tail (`KvLayout`) parks without a Move:
    /// no Request survives a park and a restore starts the pool's token
    /// range empty, so no row is read before a Step writes it again, the
    /// rule a placed extent already follows (`Declared::place`). Its tail
    /// and heads are released and its extents freed (`park_tail`); the
    /// restore reserves its split again and maps fresh heads.
    fn kv_parks_unmoved(&self) -> bool {
        self.kv_tier != Tier::Ram && self.laid_tail().is_some()
    }
    fn state_layout(&self) -> Result<Layout> {
        Layout::new_extents(
            &self.local_extents[..self.local_count],
            if self.kv_tier == Tier::Ram || self.kv_parks_unmoved() {
                &[]
            } else {
                &self.kv_extents[..self.kv_count]
            },
            if self.native_bytes == 0 {
                0
            } else {
                page(self.native_bytes)?
            },
        )
    }
    pub(crate) fn parked_state(&self) -> bool {
        self.state_phase == Phase::Parked
    }
    pub(crate) fn restore_room_requests(
        &self,
    ) -> Result<impl Iterator<Item = (Tier, Ask)> + Clone + '_> {
        let count = if self.kv_tier != Tier::Ram {
            self.kv_count
        } else {
            0
        };
        let metadata = page(self.native_bytes)?;
        Ok((0..count)
            .map(move |k| {
                (
                    self.kv_tiers[k],
                    Ask::from((self.kv_extents[k], ZERO_BYTES)),
                )
            })
            .chain([
                (Tier::Vram, Ask::kv(self.local_bytes, ZERO_BYTES)),
                (Tier::Vram, Ask::from((metadata, 4096))),
            ]))
    }
    /// After park_state was called, Active with no backup means its actual
    /// RAM grant refused. Derive demand from that owner, not a second ledger.
    pub(crate) fn park_needs_ram(&self) -> bool {
        self.state_phase == Phase::Active && self.backup.is_none()
    }
    pub(crate) fn retained_state_bytes(&self) -> u64 {
        self.backup.as_ref().map_or(0, |r| r.physical().bytes)
    }
    /// Park, after Engine detach and Model::retire, as one Step on the
    /// retained channel: Map the backup, Move each state span into it, then
    /// Unmap the state, each node appended once its predecessors fenced.
    /// The Moves' Version is Committed between the last Move and the Unmap.
    pub(crate) unsafe fn park_state(
        &mut self,
        space: &mut Space<'_>,
        channel: &mut Option<Taken<'c>>,
        next: &mut u64,
        now: u64,
    ) -> Result<bool> {
        if self.state_phase == Phase::Parked {
            return Ok(true);
        }
        if self.state_phase == Phase::Active {
            let plan = self.state_layout()?;
            if !plan.admit_backup(&mut self.backup)? {
                return Ok(false);
            }
            let slot = &mut *self.slots.add(MAPS);
            let buffer = self.backup.as_ref().unwrap();
            if slot.id.is_none() {
                slot.id = Some(buffer.object());
            }
            if slot.reservation.is_none() {
                slot.reservation = Some(
                    space
                        .reserve_object(buffer.object(), ZERO_BYTES)
                        .map_err(|_| Error::Capacity)?,
                );
            }
            self.id = (*next).max(self.id).checked_add(1).ok_or(Error::Capacity)?;
            *next = self.id.checked_add(1).ok_or(Error::Capacity)?;
            let mut step = Step::open(self.id, &[])?;
            step.append(Node {
                device: 0,
                op: Op::Map { batch: SlotBatch::new(self.slots, MAPS, MAPS + 1) },
                after: 0,
            })?;
            self.step = Some(step);
            self.mapped = MAPS + 1;
            self.done = false;
            self.state_phase = Phase::Saving;
            self.started = now;
            self.state_restored = false;
        }
        let plan = self.state_layout()?;
        let mut slots = SlotDevice { inflight: &mut self.parking, space: &mut *space };
        let step = self.step.as_mut().ok_or(Error::State)?;
        if let Some(done) = slots.poll().map_err(|_| Error::Engine)? {
            step.complete(0, done)?;
        }
        if let Some(mover) = self.mover.as_mut() {
            if let Some(done) = mover.poll()? {
                step.complete(1, done)?;
            }
        }
        if let Some(error) = step.failure() {
            return Err(error);
        }
        if self.mover.is_none() && step.node_count() == 1 && step.completed_node(0).is_ok() {
            self.taken = channel.take();
            self.append_state_copy()?;
        }
        let step = self.step.as_mut().ok_or(Error::State)?;
        if self.mover.is_some() && (1..=plan.count).all(|i| step.completed_node(i as u16).is_ok()) {
            match self.mover.take().ok_or(Error::State)?.into_device() {
                Ok(device) => self.device = Some(device),
                Err(mover) => {
                    self.mover = Some(mover);
                    return Err(Error::State);
                }
            }
            // The backup's Moves fenced: Commit them as the state's Version.
            crate::memory::state::copy_version(&mut self.parked_version, &self.state_version);
            *channel = Some(self.take_channel()?);
            // No Request survives park. End the old broker/pool and every
            // current Program reference BEFORE retiring their physical VRAM.
            self.source.write(None);
            if self.kv_tier != Tier::Ram {
                self.pool.write(None);
            }
            self.tensors = &[];
            let step = self.step.as_mut().ok_or(Error::State)?;
            step.append(Node {
                device: 0,
                op: Op::Unmap {
                    batch: SlotBatch::of(self.slots, plan.spans[..plan.count].iter().map(|span| span.slot)),
                },
                after: step.node_count() as u16,
            })?;
            step.seal();
        }
        let step = self.step.as_mut().ok_or(Error::State)?;
        let mut slots = SlotDevice { inflight: &mut self.parking, space: &mut *space };
        match self.mover.as_mut() {
            Some(mover) => step.post_ready(&mut [&mut slots, mover])?,
            None => step.post_ready(&mut [&mut slots])?,
        };
        if step.status() != Status::Complete || !self.park_tail(space)? {
            return Ok(false);
        }
        self.state_phase = Phase::Parked;
        Ok(true)
    }
    /// A KV that parks unmoved (`kv_parks_unmoved`): its declared tail
    /// unmaps and frees its placed extents and unmaps its heads through the
    /// one ledger (`Space::release_tail`), then the pool's extents and VA
    /// retire as the KV's slots in one batch; `resume_state` declares a
    /// fresh tail. A RAM KV and its tail stay mapped, as a RAM pool does.
    unsafe fn park_tail(
        &mut self,
        space: &mut Space<'_>,
    ) -> Result<bool> {
        if !self.kv_parks_unmoved() {
            return Ok(true);
        }
        if let Some(tail) = self.tail.as_deref_mut() {
            match space.release_tail(tail) {
                Ok(true) => {}
                Ok(false) => return Ok(false),
                Err(_) => return Err(Error::Engine),
            }
            self.tail = None;
            super::super::retirement::buffer(&mut self.tail_buffer)?;
        }
        self.map.unmap(SlotBatch::of(self.slots, (0..self.kv_count).map(kv_slot)), space)
    }
    /// Rebind fresh immutable tensor views, then allocate only the VRAM
    /// extents that park freed. Original templates/windows/RAM data stay held.
    pub(crate) unsafe fn resume_state(
        &mut self,
        code: &mut Code<'c>,
        space: &mut Space<'_>,
        now: u64,
    ) -> Result<()> {
        let model = code.model()?;
        self.model = model;
        self.uploaded = code.uploaded()?;
        self.upstream = code.mappings()?;
        self.tensors = code.tensors();
        if self.kv_tier == Tier::Ram {
            // The quiesced RAM pool and its original Mappings survived park.
        } else {
            // The KV comes back in the split it parked in: the extents
            // `restore_room_requests` counted, each first-fit.
            let sizes = &self.kv_extents[..self.kv_count];
            let backing = objects::with_memory(|m| {
                KvBacking::reserve_split(
                    m,
                    &self.kv_tiers[..self.kv_count],
                    sizes,
                    ZERO_BYTES,
                    self.kv_tokens,
                    self.kv_page_tokens,
                )
            })
            .map_err(|_| Error::Capacity)?;
            let pool = match Pool::from_backing(backing) {
                Ok(pool) => pool,
                Err((_, backing)) => {
                    let _ = objects::with_memory(|m| backing.retire(m));
                    return Err(Error::Capacity);
                }
            };
            self.pool.write(Some(pool));
            // The slots name the exact extents through any later refusal.
            self.reserve_kv(space)?;
            // A KV that parked unmoved declares its tail again at its VA.
            self.declare_tail()?;
        }
        self.reserve_local(space)?;
        let plan = self.state_layout()?;
        for span in plan.spans[..plan.count]
            .iter()
            .filter(|span| {
                let slot = span.slot;
                !is_kv_slot(slot) && !(slot == 1 || (slot >= MAPS + KV_EXTENTS && slot < SLOTS))
            })
        {
            let id = space
                .allocate(
                    if span.slot == 1 {
                        Kind::Program
                    } else {
                        Kind::Tensor
                    },
                    Tier::Vram,
                    span.bytes,
                    if span.slot == 1 { ZERO_BYTES } else { 4096 },
                )
                .map_err(|_| Error::Capacity)?;
            let slot = &mut *self.slots.add(span.slot);
            slot.id = Some(id);
            slot.reservation = Some(
                space
                    .reserve_object(id, if span.slot == 7 { 4096 } else { ZERO_BYTES })
                    .map_err(|_| Error::Capacity)?,
            );
        }
        self.id = code.next_step_id()?;
        // A joined Code left the channel's copy engine in the body's Step:
        // the restore's Moves follow the pieces there.
        self.appended = false;
        self.activation = None;
        self.step = None;
        self.state_phase = Phase::RestoreMap;
        self.started = now;
        Ok(())
    }
    pub(super) unsafe fn advance_restore(
        &mut self,
        mut body: Option<&mut crate::image::activation::body::Placed>,
        space: &mut Space<'_>,
    ) -> Result<bool> {
        if self.state_phase == Phase::RestoreMap {
            let plan = self.state_layout()?;
            let batch = SlotBatch::of(self.slots, plan.spans[..plan.count].iter().map(|span| span.slot));
            if !self.map.map(batch, space).map_err(|_| Error::Engine)? {
                return Ok(false);
            }
            // A declared tail's heads map over the KV's extents.
            if self.tail.is_some() {
                if !self.map_kv(space)? {
                    return Ok(false);
                }
            }
            self.append_state_moves(body.as_deref_mut().ok_or(Error::State)?)?;
            self.state_phase = Phase::RestoreCopy;
        }
        let body = body.ok_or(Error::State)?;
        body.step_pass()?;
        let Some((device, step)) = body.take_gpu_step()? else { return Ok(false) };
        self.device = Some(device);
        self.activation = Some(step.id());
        self.attach_model_views()?;
        // The restore's Moves fenced: Commit the backup's Version as the
        // state of record again.
        crate::memory::state::copy_version(&mut self.state_version, &self.parked_version);
        self.state_restored = true;
        self.state_phase = Phase::Active;
        self.done = true;
        Ok(true)
    }
    /// Park and restore as Memory Moves: one a state span, between the state
    /// object and its place in the RAM backup (`ObjectMemory::copy_range`),
    /// in one Step on the channel's copy engine (`gpu::device::mover`).
    /// The state spans' Moves, one a span between the state object and its
    /// place in the RAM backup, and the mappings they resolve through.
    unsafe fn state_moves(&mut self, direction: Direction) -> Result<&'static [&'static Mapping]> {
        self.fill_refs()?;
        let backup = self.mapping(MAPS)?;
        // The backup's Mapping follows the KV's other extents' (`fill_refs`).
        let at = self.own() + MAPS + self.kv_listed() + self.local_listed();
        self.refs.add(at).write(backup);
        let retained = core::slice::from_raw_parts(self.refs, at + 1);
        let plan = self.state_layout()?;
        let slots = self.slots;
        let moves = &mut self.moves;
        objects::with_memory(|m| {
            plan.moves(m, |slot| {
                let map = (*slots.add(slot)).mapped.as_ref()?.mapping();
                Some(m.region(map.owner(), map.object_offset(), map.bytes()))
            }, m.region(backup.owner(), backup.object_offset(), backup.bytes()), direction, moves)
        })
        .map_err(|_| Error::Invalid)?;
        Ok(retained)
    }
    /// The backup's Map fenced: the Mover over the channel, and the save's
    /// Moves as nodes of the park Step after it.
    unsafe fn append_state_copy(&mut self) -> Result<()> {
        let retained = self.state_moves(Direction::Save)?;
        let maps = &retained[..self.own() + MAPS];
        let command = self.command.as_ref().ok_or(Error::State)?;
        let offset = command.physical().bytes - 4;
        let signal = &*command
            .pointer()
            .add(offset as usize)
            .cast::<UnsafeCell<u32>>();
        let plan = self.state_layout()?;
        let key = Key {
            program: self.model.facts().key,
            segment: 0,
            bindings: self.id,
        };
        let Taken { channel, .. } = self.taken.take().ok_or(Error::State)?;
        let device = GpuDevice::new(
            channel,
            &[],
            core::slice::from_raw_parts_mut(self.flights, self.depth),
        );
        let commands =
            core::slice::from_raw_parts_mut(command.pointer().cast::<u32>(), offset as usize / 4);
        let copies = core::slice::from_raw_parts_mut(self.copies, self.copy_capacity);
        let push = maps[self.own() + 3].virtual_address();
        self.mover = Some(crate::gpu::device::mover::Mover::new(
            device,
            retained,
            commands,
            push,
            signal,
            push + offset,
            copies,
            key,
            ZERO_BYTES,
        ));
        let moves = ptr::addr_of!(self.moves);
        let step = self.step.as_mut().ok_or(Error::State)?;
        for index in 0..plan.count {
            step.append(Node {
                device: 1,
                op: Op::Move {
                    plan: (*moves)[index].as_ref().unwrap_or(&crate::memory::Move::EMPTY),
                },
                after: 1,
            })?;
        }
        Ok(())
    }
    /// The restore's Moves as nodes of the body's activation Step, after
    /// the pieces its Upload copied there, on the same copy engine; the
    /// Step seals with them.
    unsafe fn append_state_moves(
        &mut self,
        body: &mut crate::image::activation::body::Placed,
    ) -> Result<()> {
        if self.appended {
            return Ok(());
        }
        let retained = self.state_moves(Direction::Restore)?;
        body.gpu.as_mut().ok_or(Error::State)?.set_extra(retained);
        let moves = ptr::addr_of!(self.moves);
        for index in 0..self.state_layout()?.count {
            let plan: &'static crate::memory::Move =
                (*moves)[index].as_ref().ok_or(Error::State)?;
            body.append_gpu(plan)?;
        }
        body.seal_gpu()?;
        self.appended = true;
        Ok(())
    }
}

#[cfg(test)]
#[path = "retained_tests.rs"]
mod tests;
