// SPDX-License-Identifier: MIT
//! Image-owned retained state over original allocations, CE and whole Steps.
//! No independent tier, allocator, model runtime or completion authority.
//! A KV in several extents parks and restores one Move an extent, each into
//! the KV's part of the backup at that extent's offset in the KV.
use super::*;
use crate::memory::state::transfer::Direction;

/// State spans: shader-local storage, each KV extent and native metadata.
pub(super) const SPANS: usize = KV_EXTENTS + LOCAL_EXTENTS + 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Phase {
    Active,
    SaveMap,
    SaveCopy,
    Detach,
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
    /// resume_state allocates the KV's extents, in their split, before the
    /// local/metadata loop.
    #[cfg(test)]
    pub(super) fn requests(&self) -> impl Iterator<Item = memory::Result<(u64, u64)>> + '_ {
        let spans = &self.spans[..self.count];
        spans
            .iter()
            .filter(|span| is_kv_slot(span.slot))
            .chain(spans.iter().filter(|span| !is_kv_slot(span.slot)))
            .map(|span| Ok((span.bytes, if span.slot == 7 { 4096 } else { ZERO_BYTES })))
    }
    /// `kv` holds the KV's extent sizes in VA order (none for a RAM KV,
    /// which stays in place): they tile the KV's part of the backup.
    #[cfg(test)]
    pub fn new(local: u64, kv: &[u64], metadata: u64) -> Result<Self> {
        Self::new_extents(&[local], kv, metadata)
    }
    pub fn new_extents(local: &[u64], kv: &[u64], metadata: u64) -> Result<Self> {
        if local.is_empty() || local.contains(&0) {
            return Err(Error::Invalid);
        }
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
    pub(super) unsafe fn moves<const O: usize, const R: usize>(
        &self,
        memory: &mut memory::ObjectMemory<O, R>,
        state: impl Fn(usize) -> Option<memory::ObjectId>,
        backup: memory::ObjectId,
        direction: Direction,
        out: &mut [Option<crate::memory::Move>],
    ) -> memory::Result<()> {
        for (index, span) in self.spans[..self.count].iter().enumerate() {
            let state = state(span.slot).ok_or(memory::Error::Invalid)?;
            let (from, to, at, into) = match direction {
                Direction::Save => (state, backup, 0, span.offset),
                Direction::Restore => (backup, state, span.offset, 0),
            };
            let source = memory.pin(from)?;
            let target = match memory.pin(to) {
                Ok(target) => target,
                Err(error) => {
                    let _ = memory.unpin(source);
                    return Err(error);
                }
            };
            let movement = memory.copy_range(&source, &target, at, into, span.bytes);
            let _ = memory.unpin(target);
            let _ = memory.unpin(source);
            *out.get_mut(index).ok_or(memory::Error::Capacity)? = Some(movement?);
        }
        Ok(())
    }
    /// A missing RAM extent is pressure, not a lost state or a completed park.
    /// No state/command owner is changed until this actual allocation succeeds.
    unsafe fn admit_backup(&self, backup: &mut Option<RamBuffer>) -> Result<bool> {
        if backup.is_some() {
            return Ok(true);
        }
        let (bytes, alignment) = self.backup_request()?;
        match RamBuffer::allocate(4, bytes, alignment) {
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
    pub(crate) fn restore_needs_room(&self) -> Result<bool> {
        let requests = self.restore_room_requests()?;
        unsafe { objects::with_memory(|m| m.needs_room_for_tiered_asks(0, requests.map(Ok))) }
            .map_err(|_| Error::Capacity)
    }
    /// After park_state was called, Active with no backup means its actual
    /// RAM grant refused. Derive demand from that owner, not a second ledger.
    pub(crate) fn park_needs_ram(&self) -> bool {
        self.state_phase == Phase::Active && self.backup.is_none()
    }
    pub(crate) fn retained_state_bytes(&self) -> u64 {
        self.backup.as_ref().map_or(0, |r| r.physical().bytes)
    }
    unsafe fn map_slot(&mut self, index: usize, space: &mut Space<'_>) -> Result<bool> {
        let slot = &mut *self.slots.add(index);
        if slot.mapped.is_some() {
            return Ok(true);
        }
        slot.map_step(space).map_err(|(error, _)| {
            self.mmu_error = Some(error);
            Error::Engine
        })
    }
    /// Park, after Engine detach and Model::retire. The same
    /// channel stays in Image/Resources through actual save and map drainage.
    pub(crate) unsafe fn park_state(
        &mut self,
        space: &mut Space<'_>,
        channel: &mut Option<Taken<'c>>,
        next: &mut u64,
        last: &mut Option<super::super::retirement::Retirement>,
        now: u64,
    ) -> Result<bool> {
        if self.state_phase == Phase::Parked {
            return Ok(true);
        }
        if self.state_phase == Phase::Active {
            if !self.done || self.failed.is_some() || self.device.is_some() || self.taken.is_some()
            {
                return Err(Error::State);
            }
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
            self.mapped = MAPS + 1;
            self.done = false;
            self.state_phase = Phase::SaveMap;
            self.started = now;
            self.state_restored = false;
        }
        if self.state_phase == Phase::SaveMap {
            if !self.map_slot(MAPS, space)? {
                return Ok(false);
            }
            self.mapped = MAPS + 1;
            self.id = (*next).max(self.id).checked_add(1).ok_or(Error::Capacity)?;
            *next = self.id.checked_add(1).ok_or(Error::Capacity)?;
            self.taken = channel.take();
            self.prepare_state_copy(Direction::Save)?;
            self.state_phase = Phase::SaveCopy;
        }
        if self.state_phase == Phase::SaveCopy {
            if !self.poll_state_copy()? {
                return Ok(false);
            }
            // The backup's Moves fenced: Commit them as the state's Version.
            if crate::memory::state::copy_version(&mut self.parked_version, &self.state_version)
                != 0
            {
                return Err(Error::Stale);
            }
            *channel = Some(self.detach_completed_channel()?);
            // No Request survives park. End the old broker/pool and every
            // current Program reference BEFORE retiring their physical VRAM.
            self.source.write(None);
            if self.kv_tier != Tier::Ram {
                self.pool.write(None);
            }
            self.tensors = &[];
            self.state_cursor = 0;
            self.state_phase = Phase::Detach;
        }
        if self.state_phase != Phase::Detach {
            return Err(Error::State);
        }
        let plan = self.state_layout()?;
        if let Some(span) = plan
            .spans
            .get(self.state_cursor)
            .filter(|_| self.state_cursor < plan.count)
        {
            if (*self.slots.add(span.slot)).retire(space, next, last)? {
                self.state_cursor += 1;
            }
            return Ok(false);
        }
        #[cfg(feature = "demand-faults")]
        if !self.park_tail(space, next, last)? {
            return Ok(false);
        }
        self.state_phase = Phase::Parked;
        Ok(true)
    }
    /// A KV that parks unmoved (`kv_parks_unmoved`): its declared tail
    /// unmaps and frees its placed extents and unmaps its heads through the
    /// one ledger (`Space::release_tail`), then the pool's extents and VA
    /// retire as the KV's slots; `resume_state` declares a fresh tail. A RAM
    /// KV and its tail stay mapped, as a RAM pool does.
    #[cfg(feature = "demand-faults")]
    unsafe fn park_tail(
        &mut self,
        space: &mut Space<'_>,
        next: &mut u64,
        last: &mut Option<super::super::retirement::Retirement>,
    ) -> Result<bool> {
        if !self.kv_parks_unmoved() {
            return Ok(true);
        }
        if let Some(tail) = self.tail.as_deref_mut() {
            match space.release_tail(tail) {
                Ok(true) => {}
                Ok(false) => return Ok(false),
                Err(error) => {
                    self.mmu_error = Some(error);
                    return Err(Error::Engine);
                }
            }
            self.tail = None;
            super::super::retirement::buffer(&mut self.tail_buffer)?;
        }
        for k in (0..self.kv_count).rev() {
            if !(*self.slots.add(kv_slot(k))).retire(space, next, last)? {
                return Ok(false);
            }
        }
        Ok(true)
    }
    /// Rebind fresh immutable tensor views, then allocate only the VRAM
    /// extents that park freed. Original templates/windows/RAM data stay held.
    pub(crate) unsafe fn resume_state(
        &mut self,
        code: &mut Code<'c>,
        space: &mut Space<'_>,
        now: u64,
    ) -> Result<()> {
        if !self.parked_state() || self.instance != code.instance() {
            return Err(Error::State);
        }
        let model = code.model()?;
        // The same KV the activation laid out and backed (`KvLayout`).
        let kv = KvLayout::of(model, self.kv_tokens())?;
        let state = kv.state;
        if state.kv_tokens != self.kv_tokens
            || state.kv_stride != self.kv_stride
            || kv.backing()? != self.kv_bytes
            || state.input_bytes != self.input_bytes
            || state.metadata_bytes != self.native_bytes
            || state.metadata_source_bytes != self.native_source_bytes
        {
            return Err(Error::Stale);
        }
        // Only a committed backup restores.
        if self.parked_version.valid != 1 {
            return Err(Error::Stale);
        }
        let buffer = self.backup.as_ref().ok_or(Error::State)?;
        let object = objects::with_memory(|m| m.get(buffer.object())).map_err(|_| Error::Stale)?;
        if object.location.tier != Tier::Ram
            || object.location.address != buffer.physical().address
            || object.bytes < self.state_layout()?.bytes
        {
            return Err(Error::Stale);
        }
        self.model = model;
        self.uploaded = code.uploaded()?;
        self.upstream = code.mappings()?;
        self.tensors = code.tensors();
        if self.kv_tier == Tier::Ram {
            // The quiesced RAM pool and its original Mappings survived park.
            let pool = (&*self.pool).as_ref().ok_or(Error::State)?;
            if (*self.slots.add(4)).id != Some(pool.object()) {
                return Err(Error::Stale);
            }
        } else {
            // The KV comes back in the split it parked in: the extents
            // `restore_needs_room` counted, each first-fit.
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
            let pool = match objects::with_memory(|m| Pool::from_backing(m, backing)) {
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
            #[cfg(feature = "demand-faults")]
            self.declare_tail()?;
        }
        self.reserve_local(space)?;
        let plan = self.state_layout()?;
        for span in plan.spans[..plan.count]
            .iter()
            .filter(|span| !is_kv_slot(span.slot) && !is_local_slot(span.slot))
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
        self.joined = code.joined();
        self.appended = false;
        self.activation = None;
        if !self.joined {
            self.taken = Some(code.take_channel()?);
        }
        self.step = None;
        self.state_cursor = 0;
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
            if self.state_cursor < plan.count {
                if self.map_slot(plan.spans[self.state_cursor].slot, space)? {
                    self.state_cursor += 1;
                }
                return Ok(false);
            }
            // A declared tail's heads map over the KV's extents.
            #[cfg(feature = "demand-faults")]
            if self.tail.is_some() {
                match self.map_kv(space) {
                    Ok(true) => {}
                    Ok(false) => return Ok(false),
                    Err((error, _, _)) => {
                        self.mmu_error = Some(error);
                        return Err(Error::Engine);
                    }
                }
            }
            if self.joined {
                self.append_state_moves(body.as_deref_mut().ok_or(Error::State)?)?;
            } else {
                self.prepare_state_copy(Direction::Restore)?;
            }
            self.state_phase = Phase::RestoreCopy;
        }
        if self.state_phase != Phase::RestoreCopy {
            return Err(Error::State);
        }
        if self.joined {
            if !self.take_state_step(body.ok_or(Error::State)?)? {
                return Ok(false);
            }
        } else if !self.poll_state_copy()? {
            return Ok(false);
        }
        self.attach_model_views()?;
        // The restore's Moves fenced: Commit the backup's Version as the
        // state of record again.
        if crate::memory::state::copy_version(&mut self.state_version, &self.parked_version) != 0 {
            return Err(Error::Stale);
        }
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
        let backup_id = self.backup.as_ref().ok_or(Error::State)?.object();
        for span in plan.spans[..plan.count].iter() {
            if self.mapping(span.slot)?.bytes() < span.bytes {
                return Err(Error::State);
            }
        }
        let slots = self.slots;
        let moves = &mut self.moves;
        objects::with_memory(|m| {
            plan.moves(m, |slot| (*slots.add(slot)).id, backup_id, direction, moves)
        })
        .map_err(|_| Error::Invalid)?;
        Ok(retained)
    }
    unsafe fn prepare_state_copy(&mut self, direction: Direction) -> Result<()> {
        let retained = self.state_moves(direction)?;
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
            Err((error, channel)) => {
                self.taken = Some(Taken {
                    id,
                    rm_handle,
                    compute,
                    channel,
                });
                return Err(error);
            }
        };
        let commands =
            core::slice::from_raw_parts_mut(command.pointer().cast::<u32>(), offset as usize / 4);
        let copies = core::slice::from_raw_parts_mut(self.copies, self.copy_capacity);
        let push = maps[self.own() + 3].virtual_address();
        let mover = match crate::gpu::device::mover::Mover::new(
            device,
            retained,
            commands,
            push,
            signal,
            push + offset,
            copies,
            key,
            ZERO_BYTES,
        ) {
            Ok(mover) => mover,
            Err((error, device)) => {
                self.device = Some(device);
                return Err(error);
            }
        };
        self.mover = Some(mover);
        let moves = ptr::addr_of!(self.moves);
        let nodes: [Node<'static>; SPANS] = core::array::from_fn(|i| Node {
            device: 0,
            op: Op::Move {
                plan: (*moves)[i].as_ref().unwrap_or(&crate::memory::Move::EMPTY),
            },
            after: &[],
        });
        self.step = Some(Step::new(self.id, &nodes[..plan.count], &[])?);
        self.state_copy_started = 0;
        Ok(())
    }
    unsafe fn poll_state_copy(&mut self) -> Result<bool> {
        let mover = self.mover.as_mut().ok_or(Error::State)?;
        let step = self.step.as_mut().ok_or(Error::State)?;
        if let Some(completion) = mover.poll()? {
            step.complete(0, completion)?;
        }
        if step.status() != Status::Complete {
            if self.state_copy_started == 0 {
                self.state_copy_started = crate::platform::envelope::role_now_ns();
            }
            step.post_ready(&mut [mover])?;
            return Ok(false);
        }
        // The channel's device returns to where the activation keeps it; the
        // drained Step stays as the restore's proof (`completed_step`).
        match self.mover.take().ok_or(Error::State)?.into_device() {
            Ok(device) => self.device = Some(device),
            Err(mover) => {
                self.mover = Some(mover);
                return Err(Error::State);
            }
        }
        self.record_state_copy();
        Ok(true)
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
        body.set_gpu_extra(retained)?;
        let moves = ptr::addr_of!(self.moves);
        for index in 0..self.state_layout()?.count {
            let plan: &'static crate::memory::Move =
                (*moves)[index].as_ref().ok_or(Error::State)?;
            self.state_nodes[index] = body.append_gpu(plan)?;
        }
        body.seal_gpu()?;
        self.state_copy_started = crate::platform::envelope::role_now_ns();
        self.appended = true;
        Ok(())
    }
    /// Once the Step fenced every node: the channel's device and the Step
    /// itself, the restore's proof (`completed_step`).
    unsafe fn take_state_step(
        &mut self,
        body: &mut crate::image::activation::body::Placed,
    ) -> Result<bool> {
        body.step_pass()?;
        let Some((device, step)) = body.take_gpu_step()? else {
            return Ok(false);
        };
        let moves = ptr::addr_of!(self.moves);
        for index in 0..self.state_layout()?.count {
            let node = step.completed_node(self.state_nodes[index])?;
            let plan: *const crate::memory::Move = (*moves)[index].as_ref().ok_or(Error::State)?;
            if !matches!(node.op,Op::Move{plan:p}if ptr::eq(p,plan)) {
                return Err(Error::Stale);
            }
        }
        self.device = Some(device);
        self.activation = Some(Fenced::of(&step)?);
        self.record_state_copy();
        Ok(true)
    }
    fn record_state_copy(&self) {
        #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
        unsafe {
            use crate::log::{role_hex, write_str};
            write_str(c"ROLE_IMAGE state_copy completed instance=".as_ptr().cast());
            role_hex(self.instance);
            write_str(c" direction=".as_ptr().cast());
            write_str(
                if self.state_phase == Phase::SaveCopy {
                    c"save"
                } else {
                    c"restore"
                }
                .as_ptr()
                .cast(),
            );
            write_str(c" step=".as_ptr().cast());
            role_hex(self.id);
            write_str(c" bytes=".as_ptr().cast());
            role_hex(self.state_layout().map_or(0, |p| p.bytes));
            write_str(c" version_epoch=".as_ptr().cast());
            role_hex(self.state_version.epoch);
            write_str(c" parked_epoch=".as_ptr().cast());
            role_hex(self.parked_version.epoch);
            write_str(c" elapsed_ns=".as_ptr().cast());
            role_hex(
                crate::platform::envelope::role_now_ns().saturating_sub(self.state_copy_started),
            );
            write_str(
                c"; actual_copy_step_complete_includes_owner_poll_gaps\n"
                    .as_ptr()
                    .cast(),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn park_backup_waits_for_actual_idle_ram_release_and_reuses_its_original_object() {
        unsafe {
            extern crate std;
            use crate::memory::{ObjectMemory, Range};
            use std::{boxed::Box, vec};
            struct Pool {
                saved: Option<ObjectMemory<{ objects::OBJECTS }, { objects::RANGES }>>,
                _backing: Box<[u64]>,
                _serial: std::sync::MutexGuard<'static, ()>,
            }
            impl Drop for Pool {
                fn drop(&mut self) {
                    unsafe {
                        objects::with_memory(|m| *m = self.saved.take().unwrap());
                    }
                }
            }
            let serial = objects::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
            let saved = objects::with_memory(|m| {
                core::mem::replace(m, ObjectMemory::new(objects::NAMESPACE))
            });
            let mut backing = vec![0u64; (36 << 20) / 8].into_boxed_slice();
            let base = ((backing.as_mut_ptr() as u64) + ZERO_BYTES - 1) & !(ZERO_BYTES - 1);
            objects::add_ram(Range {
                address: base,
                bytes: 32 << 20,
            })
            .unwrap();
            let _pool = Pool {
                saved: Some(saved),
                _backing: backing,
                _serial: serial,
            };
            let source = RamBuffer::allocate(4, 8 << 20, ZERO_BYTES).unwrap();
            let mut victim = Some(RamBuffer::allocate(4, 8 << 20, ZERO_BYTES).unwrap());
            source.pointer().write(0x5a);
            source.pointer().add((8 << 20) - 1).write(0xa5);
            let plan = Layout::new(12 << 20, &[6 << 20], 4096).unwrap();
            assert_eq!(plan.backup_request().unwrap(), (20 << 20, ZERO_BYTES));
            let mut backup = None;
            let before = objects::with_memory(|m| m.stats(Tier::Ram));
            assert!(
                !plan.admit_backup(&mut backup).unwrap(),
                "scarce RAM defers park instead of failing its Instance"
            );
            assert!(backup.is_none());
            assert_eq!(objects::with_memory(|m| m.stats(Tier::Ram)), before);
            // Another original user still owns the victim. A refused retirement
            // cannot turn its bytes into an admission or a fabricated save fence.
            let lease = objects::with_memory(|m| m.pin(victim.as_ref().unwrap().object())).unwrap();
            assert!(objects::retire_buffer(&mut victim).is_err());
            assert!(victim.is_some());
            assert!(!plan.admit_backup(&mut backup).unwrap());
            assert!(objects::with_memory(|m| m.try_unpin(lease)).is_ok());
            objects::retire_buffer(&mut victim).unwrap();
            assert!(plan.admit_backup(&mut backup).unwrap());
            let id = backup.as_ref().unwrap().object();
            let charged = objects::free_bytes();
            assert!(plan.admit_backup(&mut backup).unwrap());
            assert_eq!(backup.as_ref().unwrap().object(), id);
            assert_eq!(objects::free_bytes(), charged);
            assert_eq!(source.pointer().read(), 0x5a);
            assert_eq!(source.pointer().add((8 << 20) - 1).read(), 0xa5);
            assert_eq!(
                objects::with_memory(|m| m.get(source.object()))
                    .unwrap()
                    .bytes,
                8 << 20
            );
            objects::retire_buffer(&mut backup).unwrap();
            let mut source = Some(source);
            objects::retire_buffer(&mut source).unwrap();
            assert_eq!(objects::free_bytes(), 32 << 20);
        }
    }
    #[test]
    fn retained_state_spans_are_the_moves_one_a_state_object_into_the_backup() {
        assert!(matches!(Layout::new(0, &[4096], 0), Err(Error::Invalid)));
        assert!(matches!(
            Layout::new(u64::MAX, &[4096], 0),
            Err(Error::Capacity)
        ));
        let plan = Layout::new(ZERO_BYTES + 4096, &[ZERO_BYTES], 0).unwrap();
        assert_eq!((plan.count, plan.copies), (2, 3));
        // Each span is one Move: its state object from 0, into the backup at
        // the span's offset; the spans tile the backup with no gap.
        let spans = &plan.spans[..plan.count];
        assert_eq!(
            (spans[0].slot, spans[0].offset, spans[0].bytes),
            (1, 0, ZERO_BYTES + 4096)
        );
        assert_eq!(
            (spans[1].slot, spans[1].offset, spans[1].bytes),
            (4, ZERO_BYTES + 4096, ZERO_BYTES)
        );
        assert_eq!(plan.bytes, 2 * ZERO_BYTES + 4096);
        // A directly mapped RAM pool stays in its original Object/Mapping;
        // only device-local state moves during a park or a retained wake.
        let ram = Layout::new(ZERO_BYTES, &[], 4096).unwrap();
        assert_eq!(
            (ram.count, ram.bytes, ram.copies),
            (2, ZERO_BYTES + 4096, 2)
        );
        assert_eq!((ram.spans[0].slot, ram.spans[1].slot), (1, 7));
        assert_eq!(
            ram.requests().collect::<alloc::vec::Vec<_>>(),
            alloc::vec![Ok((ZERO_BYTES, ZERO_BYTES)), Ok((4096, 4096))]
        );
    }
    #[test]
    fn a_kv_in_extents_parks_and_restores_one_move_an_extent() {
        use crate::memory::{Location, ObjectMemory, Range};
        let mut memory = ObjectMemory::<32, 32>::new(92);
        for tier in [Tier::Vram, Tier::Ram] {
            memory
                .add_range(
                    tier,
                    Range {
                        address: ZERO_BYTES,
                        bytes: 64 << 20,
                    },
                )
                .unwrap();
        }
        // VRAM free as 8 and 6 MiB holes: a 12 MiB KV in two extents.
        let hole = memory
            .allocate(Kind::Tensor, Tier::Vram, 8 << 20, ZERO_BYTES)
            .unwrap();
        let _neighbour = memory
            .allocate(Kind::Tensor, Tier::Vram, 2 << 20, ZERO_BYTES)
            .unwrap();
        let second = memory
            .allocate(Kind::Tensor, Tier::Vram, 6 << 20, ZERO_BYTES)
            .unwrap();
        let _rest = memory
            .allocate(Kind::Tensor, Tier::Vram, 48 << 20, ZERO_BYTES)
            .unwrap();
        memory.free(hole).unwrap();
        memory.free(second).unwrap();
        let kv =
            KvBacking::reserve(&mut memory, Tier::Vram, 12 << 20, ZERO_BYTES, 8192, 1).unwrap();
        let sizes: alloc::vec::Vec<u64> = kv.extents().iter().map(|e| e.bytes).collect();
        assert_eq!(sizes, [8 << 20, 4 << 20]);
        let local = memory
            .allocate(Kind::Program, Tier::Vram, 2 << 20, ZERO_BYTES)
            .unwrap();
        let metadata = memory
            .allocate(Kind::Tensor, Tier::Ram, 4096, 4096)
            .unwrap();
        let plan = Layout::new(2 << 20, &sizes, 4096).unwrap();
        let spans = &plan.spans[..plan.count];
        // The extents tile the KV's part of the backup, in VA order.
        assert_eq!(
            spans
                .iter()
                .map(|s| (s.slot, s.offset, s.bytes))
                .collect::<alloc::vec::Vec<_>>(),
            [
                (1, 0, 2 << 20),
                (4, 2 << 20, 8 << 20),
                (MAPS + 1, 10 << 20, 4 << 20),
                (7, 14 << 20, 4096)
            ]
        );
        // The restore's room check counts the KV's extents first, in their split.
        assert_eq!(
            plan.requests().collect::<alloc::vec::Vec<_>>(),
            [
                Ok((8 << 20, ZERO_BYTES)),
                Ok((4 << 20, ZERO_BYTES)),
                Ok((2 << 20, ZERO_BYTES)),
                Ok((4096, 4096))
            ]
        );
        let (bytes, alignment) = plan.backup_request().unwrap();
        let backup = memory
            .allocate(Kind::Tensor, Tier::Ram, bytes, alignment)
            .unwrap();
        let at = memory.get(backup).unwrap().location.address;
        let ids = |slot: usize| match slot {
            1 => Some(local),
            7 => Some(metadata),
            4 => Some(kv.extents()[0].id),
            s if s == kv_slot(1) => Some(kv.extents()[1].id),
            _ => None,
        };
        for direction in [Direction::Save, Direction::Restore] {
            let mut moves: [Option<crate::memory::Move>; SPANS] = [const { None }; SPANS];
            unsafe { plan.moves(&mut memory, &ids, backup, direction, &mut moves) }.unwrap();
            for (span, movement) in spans.iter().zip(&moves) {
                let movement = movement.as_ref().unwrap();
                let state = memory.get(ids(span.slot).unwrap()).unwrap().location;
                let place = Location {
                    tier: Tier::Ram,
                    address: at + span.offset,
                };
                let (from, to) = match direction {
                    Direction::Save => (state, place),
                    Direction::Restore => (place, state),
                };
                assert_eq!(
                    (
                        movement.object().location,
                        movement.object().bytes,
                        movement.destination()
                    ),
                    (from, span.bytes, to)
                );
            }
            assert!(moves[spans.len()..].iter().all(Option::is_none));
        }
        // Every pin the Moves took is returned.
        memory.free(backup).unwrap();
        memory.free(local).unwrap();
        kv.retire(&mut memory).ok().unwrap();
    }
}
