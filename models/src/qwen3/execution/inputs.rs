// SPDX-License-Identifier: MIT
//! One charged arena owns known prompts, private Memory pins, current model
//! argument views and canonical Commit scratch. No allocator or polling loop.
use super::{kv_error, qwen3};
use crate::qwen3_5::speculation::Speculation;
use core::{
    cell::{Cell, UnsafeCell},
    mem::{align_of, size_of, MaybeUninit},
    ptr, slice,
};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::page_tables::Mapping,
    memory::state::{
        commit_batch,
        kv::{KvReservation, ReservationSource},
        Commit, KvDemand, Version,
    },
    Error, Result, Work,
};
use qwen3::native::metadata::KvAssignment;
struct InputSlot {
    generation: u32,
    request: u32,
    prompt: u32,
    budget: u32,
    reservation: Option<KvReservation>,
    speculation: Cell<Speculation>,
}
impl InputSlot {
    const EMPTY: Self = Self {
        generation: 0,
        request: 0,
        prompt: 0,
        budget: 0,
        reservation: None,
        speculation: Cell::new(Speculation::EMPTY),
    };
}
/// Exact caller-charged arena, derived from admitted context/Request capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InputsLayout {
    /// Complete arena bytes, including non-Copy pins and CPU-only scratch.
    pub bytes: usize,
    words: usize,
    ids: usize,
    slots: usize,
    assignments: usize,
    commits: usize,
    count: usize,
    sequence: usize,
}
impl InputsLayout {
    /// Reserve no physical memory; size only the SAME owner's metadata arena.
    pub fn new(sequence: u32, count: usize) -> Result<Self> {
        if sequence == 0 || count == 0 || count > u32::MAX as usize {
            return Err(Error::Invalid);
        }
        let total = count
            .checked_mul(sequence as usize)
            .ok_or(Error::Capacity)?;
        let mut bytes = 0;
        fn place<T>(bytes: &mut usize, n: usize) -> Result<usize> {
            let at = bytes
                .checked_add(align_of::<T>() - 1)
                .ok_or(Error::Capacity)?
                & !(align_of::<T>() - 1);
            *bytes = at
                .checked_add(n.checked_mul(size_of::<T>()).ok_or(Error::Capacity)?)
                .ok_or(Error::Capacity)?;
            if *bytes > isize::MAX as usize {
                return Err(Error::Capacity);
            }
            Ok(at)
        }
        let words = place::<u32>(&mut bytes, total)?;
        let ids = place::<u32>(&mut bytes, total)?;
        let slots = place::<InputSlot>(&mut bytes, count)?;
        let assignments = place::<MaybeUninit<KvAssignment<'_>>>(&mut bytes, count)?;
        let commits = place::<Commit>(&mut bytes, count)?;
        Ok(Self {
            bytes,
            words,
            ids,
            slots,
            assignments,
            commits,
            count,
            sequence: sequence as usize,
        })
    }
}
/// Stable private arena and the one actual Memory reservation source.
pub struct Inputs<'a> {
    range: MappedRange<'a>,
    cpu: *mut u8,
    layout: InputsLayout,
    source: &'a mut dyn ReservationSource,
    assigned: usize,
    _exclusive: core::marker::PhantomData<&'a mut [u64]>,
}
impl<'a> Inputs<'a> {
    /// # Safety
    /// backing is the EXACT exclusive coherent CPU alias of range after its
    /// MMU fence, retained through Instance/Request/accepted-Step retirement.
    /// It is initially private untyped storage, with no live old reservations.
    /// source is the same initialized actual KV pool; no other arena writer or
    /// move may race its readers, including quarantine/recovery.
    pub unsafe fn after_mapping(
        range: MappedRange<'a>,
        backing: &'a mut [u64],
        sequence: u32,
        count: usize,
        source: &'a mut dyn ReservationSource,
    ) -> Result<Self> {
        let layout = InputsLayout::new(sequence, count)?;
        if layout.bytes as u64 > range.bytes()
            || backing
                .len()
                .checked_mul(8)
                .is_none_or(|n| n < layout.bytes)
            || backing.as_ptr() as usize
                % align_of::<InputSlot>()
                    .max(align_of::<KvAssignment<'_>>())
                    .max(align_of::<Commit>())
                != 0
        {
            return Err(Error::Invalid);
        }
        let cpu = backing.as_mut_ptr().cast::<u8>();
        for i in 0..count {
            cpu.add(layout.slots)
                .cast::<InputSlot>()
                .add(i)
                .write(InputSlot::EMPTY);
        }
        Ok(Self {
            range,
            cpu,
            layout,
            source,
            assigned: 0,
            _exclusive: core::marker::PhantomData,
        })
    }
    fn slots(&self) -> &[InputSlot] {
        unsafe { slice::from_raw_parts(self.cpu.add(self.layout.slots).cast(), self.layout.count) }
    }
    fn slot_mut(&mut self, i: usize) -> &mut InputSlot {
        unsafe { &mut *self.cpu.add(self.layout.slots).cast::<InputSlot>().add(i) }
    }
    pub(super) fn words(&self) -> &[u32] {
        unsafe {
            slice::from_raw_parts(
                self.cpu.add(self.layout.words).cast(),
                self.layout.count * self.layout.sequence,
            )
        }
    }
    /// The current target's staged input rows, independently of this movable
    /// broker. A peer reads only these cells, never the entire prompt arena.
    /// # Safety
    /// The exact Request remains reserved through the enclosing Step's drain.
    /// Its rows are staged before publication and cannot be changed by another
    /// target, restore, release or reservation until every peer has completed.
    pub(super) unsafe fn round_tokens(&self, work: Work) -> Result<&'a [UnsafeCell<u32>]> {
        let reservation = self.reservation(work)?;
        let end = work
            .position
            .checked_add(work.count)
            .ok_or(Error::Capacity)?;
        if work.count == 0 || end > reservation.capacity() || end as usize > self.layout.sequence {
            return Err(Error::Invalid);
        }
        let first = work.handle.slot as usize * self.layout.sequence + work.position as usize;
        Ok(slice::from_raw_parts(
            self.cpu
                .add(self.layout.words)
                .cast::<UnsafeCell<u32>>()
                .add(first),
            work.count as usize,
        ))
    }
    pub(super) fn mapping(&self) -> &'a Mapping {
        self.range.mapping()
    }
    pub(super) fn range(&self) -> MappedRange<'a> {
        self.range
    }
    pub(super) fn capacity(&self) -> usize {
        self.layout.count
    }
    pub(super) fn sequence(&self) -> usize {
        self.layout.sequence
    }
    pub(super) fn reserve(
        &mut self,
        w: Work,
        prompt: &[u32],
        budget: u32,
        vocab: u32,
    ) -> Result<()> {
        let i = w.handle.slot as usize;
        let slot = self.slots().get(i).ok_or(Error::Capacity)?;
        if slot.reservation.is_some() {
            return Err(Error::State);
        }
        if w.handle.generation == 0 || w.handle.generation <= slot.generation {
            return Err(Error::Stale);
        }
        if w.position != 0
            || w.request == 0
            || prompt.is_empty()
            || budget == 0
            || prompt.len() != w.count as usize
            || prompt
                .len()
                .checked_add(budget as usize)
                .is_none_or(|n| n > self.layout.sequence)
            || prompt.iter().any(|&t| t >= vocab)
        {
            return Err(Error::Invalid);
        }
        let demand = KvDemand::new(w.request, w.count, budget).map_err(kv_error)?;
        let reservation = self.source.reserve(w.handle, demand).map_err(kv_error)?;
        let ids = unsafe {
            slice::from_raw_parts_mut(
                self.cpu
                    .add(self.layout.ids)
                    .cast::<u32>()
                    .add(i * self.layout.sequence),
                reservation.capacity() as usize,
            )
        };
        reservation
            .write_slots(ids)
            .expect("Memory reservation demand fits the admitted context");
        unsafe {
            ptr::copy_nonoverlapping(
                prompt.as_ptr(),
                self.cpu
                    .add(self.layout.words)
                    .cast::<u32>()
                    .add(i * self.layout.sequence),
                prompt.len(),
            );
        }
        *self.slot_mut(i) = InputSlot {
            generation: w.handle.generation,
            request: w.request,
            prompt: w.count,
            budget,
            reservation: Some(reservation),
            speculation: Cell::new(Speculation::EMPTY),
        };
        Ok(())
    }
    pub(super) fn reservation(&self, w: Work) -> Result<&KvReservation> {
        let slot = self
            .slots()
            .get(w.handle.slot as usize)
            .ok_or(Error::Stale)?;
        if slot.generation != w.handle.generation || slot.request != w.request {
            return Err(Error::Stale);
        }
        slot.reservation.as_ref().ok_or(Error::Stale)
    }
    pub(super) fn prompt(&self, w: Work) -> Result<&[u32]> {
        self.reservation(w)?;
        let i = w.handle.slot as usize;
        Ok(&self.words()
            [i * self.layout.sequence..i * self.layout.sequence + self.slots()[i].prompt as usize])
    }
    pub(super) fn consumed(&self, w: Work) -> Result<&[u32]> {
        let r = self.reservation(w)?;
        let n = usize::try_from(r.version().position).map_err(|_| Error::Capacity)?;
        if n > r.capacity() as usize || n > self.layout.sequence {
            return Err(Error::State);
        }
        let start = w.handle.slot as usize * self.layout.sequence;
        Ok(&self.words()[start..start + n])
    }
    pub(super) fn speculation(&self, w: Work) -> Result<Speculation> {
        self.reservation(w)?;
        Ok(self.slots()[w.handle.slot as usize].speculation.get())
    }
    pub(super) fn set_speculation(&self, w: Work, state: Speculation) -> Result<()> {
        self.reservation(w)?;
        self.slots()[w.handle.slot as usize].speculation.set(state);
        Ok(())
    }
    pub(super) fn cached(&self, w: Work) -> Result<Option<u32>> {
        let reservation = self.reservation(w)?;
        if reservation.writer().is_some() || w.count != 1 {
            return Ok(None);
        }
        let token = self.speculation(w)?.cached(w.position, w.token);
        if token.is_some() && reservation.version().position <= u64::from(w.position) {
            return Err(Error::Stale);
        }
        Ok(token)
    }
    /// Stage a known decode input and its already fenced proposals into the
    /// Request's reserved token bank. Only Version.position exposes history.
    pub(super) fn stage_candidates(&self, w: Work, count: u32) -> Result<()> {
        self.validate_work(w)?;
        let mut state = self.speculation(w)?;
        let proposals = state.proposals(w.position, w.token);
        if count == 0
            || count as usize > 1 + proposals.len()
            || w.position
                .checked_add(count)
                .is_none_or(|end| end > self.reservation(w).unwrap().capacity())
        {
            return Err(Error::Invalid);
        }
        let start = w.handle.slot as usize * self.layout.sequence + w.position as usize;
        unsafe {
            let tokens = self.cpu.add(self.layout.words).cast::<u32>().add(start);
            tokens.write(w.token);
            ptr::copy_nonoverlapping(proposals.as_ptr(), tokens.add(1), count as usize - 1);
        }
        state.staged_at = w.position;
        state.staged = count;
        self.set_speculation(w, state)
    }
    pub(super) fn round_rows(&self, w: Work, quantum: u32) -> Result<u32> {
        let prompt = self.prompt(w)?;
        let slot = &self.slots()[w.handle.slot as usize];
        if w.count as usize != prompt.len()
            || quantum == 0
            || w.position
                >= slot
                    .prompt
                    .checked_add(slot.budget)
                    .ok_or(Error::Capacity)?
        {
            return Err(Error::Invalid);
        }
        Ok(if w.position < slot.prompt {
            quantum.min(slot.prompt - w.position)
        } else {
            1
        })
    }
    pub(super) fn needs_sample(&self, w: Work) -> Result<bool> {
        Ok(
            w.position.checked_add(w.count).ok_or(Error::Capacity)? as usize
                >= self.prompt(w)?.len(),
        )
    }
    pub(super) fn validate_work(&self, w: Work) -> Result<()> {
        let r = self.reservation(w)?;
        let prompt = self.prompt(w)?;
        let end = w.position.checked_add(w.count).ok_or(Error::Capacity)?;
        if w.count == 0
            || end > r.capacity()
            || ((w.position as usize) < prompt.len() && end as usize > prompt.len())
            || (w.position as usize >= prompt.len() && w.count != 1)
        {
            return Err(Error::Invalid);
        }
        if r.writer().is_some() || r.version().position != u64::from(w.position) {
            return Err(Error::Stale);
        }
        Ok(())
    }
    pub(super) fn release(&mut self, w: Work) -> Result<()> {
        self.reservation(w)?;
        if self
            .assignments()
            .iter()
            .any(|a| a.reservation().handle() == w.handle)
        {
            return Err(Error::State);
        }
        let r = self
            .slot_mut(w.handle.slot as usize)
            .reservation
            .take()
            .unwrap();
        match self.source.release(r) {
            Ok(()) => Ok(()),
            Err((error, r)) => {
                self.slot_mut(w.handle.slot as usize).reservation = Some(r);
                Err(kv_error(error))
            }
        }
    }
    /// No live/accepted current Program may borrow these CPU view records.
    pub(super) unsafe fn clear_assignments(&mut self) {
        for i in 0..self.assigned {
            self.cpu
                .add(self.layout.assignments)
                .cast::<KvAssignment<'a>>()
                .add(i)
                .drop_in_place();
        }
        self.assigned = 0;
    }
    pub(super) unsafe fn prepare_assignments(
        &mut self,
        work: &[Work],
        kv: MappedRange<'a>,
    ) -> Result<&'a [KvAssignment<'a>]> {
        if self.assigned != 0
            || kv.mapping().object() != self.source.object()
            || work.len() > self.layout.count
        {
            return Err(Error::State);
        }
        for w in work {
            self.validate_work(*w)?;
        }
        for w in work {
            let i = w.handle.slot as usize;
            let slot: &'a InputSlot = &*self.cpu.add(self.layout.slots).cast::<InputSlot>().add(i);
            let r = slot.reservation.as_ref().unwrap();
            let ids = &*ptr::slice_from_raw_parts(
                self.cpu
                    .add(self.layout.ids)
                    .cast::<u32>()
                    .add(i * self.layout.sequence),
                r.capacity() as usize,
            );
            let a = match KvAssignment::from_memory(r, ids, kv) {
                Ok(a) => a,
                Err(_) => {
                    self.clear_assignments();
                    return Err(Error::Invalid);
                }
            };
            self.cpu
                .add(self.layout.assignments)
                .cast::<KvAssignment<'a>>()
                .add(self.assigned)
                .write(a);
            self.assigned += 1;
        }
        Ok(slice::from_raw_parts(
            self.cpu.add(self.layout.assignments).cast(),
            self.assigned,
        ))
    }
    pub(super) fn assignments(&self) -> &[KvAssignment<'a>] {
        unsafe {
            slice::from_raw_parts(self.cpu.add(self.layout.assignments).cast(), self.assigned)
        }
    }
    /// Source history must be the known-owned prompt, never this Step's output.
    pub(super) unsafe fn restore(
        &self,
        w: Work,
        version: &Version,
        done: &modelos_core::model::program::CompletedStep<'_>,
    ) -> Result<()> {
        let prompt = self.prompt(w)?;
        let n = usize::try_from(version.position).map_err(|_| Error::Capacity)?;
        if n > prompt.len()
            || version.history[1] != (if n == 0 { -1 } else { prompt[n - 1] as i32 })
            || version.history[0] != (if n < 2 { -1 } else { prompt[n - 2] as i32 })
        {
            return Err(Error::Invalid);
        }
        self.reservation(w)?
            .restore_after_fence(done, version)
            .map_err(kv_error)?;
        self.set_speculation(w, Speculation::EMPTY)
    }
    /// Publish only the target's accepted input prefix, after every pass of
    /// the enclosing Step (including selected state copies) really fenced.
    pub(super) unsafe fn commit_work(
        &mut self,
        done: &modelos_core::model::program::CompletedStep<'_>,
        work: &[Work],
        keeps: &[u32],
    ) -> Result<()> {
        if work.len() != self.assigned
            || (!keeps.is_empty() && keeps.len() != work.len())
        {
            return Err(Error::State);
        }
        if work.is_empty() {
            return Ok(());
        }
        let records = self.cpu.add(self.layout.commits).cast::<Commit>();
        for (i, (w, a)) in work.iter().zip(self.assignments()).enumerate() {
            if a.reservation().handle() != w.handle
                || a.reservation().request() != w.request
                || a.reservation().version().position != u64::from(w.position)
            {
                return Err(Error::Stale);
            }
            let prompt = self.prompt(*w)?;
            if w.position as usize >= prompt.len() {
                if w.count == 1 {
                    self.cpu
                        .add(self.layout.words)
                        .cast::<u32>()
                        .add(w.handle.slot as usize * self.layout.sequence + w.position as usize)
                        .write(w.token);
                } else {
                    let staged = self.speculation(*w)?;
                    if staged.staged_at != w.position || staged.staged != w.count {
                        return Err(Error::Stale);
                    }
                }
            }
            let tokens = slice::from_raw_parts(
                self.cpu
                    .add(self.layout.words)
                    .cast::<i32>()
                    .add(w.handle.slot as usize * self.layout.sequence + w.position as usize),
                w.count as usize,
            );
            let keep = keeps.get(i).copied().unwrap_or(w.count);
            let record = a
                .reservation()
                .commit_item(done.id(), tokens, keep)
                .map_err(kv_error)?;
            records.add(i).write(record);
        }
        let rc = commit_batch(records, self.assigned as u32);
        if rc != 0 {
            return Err(Error::Engine);
        }
        for a in self.assignments() {
            a.reservation()
                .release_writer_after_fence(done.id())
                .map_err(kv_error)?;
        }
        Ok(())
    }
}
