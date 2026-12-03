// SPDX-License-Identifier: MIT
//! One charged arena owns known prompts, private Memory pins, current model
//! argument views and canonical Commit scratch. No allocator or polling loop.
use super::qwen3;
use crate::qwen3_5::speculation::Speculation;
use core::{
    cell::{Cell, UnsafeCell},
    mem::{align_of, size_of, MaybeUninit},
    ptr, slice,
};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    memory::state::{
        commit_batch,
        kv::{KvPool, KvReservation},
        Commit, KvDemand,
    },
    memory::ObjectMemory,
    platform::objects,
    Error, Result, Work,
};
use qwen3::native::metadata::KvAssignment;
struct InputSlot {
    prompt: u32,
    reservation: Option<KvReservation>,
    speculation: Cell<Speculation>,
    outcome: Cell<modelos_core::engine::policy::DraftOutcome>,
}
impl InputSlot {
    const EMPTY: Self = Self {
        prompt: 0,
        reservation: None,
        speculation: Cell::new(Speculation::EMPTY),
            outcome: Cell::new(modelos_core::engine::policy::abi::Drafts::EMPTY.outcome),
    };
}
/// Exact caller-charged arena, derived from admitted context/Request capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InputsLayout {
    /// Complete arena bytes, including non-Copy pins and CPU-only scratch.
    pub bytes: usize,
    words: usize,
    pub(super) ids: usize,
    wide: usize,
    slots: usize,
    assignments: usize,
    commits: usize,
    count: usize,
    sequence: usize,
}
impl InputsLayout {
    /// Reserve no physical memory; size only the SAME owner's metadata arena.
    pub fn new(sequence: u32, count: usize) -> Result<Self> {
        let total = count * sequence as usize;
        let mut bytes = 0;
        fn place<T>(bytes: &mut usize, n: usize) -> Result<usize> {
            super::activation::append(bytes, n, size_of::<T>(), align_of::<T>())
        }
        let words = place::<u32>(&mut bytes, total)?;
        let ids = place::<u32>(&mut bytes, total)?;
        let wide = place::<u64>(&mut bytes, total)?;
        let slots = place::<InputSlot>(&mut bytes, count)?;
        let assignments = place::<MaybeUninit<KvAssignment<'_>>>(&mut bytes, count)?;
        let commits = place::<Commit>(&mut bytes, count)?;
        Ok(Self {
            bytes,
            words,
            ids,
            wide,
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
    // Retain this arena's MMU-fenced Mapping borrow through its readers.
    pub(super) range: MappedRange<'a>,
    cpu: *mut u8,
    pub(super) layout: InputsLayout,
    // Reborrow original owner storage only during serialized pool operations.
    pool: *mut KvPool<{ objects::RANGES }>,
    memory: *mut ObjectMemory<{ objects::OBJECTS }, { objects::RANGES }>,
    assigned: usize,
    index_table: Cell<Option<(u32, u64)>>,
    _exclusive: core::marker::PhantomData<&'a mut [u64]>,
}
impl<'a> Inputs<'a> {
    /// # Safety
    /// backing is the EXACT exclusive coherent CPU alias of range after its
    /// MMU fence, retained through Instance/Request/accepted-Step retirement.
    /// It is initially private untyped storage, with no live old reservations.
    /// pool is the original stable KV pool after initialization/MMU/visibility
    /// fences. Both pool and memory stay live at those addresses through all
    /// Instance/Request/accepted-Step readers.
    /// Only the serialized owner accesses them; no concurrent/reentrant table
    /// access, arena writer, move or reset may race these readers.
    pub unsafe fn after_mapping(
        range: MappedRange<'a>,
        backing: &'a mut [u64],
        sequence: u32,
        count: usize,
        pool: *mut KvPool<{ objects::RANGES }>,
        memory: *mut ObjectMemory<{ objects::OBJECTS }, { objects::RANGES }>,
    ) -> Result<Self> {
        let layout = InputsLayout::new(sequence, count)?;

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
            pool, memory,
            assigned: 0,
            index_table: Cell::new(None),
            _exclusive: core::marker::PhantomData,
        })
    }
    fn slots(&self) -> &[InputSlot] {
        unsafe { slice::from_raw_parts(self.cpu.add(self.layout.slots).cast(), self.layout.count) }
    }
    fn slot_mut(&mut self, i: usize) -> &mut InputSlot {
        unsafe { &mut *self.cpu.add(self.layout.slots).cast::<InputSlot>().add(i) }
    }
    /// First prompt-bank word of this Request's slot.
    pub(super) fn bank(&self, w: Work) -> usize {
        w.handle.slot as usize * self.layout.sequence
    }
    fn word_ptr<T>(&self, at: usize) -> *mut T {
        unsafe { self.cpu.add(self.layout.words).cast::<T>().add(at) }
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
    pub(super) unsafe fn round_tokens(&self, work: Work) -> &'a [UnsafeCell<u32>] {
        slice::from_raw_parts(
            self.word_ptr::<UnsafeCell<u32>>(self.bank(work) + work.position as usize),
            work.count as usize,
        )
    }

    pub(super) fn reserve(&mut self, w: Work, prompt: &[u32], budget: u32) -> Result<()> {
        let i = w.handle.slot as usize;

        let demand = KvDemand { request: w.request, tokens: w.count + budget };
        let reservation = unsafe { &mut *self.pool }.reserve(unsafe { &mut *self.memory }, w.handle, demand)?;
        // The pool initialization fenced before this exclusive fresh Version.
        unsafe { reservation.initialize_after_fence() };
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
        for (n, &id) in ids.iter().enumerate() {
            unsafe { self.cpu.add(self.layout.wide).cast::<u64>().add(i * self.layout.sequence + n).write(u64::from(id)); }
        }
        unsafe {
            ptr::copy_nonoverlapping(prompt.as_ptr(), self.word_ptr(self.bank(w)), prompt.len());
        }
        *self.slot_mut(i) = InputSlot {
            prompt: w.count,
            reservation: Some(reservation),
            speculation: Cell::new(Speculation::EMPTY),
            outcome: Cell::new(modelos_core::engine::policy::abi::Drafts::EMPTY.outcome),
        };
        Ok(())
    }
    /// Reservation-native ABI views are built once and retained by this arena's Mapping.
    /// A single Request publishes its whole reserved view once; subsequent rounds
    /// refresh current row indices. Multiple Requests need the kernel's compact CSR table.
    pub(super) fn index_copies<'s>(
        &'s self, work: &'s [Work], destination: u64, width: u32,
        counts: impl Iterator<Item = u32> + 's,
    ) -> impl Iterator<Item = modelos_core::gpu::program::CopyOperands> + 's {
        let retained = work.len() == 1 && self.index_table.get() == Some((work[0].handle.slot, destination));
        let mut offset = 0;
        work.iter().zip(counts).map(move |(w, count)| {
            let start = if retained { u64::from(w.position) * u64::from(width) } else { 0 };
            let count = if work.len() == 1 { if retained { w.count } else { self.reservation(*w).capacity() } } else { count };
            let bank = if width == 8 { self.layout.wide } else { self.layout.ids };
            let copy = modelos_core::gpu::program::CopyOperands {
                source: self.range.address() + bank as u64 + self.bank(*w) as u64 * u64::from(width) + start,
                destination: destination + offset + start, bytes: count.max(1) * width,
            };
            offset += u64::from(count * width);
            copy
        })
    }
    pub(super) fn retain_indices(&self, work: &[Work], destination: u64) {
        self.index_table.set((work.len() == 1).then(|| (work[0].handle.slot, destination)));
    }
    pub(super) fn reservation(&self, w: Work) -> &KvReservation {
        self.slots()[w.handle.slot as usize]
            .reservation
            .as_ref()
            .unwrap()
    }
    pub(super) fn prompt(&self, w: Work) -> &[u32] {
        let i = w.handle.slot as usize;
        &self.words()[i * self.layout.sequence..i * self.layout.sequence + self.slots()[i].prompt as usize]
    }
    pub(super) fn consumed(&self, w: Work) -> Result<&[u32]> {
        let r = self.reservation(w);
        let n = usize::try_from(r.version().position).map_err(|_| Error::Capacity)?;

        let start = self.bank(w);
        Ok(&self.words()[start..start + n])
    }
    pub(super) fn speculation(&self, w: Work) -> Speculation {
        self.slots()[w.handle.slot as usize].speculation.get()
    }
    pub(super) fn set_speculation(&self, w: Work, state: Speculation) {
        self.slots()[w.handle.slot as usize].speculation.set(state);
    }
    pub(super) fn outcome(&self, w: Work) -> &Cell<modelos_core::engine::policy::DraftOutcome> {
        &self.slots()[w.handle.slot as usize].outcome
    }
    /// Stage a known decode input and its already fenced proposals into the
    /// Request's reserved token bank. Only Version.position exposes history.
    pub(super) fn stage_candidates(&self, w: Work, count: u32) {
        let state = self.speculation(w);
        let proposals = state.proposals(w.position, w.token);

        unsafe {
            let tokens = self.word_ptr::<u32>(self.bank(w) + w.position as usize);
            tokens.write(w.token);
            ptr::copy_nonoverlapping(proposals.as_ptr(), tokens.add(1), count as usize - 1);
        }
    }
    pub(super) fn release(&mut self, w: Work) -> Result<()> {
        self.index_table.set(None);
        let r = self
            .slot_mut(w.handle.slot as usize)
            .reservation
            .take()
            .unwrap();
        match unsafe { &mut *self.pool }.release(unsafe { &mut *self.memory }, r) {
            Ok(()) => {
                *self.slot_mut(w.handle.slot as usize) = InputSlot::EMPTY;
                Ok(())
            },
            Err((error, r)) => {
                self.slot_mut(w.handle.slot as usize).reservation = Some(r);
                Err(error.into())
            }
        }
    }
    /// No live/accepted current Program may borrow these CPU view records.
    pub(super) unsafe fn clear_assignments(&mut self) {
        self.assigned = 0;
    }
    pub(super) unsafe fn slot_ids(&self, w: Work) -> &'a [u32] {
        unsafe { slice::from_raw_parts(
            self.cpu.add(self.layout.ids).cast::<u32>().add(w.handle.slot as usize * self.layout.sequence),
            self.reservation(w).capacity() as usize,
        ) }
    }
    pub(super) unsafe fn prepare_assignments(
        &mut self,
        work: &[Work],
        kv: MappedRange<'a>,
    ) -> &'a [KvAssignment<'a>] {
        for w in work {
            let i = w.handle.slot as usize;
            let slot: &'a InputSlot = &*self.cpu.add(self.layout.slots).cast::<InputSlot>().add(i);
            let r = slot.reservation.as_ref().unwrap();
            let a = KvAssignment::from_memory(r, self.slot_ids(*w), kv);
            self.cpu
                .add(self.layout.assignments)
                .cast::<KvAssignment<'a>>()
                .add(self.assigned)
                .write(a);
            self.assigned += 1;
        }
        slice::from_raw_parts(
            self.cpu.add(self.layout.assignments).cast(),
            self.assigned,
        )
    }
    pub(super) fn assignments(&self) -> &[KvAssignment<'a>] {
        unsafe {
            slice::from_raw_parts(self.cpu.add(self.layout.assignments).cast(), self.assigned)
        }
    }
    /// Publish only the target's accepted input prefix, after every pass of
    /// the enclosing Step (including selected state copies) really fenced.
    pub(super) unsafe fn commit_work(
        &mut self,
        done: &modelos_core::model::program::CompletedStep<'_>,
        work: &[Work],
        keeps: &[u32],
    ) {
        if work.is_empty() {
            return;
        }
        let records = self.cpu.add(self.layout.commits).cast::<Commit>();
        for (i, (w, a)) in work.iter().zip(self.assignments()).enumerate() {
            let prompt = self.prompt(*w);
            if w.position as usize >= prompt.len() {
                if w.count == 1 {
                    self.word_ptr::<u32>(self.bank(*w) + w.position as usize)
                        .write(w.token);
                }
            }
            let tokens = slice::from_raw_parts(
                self.word_ptr::<i32>(self.bank(*w) + w.position as usize),
                w.count as usize,
            );
            let keep = keeps.get(i).copied().unwrap_or(w.count);
            let record = a
                .reservation()
                .commit_item(done, tokens, keep);
            records.add(i).write(record);
        }
        commit_batch(records, self.assigned as u32);
        for a in self.assignments() {
            a.reservation()
                .release_writer_after_fence();
        }
    }
}
