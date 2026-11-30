// SPDX-License-Identifier: MIT
//! Charged RAM views for conversation running state. The existing owner
//! allocates/maps storage and posts the common CopyPlan on its actual Step.
use super::{CheckpointPolicy, Model};
use crate::flash::runtime::{
    composition::Span,
    native_frame::{append, array, range},
    MAX_REQUESTS,
};
use core::{alloc::Layout, cell::UnsafeCell};
use modelos_core::{
    gpu::{self, page_tables::Mapping},
    image::BankBinding,
    memory::{
        state::transfer::{CopyPlan, Direction, MappedRange},
        Region,
    },
    Error, Result,
};

#[derive(Clone, Copy, Default)]
struct Slot {
    count: Span,
    tokens: Span,
    regions: Span,
    payload: Span,
}
#[derive(Clone, Copy, Default)]
struct Live {
    count: Span,
    tokens: Span,
}
#[derive(Clone, Copy)]
pub(crate) struct ConversationLayout {
    pub storage: Layout,
    pub capacity: u64,
    #[cfg(test)]
    pub payload_bytes: u64,
    pub banks: u32,
    metadata_bytes: usize,
    region_count: u32,
    slot_count: usize,
    slots: [Slot; Self::MAX_SLOTS],
    live: [Live; MAX_REQUESTS],
}
impl ConversationLayout {
    // Source checkpoint_at saves first, then applies the six-entry policy.
    #[cfg(test)]
    pub const SLOTS: usize = CheckpointPolicy::<usize>::CAPACITY + 1;
    const MAX_SLOTS: usize = CheckpointPolicy::<usize>::CAPACITY - 1 + 2 * MAX_REQUESTS;
    pub fn slots(&self) -> usize {
        self.slot_count
    }

    pub fn new(model: &Model<'_>) -> Result<Self> {
        let (region_count, payload_bytes) = model.running_space()?;
        let capacity = model.image().description().context;
        let banks = model.live().slots.count;
        if banks == 0 || banks as usize > MAX_REQUESTS {
            return Err(Error::Capacity);
        }
        let mut storage = Layout::from_size_align(0, 256).map_err(|_| Error::Capacity)?;
        // Six main checkpoints, one best key for every other bank, and a
        // distinct pending save per bank. One bank keeps the original seven.
        let slot_count = CheckpointPolicy::<usize>::CAPACITY - 1 + 2 * banks as usize;
        let mut slots = [Slot::default(); Self::MAX_SLOTS];
        for slot in &mut slots[..slot_count] {
            slot.count = append(&mut storage, Layout::new::<u64>())?;
            slot.tokens = append(&mut storage, array::<u32>(capacity)?)?;
            slot.regions = append(&mut storage, array::<Region>(u64::from(region_count))?)?;
        }
        // BSlot::ids is independent of the reusable Request and the main
        // session's checkpoint vectors. These keys have no snapshot payload.
        let mut live = [Live::default(); MAX_REQUESTS];
        for key in &mut live[..banks as usize] {
            key.count = append(&mut storage, Layout::new::<u64>())?;
            key.tokens = append(&mut storage, array::<u32>(capacity)?)?;
        }
        storage = storage.pad_to_align();
        let metadata_bytes = storage.size();
        for slot in &mut slots[..slot_count] {
            slot.payload = append(&mut storage, array::<u8>(payload_bytes)?)?;
        }
        Ok(Self {
            storage: storage.pad_to_align(),
            capacity,
            #[cfg(test)]
            payload_bytes,
            banks,
            metadata_bytes,
            region_count,
            slot_count,
            slots,
            live,
        })
    }
    /// # Safety
    /// As for ConversationFrame::initialize: these are the same exclusive,
    /// charged and fenced CPU/RAM aliases, retained through all consumers.
    pub unsafe fn initialize<'a>(
        self,
        cpu: &'a mut [u8],
        mapped: MappedRange<'a>,
    ) -> Result<ConversationFrame<'a>> {
        ConversationFrame::initialize(self, cpu, mapped)
    }
}

/// Metadata is prepared on CPU; payloads remain unreadable as snapshots until
/// their exact producing copy completed. No policy entry is published here.
#[derive(Clone, Copy)]
pub(crate) struct ConversationFrame<'a> {
    layout: ConversationLayout,
    cpu: &'a [UnsafeCell<u8>],
    mapped: MappedRange<'a>,
}
/// A checked CPU key append, retained only across Memory's synchronous
/// Commit. This is metadata, with no state/transfer completion authority.
pub(super) struct LiveAppend<'a> {
    destination: &'a mut [u32],
    inputs: &'a [u32],
    count: &'a mut u64,
    end: u64,
}
impl LiveAppend<'_> {
    pub(super) fn publish(self) {
        self.destination.copy_from_slice(self.inputs);
        *self.count = self.end;
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
    }
}
impl<'a> ConversationFrame<'a> {
    /// # Safety
    /// CPU storage and mapped RAM are the same exclusive charged allocation,
    /// MMU-fenced and retained through all consumers, including cancellation.
    /// All earlier users have drained. Payload initialization is the save Op's
    /// job; this constructor clears only the bounded metadata prefix.
    /// The layout is the unmodified result for the Model using these views.
    pub unsafe fn initialize(
        layout: ConversationLayout,
        cpu: &'a mut [u8],
        mapped: MappedRange<'a>,
    ) -> Result<Self> {
        if cpu.len() != layout.storage.size() || cpu.as_ptr() as usize % layout.storage.align() != 0
        {
            return Err(Error::Invalid);
        }
        let mapped = range(
            mapped,
            Span {
                offset: 0,
                bytes: layout.storage.size() as u64,
            },
        )?;
        core::ptr::write_bytes(cpu.as_mut_ptr(), 0, layout.metadata_bytes);
        Ok(Self {
            layout,
            cpu: core::slice::from_raw_parts(cpu.as_ptr().cast(), cpu.len()),
            mapped,
        })
    }
    pub fn layout(&self) -> ConversationLayout {
        self.layout
    }
    pub fn payload(&self, slot: usize) -> Result<MappedRange<'a>> {
        range(self.mapped, self.slot(slot)?.payload)
    }
    fn slot(&self, index: usize) -> Result<Slot> {
        self.layout.slots[..self.layout.slot_count]
            .get(index)
            .copied()
            .ok_or(Error::Invalid)
    }
    /// Stage immutable dependency tokens before an actual save. This alone
    /// neither initializes its payload nor makes it eligible for the policy.
    /// # Safety
    /// All prior users/immutable borrows of this slot have ended. The input
    /// does not overlap its destination. Retain these records and the frame
    /// through every consuming copy and retained checkpoint/restore.
    #[cfg(test)]
    pub unsafe fn stage(&self, slot: usize, tokens: &[u32]) -> Result<()> {
        self.stage_parts(slot, tokens, &[])
    }
    /// # Safety
    /// As for stage: both input spans are disjoint from the unretained slot.
    pub(super) unsafe fn stage_parts(
        &self,
        slot: usize,
        prefix: &[u32],
        inputs: &[u32],
    ) -> Result<()> {
        let slot = self.slot(slot)?;
        let count = prefix
            .len()
            .checked_add(inputs.len())
            .ok_or(Error::Capacity)?;
        if count as u64 > self.layout.capacity {
            return Err(Error::Invalid);
        }
        let base = self.cpu.as_ptr().cast::<u8>().cast_mut();
        let destination = base.add(slot.tokens.offset as usize).cast::<u32>();
        core::ptr::copy_nonoverlapping(prefix.as_ptr(), destination, prefix.len());
        core::ptr::copy_nonoverlapping(
            inputs.as_ptr(),
            destination.add(prefix.len()),
            inputs.len(),
        );
        base.add(slot.count.offset as usize)
            .cast::<u64>()
            .write(count as u64);
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        Ok(())
    }
    /// # Safety
    /// The bank's earlier live-key readers drained. The source sequence does
    /// not overlap this independent token record; retain the charged frame.
    pub(super) unsafe fn stage_live(&self, bank: u32, tokens: &[u32]) -> Result<()> {
        let key = self.live_slot(bank)?;
        self.stage_tokens(key.count, key.tokens, tokens)
    }
    /// # Safety
    /// The bank's frozen prefix has no outstanding readers/writers. Inputs
    /// are a disjoint retained frame slice through this append's publication.
    /// Only the exact successful Memory Commit authorizes publishing it.
    pub(super) unsafe fn append_live(
        &self,
        bank: u32,
        position: usize,
        inputs: &'a [u32],
    ) -> Result<LiveAppend<'a>> {
        let key = self.live_slot(bank)?;
        if self.live_tokens(bank)?.len() != position {
            return Err(Error::Stale);
        }
        let end = position.checked_add(inputs.len()).ok_or(Error::Capacity)?;
        if end as u64 > self.layout.capacity {
            return Err(Error::Capacity);
        }
        let base = self.cpu.as_ptr().cast::<u8>().cast_mut();
        Ok(LiveAppend {
            destination: core::slice::from_raw_parts_mut(
                base.add(key.tokens.offset as usize)
                    .cast::<u32>()
                    .add(position),
                inputs.len(),
            ),
            inputs,
            count: &mut *base.add(key.count.offset as usize).cast::<u64>(),
            end: end as u64,
        })
    }
    fn live_slot(&self, bank: u32) -> Result<Live> {
        if bank >= self.layout.banks {
            return Err(Error::Invalid);
        }
        Ok(self.layout.live[bank as usize])
    }
    unsafe fn stage_tokens(&self, count: Span, cells: Span, tokens: &[u32]) -> Result<()> {
        if tokens.len() as u64 > self.layout.capacity {
            return Err(Error::Invalid);
        }
        let base = self.cpu.as_ptr().cast::<u8>().cast_mut();
        core::ptr::copy_nonoverlapping(
            tokens.as_ptr(),
            base.add(cells.offset as usize).cast(),
            tokens.len(),
        );
        base.add(count.offset as usize)
            .cast::<u64>()
            .write(tokens.len() as u64);
        core::sync::atomic::fence(core::sync::atomic::Ordering::SeqCst);
        Ok(())
    }
    /// Immutable CPU dependency records, without a payload-readiness claim.
    /// # Safety
    /// Metadata publication has fenced and every writer/reset to this slot
    /// remains excluded until the returned borrow ends.
    pub unsafe fn tokens(&self, slot: usize) -> Result<&'a [u32]> {
        let slot = self.slot(slot)?;
        self.token_slice(slot.count, slot.tokens)
    }
    /// # Safety
    /// As for tokens: no live-key rewrite while this borrow is retained.
    pub(super) unsafe fn live_tokens(&self, bank: u32) -> Result<&'a [u32]> {
        let key = self.live_slot(bank)?;
        self.token_slice(key.count, key.tokens)
    }
    unsafe fn token_slice(&self, count: Span, cells: Span) -> Result<&'a [u32]> {
        let base = self.cpu.as_ptr().cast::<u8>();
        let count = base
            .add(count.offset as usize)
            .cast::<u64>()
            .read_volatile();
        if count > self.layout.capacity {
            return Err(Error::Invalid);
        }
        Ok(core::slice::from_raw_parts(
            base.add(cells.offset as usize).cast(),
            count as usize,
        ))
    }
    /// # Safety
    /// Source state/metadata are frozen at this token count, or this exact
    /// payload's prior save fenced for Restore. The restore destination's
    /// positional K/V must still hold these tokens; it is absent from this
    /// payload. Earlier Region/Plan readers
    /// of this slot drained. Keep all Objects/mappings through the actual Op.
    /// A returned plan is not a copy completion, Commit or Version receipt.
    pub unsafe fn plan<'p>(
        &'p self,
        model: &Model<'_>,
        slot: usize,
        bank: &'p BankBinding<'p>,
        live: &'p [&'p Mapping],
        direction: Direction,
    ) -> gpu::Result<CopyPlan<'p>> {
        let position = self.tokens(slot).map_err(|_| gpu::Error::Invalid)?.len() as u64;
        let fields = self.slot(slot).map_err(|_| gpu::Error::Invalid)?;
        let regions = core::slice::from_raw_parts_mut(
            self.cpu
                .as_ptr()
                .cast::<u8>()
                .add(fields.regions.offset as usize)
                .cast_mut()
                .cast::<Region>(),
            self.layout.region_count as usize,
        );
        model.conversation_copy(
            position,
            bank,
            regions,
            live,
            self.payload(slot).map_err(|_| gpu::Error::Invalid)?,
            direction,
        )
    }
}

#[cfg(test)]
#[path = "checkpoint_frame_tests.rs"]
mod tests;
