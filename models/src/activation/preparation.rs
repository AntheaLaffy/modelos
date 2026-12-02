// SPDX-License-Identifier: MIT
//! Model ownership adapter for the activation owner's charged preparation.
//!
//! The CPU aliases point into C7-owned retained RAM. `BindingSlots` keeps the
//! corresponding Mapping values, not references to these wrapper values, so
//! moving this adapter does not create a self-reference.
extern crate alloc;
use alloc::vec::Vec;
use core::{alloc::Layout, cell::UnsafeCell};
use modelos_core::{
    gpu::{
        self,
        entry::DriverWindows,
        launch::LocalStorage,
        program::{
            CopySlot, RecordedProgram, RelocationSlot, StagingLayout, Storage,
            TemplateStorage, Timing,
        },
    },
    memory::state::transfer::MappedRange,
    model::{
        graph::TemplateKey,
        program::{install, BindingSlots, InstalledProgram, SlotLease},
        PreparationHandoff, PreparationLayout, PreparationSlot, PreparationSlotLayout, PREPARATION_SLOTS,
    },
    Error, Result,
};

fn region(bytes: u64, alignment: usize) -> Result<Layout> {
    let bytes = usize::try_from(bytes).map_err(|_| Error::Capacity)?;
    Layout::from_size_align(bytes, alignment).map_err(|_| Error::Capacity)
}

/// Fixed Program geometry for one architecture-declared recording. The caller
/// supplies the exact row-table capacity; physical coallocation, tiers and
/// retained Objects remain properties of the activation owner.
pub(crate) fn preparation_layout(
    staging: StagingLayout,
    row_bytes: u64,
    output_rows: u32,
    extra_bytes: u64,
) -> Result<PreparationLayout> {
    let extra_bytes = extra_bytes.max(StepStorage::new::<()>(1).bytes as u64);
    let descriptors = u64::try_from(staging.descriptors).map_err(|_| Error::Capacity)?;
    let push_words = u64::try_from(staging.push_words).map_err(|_| Error::Capacity)?;
    let push = push_words * 4;
    let relocation_count = staging.relocation_slots().map_err(|_| Error::Capacity)? + 1;
    let relocations =
        Layout::array::<RelocationSlot>(relocation_count).map_err(|_| Error::Capacity)?;
    let slot = PreparationSlotLayout {
        rows: region(row_bytes, 16)?,
        descriptor_source: region(descriptors, 256)?,
        descriptors: region(descriptors, 256)?,
        push: region(push, 4)?,
        readback: region(u64::from(output_rows) * 8, 8)?,
        signal: region(4, 4)?,
        relocations: relocations,
        extra: region(extra_bytes, 16)?,
    };
    Ok(PreparationLayout {
        template_descriptors: region(descriptors, 256)?,
        template_push: region(push, 4)?,
        template_relocations: relocations,
        slots: [Some(slot), Some(slot)],
        worker_copy_max: 0,
    })
}

/// Stable owner frame for one charged fixed-Program preparation.
///
/// The activation Context owns this value outside the movable compiler.
/// A bound Program borrows the installed entry and the leased slot here
/// through its device fence.
pub struct Preparation<'a> {
    pub(crate) image: modelos_core::resources::ObjectId,
    template: UnsafeCell<Option<TemplateStorage<'a>>>,
    template_memory: (*mut [u8], *mut [u32], *mut [RelocationSlot]),
    slots: BindingSlots<'a>,
    aliases: [UnsafeCell<Option<PreparationSlot<'a>>>; PREPARATION_SLOTS],
    // Entries consume disjoint prefixes of the one charged arena. Its byte
    // capacity bounds retention; no geometry allocates another command arena.
    pub(crate) cache: UnsafeCell<Vec<(TemplateKey, InstalledProgram<'a>, Vec<crate::qwen3_5::workspace::Layout>)>>,
}

/// Regions owned by a prepared Program.
pub(crate) struct StepStorage {
    pub nodes: usize,
    pub frame: usize,
    pub bytes: usize,
}
impl StepStorage {
    pub(crate) fn new<T>(nodes: usize) -> Self {
        fn add(at: &mut usize, bytes: usize, alignment: usize) -> usize {
            let start = (*at + alignment - 1) & !(alignment - 1);
            *at = start + bytes;
            start
        }
        let mut at = Timing::BYTES as usize;
        let node_at = add(
            &mut at,
            nodes * core::mem::size_of::<modelos_core::step::Node>(),
            core::mem::align_of::<modelos_core::step::Node>(),
        );
        let frame = add(&mut at, core::mem::size_of::<T>(), core::mem::align_of::<T>());
        Self {
            nodes: node_at,
            frame,
            bytes: add(&mut at, 0, 8),
        }
    }
}
impl<'a> Preparation<'a> {
    pub fn new(image: modelos_core::resources::ObjectId, preparation: PreparationHandoff<'a>) -> Result<Self> {
        let PreparationHandoff { template, slots } = preparation;
        let storage = slots.each_ref().map(|s| s.as_ref().map(|s| s.storage));
        Ok(Self {
            image,
            template_memory: (
                core::ptr::from_mut(template.descriptors),
                core::ptr::from_mut(template.push_words),
                core::ptr::from_mut(template.relocations),
            ),
            template: UnsafeCell::new(Some(template)),
            slots: BindingSlots::new(storage[0].ok_or(Error::Invalid)?, storage[1]),
            aliases: slots.map(UnsafeCell::new),
            cache: UnsafeCell::new(Vec::new()),
        })
    }

    pub fn slots(&self) -> &BindingSlots<'a> {
        &self.slots
    }

    /// # Safety
    /// The owner keeps the installed recording until its last ticket retires.
    pub(crate) unsafe fn cached(&self, key: &TemplateKey) -> Option<&InstalledProgram<'a>> {
        (&*self.cache.get()).iter()
            .find_map(|(shape, installed, _)| (shape == key).then_some(installed))
    }

    /// Stage every retained shape at its own offset in the existing charged
    /// slot. Shape selection and dynamic ports wait for predecessor Commit.
    /// # Safety
    /// The owner holds this idle slot; accepted work uses the other slot.
    pub(crate) unsafe fn prepare_program_step(
        &self, slot: &SlotLease<'_, 'a>, windows: DriverWindows, local: LocalStorage,
    ) -> Result<()> {
        let free = (&*self.template.get()).as_ref().unwrap();
        let (descriptors, push, _) = self.template_memory;
        let (mut storage, _) = self.slot_recording_storage(slot, windows, local)?;
        slot.prepare_commands(&mut storage,
            &(&*descriptors)[..descriptors.len() - free.descriptors.len()],
            &(&*push)[..push.len() - free.push_words.len()]);
        Ok(())
    }

    /// Borrow one slot's stable CPU aliases while its matching lease is held.
    ///
    /// # Safety
    /// The caller holds `slot` from this frame, owns its idle storage and
    /// keeps the returned aliases inside the lease's lifetime.
    pub(crate) unsafe fn slot_aliases<'s>(
        &'s self,
        slot: &SlotLease<'s, 'a>,
    ) -> Result<&'s mut PreparationSlot<'a>> {
        (&mut *self.aliases[slot.index()].get())
            .as_mut()
            .ok_or(Error::State)
    }

    /// Materialize the original recorder's private storage from one charged
    /// slot's fixed timing/signal layout. The relocation trace is returned beside
    /// the storage so the same lease owns every mutable byte used by `Sequence`.
    ///
    /// # Safety
    /// The caller holds `slot`, is the exclusive idle owner and retains the
    /// supplied timing/signal layout and context windows/local allocation through
    /// recording and every later use of the retained template. Each recording
    /// carries the Activation's context settings, including on an unshared channel.
    pub(crate) unsafe fn slot_recording_storage<'s>(
        &'s self,
        slot: &SlotLease<'s, 'a>,
        windows: DriverWindows,
        local: LocalStorage,
    ) -> Result<(Storage<'s>, &'s mut [RelocationSlot])>
    where
        'a: 's,
    {
        let areas = slot.storage();
        let aliases = self.slot_aliases(slot)?;
        let timing = areas.extra.map(|range| Timing::after_mapping(
            MappedRange::new(range.mapping(), range.address() - range.mapping().virtual_address(), Timing::BYTES),
            &*aliases.extra.as_ptr().cast(),
        ));
        let storage = Storage {
            timing,
            descriptors: areas.descriptors,
            descriptor_source: areas.descriptor_source,
            descriptor_bytes: aliases.descriptor_source,
            push: areas.push,
            push_words: aliases.push,
            signal: areas.signal,
            signal_cpu: &*aliases.signal.as_ptr(),
            value: 1,
            windows,
            local,
            initialize_context: true,
        };
        Ok((storage, aliases.relocations))
    }

    /// # Safety
    /// Caller holds this slot and excludes every old Program and AP reader.
    /// The resulting node/scratch aliases stay inside that same Step ticket.
    pub(crate) unsafe fn step_storage(
        &self,
        slot: &SlotLease<'_, 'a>,
    ) -> Result<(MappedRange<'a>, *mut u8)> {
        let area = slot.storage().extra.ok_or(Error::State)?;
        let aliases = self.slot_aliases(slot)?;

        Ok((area, aliases.extra.as_mut_ptr().cast()))
    }

    /// Retain a shape in the remaining charged arena; reclaim it only when full.
    ///
    /// # Safety
    /// The caller is the exclusive idle owner. `recorded`, the
    /// optional COPY port and `slot` from this frame describe the same
    /// completed recording. Every previous ticket and BoundProgram has retired;
    /// only this idle owner can reclaim the arena when the next shape fills it.
    pub(crate) unsafe fn retain_and_install(
        &self,
        recorded: &RecordedProgram<'_>,
        copy_slots: &[CopySlot],
        key: TemplateKey,
        layouts: Vec<crate::qwen3_5::workspace::Layout>,
    ) -> Result<&InstalledProgram<'a>> {
        let cache = &mut *self.cache.get();
        let aliases = &mut *self.template.get();
        let mut memory = aliases.take().ok_or(Error::State)?;
        let (descriptors, push, relocations) = (
            recorded.descriptors.len().next_multiple_of(256), recorded.push_words.len(), recorded.relocations.len(),
        );
        if descriptors > memory.descriptors.len() || push > memory.push_words.len()
            || relocations > memory.relocations.len() {
            cache.clear();
            self.slots.invalidate_preparations();
            let (descriptors, push_words, relocations) = self.template_memory;
            memory = TemplateStorage {
                descriptors: &mut *descriptors,
                push_words: &mut *push_words,
                relocations: &mut *relocations,
            };
        }
        let offsets = (
            memory.descriptors.as_ptr() as usize - self.template_memory.0 as *mut u8 as usize,
            (memory.push_words.as_ptr() as usize - self.template_memory.1 as *mut u32 as usize) / 4,
        );
        let (descriptors, free_descriptors) = memory.descriptors.split_at_mut(descriptors);
        let (push_words, free_push) = memory.push_words.split_at_mut(push);
        let (relocations, free_relocations) = memory.relocations.split_at_mut(relocations);
        *aliases = Some(TemplateStorage {
            descriptors: free_descriptors, push_words: free_push, relocations: free_relocations,
        });
        let installed = install(recorded, copy_slots,
            TemplateStorage { descriptors, push_words, relocations }, offsets)
            .map_err(|(error, _)| retention_error(error))?;
        cache.push((key, installed, layouts));
        Ok(&cache.last().unwrap().1)
    }
}

pub(crate) fn retention_error(error: gpu::Error) -> Error {
    match error {
        gpu::Error::Bounds => Error::Capacity,
        gpu::Error::Busy => Error::State,
        gpu::Error::Invalid
        | gpu::Error::Unsupported
        | gpu::Error::Missing
        | gpu::Error::Arguments => Error::Invalid,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_prepare_geometry_has_separate_template_and_two_complete_slots() {
        let staging = StagingLayout {
            descriptors: 12_288,
            push_words: 4_096,
            kernels: 64,
        };
        let layout = preparation_layout(staging, 65_536, 16, Timing::BYTES).unwrap();
        let relocation_bytes = u64::try_from(
            Layout::array::<RelocationSlot>(staging.relocation_slots().unwrap() + 1)
                .unwrap()
                .size(),
        )
        .unwrap();

        assert_eq!(layout.template_descriptors, region(12_288, 256).unwrap());
        assert_eq!(layout.template_push, region(16_384, 4).unwrap());
        assert_eq!(layout.template_relocations.size() as u64, relocation_bytes);
        let first = layout.slots[0].unwrap();
        let second = layout.slots[1].unwrap();
        assert_eq!(first, second);
        assert_eq!(first.rows, region(65_536, 16).unwrap());
        assert_eq!(first.descriptor_source, region(12_288, 256).unwrap());
        assert_eq!(first.descriptors, region(12_288, 256).unwrap());
        assert_eq!(first.push, region(16_384, 4).unwrap());
        assert_eq!(first.readback, region(128, 8).unwrap());
        assert_eq!(first.signal, region(4, 4).unwrap());
        assert_eq!(first.relocations.size() as u64, relocation_bytes);
        assert_eq!(first.extra, region(112, 16).unwrap());
    }
}
