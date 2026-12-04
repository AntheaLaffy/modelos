// SPDX-License-Identifier: MIT
//! Model ownership adapter for the activation owner's charged preparation.
//!
//! Each leased slot holds its device ranges and CPU aliases into C7-owned RAM.
extern crate alloc;
use alloc::vec::Vec;
use core::{alloc::Layout, cell::UnsafeCell};
use modelos_core::{
    image::activation::resources::ProgramImage,
    gpu::{
        entry::DriverWindows,
        launch::LocalStorage,
        program::{
            CoherentFlag, CopyOperands, CopySlot, ProgramTemplate, RelocationSlot, Sequence, StagingLayout, Storage,
            Timing,
        },
    },
    memory::state::transfer::MappedRange,
    model::{
        graph::TemplateKey,
        program::{BindingSlots, SlotLease},
        PreparationHandoff, PreparationLayout, PreparationSlotLayout,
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
    arguments_per_kernel: usize,
) -> Result<PreparationLayout> {
    let extra_bytes = extra_bytes.max(StepStorage::new::<()>().bytes as u64);
    let descriptors = region(staging.descriptors as u64, 256)?;
    let push = region(staging.push_words as u64 * 4, 4)?;
    let relocation_count = staging.relocation_slots() + 1 + staging.kernels * arguments_per_kernel;
    let relocations =
        Layout::array::<RelocationSlot>(relocation_count).map_err(|_| Error::Capacity)?;
    let slot = PreparationSlotLayout {
        rows: region(row_bytes, 16)?,
        descriptor_source: descriptors,
        descriptors,
        push,
        readback: region(u64::from(output_rows) * 8, 8)?,
        signal: region(4, 4)?,
        relocations: relocations,
        extra: region(extra_bytes, 16)?,
    };
    Ok(PreparationLayout {
        template_descriptors: descriptors,
        template_push: push,
        template_relocations: relocations,
        slots: [Some(slot), Some(slot)],
    })
}

/// Stable owner frame for one charged fixed-Program preparation.
///
/// The activation Context owns this value outside the movable compiler.
/// A bound Program borrows the installed entry and the leased slot here
/// through its device fence.
pub struct Preparation<'a> {
    pub(crate) template: alloc::rc::Rc<modelos_core::image::activation::resources::TemplateSources<'a>>,
    slots: BindingSlots<'a>,
    // One layout per shape for this model, retained with its command source.
    pub(crate) hybrid_layouts: UnsafeCell<Vec<crate::qwen3_5::workspace::Layout>>,
}

/// Regions owned by a prepared Program.
pub(crate) struct StepStorage {
    pub frame: usize,
    pub bytes: usize,
}
impl StepStorage {
    pub(crate) fn new<T>() -> Self {
        let frame = (Timing::BYTES as usize).next_multiple_of(core::mem::align_of::<T>());
        Self {
            frame,
            bytes: (frame + core::mem::size_of::<T>()).next_multiple_of(8),
        }
    }
}
impl<'a> Preparation<'a> {
    pub fn new(preparation: PreparationHandoff<'a>) -> Result<Self> {
        let PreparationHandoff { template, slots } = preparation;
        let [first, second] = slots;
        Ok(Self {
            template,
            slots: BindingSlots::new(first.ok_or(Error::Invalid)?, second),
            hybrid_layouts: UnsafeCell::new(Vec::new()),
        })
    }

    pub fn slots(&self) -> &BindingSlots<'a> {
        &self.slots
    }

    /// Select the retained backend and its COPY ports before recording or replay.
    /// # Safety
    /// The owner excludes other cache access through recording and binding.
    /// Native recordings stay boxed through their last ticket's retirement.
    pub(crate) unsafe fn cached(
        &self, key: &TemplateKey,
        #[cfg(target_os = "linux")] vendor: Option<&mut crate::linux::Vendor<'_>>,
        _wait: Option<&CoherentFlag<'_>>, _copies: &[CopyOperands],
    ) -> Result<(Option<&ProgramTemplate<'a>>, Option<(&mut Vec<CopySlot>, bool)>)> {
        let cache = &mut *self.template.cache.get();
        let at = match cache.iter().position(|(shape, _)| shape == key) {
            Some(at) => at,
            #[cfg(target_os = "linux")]
            None if vendor.is_some() => {
                cache.push((*key, ProgramImage::Vendor(Vec::new())));
                cache.len() - 1
            }
            None => return Ok((None, None)),
        };
        Ok(match &mut cache[at].1 {
            ProgramImage::Native(program) => (Some(program), None),
            #[cfg(target_os = "linux")]
            ProgramImage::Vendor(ports) => {
                let vendor = vendor.unwrap();
                let ready = vendor.select(at as u64 + 1, _wait)?;
                if ready {
                    for (port, copy) in ports.iter().zip(_copies) { vendor.patch(port.stream_index(), *copy)?; }
                }
                (None, Some((ports, ready)))
            }
            #[cfg(not(target_os = "linux"))]
            _ => (None, None),
        })
    }

    /// Finish a recording into the selected backend's retained command source.
    /// # Safety
    /// The recording and COPY ports belong to this exclusively borrowed entry.
    pub(crate) unsafe fn finish_recording(
        &self, sequence: Sequence<'_>, ports: &[CopySlot],
        vendor: &mut Option<(&mut Vec<CopySlot>, bool)>, key: TemplateKey,
    ) -> Result<Option<&ProgramTemplate<'a>>> {
        if let Some((bindings, _)) = vendor {
            sequence.finish_stream()?;
            bindings.clear();
            bindings.extend_from_slice(ports);
            Ok(None)
        } else {
            self.retain_and_install(&sequence.finish_template()?, ports, key).map(Some)
        }
    }

    /// Materialize the original recorder's private storage from one charged
    /// slot's fixed timing/signal layout. The relocation trace is returned beside
    /// the storage so the same lease owns every mutable byte used by `Sequence`.
    ///
    /// # Safety
    /// The caller owns the idle `slot` and retains the
    /// supplied timing/signal layout and context windows/local allocation through
    /// recording and every later use of the retained template. Each recording
    /// carries the Activation's context settings, including on an unshared channel.
    pub(crate) unsafe fn slot_recording_storage<'s>(
        &'s self,
        slot: &SlotLease<'s, 'a>,
        windows: DriverWindows,
        local: LocalStorage,
    ) -> (Storage<'s>, &'s mut [RelocationSlot]) {
        let areas = slot.storage();
        let aliases = slot.aliases();
        let timing = areas.extra.map(|range| Timing::after_mapping(
            MappedRange::new(range.mapping(), range.address() - range.mapping().virtual_address(), Timing::BYTES),
            &*aliases.extra.as_ptr().cast(),
        ));
        (Storage {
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
        }, aliases.relocations)
    }

    /// Retain this shape in C7-owned source storage, independently of its slot.
    /// # Safety
    /// The serialized source allocator retains C7 and the CPU source through template readers; current Mappings stay
    /// with each bound Step through its device fence; COPY ports belong to this recording.
    pub(crate) unsafe fn retain_and_install(
        &self,
        recorded: &ProgramTemplate<'_>,
        copy_slots: &[CopySlot],
        key: TemplateKey,
    ) -> Result<&ProgramTemplate<'a>> {
        let cache = &mut *self.template.cache.get();
        let storage = self.template.allocate((recorded.descriptors.len(), recorded.push_words.len(), recorded.relocations.len()))?;
        let installed = ProgramTemplate::retain(recorded, copy_slots, storage);
        cache.push((key, ProgramImage::Native(alloc::boxed::Box::new(installed))));
        let ProgramImage::Native(program) = &cache.last().unwrap().1 else { unreachable!() };
        Ok(program)
    }
}
