// SPDX-License-Identifier: MIT
//! Charged production preparation aliases with emulated physical RAM/MMU.
extern crate alloc;
use core::cell::UnsafeCell;
use modelos_core::{
    gpu::{page_tables::Mapping, program::TemplateStorage},
    memory::state::transfer::MappedRange,
    model::{program::SlotStorage, PreparationHandoff, PreparationLayout, PreparationSlot},
};
pub fn capacity(layout: PreparationLayout) -> u64 {
    let mut total = 0u64;
    let mut add = |region: core::alloc::Layout| {
        total = total
            .checked_add(region.size() as u64)
            .and_then(|bytes| bytes.checked_add(region.align() as u64))
            .unwrap();
    };
    add(layout.template_descriptors);
    add(layout.template_push);
    add(layout.template_relocations);
    for slot in layout.slots.into_iter().flatten() {
        add(slot.rows);
        add(slot.descriptor_source);
        add(slot.descriptors);
        add(slot.push);
        add(slot.readback);
        add(slot.signal);
        add(slot.relocations);
        add(slot.extra);
    }
    total.max(4096)
}

pub fn alignment(layout: PreparationLayout) -> usize {
    let mut alignment = 1u64;
    let mut add = |region: core::alloc::Layout| alignment = alignment.max(region.align() as u64);
    add(layout.template_descriptors);
    add(layout.template_push);
    add(layout.template_relocations);
    for slot in layout.slots.into_iter().flatten() {
        add(slot.rows);
        add(slot.descriptor_source);
        add(slot.descriptors);
        add(slot.push);
        add(slot.readback);
        add(slot.signal);
        add(slot.relocations);
        add(slot.extra);
    }
    usize::try_from(alignment).unwrap()
}

unsafe fn preparation_alias<'a, T>(
    mapping: &'a Mapping,
    cpu: *mut u8,
    cursor: &mut u64,
    region: core::alloc::Layout,
) -> (Option<MappedRange<'a>>, &'a mut [T]) {
    let alignment = region.align().max(core::mem::align_of::<T>()) as u64;
    *cursor = cursor.checked_add(alignment - 1).unwrap() & !(alignment - 1);
    let offset = *cursor;
    *cursor = cursor.checked_add(region.size() as u64).unwrap();
    assert_eq!(region.size() as u64 % core::mem::size_of::<T>() as u64, 0);
    let range = if region.size() as u64 == 0 {
        None
    } else {
        Some(MappedRange::new(mapping, offset, region.size() as u64))
    };
    let values = core::slice::from_raw_parts_mut(
        cpu.add(offset as usize).cast::<T>(),
        region.size() / core::mem::size_of::<T>(),
    );
    (range, values)
}

unsafe fn preparation_range<'a>(
    mapping: &'a Mapping,
    cursor: &mut u64,
    region: core::alloc::Layout,
) -> Option<MappedRange<'a>> {
    let alignment = region.align() as u64;
    *cursor = cursor.checked_add(alignment - 1).unwrap() & !(alignment - 1);
    let offset = *cursor;
    *cursor = cursor.checked_add(region.size() as u64).unwrap();
    (region.size() as u64 != 0).then(|| MappedRange::new(mapping, offset, region.size() as u64))
}

pub unsafe fn handoff<'a>(
    layout: PreparationLayout,
    mapping: &'a Mapping,
    cpu: &'a mut [u8],
) -> (
    PreparationHandoff<'a>,
    [&'a [UnsafeCell<i64>]; 2],
    [&'a UnsafeCell<u32>; 2],
    core::ops::Range<usize>,
) {
    use modelos_core::gpu::program::RelocationSlot;

    let alignment = alignment(layout);
    let address = cpu.as_mut_ptr() as usize;
    let aligned = address.checked_add(alignment - 1).unwrap() & !(alignment - 1);
    assert!(aligned + mapping.bytes() as usize <= address + cpu.len());
    let pointer = aligned as *mut u8;
    let mut cursor = 0u64;
    let descriptors =
        preparation_alias::<u8>(mapping, pointer, &mut cursor, layout.template_descriptors);
    let push = preparation_alias::<u32>(mapping, pointer, &mut cursor, layout.template_push);
    let end = aligned - address + cursor as usize;
    let template_push = end - layout.template_push.size()..end;
    let template = (
        descriptors,
        push,
        preparation_alias::<core::mem::MaybeUninit<RelocationSlot>>(
            mapping,
            pointer,
            &mut cursor,
            layout.template_relocations,
        ),
    );
    let mut slots = [None, None];
    let mut output = [core::ptr::null::<UnsafeCell<i64>>(); 2];
    let mut output_count = [0; 2];
    let mut signal = [core::ptr::null::<UnsafeCell<u32>>(); 2];
    for (index, (out, slot)) in slots.iter_mut().zip(layout.slots).enumerate() {
        let Some(slot) = slot else { continue };
        let rows = preparation_alias::<UnsafeCell<u8>>(mapping, pointer, &mut cursor, slot.rows);
        let source = preparation_alias::<u8>(mapping, pointer, &mut cursor, slot.descriptor_source);
        let descriptors = preparation_range(mapping, &mut cursor, slot.descriptors);
        let push = preparation_alias::<u32>(mapping, pointer, &mut cursor, slot.push);
        let readback =
            preparation_alias::<UnsafeCell<i64>>(mapping, pointer, &mut cursor, slot.readback);
        {
            output[index] = pointer
                .add((cursor - slot.readback.size() as u64) as usize)
                .cast();
            output_count[index] = slot.readback.size() / 8;
        }
        let release =
            preparation_alias::<UnsafeCell<u32>>(mapping, pointer, &mut cursor, slot.signal);
        {
            signal[index] = pointer
                .add((cursor - slot.signal.size() as u64) as usize)
                .cast();
        }
        let relocations = preparation_alias::<core::mem::MaybeUninit<RelocationSlot>>(mapping, pointer, &mut cursor, slot.relocations);
        let extra = preparation_alias::<UnsafeCell<u64>>(mapping, pointer, &mut cursor, slot.extra);
        *out = Some(PreparationSlot {
            storage: SlotStorage {
                rows: rows.0.unwrap_or(MappedRange::new(mapping, 0, 0)),
                descriptor_source: source.0,
                descriptors: descriptors.unwrap(),
                push: push.0.unwrap(),
                readback: readback.0.unwrap_or(MappedRange::new(mapping, 0, 0)),
                signal: release.0.unwrap(),
                extra: extra.0,
            },
            rows: rows.1,
            descriptor_source: source.1,
            push: push.1,
            readback: readback.1,
            signal: release.1,
            relocations: relocations.1,
            extra: extra.1,
        });
    }
    assert!(cursor <= mapping.bytes());
    // An absent second slot shares only the fixture's completion aliases.
    // The actual Preparation still receives None and has one charged slot.
    if signal[1].is_null() {
        (output[1], output_count[1], signal[1]) = (output[0], output_count[0], signal[0]);
    }
    // Both independently mapped slots have their own emulated device stores.
    (
        PreparationHandoff {
            template: alloc::rc::Rc::new(modelos_core::image::activation::resources::TemplateSources::new(TemplateStorage {
                descriptors: template.0.1,
                push_words: template.1.1,
                relocations: template.2.1,
            })),
            slots: slots,
        },
        core::array::from_fn(|i| core::slice::from_raw_parts(output[i], output_count[i])),
        signal.map(|p| &*p),
        template_push,
    )
}
