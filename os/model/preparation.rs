// SPDX-License-Identifier: MIT
//! Charged preparation storage borrowed directly from the Image resource owner.
//! Mappings and exclusive CPU slices retain their original backing lifetimes.
use super::{activation::PREPARATION_SLOTS, program::SlotStorage};
use crate::{gpu::program::RelocationSlot, image::activation::resources::TemplateSources};
use core::cell::UnsafeCell;

/// One binding's device ranges and their exclusive CPU aliases. The Image
/// owner retains every Object, Mapping and pin until all slot users drain.
pub struct PreparationSlot<'a> {
    pub storage: SlotStorage<'a>,
    pub rows: &'a mut [UnsafeCell<u8>],
    pub descriptor_source: &'a mut [u8],
    pub push: &'a mut [u32],
    pub readback: &'a mut [UnsafeCell<i64>],
    pub signal: &'a mut [UnsafeCell<u32>],
    pub relocations: &'a mut [core::mem::MaybeUninit<RelocationSlot>],
    pub extra: &'a mut [UnsafeCell<u64>],
}

/// The complete borrow after the resource owner's mappings fence.
pub struct PreparationHandoff<'a> {
    pub template: alloc::rc::Rc<TemplateSources<'a>>,
    pub slots: [Option<PreparationSlot<'a>>; PREPARATION_SLOTS],
}
