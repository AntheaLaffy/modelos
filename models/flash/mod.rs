// SPDX-License-Identifier: MIT
//! Flash architecture metadata. Device modules are opaque original bytes.
mod decision;
mod prompt;
pub use prompt::{
    mos_model_flash_prompt_bind, mos_model_flash_prompt_layout, mos_model_flash_prompt_parse,
    PromptBound, PromptEntry, PromptLayout, PromptMmq, PromptModule, PromptSource,
};

mod weights;
pub use weights::{
    Block as WeightBlock, Geometry as WeightGeometry, Rotary, StateOperands, Weight, WeightSource, Weights,
};

fn record<T: Copy>(data: &[u8], at: u64) -> Result<T, i32> {
    let at = usize::try_from(at).map_err(|_| -22)?;
    let end = at.checked_add(core::mem::size_of::<T>()).ok_or(-22)?;
    let bytes = data.get(at..end).ok_or(-22)?;
    Ok(unsafe { core::ptr::read_unaligned(bytes.as_ptr().cast()) })
}

mod live;
pub use live::mos_model_flash_live_layout;

mod slots;
pub use slots::{mos_model_flash_slots_layout,mos_model_flash_slot_address};

mod expert;
pub use expert::mos_model_flash_expert_layout;

mod tier;
pub use tier::{mos_model_flash_expert_source,mos_model_flash_expert_cpu_bind};
