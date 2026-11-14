// SPDX-License-Identifier: MIT
//! Flash architecture metadata. Device modules are opaque original bytes.
mod prompt;
pub use prompt::{
    mos_model_flash_prompt_bind, mos_model_flash_prompt_layout, mos_model_flash_prompt_parse,
    PromptBound, PromptEntry, PromptLayout, PromptMmq, PromptModule, PromptSource,
};
