// SPDX-License-Identifier: MIT
//! Flash architecture metadata. Device modules are opaque original bytes.
mod prompt;
pub use prompt::{
    mos_model_flash_prompt_entry, mos_model_flash_prompt_parse, PromptEntry, PromptMmq,
    PromptModule, PromptSource,
};
