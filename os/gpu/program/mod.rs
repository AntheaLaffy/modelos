// SPDX-License-Identifier: MIT
//! Owner-built Programs from original entry templates and live argument data.
//! Staging is unpublished until LIST upload and the final native channel fence.

mod flag;
mod layout;
mod recipe;
mod relocation;
mod sequence;
mod storage;
mod template;
mod timing;

pub use flag::CoherentFlag;
pub use layout::StagingLayout;
pub use recipe::{zero_copies, Launch, Recipe, Step, MAX_PARAMETERS};
use relocation::{KernelSite, RelocationSite};
pub use relocation::RelocationSlot;
pub use sequence::{CopyOperands, CopySlot, RecordedProgram, Recording, Sequence, Stream};
pub use storage::Storage;
pub use template::{ProgramTemplate, TemplateStorage};
pub use timing::Timing;
