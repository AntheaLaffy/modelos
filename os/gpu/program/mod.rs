// SPDX-License-Identifier: MIT
//! Owner-built Programs from original entry templates and live argument data.
//! Staging is unpublished until LIST upload and the final native channel fence.

mod compose;
mod flag;
mod kernel;
mod layout;
mod recipe;
mod relocation;
mod sequence;
mod storage;
mod template;
mod timing;
mod worker_copy;

pub use compose::compose_program;
pub use flag::CoherentFlag;
pub use kernel::{Invocation, KernelBinding, KernelRecipe, ParameterPatch};
pub use layout::StagingLayout;
pub use recipe::{Launch, Recipe, MAX_PARAMETERS};
use relocation::{KernelSite, RelocationSite};
pub use relocation::RelocationSlot;
pub use sequence::{CopyOperands, CopySlot, RecordedProgram, Recording, Sequence, WorkerRun};
pub use storage::Storage;
pub use template::{ProgramTemplate, TemplateStorage};
pub use timing::Timing;
pub use worker_copy::WorkerCopy;
