// SPDX-License-Identifier: MIT
//! Owner-built Programs from original entry templates and live argument data.
//! Staging is unpublished until LIST upload and the final native channel fence.

mod arguments;
mod compose;
mod flag;
mod kernel;
mod layout;
mod relocation;
mod sequence;
mod storage;
mod template;
mod timing;

use arguments::ArgumentSlot;
use arguments::{KernelArguments, KernelLayout};
pub use compose::compose_program;
pub use flag::CoherentFlag;
pub use kernel::KernelBinding;
pub use layout::StagingLayout;
use relocation::RelocationSite;
pub use relocation::{RecordedRelocations, RelocationSlot};
pub use sequence::{CopyOperands, CopySlot, RecordedProgram, Recording, Sequence};
pub use storage::{overlap, Storage};
pub use template::{ProgramTemplate, TemplateStorage};
pub use timing::{Duration, Timing};
