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
mod worker_copy;

use arguments::KernelSite;
pub use compose::compose_program;
pub use flag::CoherentFlag;
pub use kernel::KernelBinding;
pub use layout::{DescriptorLayout, StagingLayout};
use relocation::RelocationSite;
pub use relocation::RelocationSlot;
pub(crate) use relocation::WorkerEvent;
pub use sequence::{CopyOperands, CopySlot, RecordedProgram, Recording, Sequence};
pub use storage::Storage;
pub use template::{ProgramTemplate, TemplateStorage};
pub use timing::Timing;
pub use worker_copy::WorkerCopy;
