// SPDX-License-Identifier: MIT
//! Binding and execution of retained model Programs.
mod binding;
mod flight;

pub use binding::{
    BindingDomain, BindingGeneration, BindingKey, BindingOperands, BindingSlot, BindingSlots,
    BoundProgram, InstalledProgram, ProgramCache, ProgramCacheView, ProgramRef, SlotExtras,
    SlotLease, SlotStorage,
};
pub(crate) use flight::PROGRAM_NODES;
pub use flight::{
    CompletedStep, DrainedProof, LaunchOutcome, PreparedProgramStep, PreparedStep,
    ProgramStepTicket, StepDeps, StepDeviceSet, StepId, StepOutput, StepProgress, StepTicket,
    WithdrawnStep,
};

#[cfg(test)]
#[path = "../../../tests/support/gpu_program.rs"]
pub(crate) mod test_support;
