// SPDX-License-Identifier: MIT
//! Binding and execution of retained model Programs.
mod binding;
mod flight;

pub use binding::{
    bind, install, BindingDomain, BindingKey, BindingSlot, BindingSlots, BoundProgram,
    InstalledProgram, ProgramRef, SlotLease, SlotStorage,
};
pub use flight::{
    step_storage_bytes, CompletedStep, LaunchOutcome, PreparedProgramStep, PreparedStep,
    StepId, StepTicket,
};

#[cfg(test)]
#[path = "../../../tests/support/gpu_program.rs"]
pub(crate) mod test_support;
