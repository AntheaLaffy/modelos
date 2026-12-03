// SPDX-License-Identifier: MIT
//! Binding and execution of retained model Programs.
mod binding;
mod flight;

pub use binding::{
    bind, install, BindingSlots, BoundProgram,
    InstalledProgram, SlotLease, SlotStorage,
};
pub use flight::{next_id, CompletedStep, ProgramBinding, ProgramStep, StepTicket};

#[cfg(test)]
#[path = "../../../tests/support/gpu_program.rs"]
pub(crate) mod test_support;
