// SPDX-License-Identifier: MIT
//! Import compatibility for existing model/program bindings. The sole state
//! transfer planner lives in Memory; GPU retains CAB5 encoding and transport.
pub use crate::memory::state::transfer::{CopyPlan,Direction,Encoded,FrameLayout,MappedRange,frame_layout};
