// SPDX-License-Identifier: MIT
//! Original verifier GDN argument data. Admission, bank ownership and launch
//! ordering belong to the graph recorder; these types implement no arithmetic.
use modelos_core::gpu::{Error, Result};

pub const MAX_ROWS: usize = 8;
pub const CONV_BYTES: usize = 49;
pub const AB_BYTES: usize = 68;
pub const GROUP_BYTES: usize = 200;
pub const STEP_BYTES: usize = 312;
pub const CONV_KEY: u32 = 101;

/// Original `GdnGroups`, passed by value even for a single sequence. A zero
/// count selects the ordinary state/keep/row arguments of the recurrence.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Groups {
    pub state: [u64; MAX_ROWS],
    pub keep: [u64; MAX_ROWS],
    pub first: [i32; MAX_ROWS],
    pub rows: [i32; MAX_ROWS],
    pub count: i32,
}

/// The source wrapper's exact 1..6 columns and generic eight-column entry.
pub fn ab_key(rows: u32) -> Result<u32> {
    Ok(match rows { 1..=6 => 93 + rows, 7 | 8 => 100, _ => return Err(Error::Invalid) })
}

/// These template booleans are the original ALL_OUT and Q8-output variants;
/// `keep` and group state remain device operands, not host accept decisions.
pub fn step_key(all_output: bool, q8_output: bool) -> u32 {
    102 + u32::from(all_output) * 2 + u32::from(q8_output)
}

#[cfg(test)]
#[path = "native_gdn_tests.rs"]
mod tests;
