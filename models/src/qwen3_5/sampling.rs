// SPDX-License-Identifier: MIT
//! Device launch facts consumed by the original sampling recipe.
#[derive(Clone, Copy)]
pub struct Device {
    pub compute_units: u32,
    pub max_threads_per_sm: u32,
}
