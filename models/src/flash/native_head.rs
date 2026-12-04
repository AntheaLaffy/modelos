// SPDX-License-Identifier: MIT
//! Original greedy picker entry used by the Flash vocabulary.
pub const GREEDY_KEY: u32 = 285;

#[cfg(test)]
#[path = "native_head_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "native_head_mix_tests.rs"]
mod mix_tests;

#[cfg(test)]
#[path = "native_head_bindings_tests.rs"]
mod bindings_tests;

#[cfg(test)]
#[path = "native_head_graph_tests.rs"]
mod graph_tests;
