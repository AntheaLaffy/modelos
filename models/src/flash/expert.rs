// SPDX-License-Identifier: MIT
//! Retained CPU Expert worker rendezvous ports.
use modelos_core::{
    gpu::program::CoherentFlag,
    memory::state::transfer::MappedRange,
};
/// The owner supplies the CPU half before routing/grouping. These are the
/// coherent input-ready and source-ready ports retained by the enclosing Step.
#[derive(Clone, Copy)]
pub struct CpuExchange<'f, 'a> {
    pub input: MappedRange<'a>,
    /// Published once the layer's routing and expert input are visible.
    pub h: &'f CoherentFlag<'a>,
    /// Waited before the routed groups: the worker wrote their tables.
    pub tables: &'f CoherentFlag<'a>,
    /// Waited before the combine: the worker's CPU share is in place.
    pub x: &'f CoherentFlag<'a>,
}
