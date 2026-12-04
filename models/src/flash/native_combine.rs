// SPDX-License-Identifier: MIT
//! Original routed/shared sum, after the owner's rendezvous.
use crate::flash::program::Command;
use modelos_core::gpu::program::{Launch, Recipe};
use super::*;
pub const COMBINE_KEY: u32 = 279;
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Combine {
    pub parts: u64,
    pub weights: u64,
    pub shared: u64,
    pub output: u64,
    pub vectors: u64,
}
impl Combine {
    pub fn parameters(&self) -> Launch<256> {
        Recipe::arguments::<256>([
            (8, self.parts), (8, self.weights), (8, self.shared), (8, self.output), (8, self.vectors),
        ])
    }
}

pub(in crate::flash) struct CombineInput<'a> {
    pub rows: u32,
    pub parts: MappedRange<'a>,
    pub weights: MappedRange<'a>,
    /// Original shared Expert output, already sigmoid scaled.
    pub shared: MappedRange<'a>,
    pub output: MappedRange<'a>,
}
impl super::super::Model<'_> {
    pub(in crate::flash) fn native_combine_calls(
        &self,
        registry: crate::flash::program::Registry<'_>,
        p: &CombineInput<'_>,
        sink: &mut dyn FnMut(super::super::program::Command<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self.prompt().weights().geometry();
        let combine_role = self.entry(registry, COMBINE_KEY)?;
        let args = Combine {
            parts: p.parts.address(),
            weights: p.weights.address(),
            shared: p.shared.address(),
            output: p.output.address(),
            vectors: u64::from(g.n / 4),
        }
        .parameters();
        sink(Command::Kernel { role: (combine_role, None, &[], &[]), parameters: args.bytes(), grid: [(g.n / 4).div_ceil(128), p.rows, 1], block: [128, 1, 1], shared: 0 })
    }
}
#[cfg(test)]
#[path = "native_combine_tests.rs"]
mod tests;
