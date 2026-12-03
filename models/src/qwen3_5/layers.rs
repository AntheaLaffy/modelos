// SPDX-License-Identifier: MIT
//! Native hybrid projection/GDN/MLP recipes over original entry serializers.
//! Every mutable operand borrows caller-owned scratch/state through its fence.
use super::workspace::{Buffer as B, Layout};
use modelos_core::gpu::{Error, Result};
use modelos_core::memory::state::transfer::MappedRange;
pub struct Scratch<'a> {
    layout: Layout,
    range: MappedRange<'a>,
    zeros: MappedRange<'a>,
    tokens: MappedRange<'a>,
}
impl<'a> Scratch<'a> {
    pub fn bind(layout: Layout, range: MappedRange<'a>, zeros: MappedRange<'a>, tokens: MappedRange<'a>) -> Self {
        Self { layout, range, zeros, tokens }
    }
    pub fn rows(&self) -> u32 {
        self.layout.rows()
    }
    /// The arena's base: the composer resolves buffers from it.
    pub fn arena(&self) -> u64 {
        self.range.address()
    }
    /// A buffer operand the composer resolved inside this arena.
    pub fn at(&self, r: &modelos_core::model::graph::Resolved) -> Result<MappedRange<'a>> {
        let offset = r.value.checked_sub(self.range.address()).ok_or(Error::Bounds)?;
        Ok(self.range.sub(offset, r.bytes))
    }
    pub fn get(&self, b: B) -> MappedRange<'a> {
        match b {
            B::Zeros => self.zeros,
            B::Tokens => self.tokens,
            _ => self.layout.view(self.range, b),
        }
    }

    pub fn layout(&self) -> Layout {
        self.layout
    }
    pub fn sample(&self) -> Self {
        Self {
            layout: self.layout.sample_layout(),
            range: self.range,
            zeros: self.zeros,
            tokens: self.tokens,
        }
    }
}
