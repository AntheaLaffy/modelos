// SPDX-License-Identifier: MIT
//! Native hybrid projection/GDN/MLP recipes over original entry serializers.
//! Every mutable operand borrows caller-owned scratch/state through its fence.
use super::workspace::{Buffer as B, Layout};
use modelos_core::gpu::{Error, Result};
use modelos_core::memory::state::transfer::MappedRange;
pub struct Scratch<'a> {
    layout: Layout,
    range: MappedRange<'a>,
    zeros: Option<MappedRange<'a>>,
    tokens: Option<MappedRange<'a>>,
}
impl<'a> Scratch<'a> {
    pub fn bind(layout: Layout, range: MappedRange<'a>) -> Self {
        Self { layout, range, zeros: None, tokens: None }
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
    pub fn get(&self, b: B) -> Result<MappedRange<'a>> {
        match b {
            B::Zeros if self.zeros.is_some() => Ok(self.zeros.unwrap()),
            B::Tokens if self.tokens.is_some() => Ok(self.tokens.unwrap()),
            _ => self.layout.view(self.range, b),
        }
    }

    /// Bind the same Program's published metadata zero source and the owner's
    /// coherent sampled-output cells, without allocating or granting readiness.
    pub(crate) fn with_auxiliary(
        mut self,
        zeros: MappedRange<'a>,
        tokens: MappedRange<'a>,
    ) -> Self {
        self.zeros = Some(zeros);
        self.tokens = Some(tokens);
        self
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
