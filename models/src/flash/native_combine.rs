// SPDX-License-Identifier: MIT
//! Original routed/shared sum, after the owner's rendezvous.
use super::*;
pub const COMBINE_KEY: &str = "16combine_k10_vec4EPK6float4PKfS4_PS2_l";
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
    pub fn parameters(&self) -> Parameters {
        let mut bytes = Arguments::new();
        bytes.wide(self.parts);
        bytes.wide(self.weights);
        bytes.wide(self.shared);
        bytes.wide(self.output);
        bytes.wide(self.vectors);
        Parameters(bytes)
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
        p: &CombineInput<'_>,
        sink: &mut dyn FnMut(super::super::program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        router_key(p.rows)?;
        let g = self.geometry();
        if (g.n, g.top_k) != (2560, 10) {
            return Err(Error::Unsupported);
        }
        let bytes = u64::from(p.rows) * u64::from(g.n) * 4;
        let parts = p.parts.head(bytes * 10)?;
        let weights = p.weights.head(u64::from(p.rows) * 10 * 4)?;
        let shared = p.shared.head(bytes)?;
        let output = p.output.head(bytes)?;
        if (parts.address() | shared.address() | output.address()) & 15 != 0
            || weights.address() & 3 != 0
        {
            return Err(Error::Invalid);
        }

        let role = |key| {
            self.prompt()
                .kernel_role(key)
                .map_err(|_| Error::Invalid)?
                .ok_or(Error::Missing)
        };
        let combine_role = role(COMBINE_KEY)?;
        let args = Combine {
            parts: parts.address(),
            weights: weights.address(),
            shared: shared.address(),
            output: output.address(),
            vectors: u64::from(g.n / 4),
        }
        .parameters();
        sink(args.0.call_with(
            combine_role,
            [(g.n / 4).div_ceil(128), p.rows, 1],
            [128, 1, 1],
            0,
        ))
    }
}
#[cfg(test)]
#[path = "native_combine_tests.rs"]
mod tests;
