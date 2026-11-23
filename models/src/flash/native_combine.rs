// SPDX-License-Identifier: MIT
//! Original hit accumulation and routed/shared sum, after the owner's rendezvous.
use super::*;
pub const ADD_KEY: &str = "15add_hits_kernelEPfPKfPKiS6_i";
pub const COMBINE_KEY: &str = "16combine_k10_vec4EPK6float4PKfS4_PS2_l";
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct AddHits {
    pub parts: u64,
    pub hits: u64,
    pub destinations: u64,
    pub count: u64,
    pub width: u32,
}
impl AddHits {
    pub fn parameters(&self) -> Parameters {
        let mut a = Arguments::new();
        for v in [self.parts, self.hits, self.destinations, self.count] {
            a.wide(v);
        }
        a.word(self.width);
        Parameters(a)
    }
}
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
        let mut a = Arguments::new();
        for v in [
            self.parts,
            self.weights,
            self.shared,
            self.output,
            self.vectors,
        ] {
            a.wide(v);
        }
        Parameters(a)
    }
}
pub(in crate::flash) struct Hits<'a> {
    pub output: MappedRange<'a>,
    /// Existing device table: count <= rows*10; distinct destinations < rows*10.
    pub destinations: MappedRange<'a>,
    pub count: MappedRange<'a>,
}
pub(in crate::flash) struct CombineInput<'a> {
    pub rows: u32,
    pub parts: MappedRange<'a>,
    pub weights: MappedRange<'a>,
    /// Original shared Expert output, already sigmoid scaled.
    pub shared: MappedRange<'a>,
    pub output: MappedRange<'a>,
    pub hits: Option<Hits<'a>>,
}
impl super::super::Model<'_> {
    pub(in crate::flash) fn native_combine_calls(
        &self,
        p: &CombineInput<'_>,
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(super::super::program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        router_key(p.rows)?;
        let g = self
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| Error::Invalid)?;
        if (g.n, g.top_k) != (2560, 10) {
            return Err(Error::Unsupported);
        }
        let bytes = u64::from(p.rows) * u64::from(g.n) * 4;
        let parts = view(p.parts, bytes * 10)?;
        let weights = view(p.weights, u64::from(p.rows) * 10 * 4)?;
        let shared = view(p.shared, bytes)?;
        let output = view(p.output, bytes)?;
        if (parts.address() | shared.address() | output.address()) & 15 != 0
            || weights.address() & 3 != 0
        {
            return Err(Error::Invalid);
        }
        super::super::mmq::aliases(&[parts, weights, shared], &[output], private, operands)?;
        let role = |key| {
            self.prompt()
                .kernel_role(key)
                .map_err(|_| Error::Invalid)?
                .ok_or(Error::Missing)
        };
        let combine_role = role(COMBINE_KEY)?;
        let add = if let Some(h) = &p.hits {
            let hits = view(h.output, parts.bytes())?;
            let destinations = view(h.destinations, u64::from(p.rows) * 10 * 4)?;
            let count = view(h.count, 4)?;
            if (hits.address() | destinations.address() | count.address()) & 3 != 0 {
                return Err(Error::Invalid);
            }
            super::super::mmq::aliases(
                &[hits, destinations, count, weights, shared],
                &[parts, output],
                private,
                operands,
            )?;
            Some((
                role(ADD_KEY)?,
                AddHits {
                    parts: parts.address(),
                    hits: hits.address(),
                    destinations: destinations.address(),
                    count: count.address(),
                    width: g.n,
                }
                .parameters(),
            ))
        } else {
            None
        };
        if let Some((role, args)) = add {
            sink(args.0.call_with(
                role,
                [g.n.div_ceil(256).min(8), p.rows * 10, 1],
                [256, 1, 1],
                0,
            ))?;
        }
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
