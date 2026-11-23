// SPDX-License-Identifier: MIT
//! Original native MoE routing ABI. The graph supplies dataflow; Join and the
//! common engine retain Expert transfers, CPU work and publication ownership.
use super::program::Arguments;
use modelos_core::{
    gpu::{page_tables::Mapping, Error, Result},
    memory::state::transfer::MappedRange,
};
pub fn router_key(rows: u32) -> Result<&'static str> {
    Ok(match rows {
        1 => "5routeEPKfPiPf",
        2..=8 => "11route_multiEPKfPiPfi",
        _ => return Err(Error::Invalid),
    })
}
pub struct Parameters(Arguments);
impl Parameters {
    pub fn bytes(&self) -> &[u8] {
        self.0.call(0, [1, 1, 1]).parameters
    }
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Route {
    pub logits: u64,
    pub ids: u64,
    pub weights: u64,
    pub rows: u32,
}
impl Route {
    pub fn parameters(&self) -> Result<Parameters> {
        router_key(self.rows)?;
        let mut a = Arguments::new();
        for v in [self.logits, self.ids, self.weights] {
            a.wide(v);
        }
        if self.rows > 1 {
            a.word(self.rows);
        }
        Ok(Parameters(a))
    }
}
pub(in crate::flash) struct RouterInput<'a> {
    pub rows: u32,
    pub logits: MappedRange<'a>,
    pub ids: MappedRange<'a>,
    pub weights: MappedRange<'a>,
}
impl super::Model<'_> {
    pub(in crate::flash) fn native_router_calls(
        &self,
        p: &RouterInput<'_>,
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(super::program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let key = router_key(p.rows)?;
        let g = self
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| Error::Invalid)?;
        if (g.experts, g.top_k) != (512, 10) {
            return Err(Error::Unsupported);
        }
        fn view<'a>(r: MappedRange<'a>, bytes: u64) -> Result<MappedRange<'a>> {
            if bytes > r.bytes() {
                return Err(Error::Bounds);
            }
            MappedRange::new(
                r.mapping(),
                r.address() - r.mapping().virtual_address(),
                bytes,
            )
        }
        let logits = view(p.logits, u64::from(p.rows) * 512 * 4)?;
        let ids = view(p.ids, u64::from(p.rows) * 10 * 4)?;
        let weights = view(p.weights, ids.bytes())?;
        if (logits.address() | ids.address() | weights.address()) & 3 != 0 {
            return Err(Error::Invalid);
        }
        super::mmq::aliases(&[logits], &[ids, weights], private, operands)?;
        let role = self
            .prompt()
            .kernel_role(key)
            .map_err(|_| Error::Invalid)?
            .ok_or(Error::Missing)?;
        let args = Route {
            logits: logits.address(),
            ids: ids.address(),
            weights: weights.address(),
            rows: p.rows,
        }
        .parameters()?;
        sink(
            args.0
                .call_with(role, [p.rows.div_ceil(8), 1, 1], [32, 8, 1], 0),
        )
    }
}
#[cfg(test)]
#[path = "native_moe_tests.rs"]
mod tests;

pub const SWIGLU_KEY: &str = "34native_swiglu_quantize_q8_1_kernelEPKfS3_PNS1_8Q81BlockEi";
pub const SCALE_KEY: &str = "30sigmoid_scale_rows_vec4_kernelEP6float4PKfi";
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct SwigluQuantize {
    pub gate: u64,
    pub up: u64,
    pub output: u64,
    pub elements: u32,
}
impl SwigluQuantize {
    pub fn parameters(&self) -> Parameters {
        let mut a = Arguments::new();
        a.wide(self.gate);
        a.wide(self.up);
        a.wide(self.output);
        a.word(self.elements);
        Parameters(a)
    }
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct SigmoidScale {
    pub output: u64,
    pub scalar: u64,
    pub vectors: u32,
}
impl SigmoidScale {
    pub fn parameters(&self) -> Parameters {
        let mut a = Arguments::new();
        a.wide(self.output);
        a.wide(self.scalar);
        a.word(self.vectors);
        Parameters(a)
    }
}
pub(in crate::flash) struct SwigluInput<'a> {
    pub rows: u32,
    pub gate: MappedRange<'a>,
    pub up: MappedRange<'a>,
    pub output: MappedRange<'a>,
}
pub(in crate::flash) struct ScaleInput<'a> {
    pub rows: u32,
    pub scalar: MappedRange<'a>,
    pub output: MappedRange<'a>,
}
fn view<'a>(r: MappedRange<'a>, bytes: u64) -> Result<MappedRange<'a>> {
    if bytes > r.bytes() {
        return Err(Error::Bounds);
    }
    MappedRange::new(
        r.mapping(),
        r.address() - r.mapping().virtual_address(),
        bytes,
    )
}
impl super::Model<'_> {
    pub(in crate::flash) fn native_shared_swiglu_calls(
        &self,
        p: &SwigluInput<'_>,
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(super::program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        router_key(p.rows)?;
        let g = self
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| Error::Invalid)?;
        let elements = p.rows.checked_mul(g.ff).ok_or(Error::Bounds)?;
        let gate = view(p.gate, u64::from(elements) * 4)?;
        let up = view(p.up, gate.bytes())?;
        let output = view(p.output, super::native_mmvq::q8_bytes(g.ff, p.rows)?)?;
        super::mmq::aliases(&[gate, up], &[output], private, operands)?;
        let role = self
            .prompt()
            .kernel_role(SWIGLU_KEY)
            .map_err(|_| Error::Invalid)?
            .ok_or(Error::Missing)?;
        let args = SwigluQuantize {
            gate: gate.address(),
            up: up.address(),
            output: output.address(),
            elements,
        }
        .parameters();
        sink(
            args.0
                .call_with(role, [elements.div_ceil(256), 1, 1], [256, 1, 1], 0),
        )
    }
    pub(in crate::flash) fn native_shared_scale_calls(
        &self,
        p: &ScaleInput<'_>,
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(super::program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        router_key(p.rows)?;
        let g = self
            .prompt()
            .weights()
            .geometry()
            .map_err(|_| Error::Invalid)?;
        let scalar = view(p.scalar, u64::from(p.rows) * 4)?;
        let output = view(p.output, u64::from(p.rows) * u64::from(g.n) * 4)?;
        if g.n % 4 != 0 || output.address() & 15 != 0 {
            return Err(Error::Unsupported);
        }
        super::mmq::aliases(&[scalar], &[output], private, operands)?;
        let role = self
            .prompt()
            .kernel_role(SCALE_KEY)
            .map_err(|_| Error::Invalid)?
            .ok_or(Error::Missing)?;
        let args = SigmoidScale {
            output: output.address(),
            scalar: scalar.address(),
            vectors: g.n / 4,
        }
        .parameters();
        sink(
            args.0
                .call_with(role, [(g.n / 4).div_ceil(128), p.rows, 1], [128, 1, 1], 0),
        )
    }
}
