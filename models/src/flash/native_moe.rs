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
