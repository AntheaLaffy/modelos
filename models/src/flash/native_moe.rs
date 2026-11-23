// SPDX-License-Identifier: MIT
//! Original native MoE routing ABI. The graph supplies dataflow; Join and the
//! common engine retain Expert transfers, CPU work and publication ownership.
use super::program::Arguments;
use modelos_core::{
    gpu::{page_tables::Mapping, Error, Result},
    memory::state::transfer::MappedRange,
};
mod native_grouped;
pub use native_grouped::{GroupTables, GroupWork, PublishedGroups};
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

/// Original NativeExpertLayout, passed by value to grouped GU and down.
/// Dimensions, GGUF row sizes and blob offsets come from the Image catalogue.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct ExpertLayout {
    pub gu_type: u32,
    pub down_type: u32,
    pub hidden: u64,
    pub feed_forward: u64,
    pub gu_row: u64,
    pub down_row: u64,
    pub up_offset: u64,
    pub down_offset: u64,
    pub bytes: u64,
    pub tail_offset: u64,
    pub hadamard: u32,
    pub signs: u64,
}
impl ExpertLayout {
    pub fn from_format(f: &super::Format) -> Result<Self> {
        if (f.n, f.ff) != (2560, 640) || f.hadamard != 0 || f.tail != 0 {
            return Err(Error::Unsupported);
        }
        Ok(Self {
            gu_type: f.gu_type,
            down_type: f.down_type,
            hidden: u64::from(f.n),
            feed_forward: u64::from(f.ff),
            gu_row: f.gu_row,
            down_row: f.down_row,
            up_offset: f.up,
            down_offset: f.down,
            bytes: f.bytes,
            ..Self::default()
        })
    }
    fn write(&self, a: &mut Arguments) {
        a.word(self.gu_type);
        a.word(self.down_type);
        for v in [
            self.hidden,
            self.feed_forward,
            self.gu_row,
            self.down_row,
            self.up_offset,
            self.down_offset,
            self.bytes,
            self.tail_offset,
        ] {
            a.wide(v);
        }
        a.word(self.hadamard);
        a.wide(self.signs);
    }
}
/// `entries` names token ids for GU and destination ids for down. The input
/// is respectively the mixed Q8_1 rows or the grouped hidden Q8_1 rows.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Grouped {
    pub pointers: u64,
    pub starts: u64,
    pub counts: u64,
    pub entries: u64,
    pub input: u64,
    pub layout: ExpertLayout,
    pub output: u64,
}
impl Grouped {
    pub fn parameters(&self) -> Parameters {
        let mut a = Arguments::new();
        for v in [
            self.pointers,
            self.starts,
            self.counts,
            self.entries,
            self.input,
        ] {
            a.wide(v);
        }
        self.layout.write(&mut a);
        a.wide(self.output);
        Parameters(a)
    }
}
/// These booleans are original entry specializations, supplied as declaration
/// data. They choose no partition, fill policy or alternative math kernel.
pub fn grouped_gu_key(kind: u32, staged: bool) -> Result<&'static str> {
    Ok(match (kind,staged) {
        (18,false)=>"23native_gu_swiglu_kernelILi18ELb0EEEvPKyPKiS6_S6_PK10block_q8_1NS0_18NativeExpertLayoutEPS7_",
        (18,true)=>"23native_gu_swiglu_kernelILi18ELb1EEEvPKyPKiS6_S6_PK10block_q8_1NS0_18NativeExpertLayoutEPS7_",
        (21,false)=>"23native_gu_swiglu_kernelILi21ELb0EEEvPKyPKiS6_S6_PK10block_q8_1NS0_18NativeExpertLayoutEPS7_",
        (21,true)=>"23native_gu_swiglu_kernelILi21ELb1EEEvPKyPKiS6_S6_PK10block_q8_1NS0_18NativeExpertLayoutEPS7_",
        (22,false)=>"23native_gu_swiglu_kernelILi22ELb0EEEvPKyPKiS6_S6_PK10block_q8_1NS0_18NativeExpertLayoutEPS7_",
        (22,true)=>"23native_gu_swiglu_kernelILi22ELb1EEEvPKyPKiS6_S6_PK10block_q8_1NS0_18NativeExpertLayoutEPS7_",
        (23,false)=>"23native_gu_swiglu_kernelILi23ELb0EEEvPKyPKiS6_S6_PK10block_q8_1NS0_18NativeExpertLayoutEPS7_",
        _=>return Err(Error::Unsupported),
    })
}
pub fn grouped_down_key(kind: u32, sub16: bool) -> Result<&'static str> {
    Ok(match (kind,sub16) {
        (20,false)=>"24native_down_multi_kernelILi20ELb0EEEvPKyPKiS6_S6_PK10block_q8_1NS0_18NativeExpertLayoutEPf",
        (20,true)=>"24native_down_multi_kernelILi20ELb1EEEvPKyPKiS6_S6_PK10block_q8_1NS0_18NativeExpertLayoutEPf",
        (42,false)=>"24native_down_multi_kernelILi42ELb0EEEvPKyPKiS6_S6_PK10block_q8_1NS0_18NativeExpertLayoutEPf",
        (42,true)=>"24native_down_multi_kernelILi42ELb1EEEvPKyPKiS6_S6_PK10block_q8_1NS0_18NativeExpertLayoutEPf",
        _=>return Err(Error::Unsupported),
    })
}

#[cfg(test)]
#[path = "native_grouped_tests.rs"]
mod grouped_tests;

#[path = "native_combine.rs"]
mod combine;
pub(in crate::flash) use combine::{CombineInput, Hits};

pub const EXPERT_QUANTIZE_KEY: &str = "20quantize_q8_1_kernelEPKfP10block_q8_1x";
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ExpertQuantize {
    pub input: u64,
    pub output: u64,
    pub elements: u64,
}
impl ExpertQuantize {
    pub fn parameters(&self) -> Parameters {
        let mut a = Arguments::new();
        for v in [self.input, self.output, self.elements] {
            a.wide(v);
        }
        Parameters(a)
    }
}
impl super::Model<'_> {
    pub(in crate::flash) fn native_expert_quantize_calls(
        &self,
        p: &super::native_mmvq::QuantizeInput<'_>,
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(super::program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let bytes = super::native_mmvq::q8_bytes(p.inputs, p.rows)?;
        let elements = u64::from(p.inputs) * u64::from(p.rows);
        let input = view(p.input, elements * 4)?;
        let output = view(p.output, bytes)?;
        if (input.address() | output.address()) & 3 != 0 {
            return Err(Error::Invalid);
        }
        super::mmq::aliases(&[input], &[output], private, operands)?;
        let role = self
            .prompt()
            .kernel_role(EXPERT_QUANTIZE_KEY)
            .map_err(|_| Error::Invalid)?
            .ok_or(Error::Missing)?;
        let args = ExpertQuantize {
            input: input.address(),
            output: output.address(),
            elements,
        }
        .parameters();
        sink(args.0.call_with(
            role,
            [
                u32::try_from(elements.div_ceil(256)).map_err(|_| Error::Bounds)?,
                1,
                1,
            ],
            [256, 1, 1],
            0,
        ))
    }
}
#[cfg(test)]
#[path = "native_ffn_tests.rs"]
mod ffn_tests;
