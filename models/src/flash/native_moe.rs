// SPDX-License-Identifier: MIT
//! Original native MoE routing ABI. The graph supplies dataflow; Join and the
//! common engine retain Expert transfers, CPU work and publication ownership.
use super::program::Arguments;
use modelos_core::{
    gpu::{Error, Result},
    memory::state::transfer::MappedRange,
};
mod native_grouped;
pub use native_grouped::{DeclaredGroups, GroupTables, GroupWork};
pub(crate) fn router_key(rows: u32) -> Result<&'static str> {
    Ok(match rows {
        1 => "5routeEPKfPiPf",
        2..=8 => "11route_multiEPKfPiPfi",
        _ => return Err(Error::Invalid),
    })
}
use crate::flash::program::Parameters;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Route {
    pub logits: u64,
    pub ids: u64,
    pub weights: u64,
    pub rows: u32,
}
impl Route {
    pub(crate) fn parameters(&self) -> Result<Parameters> {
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
/// Strata's verify window plan (`resident_plan`, `verify_kernels.cu`): when
/// every routed Expert of a layer is in the residency table, the layer's
/// group tables (counts, starts, destinations, tokens, pointers) are written
/// on the device, in the pool's layout and order. Otherwise the plan is left
/// empty and `plan_err` is set, and the host plans the layer.
pub const RESIDENT_PLAN_KEY: &str = "20resident_plan_kernelEPKiiiS3_iPKhPKyxPixPjjPVj";

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct ResidentPlan {
    pub ids: u64,
    pub entries: u32,
    pub top_k: u32,
    pub residency: u64,
    pub experts: u32,
    pub cache_base: u64,
    pub offsets: u64,
    pub blob: u64,
    pub plan: u64,
    pub capacity: u64,
    pub plan_err: u64,
}
impl ResidentPlan {
    pub(crate) fn parameters(&self) -> Parameters<96> {
        let mut a = super::program::ArgumentBytes::new();
        a.wide(self.ids);
        a.word(self.entries);
        a.word(self.top_k);
        a.wide(self.residency);
        a.word(self.experts);
        a.wide(self.cache_base);
        a.wide(self.offsets);
        a.wide(self.blob);
        a.wide(self.plan);
        a.wide(self.capacity);
        // No skip word and no ring: the host decides from `plan_err`.
        a.wide(0);
        a.word(0);
        a.wide(self.plan_err);
        Parameters(a)
    }
}
pub(in crate::flash) struct PlanInput<'a> {
    pub layer: u32,
    pub rows: u32,
    pub ids: MappedRange<'a>,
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
        sink: &mut dyn FnMut(super::program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let key = router_key(p.rows)?;
        let logits = p.logits.head(u64::from(p.rows) * 512 * 4)?;
        let ids = p.ids.head(u64::from(p.rows) * 10 * 4)?;
        let weights = p.weights.head(ids.bytes())?;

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
impl super::Model<'_> {
    pub(in crate::flash) fn resident_plan_calls(
        &self,
        p: &PlanInput<'_>,
        sink: &mut dyn FnMut(super::program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self.geometry();
        let live = self.live();
        let entries = p.rows.checked_mul(g.top_k).ok_or(Error::Bounds)?;
        // One thread per routed entry in one block of 128.
        if entries == 0 || entries > 128 || p.layer >= live.residency.layers {
            return Err(Error::Invalid);
        }
        let role = self
            .prompt()
            .kernel_role(RESIDENT_PLAN_KEY)
            .map_err(|_| Error::Invalid)?
            .ok_or(Error::Missing)?;
        let row = u64::from(g.experts) * 4;
        let args = ResidentPlan {
            ids: p.ids.head(u64::from(entries) * 4)?.address(),
            entries,
            top_k: g.top_k,
            residency: live.residency.va + u64::from(p.layer) * row,
            experts: g.experts,
            cache_base: live.plan.cache_base,
            offsets: live.residency.offsets_va(),
            blob: live.plan.cache_blob,
            plan: live.roles.plan.va,
            capacity: u64::from(live.plan.cap),
            plan_err: live.roles.plan_err.va,
        }
        .parameters();
        sink(args.0.call_with(role, [1, 1, 1], [128, 1, 1], 0))
    }
}
#[cfg(test)]
#[path = "native_moe_tests.rs"]
mod tests;

pub const SWIGLU_KEY: &str = "34native_swiglu_quantize_q8_1_kernelEPKfS3_PNS1_8Q81BlockEi";
pub(crate) const SCALE_KEY: &str = "30sigmoid_scale_rows_vec4_kernelEP6float4PKfi";
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct SwigluQuantize {
    pub gate: u64,
    pub up: u64,
    pub output: u64,
    pub elements: u32,
}
impl SwigluQuantize {
    pub(crate) fn parameters(&self) -> Parameters {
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
pub(crate) struct SigmoidScale {
    pub output: u64,
    pub scalar: u64,
    pub vectors: u32,
}
impl SigmoidScale {
    pub(crate) fn parameters(&self) -> Parameters {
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
impl super::Model<'_> {
    pub(in crate::flash) fn native_shared_swiglu_calls(
        &self,
        p: &SwigluInput<'_>,
        sink: &mut dyn FnMut(super::program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        router_key(p.rows)?;
        let g = self.geometry();
        let elements = p.rows.checked_mul(g.ff).ok_or(Error::Bounds)?;
        let gate = p.gate.head(u64::from(elements) * 4)?;
        let up = p.up.head(gate.bytes())?;
        let output = p.output.head(super::native_mmvq::q8_bytes(g.ff, p.rows)?)?;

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
        sink: &mut dyn FnMut(super::program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        router_key(p.rows)?;
        let g = self.geometry();
        let scalar = p.scalar.head(u64::from(p.rows) * 4)?;
        let output = p.output.head(u64::from(p.rows) * u64::from(g.n) * 4)?;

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
pub(crate) struct ExpertLayout {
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
    pub(crate) fn from_format(f: &super::Format) -> Result<Self> {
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
pub(crate) struct Grouped {
    pub pointers: u64,
    pub starts: u64,
    pub counts: u64,
    pub entries: u64,
    pub input: u64,
    pub layout: ExpertLayout,
    pub output: u64,
}
impl Grouped {
    pub(crate) fn parameters(&self) -> Parameters {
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
pub(crate) fn grouped_gu_key(kind: u32, staged: bool) -> Result<&'static str> {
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
pub(crate) fn grouped_down_key(kind: u32, sub16: bool) -> Result<&'static str> {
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
pub(in crate::flash) use combine::CombineInput;

pub(crate) const EXPERT_QUANTIZE_KEY: &str = "20quantize_q8_1_kernelEPKfP10block_q8_1x";
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct ExpertQuantize {
    pub input: u64,
    pub output: u64,
    pub elements: u64,
}
impl ExpertQuantize {
    pub(crate) fn parameters(&self) -> Parameters {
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
        sink: &mut dyn FnMut(super::program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let bytes = super::native_mmvq::q8_bytes(p.inputs, p.rows)?;
        let elements = u64::from(p.inputs) * u64::from(p.rows);
        let input = p.input.head(elements * 4)?;
        let output = p.output.head(bytes)?;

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
