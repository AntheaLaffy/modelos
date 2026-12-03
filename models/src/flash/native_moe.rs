// SPDX-License-Identifier: MIT
//! Original native MoE routing ABI. The graph supplies dataflow; Join and the
//! common engine retain Expert transfers, CPU work and publication ownership.
use crate::flash::program::Call;
use modelos_core::gpu::program::{Launch, Recipe};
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

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Route {
    pub logits: u64,
    pub ids: u64,
    pub weights: u64,
    pub rows: u32,
}
impl Route {
    pub(crate) fn parameters(&self) -> Launch<256> {
        Recipe::arguments([(8, self.logits), (8, self.ids), (8, self.weights)].into_iter()
            .chain((self.rows > 1).then_some((4, u64::from(self.rows)))))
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
    pub(crate) fn parameters(&self) -> Launch<96> {
        Recipe::arguments::<96>([
            (8, self.ids), (4, (self.entries) as u64), (4, (self.top_k) as u64), (8, self.residency),
            (4, (self.experts) as u64), (8, self.cache_base), (8, self.offsets), (8, self.blob),
            (8, self.plan), (8, self.capacity), (8, 0), (4, (0) as u64), (8, self.plan_err),
        ])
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
        registry: crate::flash::program::Registry<'_>,
        p: &RouterInput<'_>,
        sink: &mut dyn FnMut(super::program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let key = router_key(p.rows)?;
        let role = self.entry_role(registry, key)?;
        let args = Route {
            logits: p.logits.address(),
            ids: p.ids.address(),
            weights: p.weights.address(),
            rows: p.rows,
        }
        .parameters();
        sink(
            Call::with(&args, role, [p.rows.div_ceil(8), 1, 1], [32, 8, 1], 0),
        )
    }
}
impl super::Model<'_> {
    pub(in crate::flash) fn resident_plan_calls(
        &self,
        registry: crate::flash::program::Registry<'_>,
        p: &PlanInput<'_>,
        sink: &mut dyn FnMut(super::program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self.prompt().weights().geometry();
        let live = self.live();
        let entries = p.rows * g.top_k;
        let role = self.entry_role(registry, RESIDENT_PLAN_KEY)?;
        let row = u64::from(g.experts) * 4;
        let args = ResidentPlan {
            ids: p.ids.head(u64::from(entries) * 4).address(),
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
        sink(Call::with(&args, role, [1, 1, 1], [128, 1, 1], 0))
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
    pub(crate) fn parameters(&self) -> Launch<256> {
        Recipe::arguments::<256>([(8, self.gate), (8, self.up), (8, self.output), (4, (self.elements) as u64)])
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
    pub(crate) fn parameters(&self) -> Launch<256> {
        Recipe::arguments::<256>([(8, self.output), (8, self.scalar), (4, (self.vectors) as u64)])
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
        registry: crate::flash::program::Registry<'_>,
        p: &SwigluInput<'_>,
        sink: &mut dyn FnMut(super::program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self.prompt().weights().geometry();
        let elements = p.rows * g.ff;

        let role = self.entry_role(registry, SWIGLU_KEY)?;
        let args = SwigluQuantize {
            gate: p.gate.address(),
            up: p.up.address(),
            output: p.output.address(),
            elements,
        }
        .parameters();
        sink(
            Call::with(&args, role, [elements.div_ceil(256), 1, 1], [256, 1, 1], 0),
        )
    }
    pub(in crate::flash) fn native_shared_scale_calls(
        &self,
        registry: crate::flash::program::Registry<'_>,
        p: &ScaleInput<'_>,
        sink: &mut dyn FnMut(super::program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let g = self.prompt().weights().geometry();

        let role = self.entry_role(registry, SCALE_KEY)?;
        let args = SigmoidScale {
            output: p.output.address(),
            scalar: p.scalar.address(),
            vectors: g.n / 4,
        }
        .parameters();
        sink(
            Call::with(&args, role, [(g.n / 4).div_ceil(128), p.rows, 1], [128, 1, 1], 0),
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
    pub(crate) fn from_format(f: &super::Format) -> Self {
        Self {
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
        }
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
    pub(crate) fn parameters(&self) -> Launch<256> {
        Recipe::arguments::<256>([
            (8, self.pointers), (8, self.starts), (8, self.counts),
            (8, self.entries), (8, self.input), (4, (self.layout.gu_type) as u64),
            (4, (self.layout.down_type) as u64), (8, self.layout.hidden), (8, self.layout.feed_forward),
            (8, self.layout.gu_row), (8, self.layout.down_row), (8, self.layout.up_offset),
            (8, self.layout.down_offset), (8, self.layout.bytes), (8, self.layout.tail_offset),
            (4, (self.layout.hadamard) as u64), (8, self.layout.signs), (8, self.output),
        ])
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
    pub(crate) fn parameters(&self) -> Launch<256> {
        Recipe::arguments::<256>([(8, self.input), (8, self.output), (8, self.elements)])
    }
}
impl super::Model<'_> {
    pub(in crate::flash) fn native_expert_quantize_calls(
        &self,
        registry: crate::flash::program::Registry<'_>,
        p: &super::native_mmvq::QuantizeInput<'_>,
        sink: &mut dyn FnMut(super::program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let bytes = super::native_mmvq::q8_bytes(p.inputs, p.rows)?;
        let elements = u64::from(p.inputs) * u64::from(p.rows);
        let input = p.input.head(elements * 4);
        let output = p.output.head(bytes);

        let role = self.entry_role(registry, EXPERT_QUANTIZE_KEY)?;
        let args = ExpertQuantize {
            input: input.address(),
            output: output.address(),
            elements,
        }
        .parameters();
        sink(Call::with(&args,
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
