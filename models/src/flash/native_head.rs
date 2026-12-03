// SPDX-License-Identifier: MIT
//! Original greedy picker. Arithmetic stays in Strata's unchanged device
//! modules; the final head HC read uses the shared HC encoder.
use modelos_core::gpu::program::{Launch, Recipe};
use super::{
    program::Call,
    Model,
};
use modelos_core::{
    gpu::Result,
    memory::state::transfer::MappedRange,
};

pub const GREEDY_KEY: u32 = 285;

/// Optional views appended after the original globals and E-9 tensors.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tensor {
    Full = 0,
    Draft = 1,
    Vocabulary = 2,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Greedy {
    pub logits: u64,
    pub vocabulary: u32,
    pub ids: u64,
}
impl Greedy {
    pub fn parameters(&self) -> Launch<256> {
        Recipe::arguments::<256>([(8, self.logits), (4, (self.vocabulary) as u64), (8, self.ids)])
    }
}

/// A contiguous FP32 logit row per query, producing one int32 ID per row.
/// `vocabulary` is the head's actual width, including a draft subset width;
/// mapping subset IDs to tokens is a separate original operation.
pub struct Pick<'a> {
    pub rows: u32,
    pub vocabulary: u32,
    pub logits: MappedRange<'a>,
    pub ids: MappedRange<'a>,
}

impl Model<'_> {
    /// Architecture stages append this call to their existing recorder.
    pub(in crate::flash) fn native_greedy_calls(
        &self,
        registry: crate::flash::program::Registry<'_>,
        p: &Pick<'_>,
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        // sample_greedy_cluster's CUDA wrapper accepts these row bounds.
        let logits = p
            .logits
            .head(u64::from(p.rows) * u64::from(p.vocabulary) * 4);
        let ids = p.ids.head(u64::from(p.rows) * 4);

        let role = self.entry(registry, GREEDY_KEY)?;
        let args = Greedy {
            logits: logits.address(),
            vocabulary: p.vocabulary,
            ids: ids.address(),
        }
        .parameters();
        sink(Call {
            entry: role,
            parameters: args.bytes(),
            grid: [8, p.rows, 1],
            block: [1024, 1, 1],
            shared: 0,
            state: &[], patches: &[], cluster: Some(modelos_core::gpu::launch::Cluster {
                dimensions: [8, 1, 1],
            }),
        })
    }
}

#[cfg(test)]
#[path = "native_head_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "native_head_mix_tests.rs"]
mod mix_tests;

#[cfg(test)]
#[path = "native_head_bindings_tests.rs"]
mod bindings_tests;

#[cfg(test)]
#[path = "native_head_graph_tests.rs"]
mod graph_tests;
