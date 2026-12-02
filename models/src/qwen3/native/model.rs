// SPDX-License-Identifier: MIT
//! Image-shaped Qwen3 forward composition. Inputs are this round's rows,
//! placement and causal metadata, never captured launches or an Image DAG.
//! The owner stages the emitted Ops and publishes only after build succeeds.
use crate::qwen3::native::{
    program::{Launch, Recipe, Step},
    Error, Result,
};
use modelos_core::model::graph::{Places, Resolved, OPERANDS};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Layer {
    pub input_norm: u64,
    pub qkv_weight: u64,
    pub q_norm: u64,
    pub k_norm: u64,
    pub k: u64,
    pub v: u64,
    pub output_weight: u64,
    pub post_norm: u64,
    pub gate_up_weight: u64,
    pub down_weight: u64,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ForwardConfig {
    pub rows: u32,
    pub outputs: u32,
    pub down_splits: u32,
    pub device_cores: u32,
    pub max_sequences: u32,
    pub metadata_shared: u32,
    pub epsilon_bits: u32,
    pub attention_maximum: u32,
    pub phase: u32,
    pub max_extend: u32,
    pub kv_slots: u64,
    pub ids: u64,
    pub positions: u64,
    pub slots: u64,
    pub lengths: u64,
    pub indptr: u64,
    pub indices: u64,
    pub splits: u64,
    pub uneven: u64,
    pub residual: u64,
    pub hidden: u64,
    pub qkv: u64,
    pub attention: u64,
    pub gate_up: u64,
    pub activation: u64,
    pub mid: u64,
    pub lse: u64,
    pub partial: u64,
    pub selected: u64,
    pub logits: u64,
    pub tokens: u64,
    pub embedding: u64,
    pub rope: u64,
    pub final_norm: u64,
    pub head: u64,
    pub logits_f32: u64,
    /// Dedicated sampler scratch; it must not alias forward tensors or inputs.
    pub counters: u64,
    pub counter_zero: u64,
    pub qo: u64,
    pub layer_count: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub query_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub vocab_size: u32,
    /// Phase 0 only: the leading rows are decode rows, one per Request, that
    /// take decode attention; the rest are extend rows. Indptr then holds the
    /// decode rows' entries followed by the extend Requests' entries.
    pub decode_rows: u32,
    /// Which argument layout this Image's norm programs take: 0 is the
    /// FlashInfer CuTe norm kernels a retained Image carries, 1 is the
    /// vendored upstream SGLang rmsnorm/fused_add_rmsnorm sources.
    pub norm_abi: u32,
}
/// Borrowed layer storage makes the Rust composition API independent of the
/// retired pointer representation. There is one descriptor and one composer.
pub struct Forward<'a> {
    pub config: ForwardConfig,
    pub layers: &'a [Layer],
}
impl core::ops::Deref for Forward<'_> {
    type Target = ForwardConfig;
    fn deref(&self) -> &ForwardConfig {
        &self.config
    }
}
impl core::ops::DerefMut for Forward<'_> {
    fn deref_mut(&mut self) -> &mut ForwardConfig {
        &mut self.config
    }
}
/// CUDA launch payload has by-value ABI padding initialized by the source
/// factories. The consumer checks its length against the admitted ELF entry.
pub struct Kernel<'a> {
    /// The program role the Image's registry runs this launch with.
    pub role: &'a [u8],
    pub parameters: &'a [u8],
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared: u32,
}
pub enum Op<'a> {
    Kernel(Kernel<'a>),
    Copy {
        source: u64,
        destination: u64,
        bytes: u32,
    },
}
/// Where the argmax frame carries the token address the readback reads.
pub const ARGMAX_OUTPUT_OFFSET: usize = 1008;
/// Partition capacity the decode and metadata kernels were compiled with
/// (MAX_KV_SPLITS); an Image's split policy may ask for at most this many.
pub const MAX_KV_SPLITS: u32 = 8;
/// `ForwardConfig::norm_abi`: the FlashInfer CuTe norm kernels a retained
/// Image carries, and the vendored upstream SGLang rmsnorm sources.
pub const NORM_ABI_FLASHINFER: u32 = 0;
pub const NORM_ABI_UPSTREAM: u32 = 1;
/// The float32 bits of `1 / sqrt(dim)`, the attention scale.
fn scale_bits(dim: u32) -> i64 {
    let x = f64::from(dim);
    let mut root = x;
    for _ in 0..32 {
        root = (root + x / root) * 0.5;
    }
    i64::from(((1.0 / root) as f32).to_bits())
}
fn kernel(role: &[u8], l: &Launch, sink: &mut impl FnMut(Op<'_>) -> Result<()>) -> Result<()> {
    sink(Op::Kernel(Kernel { role, parameters: &l.parameters[..l.bytes], grid: l.grid, block: l.block, shared: l.shared }))
}
/// The dense graph's live ports and weight roles, numbered as `modelos.arch`
/// declares them (`tools/arch/graph.rs`). A layer's K and V are its KV ports.
impl Places for Forward<'_> {
    fn weight(&self, layer: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
        let address = if role < 3 {
            [self.embedding, self.final_norm, self.head][role as usize]
        } else {
            let l = self.layers.get(layer as usize).ok_or(modelos_core::Error::Invalid)?;
            *[l.input_norm, l.qkv_weight, l.q_norm, l.k_norm, l.output_weight,
                l.post_norm, l.gate_up_weight, l.down_weight]
                .get(role as usize - 3).ok_or(modelos_core::Error::Invalid)?
        };
        Ok((address, 0))
    }

    fn live(&self, layer: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
        let f = &self.config;
        let kv = |pick: fn(&Layer) -> u64| {
            self.layers.get(layer as usize).map(pick).ok_or(modelos_core::Error::Invalid)
        };
        let ports = [
            f.ids, f.positions, f.slots, f.lengths, f.indptr, f.indices, f.splits, f.uneven,
            f.residual, f.hidden, f.qkv, f.attention, f.gate_up, f.activation, f.mid, f.lse,
            f.partial, f.selected, f.logits, f.tokens, f.rope, f.logits_f32, f.counters, f.qo,
        ];
        Ok((
            match role {
                24 => kv(|l| l.k)?,
                25 => kv(|l| l.v)?,
                _ => *ports.get(role as usize).ok_or(modelos_core::Error::Invalid)?,
            },
            0,
        ))
    }
}

impl Forward<'_> {
    /// Lower one stage the OS composer resolved from the Image's graph; `o`
    /// holds the stage's operands in the graph's order. A sampled round visits
    /// segments 0 and 1, a hidden chunk only segment 0 (no gather, LM-head,
    /// sampler or generated token). `last_rows` is the owner-selected final
    /// token row of each Request that finishes prefill, or each decode row.
    /// Errors may leave private staging Ops; callers MUST NOT post them.
    #[allow(clippy::too_many_arguments)]
    pub fn lower(
        &self,
        recipe: &Recipe<'_>,
        last_rows: &[u32],
        sample: bool,
        op: &str,
        layer: u32,
        o: &[Resolved],
        sink: &mut impl FnMut(Op<'_>) -> Result<()>,
    ) -> Result<()> {
        let f = self;
        let a = |i: usize| o.get(i).map(|r| r.value).ok_or(Error::Invalid);
        let outputs = last_rows.len() as u32;
        let hidden = f.hidden_size;
        match op {
            "select" => {
                let (rows, selected) = (a(0)?, a(1)?);
                // An owner may bind selected to the exact contiguous hidden-row
                // view; the final norm has completed before the head reads it.
                // A distinct selected buffer keeps the ordinary gather.
                let hidden_bytes = u64::from(hidden) * 2;
                let alias = selected == rows + u64::from(last_rows[0]) * hidden_bytes
                    && last_rows.windows(2).all(|r| r[1] == r[0] + 1);
                // Copy each adjacent gather run once.
                let mut i = if alias { last_rows.len() } else { 0 };
                while i < last_rows.len() {
                    let mut end = i + 1;
                    while end < last_rows.len() && last_rows[end] == last_rows[end - 1] + 1 {
                        end += 1;
                    }
                    let bytes = u32::try_from((end - i) as u64 * hidden_bytes).map_err(|_| Error::Bounds)?;
                    let source = rows + u64::from(last_rows[i]) * hidden_bytes;
                    sink(Op::Copy { source, destination: selected + i as u64 * hidden_bytes, bytes })?;
                    i = end;
                }
                Ok(())
            }
            _ => {
                let input = |name: &[u8]| {
                    Ok(match name {
                        b"sample" => i64::from(sample),
                        b"outputs" => i64::from(outputs),
                        b"rows" => f.rows.into(),
                        b"config_outputs" => f.outputs.into(),
                        b"max_extend" => f.max_extend.into(),
                        b"kv_slots" => f.kv_slots as i64,
                        b"scale_bits" => scale_bits(f.head_dim),
                        b"layer" => layer.into(),
                        b"hidden" => f.hidden_size.into(),
                        b"vocab" => f.vocab_size.into(),
                        b"intermediate" => f.intermediate_size.into(),
                        b"query_heads" => f.query_heads.into(),
                        b"kv_heads" => f.kv_heads.into(),
                        b"head_dim" => f.head_dim.into(),
                        b"epsilon" => f.epsilon_bits.into(),
                        b"norm_abi" => f.norm_abi.into(),
                        b"phase" => f.phase.into(),
                        b"decode_rows" => f.decode_rows.into(),
                        b"attention_maximum" => f.attention_maximum.into(),
                        b"device_cores" => f.device_cores.into(),
                        b"metadata_shared" => f.metadata_shared.into(),
                        b"down_splits" => f.down_splits.into(),
                        b"logits_f32" => f.logits_f32 as i64,
                        b"tokens" => f.tokens as i64,
                        b"partial" => f.partial as i64,
                        b"counters" => f.counters as i64,
                        b"counter_zero" => f.counter_zero as i64,
                        _ => return Err(Error::Invalid),
                    })
                };
                let mut addresses = [0; OPERANDS];
                addresses.iter_mut().zip(o).for_each(|(a, r)| *a = r.value);
                recipe.stage(op.as_bytes(), f.device_cores, input, &addresses[..o.len().min(OPERANDS)], &mut |step| match step {
                    Step::Kernel { role, launch } => kernel(role, launch, sink),
                    Step::Copy { source, destination, bytes } => sink(Op::Copy { source, destination, bytes }),
                })
            }
        }
    }
}
