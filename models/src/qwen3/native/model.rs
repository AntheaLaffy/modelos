// SPDX-License-Identifier: MIT
//! Image-shaped Qwen3 forward composition. Inputs are this round's rows,
//! placement and causal metadata, never captured launches or an Image DAG.
//! The owner stages the emitted Ops and publishes only after build succeeds.
use crate::qwen3::native::{
    program::{Launch, Recipe},
    Error, Result,
};
use modelos_core::model::graph::{Places, Resolved};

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
fn launch(
    recipe: &Recipe<'_>,
    role: &[u8],
    entry: &[u8],
    args: &[i64],
    addresses: &[u64],
    sink: &mut impl FnMut(Op<'_>) -> Result<()>,
) -> Result<()> {
    let l = recipe.launch(recipe.entry(entry)?, args, addresses)?;
    kernel(role, &l, sink)
}
fn kernel(role: &[u8], l: &Launch, sink: &mut impl FnMut(Op<'_>) -> Result<()>) -> Result<()> {
    sink(Op::Kernel(Kernel { role, parameters: &l.parameters[..l.bytes], grid: l.grid, block: l.block, shared: l.shared }))
}
fn norm(
    f: &Forward,
    recipe: &Recipe<'_>,
    fused: bool,
    addresses: [u64; 3],
    sink: &mut impl FnMut(Op<'_>) -> Result<()>,
) -> Result<()> {
    let (role, entry): (_, &[u8]) = match (fused, f.norm_abi == NORM_ABI_UPSTREAM) {
        (false, false) => (b"rms_norm" as &[u8], b"rms_norm" as &[u8]),
        (true, false) => (b"add_rms_norm", b"add_rms_norm"),
        (false, true) => (b"rms_norm", b"rms_norm_upstream"),
        (true, true) => (b"add_rms_norm", b"add_rms_norm_upstream"),
    };
    let args = [f.rows.into(), f.hidden_size.into(), f.epsilon_bits.into()];
    launch(recipe, role, entry, &args, &addresses, sink)
}
fn gemm(
    f: &Forward,
    recipe: &Recipe<'_>,
    rows: u32,
    n: u32,
    k: u32,
    split_budget: u32,
    input: u64,
    weight: u64,
    output: u64,
    partial: u64,
    sink: &mut impl FnMut(Op<'_>) -> Result<()>,
) -> Result<()> {
    let (m, n, k) = (i64::from(rows), i64::from(n), i64::from(k));
    if rows == 1 {
        let lanes = if n >= k { 8 } else { 16 };
        let l = recipe.launch(recipe.entry(b"gemv")?, &[m, n, k, lanes, 64 / lanes], &[input, weight, output])?;
        return kernel(b"gemv", &l, sink);
    }
    let (entry, splits) = recipe.select(b"gemm_bf16", &[m, n, k, i64::from(split_budget)], f.device_cores)?;
    let role = recipe.entry_name(entry)?;
    let destination = if splits > 1 { partial } else { output };
    let args = [m, n, k, i64::from(splits), 0];
    let l = recipe.launch(entry, &args, &[input, weight, output, destination])?;
    kernel(role, &l, sink)?;
    if splits > 1 {
        let reduce = [m, n, k, i64::from(splits), 16];
        let mut l = recipe.launch(recipe.entry(b"splitk")?, &reduce, &[destination, output])?;
        l.shared = 0;
        kernel(b"splitk", &l, sink)?;
    }
    Ok(())
}

/// The dense graph's live ports and weight roles, numbered as `modelos.arch`
/// declares them (`tools/arch/graph.rs`). A layer's K and V are its KV ports.
impl Places for Forward<'_> {
    fn weight(&self, layer: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
        let l = self.layers.get(layer as usize);
        let at = |pick: fn(&Layer) -> u64| l.map(pick).ok_or(modelos_core::Error::Invalid);
        Ok((
            match role {
                0 => self.embedding,
                1 => self.final_norm,
                2 => self.head,
                3 => at(|l| l.input_norm)?,
                4 => at(|l| l.qkv_weight)?,
                5 => at(|l| l.q_norm)?,
                6 => at(|l| l.k_norm)?,
                7 => at(|l| l.output_weight)?,
                8 => at(|l| l.post_norm)?,
                9 => at(|l| l.gate_up_weight)?,
                10 => at(|l| l.down_weight)?,
                _ => return Err(modelos_core::Error::Invalid),
            },
            0,
        ))
    }
    fn state(&self, _: u32) -> modelos_core::Result<(u64, u64)> {
        Err(modelos_core::Error::Invalid)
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
        // Decode-attention rows: all rows of a decode Step, the leading
        // decode_rows of an extend Step (which keeps at least one extend row).
        let decode_rows = if f.phase == 1 { f.rows } else { f.decode_rows };
        let hidden = f.hidden_size;
        let query = f.query_heads * f.head_dim;
        let kv = f.kv_heads * f.head_dim;
        let qkv = query + (kv * 2);
        // The sampler's counters are its dedicated scratch, not transformer
        // data. Prepare them before compute so their independent CE write does
        // not split the dependent forward into another host-visible root.
        let reduce = || {
            let args = [outputs.into(), f.vocab_size.into(), 1, 512];
            recipe.launch(recipe.entry(b"argmax")?, &args, &[f.logits_f32, f.tokens, f.partial, f.counters])
        };
        match op {
            "embedding" => {
                if sample {
                    let bytes = reduce()?.semaphore_bytes;
                    if bytes != 0 {
                        let bytes = u32::try_from(bytes).map_err(|_| Error::Bounds)?;
                        sink(Op::Copy { source: f.counter_zero, destination: f.counters, bytes })?;
                    }
                }
                let args = [f.rows.into(), f.hidden_size.into(), f.vocab_size.into(), 8];
                launch(recipe, b"embedding", b"embedding", &args, &[a(1)?, a(2)?, a(0)?], sink)
            }
            "metadata" if decode_rows != 0 => {
                let args = [
                    decode_rows.into(),
                    f.query_heads.into(),
                    f.kv_heads.into(),
                    f.attention_maximum.into(),
                    f.device_cores.into(),
                    f.metadata_shared.into(),
                ];
                launch(recipe, b"metadata", b"metadata", &args, &[a(1)?, a(0)?, a(2)?], sink)
            }
            "input_norm" if layer == 0 => norm(f, recipe, false, [a(0)?, a(2)?, a(1)?], sink),
            "input_norm" => norm(f, recipe, true, [a(1)?, a(0)?, a(2)?], sink),
            "post_norm" | "final_norm" => norm(f, recipe, true, [a(0)?, a(1)?, a(2)?], sink),
            "qkv" | "output" | "gate_up" | "down" | "head" => {
                let (rows, n, k, splits) = match op {
                    "qkv" => (f.rows, qkv, hidden, 1),
                    "output" => (f.rows, hidden, query, 1),
                    "gate_up" => (f.rows, f.intermediate_size * 2, hidden, 1),
                    "down" => (f.rows, hidden, f.intermediate_size, f.down_splits),
                    _ => (outputs, f.vocab_size, hidden, 1),
                };
                gemm(f, recipe, rows, n, k, splits, a(0)?, a(1)?, a(2)?, a(3)?, sink)
            }
            "attention" => {
                let [qkv_rows, q_norm, k_norm, rope, positions, k, v, slots] =
                    [a(0)?, a(1)?, a(2)?, a(3)?, a(4)?, a(5)?, a(6)?, a(7)?];
                let [indptr, indices, splits, uneven, mid, lse, attention, qo] =
                    [a(8)?, a(9)?, a(10)?, a(11)?, a(12)?, a(13)?, a(14)?, a(15)?];
                // The three upstream SGLang launches the fused kernel replaced:
                // QK norm, rotary (original table) and the KV-slot store.
                let heads = [f.rows.into(), f.query_heads.into(), f.kv_heads.into(), f.head_dim.into()];
                let with = |last: i64| [heads[0], heads[1], heads[2], heads[3], last];
                launch(recipe, b"qk_norm", b"qk_norm", &with(f.epsilon_bits.into()), &[qkv_rows, q_norm, k_norm], sink)?;
                launch(recipe, b"rope", b"rope", &heads, &[qkv_rows, rope, positions], sink)?;
                let views = [qkv_rows + u64::from(query) * 2, qkv_rows + u64::from(query + kv) * 2];
                launch(recipe, b"kv_store", b"kv_store", &with(f.kv_slots as i64), &[views[0], views[1], k, v, slots], sink)?;
                if f.phase == 0 {
                    // Extend rows follow the decode rows: offset their Q, new K/V
                    // and output views, and read their own indptr entries.
                    let skip = u64::from(decode_rows);
                    let base = qkv_rows + skip * u64::from(qkv) * 2;
                    let args = [
                        (f.rows - decode_rows).into(),
                        (f.outputs - decode_rows).into(),
                        f.max_extend.into(),
                        qkv.into(),
                        f.query_heads.into(),
                        f.kv_heads.into(),
                        f.head_dim.into(),
                        scale_bits(f.head_dim),
                    ];
                    let extend_indptr = if skip == 0 { indptr } else { indptr + (skip + 1) * 4 };
                    let addresses = [
                        base,
                        base + u64::from(query) * 2,
                        base + u64::from(query + kv) * 2,
                        attention + skip * u64::from(query) * 2,
                        k,
                        v,
                        qo,
                        extend_indptr,
                        indices,
                    ];
                    launch(recipe, b"prefill_attention", b"extend", &args, &addresses, sink)?;
                }
                if decode_rows != 0 {
                    let rows = i64::from(decode_rows);
                    let (qh, kvh, hd) = (f.query_heads.into(), f.kv_heads.into(), f.head_dim.into());
                    let args = [rows, qh, kvh, hd, f.attention_maximum.into(), scale_bits(f.head_dim)];
                    let addresses = [qkv_rows, k, v, indptr, indices, mid, lse, splits, uneven];
                    launch(recipe, b"attention1", b"decode_partial", &args, &addresses, sink)?;
                    let addresses = [mid, lse, attention, indptr, splits];
                    launch(recipe, b"attention2", b"decode_merge", &[rows, qh, hd], &addresses, sink)?;
                }
                Ok(())
            }
            "activation" => {
                let args = [f.rows.into(), f.intermediate_size.into()];
                launch(recipe, b"silu", b"silu", &args, &[a(0)?, a(1)?], sink)
            }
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
            "sample" => {
                launch(recipe, b"cast", b"cast", &[outputs.into(), f.vocab_size.into()], &[a(0)?, a(1)?], sink)?;
                kernel(b"argmax", &reduce()?, sink)
            }
            "metadata" | "residual" => Ok(()),
            _ => Err(Error::Invalid),
        }
    }
}
