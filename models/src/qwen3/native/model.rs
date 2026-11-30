// SPDX-License-Identifier: MIT
//! Image-shaped Qwen3 forward composition. Inputs are this round's rows,
//! placement and causal metadata, never captured launches or an Image DAG.
//! The owner stages the emitted Ops and publishes only after build succeeds.
use crate::qwen3::native::{
    attention::{DecodeAttention, Metadata, MAX_KV_SPLITS},
    extend::ExtendAttention,
    gemm::{WmmaGemm, WmmaVariant},
    gemv::Gemv,
    helpers::{Helper, ADD_RMS_NORM, KV_STORE, QK_NORM, RMS_NORM, ROPE, SILU_MUL},
    selection::{self, Factory},
    tensor::{TensorKernel, ARGMAX, CAST_LOGITS, EMBEDDING},
    tensor_gemm::TensorMatrix,
    Error, Result,
};

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Embedding,
    Rms,
    Gemm,
    Qk,
    Rope,
    Kv,
    Attention1,
    Attention2,
    AddRms,
    Silu,
    SplitK,
    Metadata,
    Argmax,
    Cast,
    Prefill,
    PrefillQkv,
    PrefillOutput,
    PrefillGateUp,
    PrefillDown,
    Gemv,
    Wmma32K128,
    Wmma32K64,
    Wmma16OneStage,
    Tensor64K32SixStage,
    Tensor128x64K64,
    Tensor128x64K32,
    Tensor64x128K64,
    Tensor128x256K32,
    LoraAddQ,
    LoraAddV,
    Tensor64x256K32FourStage,
    UnsplitOutput,
    UnsplitDown,
    UnsplitQkv,
    UnsplitGateUp,
}
impl Role {
    pub fn name(self) -> &'static str {
        match self {
            Self::Embedding => "embedding",
            Self::Rms => "rms_norm",
            Self::Gemm => "gemm",
            Self::Qk => "qk_norm",
            Self::Rope => "rope",
            Self::Kv => "kv_store",
            Self::Attention1 => "attention1",
            Self::Attention2 => "attention2",
            Self::AddRms => "add_rms_norm",
            Self::Silu => "silu",
            Self::SplitK => "splitk",
            Self::Metadata => "metadata",
            Self::Argmax => "argmax",
            Self::Cast => "cast",
            Self::Prefill => "prefill_attention",
            Self::PrefillQkv => "prefill_qkv_gemm",
            Self::PrefillOutput => "prefill_output_gemm",
            Self::PrefillGateUp => "prefill_gate_up_gemm",
            Self::PrefillDown => "prefill_down_gemm",
            Self::Gemv => "gemv",
            Self::Wmma32K128 => "gemm_w32_k128",
            Self::Wmma32K64 => "gemm_w32_k64",
            Self::Wmma16OneStage => "gemm_w16_stage1",
            Self::Tensor64K32SixStage => "gemm_t64_k32_s6",
            Self::Tensor128x64K64 => "gemm_t128x64_k64",
            Self::Tensor128x64K32 => "gemm_t128x64_k32",
            Self::Tensor64x128K64 => "gemm_t64x128_k64",
            Self::Tensor128x256K32 => "gemm_t128x256_k32",
            Self::LoraAddQ => "lora_add_q",
            Self::LoraAddV => "lora_add_v",
            Self::Tensor64x256K32FourStage => "gemm_t64x256_k32",
            Self::UnsplitOutput => "gemm_unsplit_output",
            Self::UnsplitDown => "gemm_unsplit_down",
            Self::UnsplitQkv => "gemm_unsplit_qkv",
            Self::UnsplitGateUp => "gemm_unsplit_gate_up",
        }
    }
}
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
/// Owner-bound padded rank8/alpha16 adapters. A is [128,1024], B is
/// [2048 or1024,128]; unused rank columns/rows are zero. Objects remain leased
/// through the final GPU fence. This descriptor contains no captured addresses.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct LoraLayer {
    pub a_q: u64,
    pub b_q: u64,
    pub a_v: u64,
    pub b_v: u64,
}
#[repr(C)]
pub struct Lora<'a> {
    pub partial: u64, // 64*128*8 BF16
    pub z: u64,       // 64*128 BF16
    pub delta: u64,   // 64*2048 BF16
    pub layers: &'a [LoraLayer],
}
/// Owner-held Tensor storage for actual forward activations needed by LoRA
/// backward. Per layer: x[64,1024], zq[64,128], zv[64,128], all BF16.
/// It is a current-round operand, never part of an immutable launch graph.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct SavedActivation {
    pub offset: u64,
    pub bytes: u64,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct LayerTape {
    pub layer_bytes: u64,
    pub input_hidden: SavedActivation,
    pub input_residual: SavedActivation,
    pub post_hidden: SavedActivation,
    pub post_residual: SavedActivation,
    pub gate_up: SavedActivation,
    pub rotated_qkv: SavedActivation,
    pub attention: SavedActivation,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct LoraTape {
    pub address: u64,
    pub bytes: u64,
    /// Optional separate Tensor: final norm pair, then last post-norm pair, BF16.
    pub final_inputs: u64,
    /// Raw packed QKV bytes saved per layer, after adapters and before norm/RoPE.
    pub qkv_layer_bytes: u64,
    pub saved: LayerTape,
}
impl LoraTape {
    // The original adapter entries use a padded 128-column intermediate.
    // This is an entry ABI, not the hidden width or row count of a model.
    const PADDED_RANK: u64 = 128;
    fn hidden_bytes(forward: &Forward<'_>) -> Result<u64> {
        u64::from(forward.rows)
            .checked_mul(u64::from(forward.hidden_size))
            .and_then(|n| n.checked_mul(2))
            .ok_or(Error::Bounds)
    }
    fn reduced_bytes(forward: &Forward<'_>) -> Result<u64> {
        u64::from(forward.rows)
            .checked_mul(Self::PADDED_RANK)
            .and_then(|n| n.checked_mul(2))
            .ok_or(Error::Bounds)
    }
    fn layer_bytes(forward: &Forward<'_>) -> Result<u64> {
        let hidden = Self::hidden_bytes(forward)?;
        Self::reduced_bytes(forward)?
            .checked_mul(2)
            .and_then(|n| n.checked_add(hidden))
            .ok_or(Error::Bounds)
    }
    /// Bytes for saved hidden and both adapter intermediates across the
    /// selected Image's layers. This sizes storage; it does not admit kernels
    /// at a geometry their original specialization does not support.
    pub fn base_bytes(forward: &Forward<'_>) -> Result<u64> {
        Self::layer_bytes(forward)?
            .checked_mul(u64::try_from(forward.layers.len()).map_err(|_| Error::Bounds)?)
            .ok_or(Error::Bounds)
    }
    fn save(
        &self,
        layer: usize,
        forward: &Forward<'_>,
        view: SavedActivation,
        source: u64,
        sink: &mut impl FnMut(Op<'_>) -> Result<()>,
    ) -> Result<()> {
        if view.bytes == 0 {
            return Ok(());
        }
        let destination = self.address
            + Self::base_bytes(forward)?
            + forward.layers.len() as u64 * self.qkv_layer_bytes
            + layer as u64 * self.saved.layer_bytes
            + view.offset;
        sink(Op::Copy {
            source,
            destination,
            bytes: view.bytes as u32,
        })
    }
    fn validate(&self, lora: &Lora, forward: &Forward<'_>) -> Result<()> {
        let per_layer = self
            .qkv_layer_bytes
            .checked_add(self.saved.layer_bytes)
            .ok_or(Error::Bounds)?;
        let required = Self::base_bytes(forward)?
            .checked_add(
                per_layer
                    .checked_mul(lora.layers.len() as u64)
                    .ok_or(Error::Bounds)?,
            )
            .ok_or(Error::Bounds)?;
        for view in [
            self.saved.input_hidden,
            self.saved.input_residual,
            self.saved.post_hidden,
            self.saved.post_residual,
            self.saved.gate_up,
            self.saved.rotated_qkv,
            self.saved.attention,
        ] {
            if view.offset > self.saved.layer_bytes
                || view.bytes > self.saved.layer_bytes - view.offset
                || view.bytes > u32::MAX as u64
            {
                return Err(Error::Bounds);
            }
        }
        let end = self.address.checked_add(self.bytes).ok_or(Error::Bounds)?;
        if self.address == 0 || self.address & 15 != 0 || self.bytes < required || end > 1 << 57 {
            return Err(Error::Bounds);
        }
        let overlaps = |a: u64, n: u64| self.address < a + n && a < end;
        if overlaps(lora.partial, 131072)
            || overlaps(lora.z, 16384)
            || overlaps(lora.delta, 262144)
            || lora.layers.iter().any(|l| {
                [
                    (l.a_q, 262144),
                    (l.b_q, 524288),
                    (l.a_v, 262144),
                    (l.b_v, 262144),
                ]
                .iter()
                .any(|&(a, n)| overlaps(a, n))
            })
        {
            return Err(Error::Invalid);
        }
        Ok(())
    }
}
impl Lora<'_> {
    fn validate(&self, f: &Forward<'_>) -> Result<()> {
        // These two source-compiled slice binaries have fixed64-row extents.
        if f.rows != 64
            || f.hidden_size != 1024
            || f.query_heads.checked_mul(f.head_dim) != Some(2048)
            || f.kv_heads.checked_mul(f.head_dim) != Some(1024)
        {
            return Err(Error::Bounds);
        }
        if self.layers.is_empty() || self.layers.len() != f.layers.len() {
            return Err(Error::Invalid);
        }
        let scratch = [
            (self.partial, 131072),
            (self.z, 16384),
            (self.delta, 262144),
        ];
        let extent = |p: u64, bytes: u64| -> Result<()> {
            if p == 0 || p & 15 != 0 || p.checked_add(bytes).ok_or(Error::Bounds)? > 1 << 57 {
                return Err(Error::Invalid);
            }
            Ok(())
        };
        for (i, &(p, bytes)) in scratch.iter().enumerate() {
            extent(p, bytes)?;
            if scratch[..i]
                .iter()
                .any(|&(a, n)| p < a + n && a < p + bytes)
            {
                return Err(Error::Invalid);
            }
        }
        for l in self.layers {
            for (p, bytes) in [
                (l.a_q, 262144),
                (l.a_v, 262144),
                (l.b_q, 524288),
                (l.b_v, 262144),
            ] {
                extent(p, bytes)?;
                if scratch.iter().any(|&(a, n)| p < a + n && a < p + bytes) {
                    return Err(Error::Invalid);
                }
            }
        }
        Ok(())
    }
    fn emit_layer(
        &self,
        layer: usize,
        f: &Forward,
        tape: Option<&LoraTape>,
        sink: &mut impl FnMut(Op<'_>) -> Result<()>,
    ) -> Result<()> {
        let l = &self.layers[layer];
        let base = match tape {
            Some(t) => Some(t.address + layer as u64 * LoraTape::layer_bytes(f)?),
            None => None,
        };
        if let Some(destination) = base {
            sink(Op::Copy {
                source: f.hidden,
                destination,
                bytes: u32::try_from(LoraTape::hidden_bytes(f)?).map_err(|_| Error::Bounds)?,
            })?;
        }
        for (projection, (a, b, columns, role)) in [
            (l.a_q, l.b_q, 2048u32, Role::LoraAddQ),
            (l.a_v, l.b_v, 1024, Role::LoraAddV),
        ]
        .into_iter()
        .enumerate()
        {
            for (stage, g) in [
                WmmaGemm {
                    rows: f.rows,
                    columns: 128,
                    inner: 1024,
                    splits: 8,
                    input: f.hidden,
                    weight: a,
                    source: self.z,
                    output: self.partial,
                },
                WmmaGemm {
                    rows: f.rows,
                    columns,
                    inner: 128,
                    splits: 1,
                    input: self.z,
                    weight: b,
                    source: self.delta,
                    output: self.delta,
                },
            ]
            .into_iter()
            .enumerate()
            {
                let p = g.build_variant(WmmaVariant::Tile16K128TwoStage)?;
                emit(
                    Role::Gemm,
                    &p.parameters,
                    p.grid,
                    p.block,
                    p.dynamic_shared,
                    sink,
                )?;
                if g.splits > 1 {
                    let p = g.reduction()?;
                    emit(Role::SplitK, &p.parameters, p.grid, [32, 16, 1], 0, sink)?;
                }
                if stage == 0 {
                    if let Some(base) = base {
                        sink(Op::Copy {
                            source: self.z,
                            destination: base
                                + LoraTape::hidden_bytes(f)?
                                + projection as u64 * LoraTape::reduced_bytes(f)?,
                            bytes: u32::try_from(LoraTape::reduced_bytes(f)?)
                                .map_err(|_| Error::Bounds)?,
                        })?;
                    }
                }
            }
            // Actual learned ABI: input QKV, delta, SAME output QKV,
            // specialized element count and null global/profile scratch.
            let mut p = [0u8; 48];
            p[..8].copy_from_slice(&f.qkv.to_le_bytes());
            p[8..16].copy_from_slice(&self.delta.to_le_bytes());
            p[16..24].copy_from_slice(&f.qkv.to_le_bytes());
            p[24..28].copy_from_slice(&(64 * columns).to_le_bytes());
            emit(role, &p, [128, 1, 1], [128, 1, 1], 0, sink)?;
        }
        Ok(())
    }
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
    pub role: Role,
    pub parameters: &'a [u8],
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared: u32,
}
pub enum Op<'a> {
    Write {
        destination: u64,
        bytes: &'a [u8],
    },
    Kernel(Kernel<'a>),
    Copy {
        source: u64,
        destination: u64,
        bytes: u32,
    },
}
fn emit(
    role: Role,
    p: &[u8],
    grid: [u32; 3],
    block: [u32; 3],
    shared: u32,
    sink: &mut impl FnMut(Op<'_>) -> Result<()>,
) -> Result<()> {
    sink(Op::Kernel(Kernel {
        role,
        parameters: p,
        grid,
        block,
        shared,
    }))
}
fn helper(
    kind: u32,
    role: Role,
    rows: u32,
    bindings: [u64; 5],
    f: &Forward,
    sink: &mut impl FnMut(Op<'_>) -> Result<()>,
) -> Result<()> {
    let p = Helper {
        kind,
        rows,
        bindings,
        kv_slots: f.kv_slots,
        epsilon_bits: f.epsilon_bits,
        reserved: f.norm_abi,
        hidden_size: f.hidden_size,
        intermediate_size: f.intermediate_size,
        query_heads: f.query_heads,
        kv_heads: f.kv_heads,
        head_dim: f.head_dim,
    }
    .build()?;
    let bytes = p.ranges[..p.count as usize]
        .iter()
        .map(|r| (r[0] + r[1]) as usize)
        .max()
        .ok_or(Error::Arguments)?;
    emit(
        role,
        &p.data[..bytes],
        p.grid,
        p.block,
        p.dynamic_shared,
        sink,
    )
}
/// One model-independent library rule. Dimensions and core count come from
/// the Image and actual device respectively; max_splits bounds the owner's admitted partial workspace.
/// Score scheduled CTA waves by padded dot-product/iterator work, then charge
/// partial writes and reduction work. It is a work estimate, not nanoseconds.
/// Kernel tile/iterator facts are the same metadata used to build its Params.
pub fn linear_recipe(m: u32, n: u32, k: u32, cores: u32, max_splits: u32) -> Result<(Role, u32)> {
    use Role::*;
    if m == 0 || n == 0 || k == 0 || cores == 0 {
        return Err(Error::Invalid);
    }
    // The actual library Params use signed32-bit element strides and aligned
    // vector accesses. These are entry ABI bounds, not model dimension keys.
    if n < 96
        || n % 16 != 0
        || k % 64 != 0
        || u64::from(m) * u64::from(n) > i32::MAX as u64
        || u64::from(m) * u64::from(k) > i32::MAX as u64
        || u64::from(n) * u64::from(k) > i32::MAX as u64
    {
        return Err(Error::Bounds);
    }
    if m == 1 {
        return Ok((Gemv, 1));
    }
    let mut best = None;
    for entry in selection::NATIVE_MATMUL {
        let role = entry.role;
        let (tm, tn, threads) = entry.tile();
        let tiled_n = n.div_ceil(tn);
        let swizzle = if tiled_n >= 6 {
            8
        } else if tiled_n >= 3 {
            4
        } else if tiled_n >= 2 {
            2
        } else {
            1
        };
        let base = u128::from(m.div_ceil(tm)) * u128::from(tiled_n.div_ceil(swizzle) * swizzle);
        for splits in 1..=max_splits.max(1).min(k.div_ceil(64)).min(65535) {
            let chunk = u128::from(k.div_ceil(splits).div_ceil(64)) * 64;
            if u128::from(k).div_ceil(chunk) != u128::from(splits) {
                continue;
            }
            let waves = (base * u128::from(splits)).div_ceil(u128::from(cores));
            let tile = u128::from(tm) * u128::from(tn);
            let dot = tile.div_ceil(u128::from(threads));
            let staged = u128::from(tm) + u128::from(tn);
            let partial = if splits > 1 {
                u128::from(m) * u128::from(n) * u128::from(splits + 1)
            } else {
                0
            };
            let score = waves * chunk * (dot + staged) + partial.div_ceil(u128::from(cores));
            let key = (score, partial, role as u32, splits);
            if best.as_ref().is_none_or(|(old, _, _)| key < *old) {
                best = Some((key, role, splits));
            }
        }
    }
    best.map(|(_, role, splits)| (role, splits))
        .ok_or(Error::Unsupported)
}

fn gemm(
    f: &Forward,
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
    let (role, splits) = linear_recipe(rows, n, k, f.device_cores, split_budget)?;
    if role == Role::Gemv {
        let l = Gemv {
            columns: n,
            inner: k,
            lanes: if n >= k { 8 } else { 16 },
            reserved: 0,
            input,
            weight,
            output,
        }
        .build()?;
        return emit(role, &l.parameters, l.grid, l.block, l.dynamic_shared, sink);
    }
    let g = WmmaGemm {
        rows,
        columns: n,
        inner: k,
        splits,
        input,
        weight,
        source: output,
        output: if splits > 1 { partial } else { output },
    };
    let factory = selection::native(role)?.factory;
    if let Factory::Wmma(variant) = factory {
        let p = g.build_variant(variant)?;
        emit(role, &p.parameters, p.grid, p.block, p.dynamic_shared, sink)?;
    } else {
        let Factory::Tensor(variant) = factory else {
            return Err(Error::Unsupported);
        };
        let p = TensorMatrix {
            variant,
            rows,
            columns: n,
            inner: k,
            splits,
            input,
            weight,
            source: output,
            output: g.output,
            semaphore: 0,
        }
        .build()?;
        emit(role, &p.parameters, p.grid, p.block, p.dynamic_shared, sink)?;
    }
    if splits > 1 {
        let p = g.reduction()?;
        emit(Role::SplitK, &p.parameters, p.grid, [32, 16, 1], 0, sink)?;
    }
    Ok(())
}

impl Forward<'_> {
    /// `last_rows` is the current owner-selected final token row for each
    /// Request that finishes prefill, or each decode row. KV indptr/indices
    /// must describe its exact causal prefix. The owner validates their
    /// contents/extents and holds all mapped objects until the final fence.
    /// Errors may leave private staging Ops; callers MUST NOT post them.
    pub fn build(&self, last_rows: &[u32], sink: impl FnMut(Op<'_>) -> Result<()>) -> Result<()> {
        self.build_with_lora(last_rows, None, sink)
    }
    /// Adds owner-bound adapters before QK norm/rope. With adapters the owner
    /// may select every token's logits independently of the causal Request
    /// count in `outputs`; attention still uses that original Request count.
    /// Staging errors publish nothing: discard the entire private round.
    pub fn build_with_lora(
        &self,
        last_rows: &[u32],
        adapters: Option<&Lora>,
        sink: impl FnMut(Op<'_>) -> Result<()>,
    ) -> Result<()> {
        self.build_with_lora_tape(last_rows, adapters, None, sink)
    }
    /// Preserve real x/z before scratch reuse, through ordered Copy Ops.
    /// Caller holds the separate activation Tensor until its consumers fence.
    pub fn build_with_lora_tape(
        &self,
        last_rows: &[u32],
        adapters: Option<&Lora>,
        tape: Option<&LoraTape>,
        sink: impl FnMut(Op<'_>) -> Result<()>,
    ) -> Result<()> {
        self.build_mode(last_rows, adapters, tape, true, false, sink)
    }
    /// Full intermediate causal chunk. It updates the same retained KV and
    /// hidden state but emits no gather, LM-head, sampler or generated token.
    pub fn build_hidden(
        &self,
        last_rows: &[u32],
        sink: impl FnMut(Op<'_>) -> Result<()>,
    ) -> Result<()> {
        self.build_mode(last_rows, None, None, false, false, sink)
    }
    /// Independent original Op walk for complete host command comparisons.
    #[cfg(not(target_os = "none"))]
    pub fn build_reference(
        &self,
        last_rows: &[u32],
        adapters: Option<&Lora>,
        tape: Option<&LoraTape>,
        sample: bool,
        sink: impl FnMut(Op<'_>) -> Result<()>,
    ) -> Result<()> {
        self.build_mode(last_rows, adapters, tape, sample, true, sink)
    }
    fn build_mode(
        &self,
        last_rows: &[u32],
        adapters: Option<&Lora>,
        tape: Option<&LoraTape>,
        sample: bool,
        _reference: bool,
        mut sink: impl FnMut(Op<'_>) -> Result<()>,
    ) -> Result<()> {
        let f = self;
        if let Some(lora) = adapters {
            lora.validate(f)?;
        }
        if let Some(tape) = tape {
            tape.validate(adapters.ok_or(Error::Invalid)?, f)?;
        }
        let outputs = last_rows.len() as u32;
        // Decode-attention rows: all rows of a decode Step, the leading
        // decode_rows of an extend Step (which keeps at least one extend row).
        let decode_rows = if f.phase == 1 { f.rows } else { f.decode_rows };
        if f.layer_count as usize != f.layers.len()
            || f.phase > 1
            || f.phase == 1 && (f.rows != f.outputs || f.decode_rows != 0)
            || f.phase == 0 && (decode_rows >= f.outputs || decode_rows >= f.rows)
            || f.attention_maximum == 0
            || f.attention_maximum > MAX_KV_SPLITS
            || f.rows == 0
            || f.rows > f.max_sequences
            || f.outputs == 0
            || f.outputs > f.max_sequences
            || outputs == 0
            || outputs > f.max_sequences
            || adapters.is_none() && outputs != f.outputs
            || last_rows.iter().any(|&r| r >= f.rows)
            || f.down_splits == 0
            || f.kv_slots == 0
        {
            return Err(Error::Invalid);
        }
        // Matrix geometry and final-row views belong to this Image.
        let hidden = f.hidden_size;
        let query = f.query_heads.checked_mul(f.head_dim).ok_or(Error::Bounds)?;
        let kv = f.kv_heads.checked_mul(f.head_dim).ok_or(Error::Bounds)?;
        let qkv = query
            .checked_add(kv.checked_mul(2).ok_or(Error::Bounds)?)
            .ok_or(Error::Bounds)?;
        let gate = f.intermediate_size.checked_mul(2).ok_or(Error::Bounds)?;
        // Counters are the sampler's dedicated scratch, not transformer data.
        // Prepare them before compute so their independent CE write does not
        // split the dependent forward into another host-visible root. The
        // original ReduceConfig, argument bytes and numerical order stay intact.
        let reduce = if sample {
            Some(
                TensorKernel {
                    kind: ARGMAX,
                    rows: outputs,
                    device_cores: 1,
                    max_threads_per_sm: 512,
                    input: f.logits_f32,
                    output: f.tokens,
                    weight: 0,
                    workspace: f.partial,
                    semaphores: f.counters,
                    hidden_size: f.hidden_size,
                    vocab_size: f.vocab_size,
                }
                .build()?,
            )
        } else {
            None
        };
        if let Some(reduce) = &reduce {
            if reduce.semaphore_bytes != 0 {
                let bytes = u32::try_from(reduce.semaphore_bytes).map_err(|_| Error::Bounds)?;
                let (source, destination) = (f.counter_zero, f.counters);
                let a = source.checked_add(bytes as u64).ok_or(Error::Bounds)?;
                let b = destination.checked_add(bytes as u64).ok_or(Error::Bounds)?;
                if source == 0
                    || destination == 0
                    || a > 1 << 57
                    || b > 1 << 57
                    || source < b && destination < a
                {
                    return Err(Error::Invalid);
                }
                sink(Op::Copy {
                    source,
                    destination,
                    bytes,
                })?;
            }
        }
        use crate::qwen3::forward::{self, Op as ForwardOp};
        let mut lower = |op, i: usize| match op {
            ForwardOp::Embedding => {
                let e = TensorKernel {
                    kind: EMBEDDING,
                    rows: f.rows,
                    device_cores: f.device_cores,
                    max_threads_per_sm: 0,
                    input: f.ids,
                    output: f.residual,
                    weight: f.embedding,
                    workspace: 0,
                    semaphores: 0,
                    hidden_size: f.hidden_size,
                    vocab_size: f.vocab_size,
                }
                .build()?;
                emit(
                    Role::Embedding,
                    &e.data[..672],
                    e.grid,
                    e.block,
                    e.dynamic_shared,
                    &mut sink,
                )?;
                Ok(())
            }
            ForwardOp::Metadata => {
                if decode_rows != 0 {
                    let meta = Metadata {
                        rows: decode_rows,
                        max_sequences: f.max_sequences,
                        device_cores: f.device_cores,
                        reserved: 0,
                        splits: f.splits,
                        lengths: f.lengths,
                        uneven: f.uneven,
                        query_heads: f.query_heads,
                        kv_heads: f.kv_heads,
                    }
                    .parameters_with_maximum(f.attention_maximum)?;
                    emit(
                        Role::Metadata,
                        &meta,
                        [1, 1, 1],
                        [128, 1, 1],
                        f.metadata_shared,
                        &mut sink,
                    )?;
                }
                Ok(())
            }
            ForwardOp::InputNorm => {
                let l = &f.layers[i];
                if let Some(t) = tape {
                    // Layer zero consumes the embedding directly; its unused
                    // pre-add hidden slot is never read by that layer's adjoint.
                    if i != 0 {
                        t.save(i, f, t.saved.input_hidden, f.hidden, &mut sink)?;
                    }
                    t.save(i, f, t.saved.input_residual, f.residual, &mut sink)?;
                }
                if i == 0 {
                    helper(
                        RMS_NORM,
                        Role::Rms,
                        f.rows,
                        [f.residual, l.input_norm, f.hidden, 0, 0],
                        f,
                        &mut sink,
                    )?;
                } else {
                    helper(
                        ADD_RMS_NORM,
                        Role::AddRms,
                        f.rows,
                        [f.hidden, f.residual, l.input_norm, 0, 0],
                        f,
                        &mut sink,
                    )?;
                }
                Ok(())
            }
            ForwardOp::Qkv => {
                let l = &f.layers[i];
                gemm(
                    f,
                    f.rows,
                    qkv,
                    hidden,
                    1,
                    f.hidden,
                    l.qkv_weight,
                    f.qkv,
                    f.partial,
                    &mut sink,
                )?;
                if let Some(lora) = adapters {
                    lora.emit_layer(i, f, tape, &mut sink)?;
                }
                if let Some(tape) = tape.filter(|t| t.qkv_layer_bytes != 0) {
                    let bytes = u32::try_from(tape.qkv_layer_bytes).map_err(|_| Error::Bounds)?;
                    sink(Op::Copy {
                        source: f.qkv,
                        destination: tape.address
                            + LoraTape::base_bytes(f)?
                            + i as u64 * tape.qkv_layer_bytes,
                        bytes,
                    })?;
                }
                Ok(())
            }
            ForwardOp::Attention => {
                let l = &f.layers[i];
                // The three upstream SGLang launches the fused kernel replaced:
                // QK norm, rotary (original table) and the KV-slot store.
                helper(
                    QK_NORM,
                    Role::Qk,
                    f.rows,
                    [f.qkv, l.q_norm, l.k_norm, 0, 0],
                    f,
                    &mut sink,
                )?;
                helper(
                    ROPE,
                    Role::Rope,
                    f.rows,
                    [f.qkv, f.rope, f.positions, 0, 0],
                    f,
                    &mut sink,
                )?;
                helper(
                    KV_STORE,
                    Role::Kv,
                    f.rows,
                    [f.qkv, l.k, l.v, f.slots, 0],
                    f,
                    &mut sink,
                )?;
                if let Some(t) = tape {
                    t.save(i, f, t.saved.rotated_qkv, f.qkv, &mut sink)?;
                }
                if f.phase == 0 {
                    // Extend rows follow the decode rows: offset their Q, new K/V
                    // and output views, and read their own indptr entries.
                    let skip = u64::from(decode_rows);
                    let qkv_row = u64::from(qkv) * 2;
                    let base = f.qkv.checked_add(skip * qkv_row).ok_or(Error::Bounds)?;
                    let a = ExtendAttention {
                        rows: f.rows - decode_rows,
                        requests: f.outputs - decode_rows,
                        max_extend: f.max_extend,
                        new_kv_stride: qkv,
                        query_heads: f.query_heads,
                        kv_heads: f.kv_heads,
                        head_dim: f.head_dim,
                        q: base,
                        new_k: base.checked_add(query as u64 * 2).ok_or(Error::Bounds)?,
                        new_v: base
                            .checked_add((query + kv) as u64 * 2)
                            .ok_or(Error::Bounds)?,
                        output: f
                            .attention
                            .checked_add(skip * u64::from(query) * 2)
                            .ok_or(Error::Bounds)?,
                        k: l.k,
                        v: l.v,
                        qo: f.qo,
                        indptr: if skip == 0 {
                            f.indptr
                        } else {
                            f.indptr.checked_add((skip + 1) * 4).ok_or(Error::Bounds)?
                        },
                        indices: f.indices,
                    }
                    .build()?;
                    emit(
                        Role::Prefill,
                        &a.parameters,
                        a.grid,
                        [256, 1, 1],
                        65536,
                        &mut sink,
                    )?;
                }
                if decode_rows != 0 {
                    let a = DecodeAttention {
                        rows: decode_rows,
                        reserved: 0,
                        query_heads: f.query_heads,
                        kv_heads: f.kv_heads,
                        head_dim: f.head_dim,
                        qkv: f.qkv,
                        k: l.k,
                        v: l.v,
                        indptr: f.indptr,
                        indices: f.indices,
                        mid: f.mid,
                        lse: f.lse,
                        splits: f.splits,
                        uneven: f.uneven,
                        output: f.attention,
                    };
                    for (stage, role) in [(1, Role::Attention1), (2, Role::Attention2)] {
                        let p = a.build_with_maximum(stage, f.attention_maximum)?;
                        let bytes = p.ranges[..p.count as usize]
                            .iter()
                            .map(|r| (r[0] + r[1]) as usize)
                            .max()
                            .ok_or(Error::Arguments)?;
                        emit(
                            role,
                            &p.data[..bytes],
                            p.grid,
                            p.block,
                            p.dynamic_shared,
                            &mut sink,
                        )?;
                    }
                }
                if let Some(t) = tape {
                    t.save(i, f, t.saved.attention, f.attention, &mut sink)?;
                }
                Ok(())
            }
            ForwardOp::Output => {
                let l = &f.layers[i];
                gemm(
                    f,
                    f.rows,
                    hidden,
                    query,
                    1,
                    f.attention,
                    l.output_weight,
                    f.hidden,
                    f.partial,
                    &mut sink,
                )?;
                Ok(())
            }
            ForwardOp::PostNorm => {
                let l = &f.layers[i];
                if let Some(t) = tape {
                    t.save(i, f, t.saved.post_hidden, f.hidden, &mut sink)?;
                    t.save(i, f, t.saved.post_residual, f.residual, &mut sink)?;
                }
                if i + 1 == f.layers.len() {
                    if let Some(t) = tape.filter(|t| t.final_inputs != 0) {
                        sink(Op::Copy {
                            source: f.hidden,
                            destination: t.final_inputs + 262144,
                            bytes: 131072,
                        })?;
                        sink(Op::Copy {
                            source: f.residual,
                            destination: t.final_inputs + 393216,
                            bytes: 131072,
                        })?;
                    }
                }
                helper(
                    ADD_RMS_NORM,
                    Role::AddRms,
                    f.rows,
                    [f.hidden, f.residual, l.post_norm, 0, 0],
                    f,
                    &mut sink,
                )?;
                Ok(())
            }
            ForwardOp::GateUp => {
                let l = &f.layers[i];
                gemm(
                    f,
                    f.rows,
                    gate,
                    hidden,
                    1,
                    f.hidden,
                    l.gate_up_weight,
                    f.gate_up,
                    f.partial,
                    &mut sink,
                )?;
                if let Some(t) = tape {
                    t.save(i, f, t.saved.gate_up, f.gate_up, &mut sink)?;
                }
                Ok(())
            }
            ForwardOp::Activation => {
                helper(
                    SILU_MUL,
                    Role::Silu,
                    f.rows,
                    [f.gate_up, f.activation, 0, 0, 0],
                    f,
                    &mut sink,
                )?;
                Ok(())
            }
            ForwardOp::Down => {
                let l = &f.layers[i];
                gemm(
                    f,
                    f.rows,
                    hidden,
                    f.intermediate_size,
                    f.down_splits,
                    f.activation,
                    l.down_weight,
                    f.hidden,
                    f.partial,
                    &mut sink,
                )?;
                Ok(())
            }
            ForwardOp::FinalNorm => {
                if let Some(tape) = tape.filter(|t| t.final_inputs != 0) {
                    // Preserve both BF16 operands before the fused helper overwrites
                    // them. Its normalization uses their FP32 sum, not the rounded
                    // residual stored back to BF16.
                    sink(Op::Copy {
                        source: f.hidden,
                        destination: tape.final_inputs,
                        bytes: 131072,
                    })?;
                    sink(Op::Copy {
                        source: f.residual,
                        destination: tape.final_inputs + 131072,
                        bytes: 131072,
                    })?;
                }
                helper(
                    ADD_RMS_NORM,
                    Role::AddRms,
                    f.rows,
                    [f.hidden, f.residual, f.final_norm, 0, 0],
                    f,
                    &mut sink,
                )?;
                Ok(())
            }
            ForwardOp::Select => {
                if !sample {
                    return Ok(());
                }
                // An owner may bind selected to the exact contiguous hidden-row view.
                // The final norm has completed before the projection reads it, and the
                // scratch lease covers the whole Step. A distinct selected buffer keeps
                // the ordinary gather; partial overlaps are still rejected below.
                let hidden_bytes = u64::from(hidden) * 2;
                let selected_begin = f
                    .hidden
                    .checked_add(u64::from(last_rows[0]) * hidden_bytes)
                    .ok_or(Error::Bounds)?;
                let selected_bytes = u64::from(outputs) * hidden_bytes;
                let selected_alias =
                    f.selected == selected_begin && last_rows.windows(2).all(|r| r[1] == r[0] + 1);
                if selected_alias
                    && (selected_begin == 0 || selected_begin > (1 << 57) - selected_bytes)
                {
                    return Err(Error::Invalid);
                }
                // Copy each adjacent gather run once. Aliased views need no DMA or
                // cross-engine hand-off; strided/reordered selections retain copies.
                let mut i = if selected_alias { last_rows.len() } else { 0 };
                while i < last_rows.len() {
                    let r = last_rows[i];
                    let mut end = i + 1;
                    while end < last_rows.len() && last_rows[end] == last_rows[end - 1] + 1 {
                        end += 1;
                    }
                    let bytes = u32::try_from((end - i) as u64 * hidden_bytes)
                        .map_err(|_| Error::Bounds)?;
                    let source = f
                        .hidden
                        .checked_add(r as u64 * hidden_bytes)
                        .ok_or(Error::Bounds)?;
                    let destination = f
                        .selected
                        .checked_add(i as u64 * hidden_bytes)
                        .ok_or(Error::Bounds)?;
                    if source == 0
                        || destination == 0
                        || source > (1 << 57) - u64::from(bytes)
                        || destination > (1 << 57) - u64::from(bytes)
                        || source < destination + u64::from(bytes)
                            && destination < source + u64::from(bytes)
                    {
                        return Err(Error::Invalid);
                    }
                    sink(Op::Copy {
                        source,
                        destination,
                        bytes,
                    })?;
                    i = end;
                }
                Ok(())
            }
            ForwardOp::Head => {
                if !sample {
                    return Ok(());
                }
                gemm(
                    f,
                    outputs,
                    f.vocab_size,
                    hidden,
                    1,
                    f.selected,
                    f.head,
                    f.logits,
                    f.partial,
                    &mut sink,
                )?;
                Ok(())
            }
            ForwardOp::Sample => {
                if !sample {
                    return Ok(());
                }
                let cast = TensorKernel {
                    kind: CAST_LOGITS,
                    rows: outputs,
                    device_cores: 1,
                    max_threads_per_sm: 512,
                    input: f.logits,
                    output: f.logits_f32,
                    weight: 0,
                    workspace: 0,
                    semaphores: 0,
                    hidden_size: f.hidden_size,
                    vocab_size: f.vocab_size,
                }
                .build()?;
                let bytes = cast.ranges[..cast.count as usize]
                    .iter()
                    .map(|r| (r[0] + r[1]) as usize)
                    .max()
                    .ok_or(Error::Arguments)?;
                emit(
                    Role::Cast,
                    &cast.data[..bytes],
                    cast.grid,
                    cast.block,
                    cast.dynamic_shared,
                    &mut sink,
                )?;
                let reduce = reduce.as_ref().ok_or(Error::Invalid)?;
                emit(
                    Role::Argmax,
                    &reduce.data,
                    reduce.grid,
                    reduce.block,
                    reduce.dynamic_shared,
                    &mut sink,
                )
            }
            ForwardOp::Residual => Ok(()),
        };
        #[cfg(not(target_os = "none"))]
        if _reference {
            return forward::reference(f.layers.len(), &mut lower);
        }
        forward::compose(f, outputs, sample, &mut lower)
    }
}
