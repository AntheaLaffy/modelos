// SPDX-License-Identifier: MIT
//! Source Qwen3-0.6B forward composition. Inputs are this round's rows,
//! placement and causal metadata, never captured launches or an Image DAG.
//! The owner stages the emitted Ops and publishes only after build succeeds.
use crate::{
    attention::{DecodeAttention, Metadata},
    extend::ExtendAttention,
    gemm::{WmmaGemm, WmmaVariant},
    gemv::Gemv,
    helpers::{Helper, ADD_RMS_NORM, KV_STORE, QK_NORM, RMS_NORM, ROPE, SILU_MUL},
    tensor::{TensorKernel, ARGMAX, CAST_LOGITS, EMBEDDING},
    tensor_gemm::{TensorMatrix, Variant},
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
    LoraAdd,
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
            Self::LoraAdd => "lora_scale_add",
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
pub struct Lora {
    pub partial: u64, // 64*128*8 BF16
    pub z: u64,       // 64*128 BF16
    pub delta: u64,   // 64*2048 BF16
    pub packed: u64,  // 4*131072 BF16, private round staging
    pub updated: u64, // 131072 BF16
    pub zero: u64,    // initialized immutable 4*131072 BF16 zeros
    pub layers: [LoraLayer; 28],
}
impl Lora {
    fn validate(&self, rows: u32) -> Result<()> {
        if rows == 0 || rows > 64 {
            return Err(Error::Bounds);
        }
        let scratch = [
            (self.partial, 131072),
            (self.z, 16384),
            (self.delta, 262144),
            (self.packed, 1048576),
            (self.updated, 262144),
            (self.zero, 1048576),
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
        for l in &self.layers {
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
        sink: &mut impl FnMut(Op<'_>) -> Result<()>,
    ) -> Result<()> {
        let l = &self.layers[layer];
        for (a, b, columns, offset) in [(l.a_q, l.b_q, 2048u32, 0u64), (l.a_v, l.b_v, 1024, 6144)] {
            for g in [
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
            ] {
                let p = g.build()?;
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
            }
            sink(Op::Copy {
                source: self.zero,
                destination: self.packed,
                bytes: 1048576,
            })?;
            for row in 0..f.rows as u64 {
                sink(Op::Copy {
                    source: f
                        .qkv
                        .checked_add(row * 8192 + offset)
                        .ok_or(Error::Bounds)?,
                    destination: self.packed + row * columns as u64 * 2,
                    bytes: columns * 2,
                })?;
            }
            sink(Op::Copy {
                source: self.delta,
                destination: self.packed + 262144,
                bytes: f.rows * columns * 2,
            })?;
            // ABI of the qualified TorchInductor scale/add binary. Its extent
            // and packed row stride are compiled constants, so always zero-pad.
            let mut p = [0u8; 40];
            p[..8].copy_from_slice(&self.packed.to_le_bytes());
            p[8..16].copy_from_slice(&self.updated.to_le_bytes());
            p[16..20].copy_from_slice(&131072u32.to_le_bytes());
            emit(Role::LoraAdd, &p, [128, 1, 1], [128, 1, 1], 0, sink)?;
            for row in 0..f.rows as u64 {
                sink(Op::Copy {
                    source: self.updated + row * columns as u64 * 2,
                    destination: f
                        .qkv
                        .checked_add(row * 8192 + offset)
                        .ok_or(Error::Bounds)?,
                    bytes: columns * 2,
                })?;
            }
        }
        Ok(())
    }
}
#[repr(C)]
pub struct Forward {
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
    pub counters: u64,
    pub counter_zero: u64,
    pub qo: u64,
    pub layers: [Layer; 28],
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
        reserved: 0,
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
/// Per-matmul library dispatch, independent of Requests, phase or a model
/// graph. The owner rebuilds every Step from live rows/bindings. These choices
/// match ordinary cuBLAS's admitted Qwen linears; unprofiled extents use a
/// valid generic WMMA fallback, and still require the model's exact gate.
pub fn linear_recipe(m: u32, n: u32, k: u32, down_hint: u32) -> Result<(Role, u32, bool)> {
    use Role::*;
    let kind = match (n, k) {
        (4096, 1024) => 0,
        (1024, 2048) => 1,
        (6144, 1024) => 2,
        (1024, 3072) => 3,
        (151936, 1024) => 4,
        _ => return Err(Error::Unsupported),
    };
    if m == 0 {
        return Err(Error::Invalid);
    }
    if m == 1 {
        return Ok((Gemv, 1, false));
    }
    if m <= 16 {
        let splits = if kind == 3 {
            if m == 3 {
                9
            } else if m <= 5 {
                16
            } else {
                1
            }
        } else {
            1
        };
        return Ok((
            if kind == 4 && m == 16 {
                Wmma16OneStage
            } else {
                Gemm
            },
            splits,
            false,
        ));
    }
    let choices = match m {
        64 => [
            (Wmma32K128, 1),
            (PrefillOutput, 5),
            (Tensor64K32SixStage, 1),
            (Tensor64K32SixStage, 8),
            (Tensor128x64K64, 1),
        ],
        65 => [
            (Wmma32K64, 1),
            (Wmma32K64, 8),
            (Wmma32K128, 1),
            (Wmma32K64, 8),
            (Gemm, 1),
        ],
        128 => [
            (Tensor64K32SixStage, 1),
            (PrefillDown, 5),
            (Tensor128x64K64, 1),
            (PrefillDown, 5),
            (Gemm, 1),
        ],
        129 => [
            (Wmma32K128, 1),
            (Wmma32K128, 1),
            (Tensor128x64K64, 1),
            (Tensor128x64K32, 7),
            (Gemm, 1),
        ],
        325 => [
            (PrefillQkv, 1),
            (Tensor128x64K64, 3),
            (PrefillQkv, 1),
            (Tensor64x128K64, 3),
            (Gemm, 1),
        ],
        387 => [
            (PrefillQkv, 1),
            (Tensor128x64K64, 3),
            (Tensor128x64K64, 1),
            (Tensor128x64K32, 3),
            (Gemm, 1),
        ],
        512 | 513 => [
            (PrefillQkv, 1),
            (PrefillOutput, 1),
            (PrefillGateUp, 1),
            (PrefillDown, 1),
            (Gemm, 1),
        ],
        1024 => [
            (PrefillGateUp, 1),
            (Tensor128x64K64, 1),
            (PrefillQkv, 1),
            (Tensor64x128K64, 1),
            (Gemm, 1),
        ],
        8192 => [
            (PrefillGateUp, 1),
            (Tensor128x64K64, 1),
            (PrefillGateUp, 1),
            (Tensor128x256K32, 3),
            (Gemm, 1),
        ],
        _ => [
            (Gemm, 1),
            (Gemm, 1),
            (Gemm, 1),
            (Gemm, down_hint),
            (Gemm, 1),
        ],
    };
    let (role, splits) = choices[kind];
    Ok((role, splits, m == 8192 && kind == 3))
}
fn gemm(
    f: &Forward,
    rows: u32,
    n: u32,
    k: u32,
    down_hint: u32,
    input: u64,
    weight: u64,
    output: u64,
    partial: u64,
    sink: &mut impl FnMut(Op<'_>) -> Result<()>,
) -> Result<()> {
    let (role, splits, serial) = linear_recipe(rows, n, k, down_hint)?;
    if role == Role::Gemv {
        let l = Gemv {
            columns: n,
            inner: k,
            lanes: if n == 151936 { 8 } else { 16 },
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
        output: if splits > 1 && !serial {
            partial
        } else {
            output
        },
    };
    let wmma = match role {
        Role::Gemm => Some(WmmaVariant::Tile16K128TwoStage),
        Role::Wmma32K128 => Some(WmmaVariant::Tile32K128TwoStage),
        Role::Wmma32K64 => Some(WmmaVariant::Tile32K64TwoStage),
        Role::Wmma16OneStage => Some(WmmaVariant::Tile16K128OneStage),
        _ => None,
    };
    if let Some(variant) = wmma {
        let p = g.build_variant(variant)?;
        emit(role, &p.parameters, p.grid, p.block, p.dynamic_shared, sink)?;
    } else {
        let variant = match role {
            Role::PrefillQkv => Variant::Tile128x128K32FourStage,
            Role::PrefillOutput => Variant::Tile64x64K32TenStage,
            Role::PrefillGateUp => Variant::Tile256x128K32ThreeStage,
            Role::PrefillDown => Variant::Tile64x64K64SixStage,
            Role::Tensor64K32SixStage => Variant::Tile64x64K32SixStage,
            Role::Tensor128x64K64 => Variant::Tile128x64K64ThreeStage,
            Role::Tensor128x64K32 => Variant::Tile128x64K32SixStage,
            Role::Tensor64x128K64 => Variant::Tile64x128K64ThreeStage,
            Role::Tensor128x256K32 => Variant::Tile128x256K32ThreeStage,
            _ => return Err(Error::Unsupported),
        };
        if serial
            && (f.counters == 0
                || f.counter_zero == 0
                || (f.counters | f.counter_zero) & 3 != 0
                || f.counters >= 1 << 57
                || f.counter_zero >= 1 << 57)
        {
            return Err(Error::Invalid);
        }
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
            semaphore: if serial { f.counters } else { 0 },
        }
        .build()?;
        if p.semaphore_bytes > 0 {
            if p.semaphore_bytes > 4096 {
                return Err(Error::Bounds);
            }
            sink(Op::Copy {
                source: f.counter_zero,
                destination: f.counters,
                bytes: p.semaphore_bytes as u32,
            })?;
        }
        emit(role, &p.parameters, p.grid, p.block, p.dynamic_shared, sink)?;
    }
    if splits > 1 && !serial {
        let p = g.reduction()?;
        emit(Role::SplitK, &p.parameters, p.grid, [32, 16, 1], 0, sink)?;
    }
    Ok(())
}

impl Forward {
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
        mut sink: impl FnMut(Op<'_>) -> Result<()>,
    ) -> Result<()> {
        let f = self;
        if let Some(lora) = adapters {
            lora.validate(f.rows)?;
        }
        let outputs = last_rows.len() as u32;
        if f.phase > 1
            || f.phase == 1 && f.rows != f.outputs
            || f.attention_maximum != 2
            || f.rows == 0
            || f.rows > f.max_sequences
            || f.outputs == 0
            || f.outputs > 64
            || outputs == 0
            || outputs > 64
            || adapters.is_none() && outputs != f.outputs
            || last_rows.iter().any(|&r| r >= f.rows)
            || f.down_splits == 0
            || f.kv_slots == 0
        {
            return Err(Error::Invalid);
        }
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
        if f.phase == 1 {
            let meta = Metadata {
                rows: f.rows,
                max_sequences: f.max_sequences,
                device_cores: f.device_cores,
                reserved: 0,
                splits: f.splits,
                lengths: f.lengths,
                uneven: f.uneven,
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
        for (i, l) in f.layers.iter().enumerate() {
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
            gemm(
                f,
                f.rows,
                4096,
                1024,
                1,
                f.hidden,
                l.qkv_weight,
                f.qkv,
                f.partial,
                &mut sink,
            )?;
            if let Some(lora) = adapters {
                lora.emit_layer(i, f, &mut sink)?;
            }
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
            if f.phase == 0 {
                let a = ExtendAttention {
                    rows: f.rows,
                    requests: f.outputs,
                    max_extend: f.max_extend,
                    new_kv_stride: 4096,
                    q: f.qkv,
                    new_k: f.qkv.checked_add(4096).ok_or(Error::Bounds)?,
                    new_v: f.qkv.checked_add(6144).ok_or(Error::Bounds)?,
                    output: f.attention,
                    k: l.k,
                    v: l.v,
                    qo: f.qo,
                    indptr: f.indptr,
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
            } else {
                let a = DecodeAttention {
                    rows: f.rows,
                    reserved: 0,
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
            gemm(
                f,
                f.rows,
                1024,
                2048,
                1,
                f.attention,
                l.output_weight,
                f.hidden,
                f.partial,
                &mut sink,
            )?;
            helper(
                ADD_RMS_NORM,
                Role::AddRms,
                f.rows,
                [f.hidden, f.residual, l.post_norm, 0, 0],
                f,
                &mut sink,
            )?;
            gemm(
                f,
                f.rows,
                6144,
                1024,
                1,
                f.hidden,
                l.gate_up_weight,
                f.gate_up,
                f.partial,
                &mut sink,
            )?;
            helper(
                SILU_MUL,
                Role::Silu,
                f.rows,
                [f.gate_up, f.activation, 0, 0, 0],
                f,
                &mut sink,
            )?;
            gemm(
                f,
                f.rows,
                1024,
                3072,
                f.down_splits,
                f.activation,
                l.down_weight,
                f.hidden,
                f.partial,
                &mut sink,
            )?;
        }
        helper(
            ADD_RMS_NORM,
            Role::AddRms,
            f.rows,
            [f.hidden, f.residual, f.final_norm, 0, 0],
            f,
            &mut sink,
        )?;
        // Decode selects all contiguous hidden rows. Copy each adjacent run
        // once instead of issuing a SYS release/acquire for every Request.
        // Prefill may select strided final rows; those runs remain separate.
        let mut i = 0;
        while i < last_rows.len() {
            let r = last_rows[i];
            let mut end = i + 1;
            while end < last_rows.len() && last_rows[end] == last_rows[end - 1] + 1 {
                end += 1;
            }
            let bytes = ((end - i) * 2048) as u32; // outputs<=64, checked above
            let source = f.hidden.checked_add(r as u64 * 2048).ok_or(Error::Bounds)?;
            let destination = f
                .selected
                .checked_add(i as u64 * 2048)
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
        gemm(
            f, outputs, 151936, 1024, 1, f.selected, f.head, f.logits, f.partial, &mut sink,
        )?;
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
        // The upstream ReduceConfig policy runs on a one-unit scheduling
        // budget. Any cross-CTA scratch/counters are real owner-held objects;
        // the owner stages zeros after the preceding Step fences and CAB5
        // initializes real VRAM counters before the reduction kernel.
        let reduce = TensorKernel {
            kind: ARGMAX,
            rows: outputs,
            device_cores: 1,
            max_threads_per_sm: 512,
            input: f.logits_f32,
            output: f.tokens,
            weight: 0,
            workspace: f.partial,
            semaphores: f.counters,
        }
        .build()?;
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
        emit(
            Role::Argmax,
            &reduce.data,
            reduce.grid,
            reduce.block,
            reduce.dynamic_shared,
            &mut sink,
        )
    }
}
