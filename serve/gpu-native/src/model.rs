// SPDX-License-Identifier: MIT
//! Source Qwen3-0.6B forward composition. Inputs are this round's rows,
//! placement and causal metadata, never captured launches or an Image DAG.
//! The owner stages the emitted Ops and publishes only after build succeeds.
use crate::{
    attention::{DecodeAttention, Metadata},
    extend::ExtendAttention,
    gemm::WmmaGemm,
    helpers::{Helper, ADD_RMS_NORM, KV_STORE, QK_NORM, RMS_NORM, ROPE, SILU_MUL},
    tensor::{TensorKernel, ARGMAX, CAST_LOGITS, EMBEDDING},
    tensor_gemm::{Kind, TensorGemm},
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
#[repr(C)]
pub struct Forward {
    pub rows: u32,
    pub outputs: u32,
    pub down_splits: u32,
    pub device_cores: u32,
    pub max_sequences: u32,
    pub metadata_shared: u32,
    pub epsilon_bits: u32,
    pub reserved: u32,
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
fn gemm(
    phase: u32,
    rows: u32,
    n: u32,
    k: u32,
    splits: u32,
    input: u64,
    weight: u64,
    output: u64,
    partial: u64,
    sink: &mut impl FnMut(Op<'_>) -> Result<()>,
) -> Result<()> {
    if phase == 0 && n != 151936 {
        let (kind, role) = match (n, k) {
            (4096, 1024) => (Kind::Qkv, Role::PrefillQkv),
            (1024, 2048) => (Kind::Output, Role::PrefillOutput),
            (6144, 1024) => (Kind::GateUp, Role::PrefillGateUp),
            (1024, 3072) => (Kind::Down, Role::PrefillDown),
            _ => return Err(Error::Unsupported),
        };
        let p = TensorGemm {
            kind,
            rows,
            input,
            weight,
            output,
        }
        .build()?;
        return emit(role, &p.parameters, p.grid, p.block, p.dynamic_shared, sink);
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
    let p = g.build()?;
    emit(Role::Gemm, &p.parameters, p.grid, [32, 4, 1], 16896, sink)?;
    if splits > 1 {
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
    pub fn build(
        &self,
        last_rows: &[u32],
        mut sink: impl FnMut(Op<'_>) -> Result<()>,
    ) -> Result<()> {
        let f = self;
        if f.phase > 1
            || f.phase == 1 && f.rows != f.outputs
            || f.reserved != 0
            || f.rows == 0
            || f.rows > f.max_sequences
            || f.outputs == 0
            || f.outputs > 64
            || last_rows.len() != f.outputs as usize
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
            .parameters()?;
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
                f.phase,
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
                    let p = a.build(stage)?;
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
                f.phase,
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
                f.phase,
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
                f.phase,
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
        for (i, &r) in last_rows.iter().enumerate() {
            let source = f.hidden.checked_add(r as u64 * 2048).ok_or(Error::Bounds)?;
            let destination = f
                .selected
                .checked_add(i as u64 * 2048)
                .ok_or(Error::Bounds)?;
            if source == 0
                || destination == 0
                || source > (1 << 57) - 2048
                || destination > (1 << 57) - 2048
                || source < destination + 2048 && destination < source + 2048
            {
                return Err(Error::Invalid);
            }
            sink(Op::Copy {
                source,
                destination,
                bytes: 2048,
            })?;
        }
        gemm(
            f.phase, f.outputs, 151936, 1024, 1, f.selected, f.head, f.logits, f.partial, &mut sink,
        )?;
        let cast = TensorKernel {
            kind: CAST_LOGITS,
            rows: f.outputs,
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
            rows: f.outputs,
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
