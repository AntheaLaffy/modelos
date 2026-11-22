// SPDX-License-Identifier: MIT
//! Parallel GDN layer recipe, lowered to the SAME common native recorder.
//! No allocation, scheduling, state ownership, upload or execution loop.
use super::{
    binding::GatedDelta,
    commands::{emit, Command},
    gate,
    layers::{self, Scratch},
    prefill::{Shape, Stage},
    prefill_qkv::Strides,
    workspace::Buffer as B,
    Model, Op,
};
use modelos_core::gpu::{Error, Result};
use modelos_core::memory::state::transfer::MappedRange;
#[derive(Clone, Copy)]
pub struct Tables<'a> {
    pub indices: MappedRange<'a>,
    pub has_initial: MappedRange<'a>,
    pub indptr: MappedRange<'a>,
    pub chunk_indices: MappedRange<'a>,
    pub chunk_offsets: MappedRange<'a>,
}
pub struct Gdn<'m, 'a> {
    pub model: &'m Model<'a>,
    pub scratch: &'m Scratch<'a>,
    pub weights: &'m GatedDelta<'a>,
    pub state: [MappedRange<'a>; 2],
    pub tables: Tables<'a>,
    pub shape: Shape,
}
fn slice<'a>(v: MappedRange<'a>, offset: u64, bytes: u64) -> Result<MappedRange<'a>> {
    if offset > v.bytes() || bytes > v.bytes() - offset {
        return Err(Error::Bounds);
    }
    MappedRange::new(
        v.mapping(),
        v.address() - v.mapping().virtual_address() + offset,
        bytes,
    )
}
fn strided<'a>(
    v: MappedRange<'a>,
    offset: u64,
    rows: u32,
    stride: u32,
    width: u32,
) -> Result<MappedRange<'a>> {
    if rows == 0 || width > stride {
        return Err(Error::Bounds);
    }
    let bytes = ((rows - 1) as u64)
        .checked_mul(stride as u64)
        .and_then(|n| n.checked_add(width as u64))
        .and_then(|n| n.checked_mul(2))
        .ok_or(Error::Bounds)?;
    slice(v, offset, bytes)
}
pub(super) fn clear(
    destination: u64,
    bytes: u64,
    zeros: MappedRange<'_>,
    sink: &mut impl FnMut(Command<'_>) -> Result<()>,
) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    if zeros.bytes() == 0 {
        return Err(Error::Bounds);
    }
    let mut cleared = bytes.min(zeros.bytes()).min(u32::MAX as u64);
    sink(Command::Copy {
        source: zeros.address(),
        destination,
        bytes: cleared as u32,
    })?;
    while cleared < bytes {
        let n = cleared.min(bytes - cleared).min(u32::MAX as u64);
        sink(Command::Copy {
            source: destination,
            destination: destination + cleared,
            bytes: n as u32,
        })?;
        cleared += n;
    }
    Ok(())
}
/// Gather each actual prompt tail after final normalization. These are
/// ordinary ordered CE copies before the existing1/16-row head, not a new
/// kernel or Request. The owner keeps source/target/zero views through that
/// same Step; argument construction alone grants no data visibility.
pub fn gather_head(
    model: &Model<'_>,
    scratch: &Scratch<'_>,
    plan: &super::prompt_tables::Plan,
    sink: &mut impl FnMut(Command<'_>) -> Result<()>,
) -> Result<()> {
    scratch.validate(model)?;
    let layout = scratch.layout();
    let shape = plan.shape();
    if !layout.is_prompt() || shape.sequences != layout.requests() || shape.tokens > scratch.rows()
    {
        return Err(Error::Invalid);
    }
    let row = (model.facts().hidden as u64)
        .checked_mul(2)
        .ok_or(Error::Bounds)?;
    if row > u32::MAX as u64 {
        return Err(Error::Bounds);
    }
    let source = scratch.get(B::Hidden)?;
    let target = scratch.get(B::HeadHidden)?;
    if source.bytes() < scratch.rows() as u64 * row
        || target.bytes() < layout.sample_rows() as u64 * row
    {
        return Err(Error::Bounds);
    }
    for i in 0..shape.sequences {
        sink(Command::Copy {
            source: source.address() + plan.last_row(i)? as u64 * row,
            destination: target.address() + i as u64 * row,
            bytes: row as u32,
        })?;
    }
    clear(
        target.address() + shape.sequences as u64 * row,
        (layout.sample_rows() - shape.sequences) as u64 * row,
        scratch.get(B::Zeros)?,
        sink,
    )
}
/// Full prompt recipe over the same forward wave and caller-retained rows.
/// Plan owns only sixteen small CPU records, never state or a Request lease.
pub struct Wave<'m, 'a> {
    pub wave: super::forward::Wave<'m, 'a>,
    pub plan: super::prompt_tables::Plan,
    pub tables: Tables<'a>,
}
impl Wave<'_, '_> {
    #[cfg(not(target_os = "none"))]
    pub fn build_reference(
        &self,
        sample: bool,
        mut sink: impl FnMut(Command<'_>) -> Result<()>,
    ) -> Result<()> {
        self.wave
            .build_reference_mode(sample, Some((&self.plan, self.tables)), &mut sink)
    }
    pub fn build(&self, mut sink: impl FnMut(Command<'_>) -> Result<()>) -> Result<()> {
        self.wave
            .build_prompt(&self.plan, self.tables, true, &mut sink)
    }
    pub fn build_hidden(&self, mut sink: impl FnMut(Command<'_>) -> Result<()>) -> Result<()> {
        self.wave
            .build_prompt(&self.plan, self.tables, false, &mut sink)
    }
}
impl Gdn<'_, '_> {
    /// State rows and tables belong to already retained canonical Requests.
    /// Fresh rows and the immutable zero source must be initialized in the
    /// SAME Program before these readers. Any refusal discards the unpublished
    /// whole recipe, even if earlier command bytes were already staged.
    pub fn build(&self, sink: &mut impl FnMut(Command<'_>) -> Result<()>) -> Result<()> {
        self.build_observed(None, sink)
    }
    pub(super) fn build_observed(
        &self,
        _observation: Option<&super::prompt_tables::Plan>,
        sink: &mut impl FnMut(Command<'_>) -> Result<()>,
    ) -> Result<()> {
        let m = self.model;
        let s = self.scratch;
        let w = self.weights;
        let shape = self.shape;
        let t = self.tables;
        s.validate(m)?;
        let layout = s.layout();
        if !layout.is_prompt()
            || shape.tokens == 0
            || shape.tokens > s.rows()
            || shape.sequences > layout.requests()
            || shape.chunks > layout.chunks()
        {
            return Err(Error::Invalid);
        }
        let table = m.compiled()?;
        let (programs, spec) = table.prefill(m.schema())?;
        let (qkv_program, materializer) = table.prefill_qkv(m.schema())?;
        let keys = spec
            .key_heads
            .checked_mul(spec.key_dim)
            .ok_or(Error::Bounds)?;
        let values = spec
            .value_heads
            .checked_mul(spec.value_dim)
            .ok_or(Error::Bounds)?;
        let channels = keys
            .checked_mul(2)
            .and_then(|n| n.checked_add(values))
            .ok_or(Error::Bounds)?;
        let packed = channels.checked_add(values).ok_or(Error::Bounds)?;
        let ba_stride = spec.value_heads.checked_mul(2).ok_or(Error::Bounds)?;
        // The original merged projection is [b,a], as both its loader and
        // witnessed gating addresses show (a is96 bytes after b here).
        let b = strided(
            s.get(B::GateBa)?,
            0,
            shape.tokens,
            ba_stride,
            spec.value_heads,
        )?;
        let a = strided(
            s.get(B::GateBa)?,
            spec.value_heads as u64 * 2,
            shape.tokens,
            ba_stride,
            spec.value_heads,
        )?;
        let z = strided(
            s.get(B::Packed)?,
            channels as u64 * 2,
            shape.tokens,
            packed,
            values,
        )?;
        let q = strided(s.get(B::Qkv)?, 0, shape.tokens, channels, keys)?;
        let k = strided(
            s.get(B::Qkv)?,
            keys as u64 * 2,
            shape.tokens,
            channels,
            keys,
        )?;
        let v = strided(
            s.get(B::Qkv)?,
            keys as u64 * 4,
            shape.tokens,
            channels,
            values,
        )?;
        let build = |stage: Stage, views: &[MappedRange<'_>], sink: &mut _| -> Result<()> {
            emit(
                programs[stage as usize],
                &spec.build(stage, shape, views)?,
                sink,
            )
        };
        let probe = |_index: usize, _buffer: B, _sink: &mut _| -> Result<()> {
            #[cfg(modelos_observe_stages)]
            if let Some(plan) = _observation {
                super::observation::copy_prefill(s, m.schema(), plan, _index, _buffer, _sink)?;
            }
            Ok(())
        };
        probe(0, B::Hidden, sink)?;
        layers::fp8(m, s, &w.qkvz, s.get(B::Hidden)?, s.get(B::Packed)?, sink)?;
        probe(1, B::Packed, sink)?;
        let projection = gate::Projection {
            columns: ba_stride,
            inner: m.facts().hidden,
        };
        let gate_spec = table.gate_matrix(s.rows(), projection.columns, projection.inner)?;
        projection.emit(
            s.rows(),
            gate_spec,
            gate::Buffers {
                input: s.get(B::Hidden)?,
                weight: w.ba.range(),
                output: s.get(B::GateBa)?,
            },
            s.get(B::GateWorkspace)?,
            table.unique(Op::GateReduction)?.program,
            sink,
        )?;
        probe(2, B::GateBa, sink)?;
        build(
            Stage::Convolution,
            &[
                s.get(B::Packed)?,
                w.convolution.range(),
                self.state[0],
                t.indices,
                t.has_initial,
                t.indptr,
                s.get(B::Qkv)?,
            ],
            sink,
        )?;
        probe(3, B::Qkv, sink)?;
        let strides = [Strides {
            token: channels,
            head: spec.key_dim,
        }; 3];
        emit(
            qkv_program,
            &materializer.build(
                shape.tokens,
                strides,
                [q, k, v],
                [s.get(B::PromptQ)?, s.get(B::PromptK)?, s.get(B::PromptV)?],
            )?,
            sink,
        )?;
        build(
            Stage::L2,
            &[s.get(B::PromptQ)?, s.get(B::PromptQNorm)?],
            sink,
        )?;
        build(
            Stage::L2,
            &[s.get(B::PromptK)?, s.get(B::PromptKNorm)?],
            sink,
        )?;
        probe(4, B::PromptQNorm, sink)?;
        probe(5, B::PromptKNorm, sink)?;
        build(
            Stage::Gating,
            &[
                s.get(B::PromptG)?,
                s.get(B::PromptBeta)?,
                w.a_log.range(),
                a,
                b,
                w.dt_bias.range(),
            ],
            sink,
        )?;
        probe(6, B::PromptG, sink)?;
        probe(7, B::PromptBeta, sink)?;
        build(
            Stage::Cumsum,
            &[
                s.get(B::PromptG)?,
                s.get(B::PromptCumulative)?,
                t.indptr,
                t.chunk_indices,
            ],
            sink,
        )?;
        probe(8, B::PromptCumulative, sink)?;
        // The original wrapper allocates A with torch.zeros EACH call. KKT
        // stores only ten lower/diagonal16x16 tiles; Recompute reads the full
        // matrix. A reused arena can contain a previous layer/varlen layout's
        // lower tiles where this call leaves upper tiles unwritten.
        let matrix = s.get(B::PromptA)?;
        let bytes = u64::from(shape.tokens)
            .checked_mul(u64::from(spec.value_heads))
            .and_then(|n| n.checked_mul(u64::from(spec.chunk)))
            .and_then(|n| n.checked_mul(2))
            .ok_or(Error::Bounds)?;
        if bytes > matrix.bytes() {
            return Err(Error::Bounds);
        }
        clear(matrix.address(), bytes, s.get(B::Zeros)?, sink)?;
        build(
            Stage::Kkt,
            &[
                s.get(B::PromptKNorm)?,
                s.get(B::PromptCumulative)?,
                s.get(B::PromptBeta)?,
                s.get(B::PromptA)?,
                t.indptr,
                t.chunk_indices,
            ],
            sink,
        )?;
        probe(9, B::PromptA, sink)?;
        build(
            Stage::Recompute,
            &[
                s.get(B::PromptKNorm)?,
                s.get(B::PromptV)?,
                s.get(B::PromptBeta)?,
                s.get(B::PromptW)?,
                s.get(B::PromptU)?,
                s.get(B::PromptA)?,
                s.get(B::PromptCumulative)?,
                t.indptr,
                t.chunk_indices,
            ],
            sink,
        )?;
        probe(10, B::PromptW, sink)?;
        probe(11, B::PromptU, sink)?;
        build(
            Stage::State,
            &[
                s.get(B::PromptKNorm)?,
                s.get(B::PromptU)?,
                s.get(B::PromptW)?,
                s.get(B::PromptVNew)?,
                s.get(B::PromptCumulative)?,
                s.get(B::PromptH)?,
                self.state[1],
                t.indices,
                t.indptr,
                t.chunk_offsets,
            ],
            sink,
        )?;
        probe(12, B::PromptVNew, sink)?;
        build(
            Stage::Output,
            &[
                s.get(B::PromptQNorm)?,
                s.get(B::PromptKNorm)?,
                s.get(B::PromptVNew)?,
                s.get(B::PromptH)?,
                s.get(B::PromptCumulative)?,
                s.get(B::Value)?,
                t.indptr,
                t.chunk_indices,
            ],
            sink,
        )?;
        probe(13, B::Value, sink)?;
        build(
            Stage::Norm,
            &[
                s.get(B::Value)?,
                s.get(B::Normalized)?,
                w.norm.range(),
                z,
                s.get(B::Rstd)?,
            ],
            sink,
        )?;
        // Matrix rows stay at an original physical shape. Initialize only its
        // unused normalized tail before the original quantizer reads it; no
        // dummy state row or Request is invented for those matrix lanes.
        if shape.tokens < s.rows() {
            let destination =
                s.get(B::Normalized)?.address() + shape.tokens as u64 * values as u64 * 2;
            let bytes = (s.rows() - shape.tokens) as u64 * values as u64 * 2;
            clear(destination, bytes, s.get(B::Zeros)?, sink)?;
        }
        layers::fp8(
            m,
            s,
            &w.output,
            s.get(B::Normalized)?,
            s.get(B::Hidden)?,
            sink,
        )
    }
}
