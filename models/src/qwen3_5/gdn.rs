// SPDX-License-Identifier: MIT
//! SGLang fused decode convolution, packed recurrence and gated RMSNorm ABI.
//! No GPU arithmetic: these arguments select unchanged captured entries.
use modelos_core::gpu::{Error, Result};
use modelos_core::memory::state::transfer::MappedRange;

/// Compile-time dimensions of the selected original Triton entries. They are
/// read from producer metadata, never inferred from a checkpoint's name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Specialization {
    pub key_heads: u32,
    pub value_heads: u32,
    pub key_dim: u32,
    pub value_dim: u32,
    pub conv_width: u32,
    pub state_slots: u32,
    pub conv_tile: u32,
    pub recurrent_value_tile: u32,
    pub conv_threads: u32,
    pub recurrent_threads: u32,
    pub norm_threads: u32,
    pub recurrent_shared: u32,
    pub scale_bits: u32,
    pub epsilon_bits: u32,
}
fn product(parts: &[u64]) -> Result<u64> {
    parts
        .iter()
        .try_fold(1u64, |n, &v| n.checked_mul(v).ok_or(Error::Bounds))
}
fn word(value: u64) -> Result<u32> {
    u32::try_from(value).map_err(|_| Error::Bounds)
}
fn ceil(n: u32, tile: u32) -> Result<u32> {
    if tile == 0 {
        return Err(Error::Invalid);
    }
    Ok(n / tile + u32::from(n % tile != 0))
}
fn view(range: MappedRange<'_>, bytes: u64, alignment: u64) -> Result<u64> {
    if bytes == 0 || bytes > range.bytes() || range.address() % alignment != 0 {
        return Err(Error::Bounds);
    }
    Ok(range.address())
}

/// All views borrow the original owner mappings. Callers retain their leases
/// through the enclosing Step and publish state only at its completion fence.
pub struct Buffers<'a> {
    pub projected_qkvz: MappedRange<'a>,
    pub projected_ba: MappedRange<'a>,
    pub conv_state: MappedRange<'a>,
    pub initial_state: MappedRange<'a>,
    pub final_state: MappedRange<'a>,
    pub state_indices: MappedRange<'a>,
    pub conv_weight: MappedRange<'a>,
    pub a_log: MappedRange<'a>,
    pub dt_bias: MappedRange<'a>,
    pub norm_weight: MappedRange<'a>,
    pub qkv: MappedRange<'a>,
    pub z: MappedRange<'a>,
    pub b: MappedRange<'a>,
    pub a: MappedRange<'a>,
    pub value: MappedRange<'a>,
    pub normalized: MappedRange<'a>,
    pub rstd: MappedRange<'a>,
}
pub use super::program::{Invocation, Op};
/// Borrowed operands of the original SGLang convolution alone. Separating
/// this entry lets verification retain each temporal prefix before recurrence.
#[derive(Clone, Copy)]
pub struct ConvolutionBuffers<'a> {
    pub projected_qkvz: MappedRange<'a>,
    pub projected_ba: MappedRange<'a>,
    pub state: MappedRange<'a>,
    pub weight: MappedRange<'a>,
    pub indices: MappedRange<'a>,
    pub qkv: MappedRange<'a>,
    pub z: MappedRange<'a>,
    pub b: MappedRange<'a>,
    pub a: MappedRange<'a>,
}
impl Specialization {
    pub fn convolution(&self, rows: u32, b: ConvolutionBuffers<'_>) -> Result<Invocation> {
        let s = self;
        if rows == 0
            || rows > s.state_slots
            || s.key_heads == 0
            || s.value_heads == 0
            || s.value_heads % s.key_heads != 0
            || s.key_dim == 0
            || s.value_dim == 0
            || s.conv_width < 2
            || s.conv_tile == 0
            || s.conv_threads == 0
            || s.conv_threads > 1024
        {
            return Err(Error::Invalid);
        }
        let value = product(&[s.value_heads as u64, s.value_dim as u64])?;
        let channels = product(&[2, s.key_heads as u64, s.key_dim as u64])?
            .checked_add(value)
            .ok_or(Error::Bounds)?;
        let bf = |columns| product(&[rows as u64, columns, 2]);
        let operands = [
            view(b.qkv, bf(channels)?, 2)?,
            view(b.z, bf(value)?, 2)?,
            view(b.b, bf(s.value_heads as u64)?, 2)?,
            view(b.a, bf(s.value_heads as u64)?, 2)?,
            view(
                b.projected_qkvz,
                bf(channels.checked_add(value).ok_or(Error::Bounds)?)?,
                2,
            )?,
            view(b.projected_ba, bf(2 * s.value_heads as u64)?, 2)?,
            view(
                b.state,
                product(&[s.state_slots as u64, channels, (s.conv_width - 1) as u64, 2])?,
                2,
            )?,
            view(b.weight, product(&[channels, s.conv_width as u64, 2])?, 2)?,
            view(b.indices, product(&[rows as u64, 4])?, 4)?,
        ];
        let mut call = Invocation {
            op: Op::Convolution,
            data: [0; 96],
            used: 88,
            grid: [rows, ceil(word(channels)?, s.conv_tile)?, 1],
            block: [s.conv_threads, 1, 1],
            shared: 0,
        };
        for (i, address) in operands.into_iter().enumerate() {
            call.wide(i * 8, address);
        }
        Ok(call)
    }
}
impl Specialization {
    /// Compose one row per admitted Request. The enclosing model owns slot
    /// selection and checks the contents of state_indices before publication.
    /// State can be in place or have distinct input/output Version banks.
    /// QKV and B scratch may be reused by the LAST norm, as in SGLang.
    pub fn decode(
        &self,
        rows: u32,
        b: &Buffers<'_>,
        mut emit: impl FnMut(Invocation) -> Result<()>,
    ) -> Result<()> {
        let s = self;
        if rows == 0
            || rows > s.state_slots
            || s.key_heads == 0
            || s.value_heads == 0
            || s.value_heads % s.key_heads != 0
            || s.key_dim == 0
            || s.value_dim == 0
            || s.conv_width < 2
            || s.conv_tile == 0
            || s.recurrent_value_tile == 0
            || [s.conv_threads, s.recurrent_threads, s.norm_threads]
                .iter()
                .any(|&v| v == 0 || v > 1024)
            || !f32::from_bits(s.scale_bits).is_finite()
            || f32::from_bits(s.scale_bits) <= 0.0
            || !f32::from_bits(s.epsilon_bits).is_finite()
            || f32::from_bits(s.epsilon_bits) <= 0.0
        {
            return Err(Error::Invalid);
        }
        let v = product(&[s.value_heads as u64, s.value_dim as u64])?;
        let qk = product(&[2, s.key_heads as u64, s.key_dim as u64])?;
        let channels = qk.checked_add(v).ok_or(Error::Bounds)?;
        let qkvz = channels.checked_add(v).ok_or(Error::Bounds)?;
        let bf = |n| product(&[rows as u64, n, 2]);
        let conv = product(&[s.state_slots as u64, channels, (s.conv_width - 1) as u64, 2])?;
        let state = product(&[
            s.state_slots as u64,
            s.value_heads as u64,
            s.key_dim as u64,
            s.value_dim as u64,
            4,
        ])?;
        // Validate all views before appending any work to a caller's recorder.
        let _qkvz = view(b.projected_qkvz, bf(qkvz)?, 2)?;
        let _ba = view(b.projected_ba, bf(2 * s.value_heads as u64)?, 2)?;
        let _cs = view(b.conv_state, conv, 2)?;
        let h0 = view(b.initial_state, state, 4)?;
        let ht = view(b.final_state, state, 4)?;
        let indices = view(b.state_indices, product(&[rows as u64, 4])?, 4)?;
        let _cw = view(
            b.conv_weight,
            product(&[channels, s.conv_width as u64, 2])?,
            2,
        )?;
        let a_log = view(b.a_log, product(&[s.value_heads as u64, 4])?, 4)?;
        let dt = view(b.dt_bias, product(&[s.value_heads as u64, 2])?, 2)?;
        let nw = view(b.norm_weight, product(&[s.value_dim as u64, 2])?, 2)?;
        let qkv = view(b.qkv, bf(channels)?, 2)?;
        let z = view(b.z, bf(v)?, 2)?;
        let beta = view(b.b, bf(s.value_heads as u64)?, 2)?;
        let alpha = view(b.a, bf(s.value_heads as u64)?, 2)?;
        let value = view(b.value, bf(v)?, 2)?;
        let normalized = view(b.normalized, bf(v)?, 2)?;
        let rstd = view(b.rstd, product(&[rows as u64, s.value_heads as u64, 4])?, 4)?;
        let heads = word(product(&[rows as u64, s.value_heads as u64])?)?;
        if heads > i32::MAX as u32 || s.value_dim > i32::MAX as u32 {
            return Err(Error::Bounds);
        }
        let conv = s.convolution(
            rows,
            ConvolutionBuffers {
                projected_qkvz: b.projected_qkvz,
                projected_ba: b.projected_ba,
                state: b.conv_state,
                weight: b.conv_weight,
                indices: b.state_indices,
                qkv: b.qkv,
                z: b.z,
                b: b.b,
                a: b.a,
            },
        )?;
        let mut recurrent = Invocation {
            op: Op::Recurrence,
            data: [0; 96],
            used: 96,
            grid: [ceil(s.value_dim, s.recurrent_value_tile)?, heads, 1],
            block: [s.recurrent_threads, 1, 1],
            shared: s.recurrent_shared,
        };
        for (i, p) in [qkv, alpha, beta, a_log, dt, value, h0, ht, indices]
            .into_iter()
            .enumerate()
        {
            recurrent.wide(i * 8, p);
        }
        recurrent.word(72, s.scale_bits);
        let mut norm = Invocation {
            op: Op::GatedNorm,
            data: [0; 96],
            used: 88,
            grid: [heads, 1, 1],
            block: [s.norm_threads, 1, 1],
            shared: 0,
        };
        for (i, p) in [value, normalized, nw, z, rstd].into_iter().enumerate() {
            norm.wide(i * 8, p);
        }
        for at in [40, 44, 48] {
            norm.word(at, s.value_dim);
        }
        norm.word(60, heads);
        norm.word(64, s.epsilon_bits);
        emit(conv)?;
        emit(recurrent)?;
        emit(norm)
    }
}

/// Parameter element types of the original vLLM fused GDN MTP entry.
#[derive(Clone, Copy)]
pub enum MtpBias {
    Float32,
    Bfloat16,
    Float16,
}
impl MtpBias {
    pub fn from_word(value: u32) -> Result<Self> {
        match value {
            0 => Ok(Self::Float32),
            1 => Ok(Self::Bfloat16),
            2 => Ok(Self::Float16),
            _ => Err(Error::Unsupported),
        }
    }
    fn code(self) -> u32 {
        match self {
            Self::Float32 => 0,
            Self::Bfloat16 => 1,
            Self::Float16 => 2,
        }
    }
    fn bytes(self) -> u64 {
        match self {
            Self::Float32 => 4,
            _ => 2,
        }
    }
}
/// The witnessed float-state, HV/H=3, SiLU original entry. Head dimensions
/// are128; the installed original caller supports at most8 temporal columns.
/// This constructs host arguments only, not a speculative execution owner.
pub struct Mtp {
    pub key_heads: u32,
    pub value_heads: u32,
    pub state_columns: u32,
    pub bias: MtpBias,
    pub norm_bfloat16: bool,
    pub scale_bits: u32,
    pub epsilon_bits: u32,
}
#[derive(Clone, Copy)]
pub struct MtpStrides {
    pub mixed_row: u64,
    pub a_row: u64,
    pub b_row: u64,
    pub gate_row: u64,
    pub state_slot: u64,
}
pub struct MtpBuffers<'a> {
    pub mixed_qkv: MappedRange<'a>,
    pub a: MappedRange<'a>,
    pub b: MappedRange<'a>,
    pub a_log: MappedRange<'a>,
    pub dt_bias: MappedRange<'a>,
    pub state_indices: MappedRange<'a>,
    pub cu_seqlens: MappedRange<'a>,
    pub accepted: MappedRange<'a>,
    pub state: MappedRange<'a>,
    pub gate: MappedRange<'a>,
    pub norm_weight: MappedRange<'a>,
    pub output: MappedRange<'a>,
}
impl Mtp {
    /// The owner stages monotone query offsets, valid positive state slots
    /// and an accepted count in1..=state_columns for each nonempty sequence.
    /// Original slot0 is invalid. Every temporal state and operand stays
    /// retained through the Step fence; rejected suffixes are not published.
    pub fn build(
        &self,
        requests: u32,
        tokens: u32,
        state_slots: u32,
        s: MtpStrides,
        b: MtpBuffers<'_>,
    ) -> Result<Invocation<192>> {
        if requests == 0
            || tokens == 0
            || state_slots < 2
            || state_slots > i32::MAX as u32
            || self.key_heads == 0
            || self.key_heads.checked_mul(3) != Some(self.value_heads)
            || self.value_heads > i32::MAX as u32
            || !(1..=8).contains(&self.state_columns)
            || tokens as u64 > requests as u64 * self.state_columns as u64
            || !f32::from_bits(self.scale_bits).is_finite()
            || f32::from_bits(self.scale_bits) <= 0.0
            || !f32::from_bits(self.epsilon_bits).is_finite()
            || f32::from_bits(self.epsilon_bits) < 0.0
        {
            return Err(Error::Invalid);
        }
        let value = product(&[self.value_heads as u64, 128])?;
        let channels = product(&[self.key_heads as u64, 256])?
            .checked_add(value)
            .ok_or(Error::Bounds)?;
        let cell = product(&[value, 128])?;
        if s.state_slot < cell || s.state_slot % 4 != 0 {
            return Err(Error::Bounds);
        }
        let span = |rows: u32, stride: u64, width: u64| -> Result<u64> {
            if stride < width || stride > i64::MAX as u64 {
                return Err(Error::Bounds);
            }
            let elements = (rows as u64 - 1)
                .checked_mul(stride)
                .and_then(|n| n.checked_add(width))
                .ok_or(Error::Bounds)?;
            if elements > i64::MAX as u64 {
                return Err(Error::Bounds);
            }
            Ok(elements)
        };
        let bf = |stride, width| {
            span(tokens, stride, width)?
                .checked_mul(2)
                .ok_or(Error::Bounds)
        };
        let addresses = [
            view(b.mixed_qkv, bf(s.mixed_row, channels)?, 2)?,
            view(b.a, bf(s.a_row, self.value_heads as u64)?, 2)?,
            view(b.b, bf(s.b_row, self.value_heads as u64)?, 2)?,
            view(b.a_log, product(&[self.value_heads as u64, 4])?, 4)?,
            view(
                b.dt_bias,
                product(&[self.value_heads as u64, self.bias.bytes()])?,
                self.bias.bytes(),
            )?,
            view(
                b.state_indices,
                product(&[requests as u64, self.state_columns as u64, 4])?,
                4,
            )?,
            view(b.cu_seqlens, product(&[requests as u64 + 1, 4])?, 4)?,
            view(b.accepted, product(&[requests as u64, 4])?, 4)?,
            view(
                b.state,
                product(&[span(state_slots, s.state_slot, cell)?, 4])?,
                16,
            )?,
            view(b.gate, bf(s.gate_row, value)?, 2)?,
            view(
                b.norm_weight,
                128 * if self.norm_bfloat16 { 2 } else { 4 },
                if self.norm_bfloat16 { 2 } else { 4 },
            )?,
            view(b.output, product(&[tokens as u64, value, 2])?, 2)?,
        ];
        let mut call = Invocation {
            op: Op::Recurrence,
            data: [0; 192],
            used: 168,
            grid: [requests, self.value_heads, 1],
            block: [256, 1, 1],
            shared: 0,
        };
        for (i, address) in addresses.into_iter().enumerate() {
            call.wide(i * 8, address);
        }
        for (i, value) in [
            self.key_heads,
            self.value_heads,
            self.state_columns,
            self.bias.code(),
            u32::from(self.norm_bfloat16),
            self.scale_bits,
            self.epsilon_bits,
        ]
        .into_iter()
        .enumerate()
        {
            call.word(96 + i * 4, value);
        }
        for (i, stride) in [s.mixed_row, s.a_row, s.b_row, s.gate_row, s.state_slot]
            .into_iter()
            .enumerate()
        {
            call.wide(128 + i * 8, stride);
        }
        Ok(call)
    }
}

/// One real Request in a verification window. `previous` is the number of
/// already published inputs in its prior window (1-based), or None after
/// ordinary prefill/restore. The owner stages matching convolution indices,
/// GDN temporal indices, accepted counts and query offsets from the same lease.
#[derive(Clone, Copy)]
pub struct MtpRequest {
    pub slot: u32,
    pub tokens: u32,
    pub previous: Option<u32>,
}
/// Original SG convolution plus original fused MTP GDN recurrence. The SG
/// convolution runs serially for each Request's candidate tokens; each compact
/// history is saved by an ordered copy. This retains the original SG layout
/// rather than allocating the vLLM convolution's large fixed slot strides.
/// It builds commands only: no lease, writer, queue, fence or Commit is added.
pub struct MtpVerification<'a, 'r> {
    pub convolution: Specialization,
    pub recurrence: Mtp,
    pub programs: [u32; 2],
    pub requests: &'r [MtpRequest],
    pub conv: ConvolutionBuffers<'a>,
    /// [source convolution slot, temporal column, original history cell].
    pub histories: MappedRange<'a>,
    pub recurrent_slots: u32,
    pub gdn: MtpBuffers<'a>,
}
fn subview<'a>(v: MappedRange<'a>, offset: u64, bytes: u64) -> Result<MappedRange<'a>> {
    if offset > v.bytes() || bytes > v.bytes() - offset {
        return Err(Error::Bounds);
    }
    MappedRange::new(
        v.mapping(),
        (v.address() - v.mapping().virtual_address())
            .checked_add(offset)
            .ok_or(Error::Bounds)?,
        bytes,
    )
}
impl MtpVerification<'_, '_> {
    /// The enclosing Program initializes fresh rows, retains all operands and
    /// publishes only the accepted prefix after completion. Histories remain
    /// keyed by the lease slot across batch reorder, never by transient row.
    /// On completion the convolution's canonical cell is its FIRST candidate
    /// prefix. The caller stages GDN column0 as its canonical recurrent cell
    /// too; accepted cached suffixes are promoted before their own Commit.
    pub fn build(
        &self,
        mut sink: impl FnMut(super::commands::Command<'_>) -> Result<()>,
    ) -> Result<()> {
        use super::commands::{emit, Command};
        use modelos_core::gpu::program::overlap;
        let s = &self.convolution;
        let r = &self.recurrence;
        let b = self.conv;
        if self.requests.is_empty()
            || self.requests.len() > s.state_slots as usize
            || self.requests.len() > u32::MAX as usize
            || s.key_heads != r.key_heads
            || s.value_heads != r.value_heads
            || s.key_dim != 128
            || s.value_dim != 128
        {
            return Err(Error::Invalid);
        }
        let values = product(&[s.value_heads as u64, 128])?;
        let channels = product(&[s.key_heads as u64, 256])?
            .checked_add(values)
            .ok_or(Error::Bounds)?;
        let widths = [
            channels.checked_add(values).ok_or(Error::Bounds)?,
            2 * s.value_heads as u64,
            channels,
            values,
            s.value_heads as u64,
            s.value_heads as u64,
        ];
        let cell = product(&[
            channels,
            (s.conv_width.checked_sub(1).ok_or(Error::Bounds)?) as u64,
            2,
        ])?;
        let history_bytes = product(&[s.state_slots as u64, r.state_columns as u64, cell])?;
        if cell > u32::MAX as u64 {
            return Err(Error::Bounds);
        }
        view(self.histories, history_bytes, 2)?;
        for operand in [
            b.projected_qkvz,
            b.projected_ba,
            b.state,
            b.weight,
            b.indices,
            b.qkv,
            b.z,
            b.b,
            b.a,
            self.gdn.mixed_qkv,
            self.gdn.a,
            self.gdn.b,
            self.gdn.a_log,
            self.gdn.dt_bias,
            self.gdn.state_indices,
            self.gdn.cu_seqlens,
            self.gdn.accepted,
            self.gdn.state,
            self.gdn.gate,
            self.gdn.norm_weight,
            self.gdn.output,
        ] {
            if overlap(self.histories, operand) {
                return Err(Error::Invalid);
            }
        }
        // The fused recurrence reads Q/K and gates while other head CTAs
        // write output. The old separate norm's dead-QKV alias is not valid.
        if [b.qkv, b.a, b.b, b.z, self.gdn.state]
            .into_iter()
            .any(|v| overlap(v, self.gdn.output))
        {
            return Err(Error::Invalid);
        }
        let mut tokens = 0u32;
        for (i, q) in self.requests.iter().enumerate() {
            if q.slot >= s.state_slots
                || q.tokens == 0
                || q.tokens > r.state_columns
                || q.previous.is_some_and(|n| n == 0 || n > r.state_columns)
                || self.requests[..i].iter().any(|old| old.slot == q.slot)
            {
                return Err(Error::Invalid);
            }
            tokens = tokens.checked_add(q.tokens).ok_or(Error::Bounds)?;
        }
        // The original recurrence accepts runtime strides, so dense SG
        // convolution outputs can be consumed directly without repacking.
        if self.gdn.mixed_qkv.address() != b.qkv.address()
            || self.gdn.a.address() != b.a.address()
            || self.gdn.b.address() != b.b.address()
            || self.gdn.gate.address() != b.z.address()
        {
            return Err(Error::Invalid);
        }
        let recurrence = r.build(
            self.requests.len() as u32,
            tokens,
            self.recurrent_slots,
            MtpStrides {
                mixed_row: channels,
                a_row: s.value_heads as u64,
                b_row: s.value_heads as u64,
                gate_row: values,
                state_slot: product(&[values, 128])?,
            },
            MtpBuffers {
                mixed_qkv: self.gdn.mixed_qkv,
                a: self.gdn.a,
                b: self.gdn.b,
                gate: self.gdn.gate,
                a_log: self.gdn.a_log,
                dt_bias: self.gdn.dt_bias,
                state_indices: self.gdn.state_indices,
                cu_seqlens: self.gdn.cu_seqlens,
                accepted: self.gdn.accepted,
                state: self.gdn.state,
                norm_weight: self.gdn.norm_weight,
                output: self.gdn.output,
            },
        )?;
        let row = |token: u32, request: usize| -> Result<Invocation> {
            let inputs = [b.projected_qkvz, b.projected_ba, b.qkv, b.z, b.b, b.a];
            let mut v = [b.qkv; 6];
            for (i, width) in widths.into_iter().enumerate() {
                let bytes = product(&[width, 2])?;
                v[i] = subview(inputs[i], product(&[token as u64, bytes])?, bytes)?;
            }
            s.convolution(
                1,
                ConvolutionBuffers {
                    projected_qkvz: v[0],
                    projected_ba: v[1],
                    state: b.state,
                    weight: b.weight,
                    indices: subview(b.indices, product(&[request as u64, 4])?, 4)?,
                    qkv: v[2],
                    z: v[3],
                    b: v[4],
                    a: v[5],
                },
            )
        };
        // Preflight every later row before emitting a restore or any kernel.
        // A short final operand cannot partially update a prior Request.
        let mut first = 0;
        for (i, q) in self.requests.iter().enumerate() {
            for t in 0..q.tokens {
                row(first + t, i)?;
            }
            first += q.tokens;
        }
        let history = |slot: u32, column: u32| -> Result<u64> {
            Ok(self
                .histories
                .address()
                .checked_add(product(&[
                    slot as u64 * r.state_columns as u64 + column as u64,
                    cell,
                ])?)
                .ok_or(Error::Bounds)?)
        };
        // Restore all old selections before replacing any history bank.
        for q in self.requests {
            if let Some(n) = q.previous {
                sink(Command::Copy {
                    source: history(q.slot, n - 1)?,
                    destination: b.state.address() + q.slot as u64 * cell,
                    bytes: cell as u32,
                })?;
            }
        }
        first = 0;
        for (i, q) in self.requests.iter().enumerate() {
            for t in 0..q.tokens {
                emit(self.programs[0], &row(first + t, i)?, &mut sink)?;
                sink(Command::Copy {
                    source: b.state.address() + q.slot as u64 * cell,
                    destination: history(q.slot, t)?,
                    bytes: cell as u32,
                })?;
            }
            first += q.tokens;
        }
        // A verification Step first publishes just one consumed input. Keep
        // its convolution history canonical even when later candidates were
        // computed. Cached accepted outputs promote their own saved history
        // before their later publication; discarding a CPU cache is harmless.
        for q in self.requests {
            sink(Command::Copy {
                source: history(q.slot, 0)?,
                destination: b.state.address() + q.slot as u64 * cell,
                bytes: cell as u32,
            })?;
        }
        emit(self.programs[1], &recurrence, &mut sink)
    }
}
