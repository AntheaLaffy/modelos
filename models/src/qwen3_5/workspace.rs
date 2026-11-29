// SPDX-License-Identifier: MIT
//! Geometry of one owner-charged decode/prompt scratch Mapping. No allocator.
use super::image::{Schema, Template};
use modelos_core::gpu::{Error, Result};
use modelos_core::memory::state::transfer::MappedRange;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Buffer {
    Residual,
    Hidden,
    Packed,
    QuantFp8,
    GateBa,
    Qkv,
    Z,
    A,
    B,
    Value,
    Normalized,
    Rstd,
    Query,
    Key,
    Gate,
    KeyDiv,
    ValueDiv,
    KeyFp8,
    ValueFp8,
    Attention,
    GateUp,
    Activation,
    QuantFp4,
    ScaleFp4,
    Fp8Workspace,
    GateWorkspace,
    AttentionPartial,
    AttentionLse,
    Logits,
    LogitsFloat,
    SamplePartial,
    Semaphores,
    Tokens,
    Zeros,
    PromptQ,
    PromptK,
    PromptV,
    PromptQNorm,
    PromptKNorm,
    PromptG,
    PromptBeta,
    PromptCumulative,
    PromptA,
    PromptW,
    PromptU,
    PromptVNew,
    PromptH,
    HeadHidden,
    Observation,
    MtpConcat,
    MtpWorkspace,
    MtpTarget,
}
pub(super) const COUNT: usize = Buffer::MtpTarget as usize + 1;
impl Buffer {
    pub(super) const ALL: [Self; COUNT] = [
        Self::Residual,
        Self::Hidden,
        Self::Packed,
        Self::QuantFp8,
        Self::GateBa,
        Self::Qkv,
        Self::Z,
        Self::A,
        Self::B,
        Self::Value,
        Self::Normalized,
        Self::Rstd,
        Self::Query,
        Self::Key,
        Self::Gate,
        Self::KeyDiv,
        Self::ValueDiv,
        Self::KeyFp8,
        Self::ValueFp8,
        Self::Attention,
        Self::GateUp,
        Self::Activation,
        Self::QuantFp4,
        Self::ScaleFp4,
        Self::Fp8Workspace,
        Self::GateWorkspace,
        Self::AttentionPartial,
        Self::AttentionLse,
        Self::Logits,
        Self::LogitsFloat,
        Self::SamplePartial,
        Self::Semaphores,
        Self::Tokens,
        Self::Zeros,
        Self::PromptQ,
        Self::PromptK,
        Self::PromptV,
        Self::PromptQNorm,
        Self::PromptKNorm,
        Self::PromptG,
        Self::PromptBeta,
        Self::PromptCumulative,
        Self::PromptA,
        Self::PromptW,
        Self::PromptU,
        Self::PromptVNew,
        Self::PromptH,
        Self::HeadHidden,
        Self::Observation,
        Self::MtpConcat,
        Self::MtpWorkspace,
        Self::MtpTarget,
    ];
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Residual => "Residual",
            Self::Hidden => "Hidden",
            Self::Packed => "Packed",
            Self::QuantFp8 => "QuantFp8",
            Self::GateBa => "GateBa",
            Self::Qkv => "Qkv",
            Self::Z => "Z",
            Self::A => "A",
            Self::B => "B",
            Self::Value => "Value",
            Self::Normalized => "Normalized",
            Self::Rstd => "Rstd",
            Self::Query => "Query",
            Self::Key => "Key",
            Self::Gate => "Gate",
            Self::KeyDiv => "KeyDiv",
            Self::ValueDiv => "ValueDiv",
            Self::KeyFp8 => "KeyFp8",
            Self::ValueFp8 => "ValueFp8",
            Self::Attention => "Attention",
            Self::GateUp => "GateUp",
            Self::Activation => "Activation",
            Self::QuantFp4 => "QuantFp4",
            Self::ScaleFp4 => "ScaleFp4",
            Self::Fp8Workspace => "Fp8Workspace",
            Self::GateWorkspace => "GateWorkspace",
            Self::AttentionPartial => "AttentionPartial",
            Self::AttentionLse => "AttentionLse",
            Self::Logits => "Logits",
            Self::LogitsFloat => "LogitsFloat",
            Self::SamplePartial => "SamplePartial",
            Self::Semaphores => "Semaphores",
            Self::Tokens => "Tokens",
            Self::Zeros => "Zeros",
            Self::PromptQ => "PromptQ",
            Self::PromptK => "PromptK",
            Self::PromptV => "PromptV",
            Self::PromptQNorm => "PromptQNorm",
            Self::PromptKNorm => "PromptKNorm",
            Self::PromptG => "PromptG",
            Self::PromptBeta => "PromptBeta",
            Self::PromptCumulative => "PromptCumulative",
            Self::PromptA => "PromptA",
            Self::PromptW => "PromptW",
            Self::PromptU => "PromptU",
            Self::PromptVNew => "PromptVNew",
            Self::PromptH => "PromptH",
            Self::HeadHidden => "HeadHidden",
            Self::Observation => "Observation",
            Self::MtpConcat => "MtpConcat",
            Self::MtpWorkspace => "MtpWorkspace",
            Self::MtpTarget => "MtpTarget",
        }
    }
}
/// Original available matrix shapes. Padded rows own no Request/state slot;
/// metadata supplies the source kernels' negative GDN index and KV sink0.
pub fn padded_rows(live: u32) -> Result<u32> {
    match live {
        1 => Ok(1),
        2..=16 => Ok(16),
        _ => Err(Error::Bounds),
    }
}
/// Largest original prompt matrix specialization. Logical Step rows may
/// span several fenced waves through the same charged scratch arena.
pub const PROMPT_WAVE_ROWS: u32 = 2048;
pub fn prompt_rows(tokens: u32) -> Result<u32> {
    match tokens {
        1..=128 => Ok(128),
        129..=2048 => Ok(2048),
        _ => Err(Error::Bounds),
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Span {
    offset: u64,
    bytes: u64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    key: u64,
    rows: u32,
    sample_rows: u32,
    requests: u32,
    chunks: u32,
    prompt: bool,
    bytes: u64,
    spans: [Span; COUNT],
}
fn mul(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b).ok_or(Error::Bounds)
}
fn align(a: u64) -> Result<u64> {
    a.checked_add(255).map(|v| v & !255).ok_or(Error::Bounds)
}
impl Layout {
    /// One owner reserves the maximum arena once. Row/chunk views for a
    /// particular drained round never create another Mapping or allocation.
    pub fn maximum(schema: &Schema<'_>) -> Result<Self> {
        let f = schema.facts();
        let chunk = schema.compiled()?.prefill(schema)?.1.chunk;
        Self::for_prompt(
            schema,
            f.rows.min(PROMPT_WAVE_ROWS),
            f.batch,
            f.rows
                .min(PROMPT_WAVE_ROWS)
                .div_ceil(chunk)
                .checked_add(f.batch - 1)
                .ok_or(Error::Bounds)?,
        )
    }
    /// These are the original available matrix shapes, not Request admission
    /// or padding policy. Prefill may compose waves; parallel prefill needs
    /// its own original specializations before selecting larger row counts.
    pub fn for_rows(schema: &Schema<'_>, rows: u32) -> Result<Self> {
        let f = schema.facts();
        if ![1, 16].contains(&rows) || rows > f.batch || f.attention_maximum == 0 {
            return Err(Error::Unsupported);
        }
        Self::build(schema, rows, rows, 0, false)
    }
    /// Physical token rows use exact original matrix shapes. Only live
    /// Requests own state rows; head buffers use their padded1/16-row shape.
    pub fn for_prompt(schema: &Schema<'_>, rows: u32, requests: u32, chunks: u32) -> Result<Self> {
        let f = schema.facts();
        let spec = schema.compiled()?.prefill(schema)?.1;
        if ![128, 2048].contains(&rows)
            || rows > f.rows
            || requests == 0
            || requests > f.batch
            || requests > rows
            || f.attention_maximum == 0
            || chunks < requests
            || chunks
                > rows
                    .div_ceil(spec.chunk)
                    .checked_add(requests - 1)
                    .ok_or(Error::Bounds)?
        {
            return Err(Error::Unsupported);
        }
        Self::build(schema, rows, requests, chunks, true)
    }
    fn build(
        schema: &Schema<'_>,
        rows: u32,
        requests: u32,
        chunks: u32,
        prompt: bool,
    ) -> Result<Self> {
        let f = schema.facts();
        let sample_rows = if prompt { padded_rows(requests)? } else { rows };
        let r = rows as u64;
        let h = f.hidden as u64;
        let i = f.intermediate as u64;
        let q = mul(f.query_heads as u64, f.head_dim as u64)?;
        let k = mul(f.kv_heads as u64, f.head_dim as u64)?;
        let [kh, vh, kd, vd, _] = schema.linear_geometry()?.map(u64::from);
        let v = mul(vh, vd)?;
        let channels = 2 * mul(kh, kd)? + v;
        let packed = (channels + v).max(2 * q + 2 * k);
        let max_inner = h.max(q).max(v);
        let mut workspace = 0;
        for n in 0..schema.templates()? {
            if let (_, Template::Fp8(t)) = schema.template(n)? {
                workspace = workspace.max(t.workspace_bytes());
            }
        }
        if workspace == 0 {
            return Err(Error::Missing);
        }
        // Original PyTorch setReduceConfig's maximum vector4 CTA split count.
        // Actual SM/thread geometry still selects the live call's split count.
        let max_sample_splits = (f.vocab as u64).div_ceil(512).div_ceil(16);
        let sf_rows = r.div_ceil(128) * 128;
        let sf_columns = h.max(i).div_ceil(64) * 4;
        let mut result = Self {
            key: f.key,
            rows,
            sample_rows,
            requests,
            chunks,
            prompt,
            bytes: 0,
            spans: [Span::default(); COUNT],
        };
        let mut take = |b: Buffer, elements: u64, width: u64| -> Result<()> {
            let start = align(result.bytes)?;
            let bytes = mul(elements, width)?;
            if bytes == 0 {
                return Err(Error::Bounds);
            }
            result.spans[b as usize] = Span {
                offset: start,
                bytes,
            };
            result.bytes = start.checked_add(bytes).ok_or(Error::Bounds)?;
            Ok(())
        };
        // Explicit diagnostic builds keep one fixed prefix in this same
        // owner-charged arena, so retirement observers need no new Mapping.
        #[cfg(modelos_observe_stages)]
        {
            // Keep the actual diagnostic marker in this same ELF for the
            // read-only debugger; its absence means ordinary scratch layout.
            let _ = unsafe {
                core::ptr::read_volatile(&super::observation::MODELOS_QWEN35_STAGE_OBSERVATION)
            };
            let _ = unsafe {
                core::ptr::read_volatile(&super::observation::MODELOS_QWEN35_ATTENTION_OBSERVATION)
            };
            take(
                Buffer::Observation,
                super::observation::Geometry::of(schema)?.bytes()?,
                1,
            )?;
        }
        if schema.mtp()?.is_some() {
            // A drafter follows the target after its fence. Its 1/16-row
            // scratch reuses this arena, so preserve all true target rows at
            // one fixed offset across decode/prompt/draft shape changes.
            take(
                Buffer::MtpTarget,
                mul(f.rows.min(PROMPT_WAVE_ROWS) as u64, h)?,
                2,
            )?;
        }
        for (b, columns, width) in [
            (Buffer::Residual, h, 2),
            (Buffer::Hidden, h, 2),
            (Buffer::Packed, packed, 2),
            (Buffer::QuantFp8, max_inner, 1),
            (Buffer::GateBa, 2 * vh, 2),
            (Buffer::Qkv, channels, 2),
            (Buffer::Z, v, 2),
            (Buffer::A, vh, 2),
            (Buffer::B, vh, 2),
            (Buffer::Value, v, 2),
            (Buffer::Normalized, v.max(q), 2),
            (Buffer::Rstd, vh, 4),
            (Buffer::Query, q, 2),
            (Buffer::Key, k, 2),
            (Buffer::Gate, q, 2),
            (Buffer::KeyDiv, k, 2),
            (Buffer::ValueDiv, k, 2),
            (Buffer::KeyFp8, k, 1),
            (Buffer::ValueFp8, k, 1),
            (Buffer::Attention, q, 2),
            (Buffer::GateUp, 2 * i, 2),
            (Buffer::Activation, i, 2),
            (Buffer::QuantFp4, h.max(i), 1),
        ] {
            take(b, mul(r, columns)?, width)?;
        }
        take(Buffer::Logits, mul(sample_rows as u64, f.vocab as u64)?, 2)?;
        take(
            Buffer::LogitsFloat,
            mul(sample_rows as u64, f.vocab as u64)?,
            4,
        )?;
        take(Buffer::ScaleFp4, mul(sf_rows, sf_columns)?, 1)?;
        take(Buffer::Fp8Workspace, workspace, 1)?;
        take(Buffer::GateWorkspace, mul(mul(r, 2 * vh)?, 16)?, 2)?;
        // Prompt planning currently uses the original direct attention path.
        // Do not reserve every decode split's large prompt intermediates.
        let partial_rows = mul(
            r,
            if prompt {
                1
            } else {
                f.attention_maximum as u64
            },
        )?;
        take(Buffer::AttentionPartial, mul(partial_rows, q)?, 2)?;
        take(
            Buffer::AttentionLse,
            mul(partial_rows, f.query_heads as u64)?,
            4,
        )?;
        let sampled = sample_rows as u64;
        take(Buffer::SamplePartial, mul(sampled, max_sample_splits)?, 16)?;
        let mut semaphore_bytes = sampled * 4;
        if prompt {
            if let Some(mtp) = schema.mtp()? {
                for weight in super::mtp::Weight::ALL {
                    semaphore_bytes =
                        semaphore_bytes.max(mtp.projection(weight, rows)?.semaphore_bytes(rows)?);
                }
            }
        }
        take(Buffer::Semaphores, semaphore_bytes, 1)?;
        take(Buffer::Tokens, sampled, 8)?;
        // The owner initializes this separate immutable source once, before
        // any accepted Step: original XMMA resets and sampler semaphores.
        take(Buffer::Zeros, 4096, 1)?;
        if prompt {
            let chunk = schema.compiled()?.prefill(schema)?.1.chunk as u64;
            for (b, columns, width) in [
                (Buffer::PromptQ, mul(kh, kd)?, 2),
                (Buffer::PromptK, mul(kh, kd)?, 2),
                (Buffer::PromptV, v, 2),
                (Buffer::PromptQNorm, mul(kh, kd)?, 2),
                (Buffer::PromptKNorm, mul(kh, kd)?, 2),
                (Buffer::PromptG, vh, 4),
                (Buffer::PromptBeta, vh, 4),
                (Buffer::PromptCumulative, vh, 4),
                (Buffer::PromptA, mul(vh, chunk)?, 2),
                (Buffer::PromptW, mul(vh, kd)?, 2),
                (Buffer::PromptU, v, 2),
                (Buffer::PromptVNew, v, 2),
            ] {
                take(b, mul(r, columns)?, width)?;
            }
            take(
                Buffer::PromptH,
                mul(mul(mul(chunks as u64, vh)?, vd)?, kd)?,
                2,
            )?;
            take(Buffer::HeadHidden, mul(sampled, h)?, 2)?;
        }
        if let Some(mtp) = schema.mtp()? {
            take(Buffer::MtpConcat, mul(r, 2 * h)?, 2)?;
            let mut bytes = 1;
            for weight in super::mtp::Weight::ALL {
                bytes = bytes.max(
                    mtp.projection(weight, sample_rows)?
                        .workspace_bytes(sample_rows)?,
                );
            }
            if prompt {
                for weight in super::mtp::Weight::ALL {
                    bytes = bytes.max(mtp.projection(weight, rows)?.workspace_bytes(rows)?);
                }
            }
            take(Buffer::MtpWorkspace, bytes, 1)?;
        }
        result.bytes = align(result.bytes)?;
        Ok(result)
    }
    pub(super) fn graph_order(&self) -> [Buffer; COUNT] {
        let mut order = Buffer::ALL;
        order.sort_unstable_by_key(|b| self.spans[*b as usize].offset);
        order
    }
    pub(super) fn buffer_bytes(&self, buffer: Buffer) -> u64 {
        self.spans[buffer as usize].bytes
    }
    /// A graph supplies placements in the same retained workspace; the
    /// original shape class still determines each builder's byte extent.
    pub(super) fn from_graph(&self, graph: &modelos_core::model::graph::Graph<'_>) -> Result<Self> {
        let mut offsets = [0; modelos_core::model::graph::MAX_BUFFERS];
        let bytes = graph
            .layout(self.rows, &mut offsets)
            .map_err(|_| Error::Bounds)?;
        if graph.buffers() as usize != COUNT {
            return Err(Error::Invalid);
        }
        let mut result = *self;
        for (i, b) in self.graph_order().into_iter().enumerate() {
            let n = graph
                .buffer_bytes(i as u32, self.rows)
                .map_err(|_| Error::Bounds)?;
            if n != self.buffer_bytes(b) {
                return Err(Error::Bounds);
            }
            result.spans[b as usize] = Span {
                offset: offsets[i],
                bytes: n,
            };
        }
        result.bytes = align(bytes)?;
        Ok(result)
    }
    pub fn rows(&self) -> u32 {
        self.rows
    }
    pub fn sample_rows(&self) -> u32 {
        self.sample_rows
    }
    pub fn requests(&self) -> u32 {
        self.requests
    }
    pub fn chunks(&self) -> u32 {
        self.chunks
    }
    pub fn is_prompt(&self) -> bool {
        self.prompt
    }
    pub(super) fn sample_layout(&self) -> Result<Self> {
        if !self.prompt {
            return Err(Error::Invalid);
        }
        let mut result = *self;
        result.rows = self.sample_rows;
        result.prompt = false;
        result.spans[Buffer::Hidden as usize] = self.spans[Buffer::HeadHidden as usize];
        Ok(result)
    }
    pub(super) fn key(&self) -> u64 {
        self.key
    }
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
    pub fn view<'a>(&self, range: MappedRange<'a>, buffer: Buffer) -> Result<MappedRange<'a>> {
        if range.bytes() < self.bytes || range.address() % 256 != 0 {
            return Err(Error::Bounds);
        }
        let s = self.spans[buffer as usize];
        if s.bytes == 0 {
            return Err(Error::Missing);
        }
        crate::flash::program::sub(range, s.offset, s.bytes)
    }
}
