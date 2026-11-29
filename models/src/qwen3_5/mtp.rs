// SPDX-License-Identifier: MIT
//! Original MTP weight/program bindings in the same model-owned Image schema.
//! No allocation, state lease, queue, execution loop or Version publication.
use super::{
    binding::{exact, scalar, Tensor},
    commands::{emit, Command},
    gate,
    image::Schema,
    Model, Op,
};
use modelos_core::{
    gpu::{Error, Result},
    memory::state::transfer::MappedRange,
};
const HEADER: usize = 88;
const RECORD: usize = 44;
const NONE: u32 = u32::MAX;
fn word(p: &[u8], at: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(
        p.get(at..at.checked_add(4).ok_or(Error::Bounds)?)
            .ok_or(Error::Bounds)?
            .try_into()
            .map_err(|_| Error::Bounds)?,
    ))
}
fn wide(p: &[u8], at: usize) -> Result<u64> {
    Ok(u64::from_le_bytes(
        p.get(at..at.checked_add(8).ok_or(Error::Bounds)?)
            .ok_or(Error::Bounds)?
            .try_into()
            .map_err(|_| Error::Bounds)?,
    ))
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Weight {
    Fc = 0,
    Qkv = 1,
    Output = 2,
    GateUp = 3,
    Down = 4,
}
impl Weight {
    pub const ALL: [Self; 5] = [Self::Fc, Self::Qkv, Self::Output, Self::GateUp, Self::Down];
    pub fn name(self) -> &'static [u8] {
        match self {
            Self::Fc => b"mtp.fc.weight",
            Self::Qkv => b"mtp.layers.0.self_attn.qkv_proj.weight",
            Self::Output => b"mtp.layers.0.self_attn.o_proj.weight",
            Self::GateUp => b"mtp.layers.0.mlp.gate_up_proj.weight",
            Self::Down => b"mtp.layers.0.mlp.down_proj.weight",
        }
    }
}
#[derive(Clone, Copy)]
pub struct Descriptor<'a> {
    data: &'a [u8],
    count: u32,
}
#[derive(Clone, Copy, Debug)]
pub struct Projection {
    pub weight: Weight,
    pub phase: u32,
    pub source_rows: u32,
    pub columns: u32,
    pub inner: u32,
    pub mode: u32,
    pub variant: u32,
    pub splits: u32,
    pub program: u32,
    pub reduction: u32,
    pub reduction_rows: u32,
}
impl<'a> Descriptor<'a> {
    pub(super) fn parse(data: &'a [u8], schema: &Schema<'_>) -> Result<Self> {
        if data.get(..8) != Some(&b"MOSMTP01"[..])
            || word(data, 8)? != 1
            || word(data, 12)? as usize != HEADER
            || wide(data, 16)? != data.len() as u64
        {
            return Err(Error::Invalid);
        }
        let count = word(data, 24)?;
        let d = Self { data, count };
        if count != 15
            || d.field(1)? as usize != HEADER
            || HEADER.checked_add(count as usize * RECORD) != Some(data.len())
            || d.field(15)? != 0
            || !(1..=8).contains(&d.field(14)?)
            || d.field(10)? > 2
            || d.field(11)? > 1
            || d.field(8)? == 0
        {
            return Err(Error::Invalid);
        }
        let table = schema.compiled()?;
        let program = |id| {
            for i in 0..table.count() {
                let s = table.get(i)?;
                if s.program == id {
                    return Ok(s);
                }
            }
            Err(Error::Missing)
        };
        for (field, op) in [(2, Op::MtpInput), (5, Op::MtpRope), (9, Op::MtpGdn)] {
            if program(d.field(field)?)?.op != op {
                return Err(Error::Invalid);
            }
        }
        for field in [3, 6] {
            if d.field(field)? == 0 || d.field(field)? > 1024 {
                return Err(Error::Invalid);
            }
        }
        let f = schema.facts();
        let input = program(d.field(2)?)?;
        let rope = program(d.field(5)?)?;
        let gdn = program(d.field(9)?)?;
        if input.constants()[..2] != [f.hidden, f.vocab]
            || rope.constants()[..9]
                != [
                    f.query_heads,
                    f.kv_heads,
                    f.head_dim,
                    schema.rotary_geometry()?[0],
                    d.field(8)?,
                    0,
                    1e-6f32.to_bits(),
                    1f32.to_bits(),
                    0,
                ]
            || gdn.constants()[..5] != [3, 128, 128, 0, 0]
        {
            return Err(Error::Unsupported);
        }
        for (spec, threads, shared) in [
            (input, d.field(3)?, d.field(4)?),
            (rope, d.field(6)?, d.field(7)?),
        ] {
            let (_, block, witness) = spec.launch_witness();
            if block != [threads, 1, 1] || witness != shared {
                return Err(Error::Invalid);
            }
        }
        for i in 0..count {
            let p = d.get(i)?;
            if p.source_rows == 0
                || p.columns == 0
                || p.inner == 0
                || p.splits == 0
                || p.phase
                    != if p.source_rows == 1 {
                        0
                    } else if p.source_rows <= 16 {
                        1
                    } else {
                        2
                    }
            {
                return Err(Error::Invalid);
            }
            let spec = program(p.program)?;
            let op = spec.op;
            let variant = match op {
                Op::MtpMatrix | Op::MtpTensor => spec.constants()[0],
                Op::GateMatrix | Op::GateTensor => spec.constants()[5],
                _ => 0,
            };
            if p.variant != variant {
                return Err(Error::Invalid);
            }
            let valid = match p.mode {
                0 => {
                    p.phase == 0
                        && p.splits == 1
                        && p.variant == 0
                        && matches!(op, Op::MtpVector | Op::GateVector)
                }
                1 | 2 => {
                    p.phase == 1
                        && p.variant <= 1
                        && matches!(op, Op::MtpMatrix | Op::GateMatrix)
                        && (p.mode != 1 || p.splits == 1)
                }
                3 | 4 => {
                    p.phase == 2 && p.variant <= 1 && matches!(op, Op::MtpTensor | Op::GateTensor)
                }
                _ => false,
            };
            if !valid {
                return Err(Error::Unsupported);
            }
            if matches!(p.mode, 2 | 3) {
                if p.reduction_rows == 0
                    || !matches!(
                        program(p.reduction)?.op,
                        Op::MtpReduction | Op::GateReduction
                    )
                {
                    return Err(Error::Invalid);
                }
            } else if p.reduction != NONE || p.reduction_rows != 0 {
                return Err(Error::Invalid);
            }
            for j in 0..i {
                let old = d.get(j)?;
                if (old.weight, old.phase) == (p.weight, p.phase) {
                    return Err(Error::Invalid);
                }
            }
        }
        for w in Weight::ALL {
            for phase in 0..3 {
                if !(0..count).any(|i| d.get(i).is_ok_and(|p| p.weight == w && p.phase == phase)) {
                    return Err(Error::Missing);
                }
            }
        }
        Ok(d)
    }
    fn field(&self, i: usize) -> Result<u32> {
        word(self.data, 24 + i * 4)
    }
    pub fn count(&self) -> u32 {
        self.count
    }
    pub fn columns(&self) -> Result<u32> {
        self.field(14)
    }
    pub fn get(&self, i: u32) -> Result<Projection> {
        if i >= self.count {
            return Err(Error::Bounds);
        }
        let at = HEADER + i as usize * RECORD;
        let w = match word(self.data, at)? {
            0 => Weight::Fc,
            1 => Weight::Qkv,
            2 => Weight::Output,
            3 => Weight::GateUp,
            4 => Weight::Down,
            _ => return Err(Error::Invalid),
        };
        Ok(Projection {
            weight: w,
            phase: word(self.data, at + 4)?,
            source_rows: word(self.data, at + 8)?,
            columns: word(self.data, at + 12)?,
            inner: word(self.data, at + 16)?,
            mode: word(self.data, at + 20)?,
            variant: word(self.data, at + 24)?,
            splits: word(self.data, at + 28)?,
            program: word(self.data, at + 32)?,
            reduction: word(self.data, at + 36)?,
            reduction_rows: word(self.data, at + 40)?,
        })
    }
    pub fn projection(&self, weight: Weight, rows: u32) -> Result<Projection> {
        if rows == 0 {
            return Err(Error::Invalid);
        }
        let phase = if rows == 1 {
            0
        } else if rows <= 16 {
            1
        } else {
            2
        };
        for i in 0..self.count {
            let p = self.get(i)?;
            if p.weight == weight && p.phase == phase {
                return Ok(p);
            }
        }
        Err(Error::Missing)
    }
    pub fn input(&self, schema: &Schema<'_>) -> Result<(u32, super::tensor::MtpInput)> {
        let f = schema.facts();
        Ok((
            self.field(2)?,
            super::tensor::MtpInput {
                hidden: f.hidden,
                vocabulary: f.vocab,
                threads: self.field(3)?,
                shared: self.field(4)?,
            },
        ))
    }
    pub fn rotary(&self, schema: &Schema<'_>) -> Result<(u32, super::transform::QkRope, u32)> {
        let f = schema.facts();
        Ok((
            self.field(5)?,
            super::transform::QkRope {
                query_heads: f.query_heads,
                kv_heads: f.kv_heads,
                head_dim: f.head_dim,
                rotary_dim: schema.rotary_geometry()?[0],
                threads: self.field(6)?,
                shared: self.field(7)?,
            },
            self.field(8)?,
        ))
    }
    pub fn gdn(&self, schema: &Schema<'_>) -> Result<(u32, super::gdn::Mtp)> {
        let [kh, vh, kd, vd, _] = schema.linear_geometry()?;
        if kd != 128 || vd != 128 {
            return Err(Error::Unsupported);
        }
        Ok((
            self.field(9)?,
            super::gdn::Mtp {
                key_heads: kh,
                value_heads: vh,
                state_columns: self.columns()?,
                bias: super::gdn::MtpBias::from_word(self.field(10)?)?,
                norm_bfloat16: self.field(11)? != 0,
                scale_bits: self.field(12)?,
                epsilon_bits: self.field(13)?,
            },
        ))
    }
}
impl Projection {
    /// Conservative split-K extent for the original1/16-row draft entries.
    /// The original factory may use fewer than the requested split count.
    pub fn workspace_bytes(&self, rows: u32) -> Result<u64> {
        let phase = if rows == 1 {
            0
        } else if rows <= 16 {
            1
        } else {
            2
        };
        if rows == 0 || self.phase != phase {
            return Err(Error::Unsupported);
        }
        if !matches!(self.mode, 2 | 3) {
            return Ok(0);
        }
        (rows as u64)
            .checked_mul(self.columns as u64)
            .and_then(|n| n.checked_mul(self.splits as u64))
            .and_then(|n| n.checked_mul(2))
            .ok_or(Error::Bounds)
    }
    /// Exact serial tensor semaphore table from the existing launch geometry.
    pub(crate) fn semaphore_bytes(&self, rows: u32) -> Result<u64> {
        use crate::qwen3::native::tensor_gemm::Variant;
        if self.mode != 4 {
            return Ok(0);
        }
        let variant = if self.variant == 0 {
            Variant::Tile128x64K64ThreeStage
        } else {
            Variant::Tile256x64K32FourStage
        };
        let (tn, tm, ..) = variant.layout();
        Ok(u64::from(rows.div_ceil(tm)) * u64::from(self.columns.div_ceil(tn)) * 4)
    }
    /// Original source-derived direct, parallel split-K or serial split-K
    /// path. Workspace and semaphores are charged/retained by the same owner.
    pub fn emit(
        &self,
        rows: u32,
        b: gate::Buffers<'_>,
        workspace: MappedRange<'_>,
        semaphores: MappedRange<'_>,
        zeros: MappedRange<'_>,
        sink: &mut impl FnMut(Command<'_>) -> Result<()>,
    ) -> Result<()> {
        use crate::qwen3::native::{gemm::WmmaVariant, tensor_gemm::Variant};
        let p = gate::Projection {
            columns: self.columns,
            inner: self.inner,
        };
        let w = if self.variant == 0 {
            WmmaVariant::Tile16K128TwoStage
        } else {
            WmmaVariant::Tile32K128TwoStage
        };
        let t = if self.variant == 0 {
            Variant::Tile128x64K64ThreeStage
        } else {
            Variant::Tile256x64K32FourStage
        };
        match self.mode {
            0 if rows == 1 => emit(self.program, &p.vector(b)?, sink),
            1 if (2..=16).contains(&rows) => emit(self.program, &p.direct(rows, w, b)?, sink),
            2 if (2..=16).contains(&rows) => {
                let calls = p.matrix_variant(rows, self.splits, w, b, workspace)?;
                emit(self.program, &calls.multiply, sink)?;
                emit(self.reduction, &calls.reduction, sink)
            }
            3 if rows > 16 => {
                let calls =
                    p.tensor_variant(rows, self.splits, t, b, workspace, self.reduction_rows)?;
                emit(self.program, &calls.multiply, sink)?;
                emit(self.reduction, &calls.reduction, sink)
            }
            4 if rows > 16 => {
                let call = p.tensor_serial(rows, self.splits, t, b, semaphores)?;
                super::prompt::clear(semaphores.address(), semaphores.bytes(), zeros, sink)?;
                emit(self.program, &call, sink)
            }
            _ => Err(Error::Invalid),
        }
    }
}
fn shape(schema: &Schema<'_>, weight: Weight) -> Result<[u64; 2]> {
    let f = schema.facts();
    let h = f.hidden as u64;
    let i = f.intermediate as u64;
    let q = f.query_heads as u64 * f.head_dim as u64;
    let k = f.kv_heads as u64 * f.head_dim as u64;
    Ok(match weight {
        Weight::Fc => [h, 2 * h],
        Weight::Qkv => [2 * q + 2 * k, h],
        Weight::Output => [h, q],
        Weight::GateUp => [2 * i, h],
        Weight::Down => [h, i],
    })
}
pub(super) fn validate(schema: &Schema<'_>) -> Result<()> {
    let Some(d) = schema.mtp()? else {
        return Ok(());
    };
    for w in Weight::ALL {
        let dims = shape(schema, w)?;
        exact(schema.named(w.name())?, 0, &dims, &[dims[1], 1])?;
        for i in 0..d.count() {
            let p = d.get(i)?;
            if p.weight == w && [p.columns as u64, p.inner as u64] != dims {
                return Err(Error::Invalid);
            }
        }
    }
    let h = schema.facts().hidden as u64;
    let dim = schema.facts().head_dim as u64;
    let rotary = schema.rotary_geometry()?[0] as u64;
    for n in [
        b"mtp.pre_fc_norm_embedding.weight" as &[u8],
        b"mtp.pre_fc_norm_hidden.weight",
        b"mtp.layers.0.input_layernorm.weight",
        b"mtp.layers.0.post_attention_layernorm.weight",
        b"mtp.norm.weight",
    ] {
        exact(schema.named(n)?, 0, &[h], &[1])?;
    }
    for n in [
        b"mtp.layers.0.self_attn.q_norm.weight" as &[u8],
        b"mtp.layers.0.self_attn.k_norm.weight",
    ] {
        exact(schema.named(n)?, 0, &[dim], &[1])?;
    }
    exact(
        schema.named(b"mtp.layers.0.self_attn.rotary_emb.cos_sin_cache")?,
        0,
        &[d.field(8)? as u64, rotary],
        &[rotary, 1],
    )?;
    for n in [
        b"mtp.layers.0.self_attn.attn._k_scale" as &[u8],
        b"mtp.layers.0.self_attn.attn._v_scale",
    ] {
        scalar(schema.named(n)?)?;
    }
    Ok(())
}
pub struct Weights<'a> {
    pub descriptor: Descriptor<'a>,
    pub fc: Tensor<'a>,
    pub qkv: Tensor<'a>,
    pub output: Tensor<'a>,
    pub gate_up: Tensor<'a>,
    pub down: Tensor<'a>,
    pub embedding_norm: Tensor<'a>,
    pub hidden_norm: Tensor<'a>,
    pub input_norm: Tensor<'a>,
    pub output_norm: Tensor<'a>,
    pub norm: Tensor<'a>,
    pub query_norm: Tensor<'a>,
    pub key_norm: Tensor<'a>,
    pub rotary: Tensor<'a>,
    pub key_scale: Tensor<'a>,
    pub value_scale: Tensor<'a>,
}
impl Model<'_> {
    pub fn mtp(&self) -> Result<Option<Weights<'_>>> {
        let Some(descriptor) = self.schema().mtp()? else {
            return Ok(None);
        };
        let get = |n: &[u8]| self.tensor(n);
        Ok(Some(Weights {
            descriptor,
            fc: get(Weight::Fc.name())?,
            qkv: get(Weight::Qkv.name())?,
            output: get(Weight::Output.name())?,
            gate_up: get(Weight::GateUp.name())?,
            down: get(Weight::Down.name())?,
            embedding_norm: get(b"mtp.pre_fc_norm_embedding.weight")?,
            hidden_norm: get(b"mtp.pre_fc_norm_hidden.weight")?,
            input_norm: get(b"mtp.layers.0.input_layernorm.weight")?,
            output_norm: get(b"mtp.layers.0.post_attention_layernorm.weight")?,
            norm: get(b"mtp.norm.weight")?,
            query_norm: get(b"mtp.layers.0.self_attn.q_norm.weight")?,
            key_norm: get(b"mtp.layers.0.self_attn.k_norm.weight")?,
            rotary: get(b"mtp.layers.0.self_attn.rotary_emb.cos_sin_cache")?,
            key_scale: get(b"mtp.layers.0.self_attn.attn._k_scale")?,
            value_scale: get(b"mtp.layers.0.self_attn.attn._v_scale")?,
        }))
    }
}

/// One draft head over the same borrowed native operands. IDs are int32;
/// `hidden` is dense BF16 true-target hidden for the first draft, or the
/// preceding draft hidden for a following approximation. The caller stages
/// one-dimensional positions and MTP-specific KV plan/store indices, including
/// valid sink rows for padding, from its retained reservations. No token is
/// accepted and no canonical target GDN/KV/Version is changed by this recipe.
pub struct Draft<'m, 'a> {
    pub wave: super::forward::Wave<'m, 'a>,
    pub ids: MappedRange<'a>,
    pub hidden: MappedRange<'a>,
}
impl Draft<'_, '_> {
    fn projection(
        &self,
        w: &Weights<'_>,
        weight: Weight,
        input: MappedRange<'_>,
        output: MappedRange<'_>,
        sink: &mut impl FnMut(Command<'_>) -> Result<()>,
    ) -> Result<()> {
        use super::workspace::Buffer as B;
        let matrix = match weight {
            Weight::Fc => w.fc.range(),
            Weight::Qkv => w.qkv.range(),
            Weight::Output => w.output.range(),
            Weight::GateUp => w.gate_up.range(),
            Weight::Down => w.down.range(),
        };
        w.descriptor
            .projection(weight, self.wave.scratch.rows())?
            .emit(
                self.wave.scratch.rows(),
                gate::Buffers {
                    input,
                    weight: matrix,
                    output,
                },
                self.wave.scratch.get(B::MtpWorkspace)?,
                self.wave.scratch.get(B::Semaphores)?,
                self.wave.scratch.get(B::Zeros)?,
                sink,
            )
    }
    /// Original MTP block and shared lm_head. Result tokens are proposals;
    /// only later target verification can authorize an accepted prefix.
    pub fn build(&self, sink: &mut impl FnMut(Command<'_>) -> Result<()>) -> Result<()> {
        self.build_mode(true, sink)
    }
    /// Keep the same causal MTP KV/hidden work when the next input is known.
    pub(crate) fn build_hidden(
        &self,
        sink: &mut impl FnMut(Command<'_>) -> Result<()>,
    ) -> Result<()> {
        self.build_mode(false, sink)
    }
    fn build_mode(
        &self,
        sample: bool,
        sink: &mut impl FnMut(Command<'_>) -> Result<()>,
    ) -> Result<()> {
        use super::{norm, tensor, transform, workspace::Buffer as B};
        let wave = &self.wave;
        let m = wave.model;
        let f = m.facts();
        let s = &wave.scratch;
        let rows = s.rows();
        s.validate(m)?;
        if !wave.state_layout.has_mtp()
            || !wave.initialize_slots.is_empty()
            || wave.inputs.summary.rows == 0
            || wave.inputs.summary.rows > rows
            || wave.device.compute_units == 0
        {
            return Err(Error::Invalid);
        }
        let w = m.mtp()?.ok_or(Error::Missing)?;
        let table = m.compiled()?;
        let concat = s.get(B::MtpConcat)?;
        if modelos_core::gpu::program::overlap(self.hidden, concat)
            || modelos_core::gpu::program::overlap(self.ids, concat)
        {
            return Err(Error::Invalid);
        }
        let (program, input) = w.descriptor.input(m.schema())?;
        let mut call = input.build(
            rows,
            tensor::MtpInputBuffers {
                ids: self.ids,
                embedding: m.embedding()?.range(),
                embedding_norm: w.embedding_norm.range(),
                hidden: self.hidden,
                hidden_norm: w.hidden_norm.range(),
                concat,
            },
        )?;
        call.op = Op::MtpInput;
        emit(program, &call, sink)?;
        self.projection(&w, Weight::Fc, concat, s.get(B::Residual)?, sink)?;
        let (program, n) = table.norm(norm::Kind::Rms)?;
        emit(
            program,
            &n.build(
                rows,
                norm::Kind::Rms,
                [s.get(B::Residual)?, w.input_norm.range(), s.get(B::Hidden)?],
            )?,
            sink,
        )?;
        self.projection(&w, Weight::Qkv, s.get(B::Hidden)?, s.get(B::Packed)?, sink)?;
        let q = f.query_heads.checked_mul(f.head_dim).ok_or(Error::Bounds)?;
        let k = f.kv_heads.checked_mul(f.head_dim).ok_or(Error::Bounds)?;
        let stride = 2 * q + 2 * k;
        let packed = s.get(B::Packed)?;
        let view = |offset: u64, bytes: u64| crate::flash::program::sub(packed, offset, bytes);
        let tail = ((rows as u64 - 1) * stride as u64 + k as u64) * 2;
        let key = view(4 * q as u64, tail)?;
        let value = view((2 * q + k) as u64 * 2, tail)?;
        let (program, rope, cache_rows) = w.descriptor.rotary(m.schema())?;
        let mut call = rope.build_rope(
            rows,
            cache_rows,
            transform::RopeBuffers {
                query_gate: packed,
                key,
                query_output: s.get(B::Query)?,
                key_output: s.get(B::Key)?,
                gate: s.get(B::Gate)?,
                query_weight: w.query_norm.range(),
                key_weight: w.key_norm.range(),
                cos_sin: w.rotary.range(),
                positions: wave.inputs.positions,
            },
        )?;
        call.op = Op::MtpRope;
        emit(program, &call, sink)?;
        let (key_cache, value_cache) = wave.state_layout.mtp_kv(m.schema(), wave.state)?;
        wave.attend(
            if wave.inputs.requests.is_empty() {
                rows
            } else {
                wave.inputs.requests.len() as u32
            },
            value,
            stride,
            [w.key_scale.range(), w.value_scale.range()],
            [key_cache, value_cache],
            None,
            sink,
        )?;
        self.projection(
            &w,
            Weight::Output,
            s.get(B::Normalized)?,
            s.get(B::Hidden)?,
            sink,
        )?;
        let (program, n) = table.norm(norm::Kind::Residual)?;
        emit(
            program,
            &n.build(
                rows,
                norm::Kind::Residual,
                [
                    s.get(B::Hidden)?,
                    s.get(B::Residual)?,
                    w.output_norm.range(),
                ],
            )?,
            sink,
        )?;
        self.projection(
            &w,
            Weight::GateUp,
            s.get(B::Hidden)?,
            s.get(B::GateUp)?,
            sink,
        )?;
        emit(
            table.unique(Op::SiluMul)?.program,
            &tensor::silu(
                rows,
                f.intermediate,
                s.get(B::GateUp)?,
                s.get(B::Activation)?,
            )?,
            sink,
        )?;
        self.projection(
            &w,
            Weight::Down,
            s.get(B::Activation)?,
            s.get(B::Hidden)?,
            sink,
        )?;
        emit(
            program,
            &n.build(
                rows,
                norm::Kind::Residual,
                [s.get(B::Hidden)?, s.get(B::Residual)?, w.norm.range()],
            )?,
            sink,
        )?;
        if !sample {
            return Ok(());
        }
        if s.layout().is_prompt() {
            // Only the last known-input row proposes a token. Keep all of
            // its causal KV writes, then gather that row into the original
            // one-request head scratch rather than sample every prompt row.
            if wave.inputs.requests.len() != 1 || s.layout().requests() != 1 {
                return Err(Error::Invalid);
            }
            let row = u64::from(f.hidden) * 2;
            sink(Command::Copy {
                source: s.get(B::Hidden)?.address() + u64::from(wave.inputs.summary.rows - 1) * row,
                destination: s.get(B::HeadHidden)?.address(),
                bytes: u32::try_from(row).map_err(|_| Error::Bounds)?,
            })?;
            wave.sample_hidden(&s.sample()?, sink)
        } else {
            wave.sample_hidden(s, sink)
        }
    }
}
