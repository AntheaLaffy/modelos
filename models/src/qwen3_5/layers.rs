// SPDX-License-Identifier: MIT
//! Native hybrid projection/GDN/MLP recipes over original entry serializers.
//! Every mutable operand borrows caller-owned scratch/state through its fence.
use super::{
    binding::{Fp8, GatedDelta, Nvfp4},
    blockscaled,
    commands::{emit, Command},
    fp8_matrix, gate, gdn,
    image::Template,
    quantization,
    workspace::{Buffer as B, Layout},
    Model, Op,
};
use modelos_core::gpu::{Error, Result};
use modelos_core::memory::state::transfer::MappedRange;
pub struct Scratch<'a> {
    layout: Layout,
    range: MappedRange<'a>,
    zeros: Option<MappedRange<'a>>,
    tokens: Option<MappedRange<'a>>,
}
impl<'a> Scratch<'a> {
    pub fn bind(model: &Model<'_>, rows: u32, range: MappedRange<'a>) -> Result<Self> {
        let layout = Layout::for_rows(model.schema(), rows)?;
        layout.view(range, B::Zeros)?;
        Ok(Self {
            layout,
            range,
            zeros: None,
            tokens: None,
        })
    }
    pub fn bind_prompt(
        model: &Model<'_>,
        rows: u32,
        requests: u32,
        chunks: u32,
        range: MappedRange<'a>,
    ) -> Result<Self> {
        let layout = Layout::for_prompt(model.schema(), rows, requests, chunks)?;
        layout.view(range, B::Zeros)?;
        Ok(Self {
            layout,
            range,
            zeros: None,
            tokens: None,
        })
    }
    pub fn rows(&self) -> u32 {
        self.layout.rows()
    }
    pub fn get(&self, b: B) -> Result<MappedRange<'a>> {
        match b {
            B::Zeros if self.zeros.is_some() => Ok(self.zeros.unwrap()),
            B::Tokens if self.tokens.is_some() => Ok(self.tokens.unwrap()),
            _ => self.layout.view(self.range, b),
        }
    }
    pub(super) fn graph(&self, graph: &modelos_core::model::graph::Graph<'_>) -> Result<Self> {
        let layout = self.layout.from_graph(graph)?;
        layout.view(self.range, B::Zeros)?;
        Ok(Self {
            layout,
            range: self.range,
            zeros: self.zeros,
            tokens: self.tokens,
        })
    }
    /// Bind the same Program's published metadata zero source and the owner's
    /// coherent sampled-output cells, without allocating or granting readiness.
    pub fn with_auxiliary(
        mut self,
        zeros: MappedRange<'a>,
        tokens: MappedRange<'a>,
    ) -> Result<Self> {
        use modelos_core::gpu::program::overlap;
        if zeros.bytes() < 4096
            || tokens.bytes() < self.layout.sample_rows() as u64 * 8
            || zeros.address() % 16 != 0
            || tokens.address() % 8 != 0
            || overlap(zeros, tokens)
            || overlap(zeros, self.range)
            || overlap(tokens, self.range)
        {
            return Err(Error::Bounds);
        }
        self.zeros = Some(zeros);
        self.tokens = Some(tokens);
        Ok(self)
    }
    pub fn layout(&self) -> Layout {
        self.layout
    }
    pub(crate) fn range(&self) -> MappedRange<'a> {
        self.range
    }
    pub fn sample(&self) -> Result<Self> {
        Ok(Self {
            layout: self.layout.sample_layout()?,
            range: self.range,
            zeros: self.zeros,
            tokens: self.tokens,
        })
    }
    pub(super) fn validate(&self, model: &Model<'_>) -> Result<()> {
        let limit = if self.layout.is_prompt() {
            model.facts().rows
        } else {
            model.facts().batch
        };
        if self.layout.key() != model.facts().key || self.rows() > limit {
            return Err(Error::Invalid);
        }
        Ok(())
    }
}
pub fn fp8(
    model: &Model<'_>,
    s: &Scratch<'_>,
    w: &Fp8<'_>,
    input: MappedRange<'_>,
    output: MappedRange<'_>,
    sink: &mut impl FnMut(Command<'_>) -> Result<()>,
) -> Result<()> {
    s.validate(model)?;
    let rows = s.rows();
    let view = w.weight.view();
    let inner = u32::try_from(view.shape[0]).map_err(|_| Error::Bounds)?;
    let columns = u32::try_from(view.shape[1]).map_err(|_| Error::Bounds)?;
    let table = model.compiled()?;
    let (qp, q) = table.fp8_quant(inner, inner)?;
    let quant = q.build(rows, input, s.get(B::QuantFp8)?, w.input_scale.range())?;
    emit(qp, &quant, sink)?;
    if rows == 1 {
        let (program, g) = table.fp8_vector(columns, inner)?;
        emit(
            program,
            &g.build(
                s.get(B::QuantFp8)?,
                w.weight.range(),
                w.alpha.range(),
                output,
            )?,
            sink,
        )
    } else {
        let (program, t) = model.matrix(false, rows, columns, inner)?;
        match t {
            Template::Fp8(t) => {
                let call = t.bind(fp8_matrix::Operands {
                    input: s.get(B::QuantFp8)?,
                    weight: w.weight.range(),
                    output,
                    input_scale: w.input_scale.range(),
                    weight_scale: w.weight_scale.range(),
                    workspace: s.get(B::Fp8Workspace)?,
                    zeros: s.get(B::Zeros)?,
                })?;
                sink(Command::Copy {
                    source: call.reset.source,
                    destination: call.reset.destination,
                    bytes: call.reset.bytes,
                })?;
                emit(program, &call.invocation, sink)
            }
            Template::Nvjet(t) => emit(
                program,
                &t.build([
                    s.get(B::QuantFp8)?,
                    w.weight.range(),
                    output,
                    w.weight_scale.range(),
                    w.input_scale.range(),
                ])?,
                sink,
            ),
            Template::Fp4(_) | Template::Fp4QuantTma(_) => Err(Error::Invalid),
        }
    }
}
fn fp4_multiply(
    model: &Model<'_>,
    s: &Scratch<'_>,
    w: &Nvfp4<'_>,
    output: MappedRange<'_>,
    sink: &mut impl FnMut(Command<'_>) -> Result<()>,
) -> Result<()> {
    let v = w.weight.view();
    let columns = u32::try_from(v.shape[0]).map_err(|_| Error::Bounds)?;
    let inner = u32::try_from(v.shape[1].checked_mul(2).ok_or(Error::Bounds)?)
        .map_err(|_| Error::Bounds)?;
    let (program, Template::Fp4(t)) = model.matrix(true, s.rows(), columns, inner)? else {
        return Err(Error::Invalid);
    };
    emit(
        program,
        &t.bind(blockscaled::Operands {
            input: s.get(B::QuantFp4)?,
            weight: w.weight.range(),
            input_scale: s.get(B::ScaleFp4)?,
            weight_scale: w.weight_scale.range(),
            alpha: w.alpha.range(),
            output,
        })?,
        sink,
    )
}
/// Plain W4A4 projection (gate/up or lm_head). The scale inverse is original
/// post-load model data; the original quantizer performs all quantization.
pub fn fp4(
    model: &Model<'_>,
    s: &Scratch<'_>,
    w: &Nvfp4<'_>,
    input: MappedRange<'_>,
    output: MappedRange<'_>,
    sink: &mut impl FnMut(Command<'_>) -> Result<()>,
) -> Result<()> {
    s.validate(model)?;
    let columns = u32::try_from(w.weight.view().shape[1] * 2).map_err(|_| Error::Bounds)?;
    if let Some((program, t)) = model.fp4_tma(s.rows(), columns)? {
        emit(
            program,
            &t.build([
                input,
                w.input_scale_inv.range(),
                s.get(B::QuantFp4)?,
                s.get(B::ScaleFp4)?,
            ])?,
            sink,
        )?;
        return fp4_multiply(model, s, w, output, sink);
    }
    let spec = model.compiled()?.unique(Op::Fp4Quant)?;
    let (grid, block, _) = spec.launch_witness();
    let layout = match spec.constants()[0] {
        0 => quantization::ScaleLayout::Swizzled128x4,
        1 => quantization::ScaleLayout::Swizzled8x4,
        2 => quantization::ScaleLayout::Linear,
        _ => return Err(Error::Unsupported),
    };
    let q = quantization::Quantization {
        batches: 1,
        rows: s.rows(),
        columns,
        padded_columns: columns,
        layout,
        launch: quantization::Launch { grid, block },
    };
    emit(
        spec.program,
        &q.build(
            input,
            Some(w.input_scale_inv.range()),
            s.get(B::QuantFp4)?,
            s.get(B::ScaleFp4)?,
        )?,
        sink,
    )?;
    fp4_multiply(model, s, w, output, sink)
}
/// Fused original SiLU/multiply/FP4 quantization then down projection.
/// The owner stages the one dense expert's live row count in `mask`.
#[derive(Clone, Copy)]
pub enum Activation {
    FusedQuant,
    MaterializedBf16,
}
pub fn mlp(
    model: &Model<'_>,
    s: &Scratch<'_>,
    gate_up: &Nvfp4<'_>,
    down: &Nvfp4<'_>,
    activation: Activation,
    mask: MappedRange<'_>,
    sink: &mut impl FnMut(Command<'_>) -> Result<()>,
) -> Result<()> {
    fp4(
        model,
        s,
        gate_up,
        s.get(B::Hidden)?,
        s.get(B::GateUp)?,
        sink,
    )?;
    if let Activation::MaterializedBf16 = activation {
        emit(
            model.compiled()?.unique(Op::SiluMul)?.program,
            &super::tensor::silu(
                s.rows(),
                model.facts().intermediate,
                s.get(B::GateUp)?,
                s.get(B::Activation)?,
            )?,
            sink,
        )?;
        return fp4(
            model,
            s,
            down,
            s.get(B::Activation)?,
            s.get(B::Hidden)?,
            sink,
        );
    }
    let spec = model.compiled()?.unique(Op::Fp4SiluQuant)?;
    let (grid, block, _) = spec.launch_witness();
    if spec.constants()[..2] != [1, 1] {
        return Err(Error::Unsupported);
    }
    let q = quantization::SiluQuantization {
        rows: s.rows(),
        columns: model.facts().intermediate,
        experts: 1,
        silu: true,
        launch: quantization::Launch { grid, block },
    };
    emit(
        spec.program,
        &q.build(
            s.get(B::GateUp)?,
            Some(down.input_scale_inv.range()),
            s.get(B::QuantFp4)?,
            s.get(B::ScaleFp4)?,
            mask,
        )?,
        sink,
    )?;
    fp4_multiply(model, s, down, s.get(B::Hidden)?, sink)
}
pub fn gated_delta(
    model: &Model<'_>,
    s: &Scratch<'_>,
    w: &GatedDelta<'_>,
    state: [MappedRange<'_>; 2],
    indices: MappedRange<'_>,
    sink: &mut impl FnMut(Command<'_>) -> Result<()>,
) -> Result<()> {
    gated_delta_projections(model, s, w, false, sink)?;
    let table = model.compiled()?;
    let (programs, spec) = table.gdn(model.schema())?;
    spec.decode(
        s.rows(),
        &gdn::Buffers {
            projected_qkvz: s.get(B::Packed)?,
            projected_ba: s.get(B::GateBa)?,
            conv_state: state[0],
            initial_state: state[1],
            final_state: state[1],
            state_indices: indices,
            conv_weight: w.convolution.range(),
            a_log: w.a_log.range(),
            dt_bias: w.dt_bias.range(),
            norm_weight: w.norm.range(),
            qkv: s.get(B::Qkv)?,
            z: s.get(B::Z)?,
            b: s.get(B::B)?,
            a: s.get(B::A)?,
            value: s.get(B::Value)?,
            normalized: s.get(B::Normalized)?,
            rstd: s.get(B::Rstd)?,
        },
        |call| {
            let i = match call.op {
                Op::Convolution => 0,
                Op::Recurrence => 1,
                Op::GatedNorm => 2,
                _ => return Err(Error::Invalid),
            };
            emit(programs[i], &call, sink)
        },
    )?;
    fp8(
        model,
        s,
        &w.output,
        s.get(B::Normalized)?,
        s.get(B::Hidden)?,
        sink,
    )
}

fn gated_delta_projections(
    model: &Model<'_>,
    s: &Scratch<'_>,
    w: &GatedDelta<'_>,
    verification: bool,
    sink: &mut impl FnMut(Command<'_>) -> Result<()>,
) -> Result<()> {
    let table = model.compiled()?;
    fp8(
        model,
        s,
        &w.qkvz,
        s.get(B::Hidden)?,
        s.get(B::Packed)?,
        sink,
    )?;
    let projection = gate::Projection {
        columns: u32::try_from(w.ba.view().shape[0]).map_err(|_| Error::Bounds)?,
        inner: model.facts().hidden,
    };
    let b = gate::Buffers {
        input: s.get(B::Hidden)?,
        weight: w.ba.range(),
        output: s.get(B::GateBa)?,
    };
    if s.rows() == 1 {
        emit(
            table.unique(Op::GateVector)?.program,
            &projection.vector(b)?,
            sink,
        )?;
    } else {
        let spec = table.gate_matrix(s.rows(), projection.columns, projection.inner)?;
        if verification && spec.op == Op::GateMatrix {
            // A verifier changes the row shape of the same target computation.
            // Keep the BF16 gate projection's accumulation in FP32 until its
            // final store, as the one-row GEMV does. The captured split-K
            // entry otherwise rounds each partial to BF16 before reduction.
            let variant = match spec.constants()[5] {
                0 => crate::qwen3::native::gemm::WmmaVariant::Tile16K128TwoStage,
                1 => crate::qwen3::native::gemm::WmmaVariant::Tile32K128TwoStage,
                _ => return Err(Error::Unsupported),
            };
            return emit(
                spec.program,
                &projection.direct(s.rows(), variant, b)?,
                sink,
            );
        }
        projection.emit(
            s.rows(),
            spec,
            b,
            s.get(B::GateWorkspace)?,
            table.unique(Op::GateReduction)?.program,
            sink,
        )?;
    }
    Ok(())
}

/// The same projections/output as decode, with the original MTP recurrence
/// and a saved SG convolution history for every candidate input.
#[allow(clippy::too_many_arguments)]
pub(super) fn gated_delta_verification<'a>(
    model: &Model<'a>,
    s: &Scratch<'a>,
    w: &GatedDelta<'a>,
    state: [MappedRange<'a>; 2],
    indices: MappedRange<'a>,
    tables: super::forward::Verification<'a>,
    requests: &[gdn::MtpRequest],
    histories: MappedRange<'a>,
    recurrent_slots: u32,
    sink: &mut impl FnMut(Command<'_>) -> Result<()>,
) -> Result<()> {
    gated_delta_projections(model, s, w, true, sink)?;
    let (programs, convolution) = model.compiled()?.gdn(model.schema())?;
    let (program, recurrence) = model
        .schema()
        .mtp()?
        .ok_or(Error::Missing)?
        .gdn(model.schema())?;
    gdn::MtpVerification {
        convolution,
        recurrence,
        programs: [programs[0], program],
        requests,
        conv: gdn::ConvolutionBuffers {
            projected_qkvz: s.get(B::Packed)?,
            projected_ba: s.get(B::GateBa)?,
            state: state[0],
            weight: w.convolution.range(),
            indices,
            qkv: s.get(B::Qkv)?,
            z: s.get(B::Z)?,
            b: s.get(B::B)?,
            a: s.get(B::A)?,
        },
        histories,
        recurrent_slots,
        gdn: gdn::MtpBuffers {
            mixed_qkv: s.get(B::Qkv)?,
            a: s.get(B::A)?,
            b: s.get(B::B)?,
            a_log: w.a_log.range(),
            dt_bias: w.dt_bias.range(),
            state_indices: tables.state_indices,
            cu_seqlens: tables.cu_seqlens,
            accepted: tables.accepted,
            state: state[1],
            gate: s.get(B::Z)?,
            norm_weight: w.norm.range(),
            output: s.get(B::Normalized)?,
        },
    }
    .build(&mut *sink)?;
    fp8(
        model,
        s,
        &w.output,
        s.get(B::Normalized)?,
        s.get(B::Hidden)?,
        sink,
    )
}
