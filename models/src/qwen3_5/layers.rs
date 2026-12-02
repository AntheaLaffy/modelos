// SPDX-License-Identifier: MIT
//! Native hybrid projection/GDN/MLP recipes over original entry serializers.
//! Every mutable operand borrows caller-owned scratch/state through its fence.
use modelos_core::gpu::program::Step;
use crate::qwen::binding::{Model, Hybrid};
use super::{
    binding::Nvfp4,
    blockscaled,
    commands::emit,
    image::Template,
    quantization,
    workspace::{Buffer as B, Layout},
    Op,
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
    pub fn bind(model: &Model<'_, Hybrid<'_>>, rows: u32, range: MappedRange<'a>) -> Result<Self> {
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
        model: &Model<'_, Hybrid<'_>>,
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
    /// The arena's base: the composer resolves buffers from it.
    pub fn arena(&self) -> u64 {
        self.range.address()
    }
    /// A buffer operand the composer resolved inside this arena.
    pub fn at(&self, r: &modelos_core::model::graph::Resolved) -> Result<MappedRange<'a>> {
        let offset = r.value.checked_sub(self.range.address()).ok_or(Error::Bounds)?;
        self.range.sub(offset, r.bytes)
    }
    pub fn get(&self, b: B) -> Result<MappedRange<'a>> {
        match b {
            B::Zeros if self.zeros.is_some() => Ok(self.zeros.unwrap()),
            B::Tokens if self.tokens.is_some() => Ok(self.tokens.unwrap()),
            _ => self.layout.view(self.range, b),
        }
    }

    /// Bind the same Program's published metadata zero source and the owner's
    /// coherent sampled-output cells, without allocating or granting readiness.
    pub(crate) fn with_auxiliary(
        mut self,
        zeros: MappedRange<'a>,
        tokens: MappedRange<'a>,
    ) -> Self {
        self.zeros = Some(zeros);
        self.tokens = Some(tokens);
        self
    }
    pub fn layout(&self) -> Layout {
        self.layout
    }
    pub fn sample(&self) -> Result<Self> {
        Ok(Self {
            layout: self.layout.sample_layout(),
            range: self.range,
            zeros: self.zeros,
            tokens: self.tokens,
        })
    }

}
fn fp4_multiply(
    model: &Model<'_, Hybrid<'_>>,
    s: &Scratch<'_>,
    w: &Nvfp4<'_>,
    output: MappedRange<'_>,
    sink: &mut impl FnMut(Step<'_, (u32, Op)>) -> Result<()>,
) -> Result<()> {
    let v = w.weight.view();
    let columns = v.shape[0] as u32;
    let inner = (v.shape[1] * 2) as u32;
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
    model: &Model<'_, Hybrid<'_>>,
    s: &Scratch<'_>,
    w: &Nvfp4<'_>,
    input: MappedRange<'_>,
    output: MappedRange<'_>,
    sink: &mut impl FnMut(Step<'_, (u32, Op)>) -> Result<()>,
) -> Result<()> {
    let columns = (w.weight.view().shape[1] * 2) as u32;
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
            &model.schema().recipe()?,
            input,
            Some(w.input_scale_inv.range()),
            s.get(B::QuantFp4)?,
            s.get(B::ScaleFp4)?,
        )?,
        sink,
    )?;
    fp4_multiply(model, s, w, output, sink)
}
