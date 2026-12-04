// SPDX-License-Identifier: MIT
//! Original native MMVQ argument and storage layouts. Kernel selection reads
//! the Image's original-library result, never an architecture tuning table.
use modelos_core::gpu::program::{Launch, Recipe};
use super::{
    linear::WeightId,
    program::Command,
    Model, PromptNativeMmvq,
};
use modelos_core::{
    gpu::{page_tables::Mapping, Error, Result},
    memory::state::transfer::MappedRange,
};

pub const QUANTIZE_KEY: u32 = 106;
pub const INTERLEAVE_KEY: u32 = 107;

fn shape(inputs: u32, columns: u32) -> Result<u32> {
    inputs
        .checked_mul(columns)
        .filter(|&n| n <= i32::MAX as u32)
        .ok_or(Error::Bounds)
}
/// native_q8_1_bytes: no padding between activation columns.
pub fn q8_bytes(inputs: u32, columns: u32) -> Result<u64> {
    Ok(u64::from(shape(inputs, columns)? / 32) * 36)
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Quantize {
    pub input: u64,
    pub output: u64,
    pub elements: u32,
}
impl Quantize {
    pub fn parameters(&self) -> Launch<20> {
        Recipe::arguments::<20>([(8, self.input), (8, self.output), (4, (self.elements) as u64)])
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Interleave {
    pub input: u64,
    pub block_major: u64,
    pub position_major: u64,
    pub scales: u64,
    pub blocks: u32,
    pub elements: u32,
    pub columns_padded: u32,
}
impl Interleave {
    pub fn parameters(&self) -> Launch<44> {
        Recipe::arguments::<44>([
            (8, self.input), (8, self.block_major), (8, self.position_major), (8, self.scales),
            (4, (self.blocks) as u64), (4, (self.elements) as u64), (4, (self.columns_padded) as u64),
        ])
    }
}
impl Interleave {
    /// Original q8_1_il_parts: two int32 planes, then FP32 block scales.
    pub fn new(input: u64, output: u64, inputs: u32, columns: u32) -> Result<Self> {
        shape(inputs, columns)?;
        let cp = match columns {
            2 => 2,
            3 | 4 => 4,
            _ => 8,
        };
        let blocks = inputs / 32;
        let plane = u64::from(blocks) * u64::from(cp) * 8 * 4;
        Ok(Self {
            input,
            block_major: output,
            position_major: output.checked_add(plane).ok_or(Error::Bounds)?,
            scales: output.checked_add(plane * 2).ok_or(Error::Bounds)?,
            blocks,
            elements: blocks * 8 * columns,
            columns_padded: cp,
        })
    }
    pub fn bytes(&self) -> u64 {
        u64::from(self.blocks) * u64::from(self.columns_padded) * 68
    }
}

/// Common GGUF weight / plain Q8_1 activation / output pointer contract.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Dot {
    pub weights: u64,
    pub input: u64,
    pub output: u64,
    pub inputs: u32,
    pub outputs: u32,
}

impl PromptNativeMmvq {
    pub fn parameters(&self, dot: Dot, interleave: Option<&Interleave>) -> Result<Launch<48>> {
        if self.layout >= 2 {
            let (input, scales) = if self.columns == 1 {
                (dot.input, 0)
            } else {
                let i = interleave.ok_or(Error::Missing)?;
                (
                    if self.layout == 3 {
                        i.position_major
                    } else {
                        i.block_major
                    },
                    i.scales,
                )
            };
            Ok(Recipe::arguments([(8, dot.weights), (8, input), (8, scales), (8, dot.output),
                (4, u64::from(dot.inputs)), (4, u64::from(dot.outputs))]))
        } else {
            Ok(Recipe::arguments([(8, dot.weights), (8, dot.input), (8, dot.output),
                (4, u64::from(dot.inputs)), (4, u64::from(dot.outputs))].into_iter()
                .chain((self.layout == 1).then_some([(8, 0), (8, 0)]).into_iter().flatten())))
        }
    }
}

pub(in crate::flash) struct QuantizeInput<'a> {
    pub inputs: u32,
    pub rows: u32,
    pub input: MappedRange<'a>,
    pub output: MappedRange<'a>,
}
pub(in crate::flash) struct Projection<'a> {
    pub weight: WeightId,
    pub rows: u32,
    pub input: MappedRange<'a>,
    pub interleaved: Option<MappedRange<'a>>,
    pub output: MappedRange<'a>,
}
impl Model<'_> {
    pub(in crate::flash) fn native_quantize_calls(
        &self,
        p: &QuantizeInput<'_>,
        role: &crate::flash::program::Entry<'_>,
        sink: &mut dyn FnMut(Command<'_>) -> Result<()>,
    ) -> Result<()> {
        let elements = shape(p.inputs, p.rows)?;
        let input = p.input.head(u64::from(elements) * 4);
        let output = p.output.head(q8_bytes(p.inputs, p.rows)?);

        let args = Quantize {
            input: input.address(),
            output: output.address(),
            elements,
        }
        .parameters();
        sink(Command::Kernel { role: (role, None, &[], &[]), parameters: args.bytes(), grid: [elements.div_ceil(256), 1, 1], block: [256, 1, 1], shared: 0 })
    }
    pub(in crate::flash) fn native_mmvq_calls(
        &self,
        registry: crate::flash::program::Registry<'_>,
        p: &Projection<'_>,
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Command<'_>) -> Result<()>,
    ) -> Result<()> {
        let weights = self.prompt().weights();
        let w = match p.weight {
            WeightId::Layer { layer, role } => weights.tensor(layer, role),
            WeightId::Global { role } => weights.global(role),
        }
        .map_err(|_| Error::Invalid)?;
        let selection = self.prompt()
            .native_mmvq_for(w.kind, w.ne0, p.rows, w.ne1)?
            .ok_or(Error::Missing)?;
        let role = self.entry(registry, selection.kernel)?;
        let block = (0..weights.blocks())
            .map(|i| weights.block(i))
            .find_map(|b| b.ok().filter(|b| b.kind == w.kind))
            .ok_or(Error::Missing)?;
        let weight = modelos_core::image::retained_range(
            operands,
            w.native,
            u64::from(w.ne0 / block.elements) * u64::from(w.ne1) * u64::from(block.bytes),
        )?;
        let input = p.input.head(q8_bytes(w.ne0, p.rows)?);
        let output = p.output.head(u64::from(p.rows) * u64::from(w.ne1) * 4);

        let interleave = if selection.layout >= 2 && p.rows > 1 {
            let r = p.interleaved.ok_or(Error::Missing)?;
            let i = Interleave::new(input.address(), r.address(), w.ne0, p.rows)?;

            Some(i)
        } else {
            None
        };

        let parameters = selection.parameters(
            Dot {
                weights: weight.address(),
                input: input.address(),
                output: output.address(),
                inputs: w.ne0,
                outputs: w.ne1,
            },
            interleave.as_ref(),
        )?;
        sink(
            Command::Kernel { role: (role, None, &[], &[]), parameters: parameters.bytes(), grid: selection.grid, block: selection.block, shared: 0 },
        )
    }
}

#[cfg(test)]
#[path = "native_mtp_projection_tests.rs"]
mod mtp_tests;
#[cfg(test)]
#[path = "native_mmvq_tests.rs"]
mod tests;
