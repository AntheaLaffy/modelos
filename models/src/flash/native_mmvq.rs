// SPDX-License-Identifier: MIT
//! Original native MMVQ argument and storage layouts. Kernel selection reads
//! the Image's original-library result, never an architecture tuning table.
use super::{
    linear::WeightId,
    mmq,
    program::{self, ArgumentBytes, Call},
    Model, PromptNativeMmvq,
};
use core::fmt::Write;
use heapless::String;
use modelos_core::{
    gpu::{page_tables::Mapping, Error, Result},
    memory::state::transfer::MappedRange,
};

pub const QUANTIZE_KEY: &str = "27native_quantize_q8_1_kernelEPKfPNS1_8Q81BlockEi";
pub const INTERLEAVE_KEY: &str = "29native_q8_1_interleave_kernelEPKNS1_8Q81BlockEPiS5_Pfiii";

pub struct Parameters<const N: usize>(ArgumentBytes<N>);
impl<const N: usize> Parameters<N> {
    pub fn bytes(&self) -> &[u8] {
        self.0.call(0, [1, 1, 1]).parameters
    }
}

fn shape(inputs: u32, columns: u32) -> Result<u32> {
    if inputs == 0 || inputs % 32 != 0 || !(1..=8).contains(&columns) {
        return Err(Error::Invalid);
    }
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
    pub fn parameters(&self) -> Parameters<20> {
        let mut p = ArgumentBytes::new();
        p.wide(self.input);
        p.wide(self.output);
        p.word(self.elements);
        Parameters(p)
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
    /// Original q8_1_il_parts: two int32 planes, then FP32 block scales.
    pub fn new(input: u64, output: u64, inputs: u32, columns: u32) -> Result<Self> {
        shape(inputs, columns)?;
        if columns == 1 {
            return Err(Error::Invalid);
        }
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
    pub fn parameters(&self) -> Parameters<44> {
        let mut p = ArgumentBytes::new();
        for v in [
            self.input,
            self.block_major,
            self.position_major,
            self.scales,
        ] {
            p.wide(v);
        }
        for v in [self.blocks, self.elements, self.columns_padded] {
            p.word(v);
        }
        Parameters(p)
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    Plain,
    Multiple,
    Interleaved,
}
pub struct Selection {
    pub symbol: String<128>,
    pub layout: Layout,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    binding: PromptNativeMmvq,
    inputs: u32,
}
impl Selection {
    /// Only source wrapper launch geometry lives here. The per-card row
    /// selector is the original library value already carried by the Image.
    pub fn new(binding: PromptNativeMmvq, inputs: u32) -> Result<Self> {
        shape(inputs, binding.columns)?;
        if binding.outputs == 0 || binding.outputs > i32::MAX as u32 {
            return Err(Error::Invalid);
        }
        if matches!(binding.kind, 8 | 20) {
            // Q8_0's single-column small_mmvq wrapper is generic in depth
            // and has no per-card row selector. The multi-column adapter
            // still covers the shared FF640 down projection: 20 blocks are
            // below either SmallTraits BPI, so its entry always uses two rows.
            if inputs != 640 && !(binding.kind == 8 && binding.columns == 1) {
                return Err(Error::Unsupported);
            }
            let (block_name, qi) = if binding.kind == 8 {
                ("Q80Block", 8)
            } else {
                ("IQ4NLBlock", 4)
            };
            let mut symbol = String::new();
            let (layout, blocks) = if binding.columns == 1 {
                let small = inputs / 32 < 2 * 4 * 32 / qi;
                write!(
                    symbol,
                    "24native_small_mmvq_kernelINS1_{}{block_name}ELi{qi}ELb{}EEE",
                    block_name.len(),
                    u8::from(small)
                )
                .map_err(|_| Error::Bounds)?;
                (
                    Layout::Plain,
                    binding.outputs.div_ceil(if small { 4 } else { 1 }),
                )
            } else {
                write!(symbol,"24native_mmvq_multi_kernelINS1_11SmallTraitsINS1_{}{block_name}ELi{qi}EEELi{}ELi4ELi2ELb0ELb0EEE",block_name.len(),binding.columns)
                    .map_err(|_|Error::Bounds)?;
                (Layout::Multiple, binding.outputs.div_ceil(2))
            };
            return Ok(Self {
                symbol,
                layout,
                grid: [blocks, 1, 1],
                block: [32, 4, 1],
                binding,
                inputs,
            });
        }
        if inputs % 256 != 0 {
            return Err(Error::Invalid);
        }
        let (kind, il, small_blocks) = match binding.kind {
            12 => ("q4_k", "Q4K", 8),
            13 => ("q5_k", "Q5K", 8),
            14 => ("q6_k", "Q6K", 4),
            23 => ("iq4_xs", "IQ4XS", 16),
            _ => return Err(Error::Unsupported),
        };
        let mut symbol = String::new();
        let columns = binding.columns;
        let (layout, blocks, block) = match binding.warp_rows {
            0 if columns == 1 => {
                // The unchanged format-specific single-column wrappers.
                let small = inputs / 256 < small_blocks;
                write!(
                    symbol,
                    "{}native_{kind}_mmvq_kernelILb{}EEE",
                    kind.len() + 19,
                    u8::from(small)
                )
                .map_err(|_| Error::Bounds)?;
                (
                    Layout::Plain,
                    binding.outputs.div_ceil(if small { 4 } else { 1 }),
                    [32, 4, 1],
                )
            }
            0 => {
                write!(
                    symbol,
                    "24native_mmvq_multi_kernelINS1_{}{il}TraitsELi{columns}ELi4ELi2ELb0ELb0EEE",
                    il.len() + 6,
                )
                .map_err(|_| Error::Bounds)?;
                (Layout::Multiple, binding.outputs.div_ceil(2), [32, 4, 1])
            }
            1 | 2 | 4 => {
                // Original launch_il_rows only instantiates R<=2 for 5..8.
                let rows = if columns > 4 {
                    binding.warp_rows.min(2)
                } else {
                    binding.warp_rows
                };
                write!(
                    symbol,
                    "21native_mmvq_il_kernelINS1_{}Il{il}ELi{columns}ELi{rows}EEE",
                    il.len() + 2,
                )
                .map_err(|_| Error::Bounds)?;
                (
                    Layout::Interleaved,
                    binding.outputs.div_ceil(rows).div_ceil(4),
                    [128, 1, 1],
                )
            }
            _ => return Err(Error::Invalid),
        };
        Ok(Self {
            symbol,
            layout,
            grid: [blocks, 1, 1],
            block,
            binding,
            inputs,
        })
    }
    pub fn parameters(&self, dot: Dot, interleave: Option<&Interleave>) -> Result<Parameters<48>> {
        if (dot.inputs, dot.outputs) != (self.inputs, self.binding.outputs) {
            return Err(Error::Invalid);
        }
        let mut p = ArgumentBytes::new();
        p.wide(dot.weights);
        if self.layout == Layout::Interleaved {
            let (input, scales) = if self.binding.columns == 1 {
                (dot.input, 0)
            } else {
                let i = interleave.ok_or(Error::Missing)?;
                if (i.input, i.blocks, i.elements)
                    != (
                        dot.input,
                        self.inputs / 32,
                        self.inputs / 32 * 8 * self.binding.columns,
                    )
                {
                    return Err(Error::Invalid);
                }
                (
                    if self.binding.kind == 23 {
                        i.position_major
                    } else {
                        i.block_major
                    },
                    i.scales,
                )
            };
            p.wide(input);
            p.wide(scales);
            p.wide(dot.output);
        } else {
            p.wide(dot.input);
            p.wide(dot.output);
        }
        p.word(dot.inputs);
        p.word(dot.outputs);
        if self.layout == Layout::Multiple {
            // The original generic kernel's PAIR=false ABI still has these.
            p.wide(0);
            p.wide(0);
        }
        Ok(Parameters(p))
    }
}

fn view(r: MappedRange<'_>, n: u64) -> Result<MappedRange<'_>> {
    if n > r.bytes() {
        return Err(Error::Bounds);
    }
    MappedRange::new(r.mapping(), r.address() - r.mapping().virtual_address(), n)
}
pub(in crate::flash) struct QuantizeInput<'a> {
    pub inputs: u32,
    pub rows: u32,
    pub input: MappedRange<'a>,
    pub output: MappedRange<'a>,
}
pub(in crate::flash) struct InterleaveInput<'a> {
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
        role: u32,
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let elements = shape(p.inputs, p.rows)?;
        let input = view(p.input, u64::from(elements) * 4)?;
        let output = view(p.output, q8_bytes(p.inputs, p.rows)?)?;
        mmq::aliases(&[input], &[output], private, operands)?;
        let args = Quantize {
            input: input.address(),
            output: output.address(),
            elements,
        }
        .parameters();
        sink(args.0.call(role, [elements.div_ceil(256), 1, 1]))
    }
    pub(in crate::flash) fn native_interleave_calls(
        &self,
        p: &InterleaveInput<'_>,
        role: u32,
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let i = Interleave::new(p.input.address(), p.output.address(), p.inputs, p.rows)?;
        let input = view(p.input, q8_bytes(p.inputs, p.rows)?)?;
        let output = view(p.output, i.bytes())?;
        mmq::aliases(&[input], &[output], private, operands)?;
        sink(
            i.parameters()
                .0
                .call(role, [i.elements.div_ceil(256), 1, 1]),
        )
    }
    pub(in crate::flash) fn native_mmvq_calls(
        &self,
        p: &Projection<'_>,
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let weights = self.prompt().weights();
        let w = match p.weight {
            WeightId::Layer { layer, role } => weights.tensor(layer, role),
            WeightId::Global { role } => weights.global(role),
        }
        .map_err(|_| Error::Invalid)?;
        // The original solo Q8_0 wrapper never enters the IL row selector.
        // Its ordinary small-block ABI needs no per-card table result.
        let rows = if w.kind == 8 && p.rows == 1 {
            0
        } else {
            self.prompt()
                .native_mmvq_for(w.kind, p.rows, w.ne1)
                .map_err(|_| Error::Invalid)?
                .ok_or(Error::Missing)?
        };
        let selection = Selection::new(
            PromptNativeMmvq {
                kind: w.kind,
                columns: p.rows,
                outputs: w.ne1,
                warp_rows: rows,
            },
            w.ne0,
        )?;
        let role = self
            .prompt()
            .kernel_role(&selection.symbol)
            .map_err(|_| Error::Invalid)?
            .ok_or(Error::Missing)?;
        let block = (0..weights.blocks())
            .map(|i| weights.block(i))
            .find_map(|b| b.ok().filter(|b| b.kind == w.kind))
            .ok_or(Error::Missing)?;
        if block.elements == 0 || w.ne0 % block.elements != 0 || w.native == 0 {
            return Err(Error::Invalid);
        }
        let weight = program::locate(
            operands,
            w.native,
            u64::from(w.ne0 / block.elements) * u64::from(w.ne1) * u64::from(block.bytes),
        )?;
        let input = view(p.input, q8_bytes(w.ne0, p.rows)?)?;
        let output = view(p.output, u64::from(p.rows) * u64::from(w.ne1) * 4)?;
        let mut reads = [weight, input, input];
        let interleave = if selection.layout == Layout::Interleaved && p.rows > 1 {
            let r = p.interleaved.ok_or(Error::Missing)?;
            let i = Interleave::new(input.address(), r.address(), w.ne0, p.rows)?;
            reads[2] = view(r, i.bytes())?;
            Some(i)
        } else {
            None
        };
        mmq::aliases(&reads, &[output], private, operands)?;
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
            parameters
                .0
                .call_with(role, selection.grid, selection.block, 0),
        )
    }
}

#[cfg(test)]
#[path = "native_mtp_projection_tests.rs"]
mod mtp_tests;
#[cfg(test)]
#[path = "native_mmvq_tests.rs"]
mod tests;
