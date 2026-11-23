// SPDX-License-Identifier: MIT
//! Original BF16-weight, FP32-input projection ABI at Flash's compiled N2560.
//! Kernel bodies and their row specializations are unchanged original entries.
use super::{linear::WeightId, program::Arguments};
use modelos_core::{
    gpu::{page_tables::Mapping, Error, Result},
    memory::state::transfer::MappedRange,
};
pub struct Parameters(Arguments);
impl Parameters {
    pub fn bytes(&self) -> &[u8] {
        self.0.call(0, [1, 1, 1]).parameters
    }
}
/// The original N2560 index products use the 256-thread MMVF entry. The
/// single-row ABI differs; 2..6 are exact columns, 7/8 use the generic entry.
pub fn key(rows: u32) -> Result<&'static str> {
    Ok(match rows {
        1 => "20bf16_f32_mmvf_kernelILi256EEEvPKfPKtPfi",
        2 => "26bf16_f32_mmvf_multi_kernelILi256ELi2ELb1EEEvPKflPKtPflii",
        3 => "26bf16_f32_mmvf_multi_kernelILi256ELi3ELb1EEEvPKflPKtPflii",
        4 => "26bf16_f32_mmvf_multi_kernelILi256ELi4ELb1EEEvPKflPKtPflii",
        5 => "26bf16_f32_mmvf_multi_kernelILi256ELi5ELb1EEEvPKflPKtPflii",
        6 => "26bf16_f32_mmvf_multi_kernelILi256ELi6ELb1EEEvPKflPKtPflii",
        7 | 8 => "26bf16_f32_mmvf_multi_kernelILi256ELi8ELb0EEEvPKflPKtPflii",
        _ => return Err(Error::Invalid),
    })
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Projection {
    pub input: u64,
    pub input_stride: u64,
    pub weight: u64,
    pub output: u64,
    pub output_stride: u64,
    pub inputs: u32,
    pub rows: u32,
}
impl Projection {
    pub fn parameters(&self) -> Result<Parameters> {
        key(self.rows)?;
        let mut p = Arguments::new();
        if self.rows == 1 {
            p.wide(self.input);
            p.wide(self.weight);
            p.wide(self.output);
            p.word(self.inputs);
        } else {
            for v in [
                self.input,
                self.input_stride,
                self.weight,
                self.output,
                self.output_stride,
            ] {
                p.wide(v);
            }
            p.word(self.inputs);
            p.word(self.rows);
        }
        Ok(Parameters(p))
    }
}
pub(in crate::flash) struct Read<'a> {
    pub weight: WeightId,
    pub rows: u32,
    pub input: MappedRange<'a>,
    pub output: MappedRange<'a>,
}
impl super::Model<'_> {
    pub(in crate::flash) fn native_mmvf_calls(
        &self,
        p: &Read<'_>,
        private: &[MappedRange<'_>],
        operands: &[&Mapping],
        sink: &mut dyn FnMut(super::program::Call<'_>) -> Result<()>,
    ) -> Result<()> {
        let key = key(p.rows)?;
        let weights = self.prompt().weights();
        let w = match p.weight {
            WeightId::Layer { layer, role } => weights.tensor(layer, role),
            WeightId::Global { role } => weights.global(role),
        }
        .map_err(|_| Error::Invalid)?;
        if w.kind != 30 || w.ne0 != 2560 {
            return Err(Error::Unsupported);
        }
        let outputs = w.ne1.max(1);
        let weight =
            super::program::locate(operands, w.data, u64::from(w.ne0) * u64::from(outputs) * 2)?;
        fn view<'a>(r: MappedRange<'a>, bytes: u64) -> Result<MappedRange<'a>> {
            if bytes > r.bytes() {
                return Err(Error::Bounds);
            }
            MappedRange::new(
                r.mapping(),
                r.address() - r.mapping().virtual_address(),
                bytes,
            )
        }
        let input = view(p.input, u64::from(p.rows) * u64::from(w.ne0) * 4)?;
        let output = view(p.output, u64::from(p.rows) * u64::from(outputs) * 4)?;
        if input.address() & 7 != 0 || weight.address() & 1 != 0 || output.address() & 3 != 0 {
            return Err(Error::Invalid);
        }
        super::mmq::aliases(&[input, weight], &[output], private, operands)?;
        let role = self
            .prompt()
            .kernel_role(key)
            .map_err(|_| Error::Invalid)?
            .ok_or(Error::Missing)?;
        let args = Projection {
            input: input.address(),
            input_stride: u64::from(w.ne0),
            weight: weight.address(),
            output: output.address(),
            output_stride: u64::from(outputs),
            inputs: w.ne0,
            rows: p.rows,
        }
        .parameters()?;
        sink(args.0.call_with(role, [outputs, 1, 1], [256, 1, 1], 0))
    }
}
