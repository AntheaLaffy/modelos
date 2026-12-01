// SPDX-License-Identifier: MIT
//! Original BF16-weight, FP32-input projection ABI at Flash's compiled N2560.
//! Kernel bodies and their row specializations are unchanged original entries.
use super::{linear::WeightId, program::Arguments};
use crate::flash::program::Parameters;
use modelos_core::{
    gpu::{page_tables::Mapping, Error, Result},
    memory::state::transfer::MappedRange,
};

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
        let outputs = w.ne1.max(1);
        let weight =
            super::program::locate(operands, w.data, u64::from(w.ne0) * u64::from(outputs) * 2)?;
        let input = p.input.head(u64::from(p.rows) * u64::from(w.ne0) * 4)?;
        let output = p.output.head(u64::from(p.rows) * u64::from(outputs) * 4)?;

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
#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    fn projection(rows: u32) -> Projection {
        Projection {
            input: 0x1000,
            input_stride: 2560,
            weight: 0x20000,
            output: 0x400000,
            output_stride: 128,
            inputs: 2560,
            rows,
        }
    }
    fn word(bytes: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
    }
    fn wide(bytes: &[u8], at: usize) -> u64 {
        u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
    }
    #[test]
    fn rows_pick_single_multi_or_generic_entry_and_reject_the_rest() {
        assert!(key(1).unwrap().contains("mmvf_kernel"));
        assert!(!key(1).unwrap().contains("multi"));
        for rows in 2..=6 {
            let name = key(rows).unwrap();
            assert!(name.contains(&std::format!("ILi256ELi{rows}ELb1E")));
        }
        assert_eq!(key(7).unwrap(), key(8).unwrap());
        assert!(key(7).unwrap().contains("ELi8ELb0E"));
        assert!(matches!(key(0), Err(Error::Invalid)));
        assert!(matches!(key(9), Err(Error::Invalid)));
    }
    #[test]
    fn single_row_arguments_are_three_pointers_and_the_input_count() {
        let p = projection(1).parameters().unwrap();
        let b = p.bytes();
        assert_eq!(b.len(), 28);
        assert_eq!(wide(b, 0), 0x1000);
        assert_eq!(wide(b, 8), 0x20000);
        assert_eq!(wide(b, 16), 0x400000);
        assert_eq!(word(b, 24), 2560);
    }
    #[test]
    fn multi_row_arguments_carry_strides_then_inputs_and_rows() {
        let p = projection(4).parameters().unwrap();
        let b = p.bytes();
        assert_eq!(b.len(), 48);
        assert_eq!(wide(b, 0), 0x1000);
        assert_eq!(wide(b, 8), 2560);
        assert_eq!(wide(b, 16), 0x20000);
        assert_eq!(wide(b, 24), 0x400000);
        assert_eq!(wide(b, 32), 128);
        assert_eq!((word(b, 40), word(b, 44)), (2560, 4));
    }
    #[test]
    fn unsupported_row_counts_produce_no_arguments() {
        assert!(matches!(projection(0).parameters(), Err(Error::Invalid)));
        assert!(matches!(projection(9).parameters(), Err(Error::Invalid)));
    }
}
