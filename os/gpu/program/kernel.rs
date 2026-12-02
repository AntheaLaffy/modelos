// SPDX-License-Identifier: MIT
//! Original Image argument recipes and launch geometry for uploaded entries.
use crate::gpu::Result;

/// An Image-provided address relocation within an original kernel argument frame.
#[derive(Clone, Copy)]
pub struct ParameterPatch {
    pub operand: usize,
    pub offset: usize,
    pub bytes: u64,
    pub addend: u64,
    pub alignment: u64,
}

/// Original parameters and launch geometry, with named operand relocations.
/// The Image retains the template; binding writes only the caller's frame.
#[derive(Clone, Copy)]
pub struct KernelRecipe<'a, const P: usize> {
    pub parameters: &'a [u8],
    pub patches: [ParameterPatch; P],
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared: u32,
}
impl<const P: usize> KernelRecipe<'_, P> {
    /// Encode the same Image recipe against the current owner's mapped operands.
    pub fn bind<const N: usize, O>(
        &self,
        op: O,
        operands: &[crate::memory::state::transfer::MappedRange<'_>],
    ) -> Result<Invocation<N, O>> {
        let mut call = Invocation {
            op,
            data: [0; N],
            used: self.parameters.len(),
            grid: self.grid,
            block: self.block,
            shared: self.shared,
        };
        call.data
            .get_mut(..self.parameters.len())
            .ok_or(crate::gpu::Error::Bounds)?
            .copy_from_slice(self.parameters);
        for patch in self.patches {
            let view = operands
                .get(patch.operand)
                .ok_or(crate::gpu::Error::Arguments)?;
            if view.bytes() < patch.bytes || view.address() % patch.alignment != 0 {
                return Err(crate::gpu::Error::Bounds);
            }
            call.data
                .get_mut(patch.offset..patch.offset + 8)
                .ok_or(crate::gpu::Error::Bounds)?
                .copy_from_slice(&(view.address() + patch.addend).to_le_bytes());
        }
        Ok(call)
    }
}

/// Original by-value arguments and launch geometry, tagged by their vocabulary.
pub struct Invocation<const N: usize, O> {
    pub op: O,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared: u32,
    pub data: [u8; N],
    pub used: usize,
}
impl<const N: usize, O> Invocation<N, O> {
    pub fn parameters(&self) -> &[u8] {
        &self.data[..self.used]
    }
    pub fn wide(&mut self, at: usize, value: u64) {
        self.data[at..at + 8].copy_from_slice(&value.to_le_bytes());
    }
    pub fn word(&mut self, at: usize, value: u32) {
        self.data[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    /// Record into the existing Sequence using the original uploaded entry.
    pub fn record(
        &self,
        entry: &crate::image::modules::Entry<'_>,
        sequence: &mut super::Sequence<'_>,
    ) -> Result<()> {
        entry.launch(
            sequence,
            self.parameters(),
            self.grid,
            self.block,
            self.shared,
            None,
        )
    }
}
