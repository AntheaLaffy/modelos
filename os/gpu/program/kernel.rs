// SPDX-License-Identifier: MIT
//! One original kernel binding shared by model-specific source registries.
//! The owner supplies upload-fenced code and private charged template storage;
//! this module neither uploads nor submits work or establishes a new fence.
use crate::gpu::{
    entry::{DriverWindows, Prepared},
    page_tables::Mapping,
    Cubin, Result,
};

/// An original full module, entry resources and its retained constant template.
/// Models retain their own source identity around this common device binding.
pub struct KernelBinding<'a> {
    code: &'a Mapping,
    resources: Prepared,
    template: &'a [u8],
}
impl<'a> KernelBinding<'a> {
    /// Bind an uploaded module at its offset using the entry's upload layout.
    ///
    /// # Safety
    /// The owner observed the upload and MMU fences for this complete module
    /// at this offset. The entry description must match the uploaded layout.
    /// The owner retains the code Mapping and constant windows through every
    /// accepted reader, and no device reader may race the template write.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn after_module_upload(
        module: &[u8],
        name: &str,
        code: &'a Mapping,
        offset: u64,
        template: &'a mut [u8],
        template_va: u64,
        windows: &DriverWindows,
        describe: fn(
            crate::gpu::Cubin<'_>,
            &str,
            u64,
            u64,
            &mut [u8],
            &DriverWindows,
        ) -> Result<Prepared>,
    ) -> Result<Self> {
        let cubin = Cubin::parse(module)?;
        let base = code.virtual_address() + offset;
        let resources = describe(cubin, name, base, template_va, template, windows)?;
        Ok(Self {
            code,
            resources,
            template: &template[..resources.constant0_bytes],
        })
    }
    /// Exact uploaded code owner, including its Object generation and MMU pin.
    pub fn code(&self) -> &'a Mapping {
        self.code
    }
    /// The original entry's admitted launch and parameter requirements.
    pub fn resources(&self) -> &Prepared {
        &self.resources
    }
    /// The retained initial constant bytes for this original entry.
    pub fn template(&self) -> &'a [u8] {
        self.template
    }
}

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
        entry: &KernelBinding<'_>,
        sequence: &mut super::Sequence<'_>,
    ) -> Result<()> {
        sequence
            .kernel(
                entry.resources(),
                entry.template(),
                self.parameters(),
                self.grid,
                self.block,
                self.shared,
                None,
            )
            .map(|_| ())
    }
}
