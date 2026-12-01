// SPDX-License-Identifier: MIT
//! Uploaded original Image entries and source identity shared by model builders.
//! This registry borrows the original code/template owners; it allocates,
//! schedules and submits nothing. Readiness still requires the real upload fence.
use crate::{
    gpu::{
        self,
        entry::{DriverWindows, Prepared},
        page_tables::Mapping,
        program::{KernelBinding, Sequence},
        Result,
    },
    image::{Program, ProgramPayload},
};
use core::str;
/// The original module relocation/upload plan on the shared Step/GpuDevice path.
pub mod upload;
/// Actual Image symbol, original module template and retained uploaded code.
/// Several source roles may use the same admitted symbol; no entry-name-only
/// lookup can silently choose a different module with the same name.
pub struct Entry<'a> {
    source: Program<'a>,
    kernel: KernelBinding<'a>,
}
impl<'a> Entry<'a> {
    /// # Safety
    /// The owner has loaded this exact full module with the one Cubin loader
    /// and fenced its upload to `code`. The original module, template Object,
    /// mapping and constant-window resources stay owned through all users.
    /// This CPU constructor neither initializes device bytes nor fences work.
    pub unsafe fn after_module_upload(
        source: Program<'a>,
        payload: ProgramPayload<'a>,
        code: &'a Mapping,
        template: &'a mut [u8],
        template_va: u64,
        windows: &DriverWindows,
    ) -> Result<Self> {
        if source.function_only {
            return Err(gpu::Error::Unsupported);
        }
        let bytes = payload.module(source).map_err(|_| gpu::Error::Invalid)?;
        let name = str::from_utf8(source.entry).map_err(|_| gpu::Error::Invalid)?;
        let kernel = KernelBinding::after_module_upload(
            bytes,
            name,
            code,
            0,
            template,
            template_va,
            windows,
            crate::gpu::entry::template,
        )
        ?;
        Ok(Self { source, kernel })
    }
    /// Exact source record from the selected Image.
    pub fn source(&self) -> Program<'a> {
        self.source
    }
    /// The exact retained uploaded Mapping, not a reconstructed virtual range.
    pub fn code(&self) -> &'a Mapping {
        self.kernel.code()
    }
    /// Original entry requirements checked against the unchanged CUBIN.
    pub fn resources(&self) -> &Prepared {
        self.kernel.resources()
    }
    /// The same retained original constant template used by all model builders.
    pub fn template(&self) -> &'a [u8] {
        self.kernel.template()
    }
    /// Append this entry's launch to `sequence`.
    pub fn launch(
        &self,
        sequence: &mut Sequence<'_>,
        parameters: &[u8],
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
        cluster: Option<gpu::launch::Cluster>,
    ) -> Result<()> {
        sequence.kernel(self.resources(), self.template(), parameters, grid, block, shared, cluster)
    }
}
/// A callable device function is not a dispatchable kernel: it has no QMD
/// entry resources/constant0 requirement. Its full module and exact target are
/// retained alongside the kernels that the sole Cubin loader links to it.
pub struct Function<'a> {
    source: Program<'a>,
    code: &'a Mapping,
    address: u64,
}
impl<'a> Function<'a> {
    /// # Safety
    /// As for Entry::after_module_upload, the exact full module was loaded,
    /// relocated and uploaded with a completed fence to this retained mapping.
    pub unsafe fn after_module_upload(
        source: Program<'a>,
        payload: ProgramPayload<'a>,
        code: &'a Mapping,
    ) -> Result<Self> {
        if !source.function_only {
            return Err(gpu::Error::Unsupported);
        }
        let module = gpu::Cubin::parse(payload.module(source).map_err(|_| gpu::Error::Invalid)?)?;
        let name = str::from_utf8(source.entry).map_err(|_| gpu::Error::Invalid)?;
        let offset = module.function_offset(name)? as u64;
        let address = code
            .virtual_address()
            .checked_add(offset)
            .ok_or(gpu::Error::Bounds)?;
        Ok(Self {
            source,
            code,
            address,
        })
    }
    /// Exact source record from the selected Image.
    pub fn source(&self) -> Program<'a> {
        self.source
    }
    /// The exact retained uploaded Mapping, not a reconstructed virtual range.
    pub fn code(&self) -> &'a Mapping {
        self.code
    }
    /// Checked callable target within that same uploaded original module.
    pub fn address(&self) -> u64 {
        self.address
    }
}
/// Owner-provided charged storage, borrowed without a second registry or
/// allocator. Both kernel modules and their external device functions remain
/// alive through every use of the compiled Program.
#[derive(Clone, Copy)]
pub struct Registry<'a> {
    /// Dispatchable source entries; the owner retains their code and templates.
    pub entries: &'a [Entry<'a>],
    /// Original callable dependencies retained through the same Program.
    pub functions: &'a [Function<'a>],
}

impl<'a> Registry<'a> {
    /// The entry whose source satisfies `matches`. Roles may alias one original
    /// kernel: such entries are interchangeable only with the same retained
    /// code mapping and constant template; differing bindings are ambiguous.
    pub fn find(self, matches: impl Fn(Program<'a>) -> bool) -> Result<&'a Entry<'a>> {
        let mut found = self.entries.iter().filter(|e| matches(e.source()));
        let first = found.next().ok_or(gpu::Error::Missing)?;
        if found.any(|alias| !core::ptr::eq(alias.code(), first.code()) || alias.template() != first.template()) {
            return Err(gpu::Error::Arguments);
        }
        Ok(first)
    }

    /// The exact uploaded mappings for entries and their callable dependencies.
    pub fn code_mappings(self) -> impl Iterator<Item = &'a Mapping> + 'a {
        self.entries
            .iter()
            .map(Entry::code)
            .chain(self.functions.iter().map(Function::code))
    }

    /// Largest constant bank among the dispatchable entries.
    pub fn largest_constant_bank(&self) -> Option<usize> {
        self.entries
            .iter()
            .map(|entry| entry.resources().constant0_bytes)
            .max()
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn an_empty_registry_finds_nothing_and_has_no_mappings_or_constant_bank() {
        let registry = Registry {
            entries: &[],
            functions: &[],
        };
        assert!(matches!(registry.find(|_| true), Err(gpu::Error::Missing)));
        assert_eq!(registry.code_mappings().count(), 0);
        assert_eq!(registry.largest_constant_bank(), None);
    }
}
