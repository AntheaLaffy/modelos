// SPDX-License-Identifier: MIT
//! Uploaded original Image entries and source identity shared by model builders.
//! This registry borrows the original code/template owners; it allocates,
//! schedules and submits nothing. Readiness still requires the real upload fence.
use crate::{
    gpu::{
        self,
        entry::{DriverWindows, Prepared},
        page_tables::Mapping,
        program::Sequence,
        Result,
    },
    image::{modules::upload::ModuleInfo, Program},
};
/// The original module relocation/upload plan on the shared Step/GpuDevice path.
pub mod upload;
/// Actual Image symbol, original module template and retained uploaded code.
/// Several source roles may use the same admitted symbol; no entry-name-only
/// lookup can silently choose a different module with the same name.
pub struct Entry<'a> {
    source: Program<'a>,
    code: Option<&'a Mapping>,
    resources: Prepared,
    template: &'a [u8],
    vendor: Option<u32>,
}
impl<'a> Entry<'a> {
    /// # Safety
    /// `info` is parsed by Layout::for_image. The owner has loaded this exact
    /// full module with the one Cubin loader
    /// and fenced its upload to `code`. The original module, template Object,
    /// mapping and constant-window resources stay owned through all users.
    /// This CPU constructor neither initializes device bytes nor fences work.
    pub unsafe fn after_module_upload(
        info: &ModuleInfo<'a>,
        code: &'a Mapping,
        template: &'a mut [u8],
        template_va: u64,
        windows: &DriverWindows,
    ) -> Result<Self> {
        let source = info.source;
        if source.function_only {
            return Err(gpu::Error::Unsupported);
        }
        let resources = gpu::entry::template(
            info.kernel.unwrap(),
            info.requirements.as_ref().unwrap(),
            code.virtual_address(),
            template_va,
            template,
            windows,
        )?;
        Ok(Self {
            source,
            code: Some(code),
            resources,
            template: &template[..resources.constant0_bytes],
            vendor: None,
        })
    }
    /// # Safety
    /// The vendor loaded this original Image module/entry at `ordinal` and
    /// retains that driver module through every recording and stream fence.
    pub unsafe fn after_vendor_load(info: &ModuleInfo<'a>, ordinal: u32) -> Self {
        Self { source: info.source, code: None, resources: *info.requirements.as_ref().unwrap(),
            template: &[], vendor: Some(ordinal) }
    }
    /// Exact source record from the selected Image.
    pub fn source(&self) -> Program<'a> {
        self.source
    }
    /// Native uploaded code owner. Vendor modules retain their driver handle
    /// instead, so they have no native code Mapping.
    pub fn code(&self) -> Option<&'a Mapping> {
        self.code
    }
    /// Original CUBIN requirements; vendor entries retain relative resources,
    /// while native entries have their admitted code/template addresses bound.
    pub fn resources(&self) -> &Prepared {
        &self.resources
    }
    /// The same retained original constant template used by all model builders.
    pub fn template(&self) -> &'a [u8] {
        self.template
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
        if let Some(ordinal) = self.vendor {
            return sequence.stream_kernel(ordinal, parameters, grid, block, shared, cluster);
        }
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
        info: &ModuleInfo<'a>,
        code: &'a Mapping,
    ) -> Result<Self> {
        let source = info.source;
        if !source.function_only {
            return Err(gpu::Error::Unsupported);
        }
        let address = code
            .virtual_address()
            .checked_add(info.function_offset)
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
    /// The first entry whose source satisfies `matches`.
    pub fn find(self, matches: impl Fn(Program<'a>) -> bool) -> Result<&'a Entry<'a>> {
        self.entries.iter().find(|e| matches(e.source())).ok_or(gpu::Error::Missing)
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
    fn an_empty_registry_finds_nothing_and_has_no_constant_bank() {
        let registry = Registry {
            entries: &[],
            functions: &[],
        };
        assert!(matches!(registry.find(|_| true), Err(gpu::Error::Missing)));
        assert_eq!(registry.largest_constant_bank(), None);
    }
}
