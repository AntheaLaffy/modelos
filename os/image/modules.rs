// SPDX-License-Identifier: MIT
//! Uploaded original Image entries and source identity shared by model builders.
//! This registry borrows the original code/template owners; it allocates,
//! schedules and submits nothing. Readiness still requires the real upload fence.
use crate::{
    gpu::{
        self,
        entry::{DriverWindows, Prepared},
        page_tables::Mapping,
        program::KernelBinding,
        Result,
    },
    image::{Program, ProgramPayload},
    memory::state::transfer::MappedRange,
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
        unsafe { Self::at_offset(source, payload, code, 0, template, template_va, windows) }
    }
    /// The same admission for a module that begins at `offset` inside `code`.
    ///
    /// A graph Image maps one class of banks in one object, so a module is at
    /// an offset inside that mapping and the descriptor's code base must
    /// include it. A native Image maps one module per object and passes 0.
    ///
    /// # Safety
    /// As for `after_module_upload`; the module additionally begins at
    /// `offset` inside the mapped object.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn at_offset(
        source: Program<'a>,
        payload: ProgramPayload<'a>,
        code: &'a Mapping,
        offset: u64,
        template: &'a mut [u8],
        template_va: u64,
        windows: &DriverWindows,
    ) -> Result<Self> {
        Self::at_offset_described(
            source,
            payload,
            code,
            offset,
            template,
            template_va,
            windows,
            crate::gpu::entry::template,
        )
    }
    /// The same admission for a module bound where it lies: a graph Image's
    /// arena holds the module's own file bytes, so the descriptor's addresses
    /// are file offsets (`entry::template_in_place`).
    ///
    /// # Safety
    /// As for `at_offset`; the module's bytes are at `offset` inside `code`
    /// and are the module's own file bytes, not a loaded image.
    pub unsafe fn at_offset_in_place(
        source: Program<'a>,
        payload: ProgramPayload<'a>,
        code: &'a Mapping,
        offset: u64,
        template: &'a mut [u8],
        template_va: u64,
        windows: &DriverWindows,
    ) -> Result<Self> {
        Self::at_offset_described(
            source,
            payload,
            code,
            offset,
            template,
            template_va,
            windows,
            crate::gpu::entry::template_in_place,
        )
    }
    unsafe fn at_offset_described(
        source: Program<'a>,
        payload: ProgramPayload<'a>,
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
        ) -> Result<crate::gpu::entry::Prepared>,
    ) -> Result<Self> {
        if source.function_only {
            return Err(gpu::Error::Unsupported);
        }
        if source.origin.is_some_and(|s| s.is_empty()) {
            return Err(gpu::Error::Missing);
        }
        let bytes = payload.module(source).map_err(|_| gpu::Error::Invalid)?;
        let name = str::from_utf8(source.entry).map_err(|_| gpu::Error::Invalid)?;
        let kernel = KernelBinding::after_module_upload(
            bytes,
            name,
            code,
            offset,
            template,
            template_va,
            windows,
            describe,
        )
        .inspect_err(|e| {
            use core::sync::atomic::Ordering::Relaxed;
            crate::gpu::entry::ENTRY_SITE.store(7, Relaxed);
            crate::gpu::entry::ENTRY_LEFT.store(*e as u64, Relaxed);
            crate::gpu::entry::ENTRY_RIGHT.store(bytes.len() as u64, Relaxed);
        })?;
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
        unsafe { Self::at_offset(source, payload, code, 0) }
    }
    /// The same admission for a module that begins at `offset` inside `code`.
    ///
    /// # Safety
    /// As for `after_module_upload`; the module additionally begins at
    /// `offset` inside the mapped object.
    pub unsafe fn at_offset(
        source: Program<'a>,
        payload: ProgramPayload<'a>,
        code: &'a Mapping,
        _offset: u64,
    ) -> Result<Self> {
        if !source.function_only {
            return Err(gpu::Error::Unsupported);
        }
        if source.origin.is_some_and(|s| s.is_empty()) {
            return Err(gpu::Error::Missing);
        }
        let module = gpu::Cubin::parse(payload.module(source).map_err(|_| gpu::Error::Invalid)?)?;
        if module.image_bytes()? as u64 > code.bytes() {
            return Err(gpu::Error::Bounds);
        }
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
    /// The exact uploaded mappings for entries and their callable dependencies.
    pub fn code_mappings(self) -> impl Iterator<Item = &'a Mapping> + 'a {
        self.entries
            .iter()
            .map(Entry::code)
            .chain(self.functions.iter().map(Function::code))
    }

    /// Whether the range aliases any registered module's uploaded bytes.
    pub fn overlaps_code(self, range: MappedRange<'_>) -> bool {
        self.code_mappings()
            .any(|code| range.overlaps(MappedRange::new(code, 0, code.bytes()).unwrap()))
    }

    /// Largest constant bank among the dispatchable entries.
    pub fn largest_constant_bank(&self) -> Option<usize> {
        self.entries
            .iter()
            .map(|entry| entry.resources().constant0_bytes)
            .max()
    }
}
