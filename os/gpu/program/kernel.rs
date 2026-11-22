// SPDX-License-Identifier: MIT
//! One original kernel binding shared by model-specific source registries.
//! The owner supplies upload-fenced code and private charged template storage;
//! this module neither uploads nor submits work or establishes a new fence.
use crate::gpu::{
    entry::{self, DriverWindows, Prepared},
    page_tables::Mapping,
    Cubin, Error, Result,
};

/// An original full module, entry resources and its retained constant template.
/// Models retain their own source identity around this common device binding.
pub struct KernelBinding<'a> {
    _module: &'a [u8],
    _name: &'a str,
    code: &'a Mapping,
    resources: Prepared,
    template: &'a [u8],
}
impl<'a> KernelBinding<'a> {
    /// Bind the exact original entry and construct its initial constant template.
    /// This performs the same loader/entry admission for every model adapter.
    ///
    /// # Safety
    /// The owner uploaded this exact complete module, with all its relocations,
    /// to `code` and observed the real upload and MMU fences. The owner retains
    /// code, the original bytes, constant windows and the charged template's
    /// actual CPU/VA aliases through every accepted reader, including recovery.
    /// Template storage is private and no device reader can race this write.
    pub unsafe fn after_module_upload(
        module: &'a [u8],
        name: &'a str,
        code: &'a Mapping,
        template: &'a mut [u8],
        template_va: u64,
        windows: &DriverWindows,
    ) -> Result<Self> {
        unsafe { Self::at_offset(module, name, code, 0, template, template_va, windows) }
    }
    /// The same admission for a module that sits at `offset` inside `code`.
    ///
    /// A native Image maps a staging object that holds exactly one module, so
    /// the code base is the mapping's own VA. A graph Image reads a whole
    /// class of banks into one object and maps it once, so a module is at some
    /// offset inside that mapping - and that offset is part of the address the
    /// descriptor must carry.
    ///
    /// # Safety
    /// As for `after_module_upload`; the module additionally begins at
    /// `offset` inside the mapped object.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn at_offset(
        module: &'a [u8],
        name: &'a str,
        code: &'a Mapping,
        offset: u64,
        template: &'a mut [u8],
        template_va: u64,
        windows: &DriverWindows,
    ) -> Result<Self> {
        Self::at_offset_described(
            module,
            name,
            code,
            offset,
            template,
            template_va,
            windows,
            entry::template,
        )
    }
    /// As for `at_offset`, over a module bound where it lies: the arena
    /// holds the module's own file bytes, so the descriptor carries file
    /// offsets rather than a loaded image's layout.
    ///
    /// # Safety
    /// As for `at_offset`.
    pub unsafe fn at_offset_in_place(
        module: &'a [u8],
        name: &'a str,
        code: &'a Mapping,
        offset: u64,
        template: &'a mut [u8],
        template_va: u64,
        windows: &DriverWindows,
    ) -> Result<Self> {
        Self::at_offset_described(
            module,
            name,
            code,
            offset,
            template,
            template_va,
            windows,
            entry::template_in_place,
        )
    }
    pub(crate) unsafe fn at_offset_described(
        module: &'a [u8],
        name: &'a str,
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
        ) -> Result<entry::Prepared>,
    ) -> Result<Self> {
        let cubin = Cubin::parse(module)?;
        let end = offset
            .checked_add(cubin.image_bytes()? as u64)
            .ok_or(Error::Bounds)?;
        if end > code.bytes() {
            return Err(Error::Bounds);
        }
        let base = code
            .virtual_address()
            .checked_add(offset)
            .ok_or(Error::Bounds)?;
        let resources = describe(cubin, name, base, template_va, template, windows)?;
        let template = &template[..resources.constant0_bytes];
        Ok(Self {
            _module: module,
            _name: name,
            code,
            resources,
            template,
        })
    }
    /// Exact uploaded code owner, including its Object generation and MMU pin.
    pub fn code(&self) -> &'a Mapping {
        self.code
    }
    /// The original entry's admitted launch and parameter requirements.
    pub fn resources(&self) -> Prepared {
        self.resources
    }
    /// The retained initial constant bytes for this original entry.
    pub fn template(&self) -> &'a [u8] {
        self.template
    }
}
