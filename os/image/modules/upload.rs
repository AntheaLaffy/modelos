// SPDX-License-Identifier: MIT
//! Original Image modules relocated once and written through the GPU owner's
//! BAR1 window before their first use.
use super::{Entry, Function};
use crate::{
    gpu::{self, entry::DriverWindows, page_tables::Mapping, Cubin, Result},
    image::{Program, ProgramPayload, Programs},
};
use core::str;
/// Exact charged storage requirements, from ALL original Image modules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    /// Largest relocated module; one temporary CPU scratch buffer is reused.
    pub scratch_bytes: usize,
    /// Number of original full modules, including callable dependencies.
    pub modules: usize,
    /// Number of dispatchable original kernel entries.
    pub entries: usize,
    /// Kernel templates in entry order, each starting at its original 256-byte
    /// alignment. Immutable once these exact source modules are admitted.
    pub template_bytes: usize,
    /// Number of callable-only original device functions.
    pub functions: usize,
    /// Actual maximum local bytes per thread, aligned for the original ABI.
    pub local_bytes: u32,
    pub largest_constant: usize,
}
/// One original module's exact loaded extent and entry requirements.
#[derive(Clone, Copy, Debug)]
pub struct ModuleInfo<'a> {
    /// The SAME Image source, not an entry-name substitute.
    pub source: Program<'a>,
    /// Complete relocated image, including the original prefetch guard.
    pub image_bytes: usize,
    /// Kernel CB0 requirement; zero for a callable-only device function.
    pub template_bytes: usize,
    /// Actual original callable target; zero for a dispatchable kernel.
    pub function_address: u64,
    local_bytes: u32,
}
/// The first program whose module is the same bytes as program `index`. A
/// module that holds several entries (a graph Image's modules hold dozens)
/// is staged, uploaded and mapped once; every entry of it binds against that
/// one copy.
pub fn owner(programs: &Programs<'_>, index: usize) -> Result<usize> {
    let p = programs
        .program(index as u32)
        .map_err(|_| gpu::Error::Invalid)?;
    for j in 0..index {
        let q = programs
            .program(j as u32)
            .map_err(|_| gpu::Error::Invalid)?;
        if q.offset == p.offset && q.bytes == p.bytes {
            return Ok(j);
        }
    }
    Ok(index)
}
fn describe<'a>(
    source: Program<'a>,
    payload: ProgramPayload<'_>,
    base: u64,
) -> Result<ModuleInfo<'a>> {
    let module = Cubin::parse(payload.module(source).map_err(|_| gpu::Error::Invalid)?)?;
    let name = str::from_utf8(source.entry).map_err(|_| gpu::Error::Invalid)?;
    let image_bytes = module.image_bytes()?;
    let (template_bytes, function_address, local_bytes) = if source.function_only {
        (
            0,
            base.checked_add(module.function_offset(name)? as u64)
                .ok_or(gpu::Error::Bounds)?,
            0,
        )
    } else {
        let entry = gpu::entry::requirements(module, name)?;
        (entry.constant0_bytes, 0, entry.local_bytes)
    };
    Ok(ModuleInfo {
        source,
        image_bytes,
        template_bytes,
        function_address,
        local_bytes,
    })
}
impl Layout {
    /// Size only: reserve no Objects, invent no VA and publish no Ready state.
    pub fn for_image(directory: &Programs<'_>, payload: ProgramPayload<'_>) -> Result<Self> {
        let mut layout = Self {
            scratch_bytes: 0,
            modules: 0,
            entries: 0,
            template_bytes: 0,
            functions: 0,
            local_bytes: 0,
            largest_constant: 0,
        };
        for (index, source) in directory.iter().enumerate() {
            let source = source.map_err(|_| gpu::Error::Invalid)?;
            let info = describe(source, payload, 0)?;
            let shared = owner(directory, index)? != index;
            layout.modules = layout.modules.checked_add(1).ok_or(gpu::Error::Bounds)?;
            if source.function_only {
                layout.functions += 1;
            } else {
                layout.entries += 1;
                layout.template_bytes = layout
                    .template_bytes
                    .checked_next_multiple_of(256)
                    .ok_or(gpu::Error::Bounds)?
                    .checked_add(info.template_bytes)
                    .ok_or(gpu::Error::Bounds)?;
                layout.largest_constant = layout.largest_constant.max(info.template_bytes);
                let local = info.local_bytes.checked_add(15).ok_or(gpu::Error::Bounds)? & !15;
                layout.local_bytes = layout.local_bytes.max(local);
            }
            if shared {
                continue;
            }
            layout.scratch_bytes = layout.scratch_bytes.max(info.image_bytes);
        }
        if layout.modules == 0 || layout.scratch_bytes > isize::MAX as usize {
            return Err(gpu::Error::Bounds);
        }
        Ok(layout)
    }
}
/// Original modules after their owner drained every BAR1 write. Only this
/// admitted source/code set can produce kernel/function bindings.
pub struct Uploaded<'a, 'image> {
    directory: Programs<'image>,
    payload: ProgramPayload<'image>,
    code: &'a [&'a Mapping],
    layout: Layout,
}
impl<'a, 'image> Uploaded<'a, 'image> {
    /// Relocate each distinct module in one reusable CPU scratch and drain its
    /// BAR1 stores before publishing Uploaded. No GPU source mapping or CE Op.
    /// # Safety
    /// `write` writes the exact retained fresh code Object through its owner's
    /// fenced BAR1 mapping, drains posted writes, and excludes GPU users until
    /// this call returns. Keep all code mappings through every executable user.
    pub unsafe fn load(
        directory: Programs<'image>,
        payload: ProgramPayload<'image>,
        code: &'a [&'a Mapping],
        layout: Layout,
        scratch: &mut [u8],
        mut write: impl FnMut(&Mapping, &[u8]) -> Result<()>,
    ) -> Result<Self> {
        let modules = Self {
            directory,
            payload,
            code,
            layout,
        };
        for i in 0..layout.modules {
            if owner(&modules.directory, i)? != i {
                continue;
            }
            let info = modules.module(i)?;
            let cubin = Cubin::parse(
                modules
                    .payload
                    .module(info.source)
                    .map_err(|_| gpu::Error::Invalid)?,
            )?;
            let bytes = &mut scratch[..info.image_bytes];
            cubin.load_with(bytes, code[i].virtual_address(), |name| {
                modules.resolve(name)
            })?;
            write(code[i], bytes)?;
        }
        Ok(modules)
    }
    /// Program identity from this SAME selected Image.
    pub fn image_key(&self) -> u64 {
        self.directory.key
    }
    /// The same exact requirements used before allocation.
    pub fn layout(&self) -> Layout {
        self.layout
    }
    /// Exact retained code owner, not a copied Mapping or nominal VA.
    pub fn code(&self, index: usize) -> Result<&'a Mapping> {
        self.code.get(index).copied().ok_or(gpu::Error::Bounds)
    }
    /// Inspect one original module and its checked address/extent.
    pub fn module(&self, index: usize) -> Result<ModuleInfo<'image>> {
        let source = self
            .directory
            .program(index as u32)
            .map_err(|_| gpu::Error::Invalid)?;
        describe(
            source,
            self.payload,
            self.code
                .get(index)
                .ok_or(gpu::Error::Bounds)?
                .virtual_address(),
        )
    }
    fn resolve(&self, name: &str) -> Option<u64> {
        // Callable modules export more symbols than their directory entry.
        self.directory.iter().enumerate().find_map(|(i, source)| {
            let source = source.ok().filter(|p| p.function_only)?;
            let cubin = Cubin::parse(self.payload.module(source).ok()?).ok()?;
            let offset = cubin.function_offset(name).ok()? as u64;
            self.code.get(i)?.virtual_address().checked_add(offset)
        })
    }
    /// Build a zero-parameter template using the ORIGINAL entry constructor.
    /// The caller retains charged template RAM and its actual constant VA.
    pub fn entry<'entry>(
        &'entry self,
        index: usize,
        template: &'entry mut [u8],
        template_va: u64,
        windows: &DriverWindows,
    ) -> Result<Entry<'entry>> {
        let source = self
            .directory
            .program(index as u32)
            .map_err(|_| gpu::Error::Invalid)?;
        unsafe {
            Entry::after_module_upload(
                source,
                self.payload,
                self.code[index],
                template,
                template_va,
                windows,
            )
        }
    }
    /// Bind the actual uploaded callable implementation, using the SAME loader.
    pub fn function(&self, index: usize) -> Result<Function<'_>> {
        let source = self
            .directory
            .program(index as u32)
            .map_err(|_| gpu::Error::Invalid)?;
        unsafe { Function::after_module_upload(source, self.payload, self.code[index]) }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::FileRange;
    fn program(offset: u64, bytes: u64) -> Program<'static> {
        Program {
            role: b"graph",
            entry: b"k",
            offset,
            bytes,
            max_sequences: 0,
            dynamic_shared: 0,
            function_only: false,
            origin: None,
        }
    }
    #[test]
    fn programs_over_the_same_module_bytes_share_the_first_owner() {
        let list = [
            program(0, 64),
            program(64, 64),
            program(0, 64),
            program(0, 32),
            program(64, 64),
        ];
        let programs = Programs {
            list: &list,
            key: 1,
        };
        let owners: Result<alloc::vec::Vec<usize>> =
            (0..list.len()).map(|i| owner(&programs, i)).collect();
        // Same offset with a different length is a different module.
        assert_eq!(owners.unwrap(), [0, 1, 0, 3, 1]);
        assert!(owner(&programs, list.len()).is_err());
    }
    #[test]
    fn a_layout_is_refused_for_an_empty_list_or_a_module_that_is_not_an_elf() {
        let data = [0u8; 64];
        let payload = ProgramPayload::new(
            FileRange {
                offset: 0,
                bytes: 64,
            },
            &data,
        )
        .unwrap();
        let empty = Programs { list: &[], key: 1 };
        assert!(Layout::for_image(&empty, payload).is_err());
        let list = [program(0, 64)];
        let junk = Programs {
            list: &list,
            key: 1,
        };
        assert!(Layout::for_image(&junk, payload).is_err());
        // A program outside the payload view is refused before any parsing.
        let outside = [program(64, 64)];
        let outside = Programs {
            list: &outside,
            key: 1,
        };
        assert!(Layout::for_image(&outside, payload).is_err());
    }
}
