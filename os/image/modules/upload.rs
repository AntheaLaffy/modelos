// SPDX-License-Identifier: MIT
//! Original Image modules relocated once and written through the GPU owner's
//! BAR1 window before their first use.
use super::{Entry, Function};
use crate::{
    gpu::{self, entry::DriverWindows, page_tables::Mapping, Cubin, Result},
    image::{Program, ProgramPayload},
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
/// One Image entry's parsed module, relative resources and first code owner.
#[derive(Clone, Copy)]
pub struct ModuleInfo<'a> {
    pub source: Program<'a>,
    /// First directory index with the same module extent.
    pub owner: usize,
    pub image_bytes: usize,
    pub template_bytes: usize,
    /// Relative callable target; relocated only when bound to a Mapping.
    pub function_offset: u64,
    index: usize,
    pub(super) cubin: Option<Cubin<'a>>,
    pub(super) kernel: Option<gpu::cubin::Kernel<'a>>,
    pub(super) requirements: Option<gpu::entry::Prepared>,
}
impl<'a> ModuleInfo<'a> {
    /// Reserve a record beside the original Program, before its payload arrives.
    pub fn new(source: Program<'a>, index: usize) -> Self {
        Self {
            source, owner: index, index, image_bytes: 0, template_bytes: 0,
            function_offset: 0, cubin: None, kernel: None, requirements: None,
        }
    }
}
impl Layout {
    /// Parse immutable Image metadata once in the Body's charged Program table.
    pub fn for_image<'image>(modules: &mut [ModuleInfo<'image>], payload: ProgramPayload<'image>) -> Result<Self> {
        modules.sort_unstable_by_key(|m| (m.source.offset, m.source.bytes, m.index));
        let mut current = None;
        let mut range = None;
        let mut owner = 0;
        let mut image_bytes = 0;
        for info in modules.iter_mut() {
            let source = info.source;
            if range != Some((source.offset, source.bytes)) {
                let cubin = Cubin::parse(payload.module(source).map_err(|_| gpu::Error::Invalid)?)?;
                image_bytes = cubin.image_bytes()?;
                current = Some(cubin);
                range = Some((source.offset, source.bytes));
                owner = info.index;
            }
            let cubin = current.unwrap();
            info.cubin = current;
            info.image_bytes = image_bytes;
            info.owner = owner;
            let name = str::from_utf8(source.entry).map_err(|_| gpu::Error::Invalid)?;
            if source.function_only {
                info.function_offset = cubin.function_offset(name)? as u64;
            } else {
                let kernel = cubin.kernel(name)?;
                let requirements = gpu::entry::requirements(cubin, kernel, image_bytes)?;
                info.template_bytes = requirements.constant0_bytes;
                info.kernel = Some(kernel);
                info.requirements = Some(requirements);
            }
        }
        modules.sort_unstable_by_key(|m| m.index);
        let mut layout = Self {
            scratch_bytes: 0, modules: modules.len(), entries: 0,
            template_bytes: 0, functions: 0, local_bytes: 0, largest_constant: 0,
        };
        for info in modules.iter() {
            if info.source.function_only {
                layout.functions += 1;
            } else {
                layout.entries += 1;
                layout.template_bytes = layout.template_bytes.checked_next_multiple_of(256)
                    .and_then(|n| n.checked_add(info.template_bytes)).ok_or(gpu::Error::Bounds)?;
                layout.largest_constant = layout.largest_constant.max(info.template_bytes);
                let local = info.requirements.unwrap().local_bytes.checked_add(15)
                    .ok_or(gpu::Error::Bounds)? & !15;
                layout.local_bytes = layout.local_bytes.max(local);
            }
            if info.owner == info.index {
                layout.scratch_bytes = layout.scratch_bytes.max(info.image_bytes);
            }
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
    modules: &'a [ModuleInfo<'image>],
    key: u64,
    code: &'a [&'a Mapping],
    layout: Layout,
}
impl<'a, 'image> Uploaded<'a, 'image> {
    /// Relocate each distinct module in one reusable CPU scratch and drain its
    /// BAR1 stores before publishing Uploaded. No GPU source mapping or CE Op.
    /// # Safety
    /// `modules` is the parsed metadata from Layout::for_image. `write` writes
    /// the exact retained fresh code Object through its owner's fenced BAR1
    /// mapping, drains posted writes, and excludes GPU users until this returns.
    /// Keep all code mappings and the Image metadata through executable users.
    pub unsafe fn load(
        modules: &'a [ModuleInfo<'image>],
        key: u64,
        code: &'a [&'a Mapping],
        layout: Layout,
        scratch: &mut [u8],
        mut write: impl FnMut(&Mapping, &[u8]) -> Result<()>,
    ) -> Result<Self> {
        let uploaded = Self { modules, key, code, layout };
        for (i, info) in modules.iter().enumerate() {
            if info.owner != i {
                continue;
            }
            let bytes = &mut scratch[..info.image_bytes];
            info.cubin.unwrap().load_with(bytes, code[i].virtual_address(), |name| {
                uploaded.resolve(name)
            })?;
            write(code[i], bytes)?;
        }
        Ok(uploaded)
    }
    pub fn image_key(&self) -> u64 {
        self.key
    }
    pub fn layout(&self) -> Layout {
        self.layout
    }
    /// Exact retained code owner, not a copied Mapping or nominal VA.
    pub fn code(&self, index: usize) -> Result<&'a Mapping> {
        self.code.get(index).copied().ok_or(gpu::Error::Bounds)
    }
    /// The same immutable requirements used before allocation.
    pub fn module(&self, index: usize) -> Result<&ModuleInfo<'image>> {
        self.modules.get(index).ok_or(gpu::Error::Bounds)
    }
    fn resolve(&self, name: &str) -> Option<u64> {
        // Callable modules export more symbols than their directory entry.
        self.modules.iter().enumerate().find_map(|(i, info)| {
            if !info.source.function_only {
                return None;
            }
            let offset = info.cubin?.function_offset(name).ok()? as u64;
            self.code.get(i)?.virtual_address().checked_add(offset)
        })
    }
    /// Build a zero-parameter template from the original cached entry metadata.
    pub fn entry<'entry>(
        &'entry self,
        index: usize,
        template: &'entry mut [u8],
        template_va: u64,
        windows: &DriverWindows,
    ) -> Result<Entry<'entry>> {
        unsafe {
            Entry::after_module_upload(self.module(index)?, self.code[index], template, template_va, windows)
        }
    }
    /// Bind the actual uploaded callable implementation at its current VA.
    pub fn function(&self, index: usize) -> Result<Function<'_>> {
        unsafe { Function::after_module_upload(self.module(index)?, self.code[index]) }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::FileRange;
    fn program(offset: u64, bytes: u64) -> Program<'static> {
        Program {
            role: b"graph",
            entry: b"native_affine",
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
        let bytes = include_bytes!("../../../tests/fixtures/native/open.cubin");
        let mut data = alloc::vec::Vec::from(&bytes[..]);
        data.extend_from_slice(bytes);
        data.push(0);
        let n = bytes.len() as u64;
        let payload = ProgramPayload::new(FileRange { offset: 0, bytes: data.len() as u64 }, &data).unwrap();
        let mut modules = [program(n, n), program(0, n), program(n, n), program(n, n + 1), program(0, n)]
            .map(|p| ModuleInfo::new(p, 0));
        for (i, m) in modules.iter_mut().enumerate() { m.index = i; }
        Layout::for_image(&mut modules, payload).unwrap();
        assert_eq!(modules.map(|m| m.owner), [0, 1, 0, 3, 1]);
        assert!(modules.iter().all(|m| m.image_bytes > 0 && m.template_bytes > 0));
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
        assert!(Layout::for_image(&mut [], payload).is_err());
        let mut junk = [ModuleInfo::new(program(0, 64), 0)];
        assert!(Layout::for_image(&mut junk, payload).is_err());
        // A program outside the payload view is refused before any parsing.
        let mut outside = [ModuleInfo::new(program(64, 64), 0)];
        assert!(Layout::for_image(&mut outside, payload).is_err());
    }
}
