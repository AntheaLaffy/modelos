// SPDX-License-Identifier: MIT
//! Original Image modules -> ONE relocated upload Program -> the SAME Engine
//! Step. No allocator, device polling, CUDA compiler or second transport.
use super::{Entry, Function};
use crate::memory::state::transfer::MappedRange;
use crate::{
    gpu::{
        self,
        dma::{self, DmaCopy},
        entry::DriverWindows,
        execution::{Key, Submission},
        page_tables::Mapping,
        program::overlap,
        Cubin, Result,
    },
    image::{Program, ProgramPayload, Programs},
    step::{Node, Op, Status, Step},
};
use core::{
    cell::UnsafeCell,
    mem::{align_of, size_of},
    str,
    sync::atomic::{fence, Ordering},
};
fn aligned(n: usize, a: usize) -> Result<usize> {
    n.checked_add(a - 1)
        .map(|n| n & !(a - 1))
        .ok_or(gpu::Error::Bounds)
}
/// Exact charged storage requirements, from ALL original Image modules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    /// Relocated code plus CPU-only DMA metadata, in one private RAM Object.
    pub staging_bytes: usize,
    /// Number of original full modules, including callable dependencies.
    pub modules: usize,
    /// Number of dispatchable original kernel entries.
    pub entries: usize,
    /// Kernel templates in entry order, each starting at its original 256-byte
    /// alignment. Immutable once these exact source modules are admitted.
    pub template_bytes: usize,
    /// Number of callable-only original device functions.
    pub functions: usize,
    /// DMA fragments in the one existing CAB5 batch.
    pub copies: usize,
    /// Words for one hardware-bounded GPFIFO post, including the final release.
    pub push_words: usize,
    /// Actual maximum local bytes per thread, aligned for the original ABI.
    pub local_bytes: u32,
    copy_offset: usize,
}
/// One original module's exact loaded extent and place in private staging.
#[derive(Clone, Copy, Debug)]
pub struct ModuleInfo<'a> {
    /// The SAME Image source, not an entry-name substitute.
    pub source: Program<'a>,
    /// Aligned private upload-source offset and complete relocated image bytes.
    pub staging_offset: usize,
    /// Complete relocated image, including the original prefetch guard.
    pub image_bytes: usize,
    /// Kernel CB0 requirement; zero for a callable-only device function.
    pub template_bytes: usize,
    /// Actual original callable target; zero for a dispatchable kernel.
    pub function_address: u64,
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
    offset: usize,
) -> Result<ModuleInfo<'a>> {
    let module = Cubin::parse(payload.module(source).map_err(|_| gpu::Error::Invalid)?)?;
    let name = str::from_utf8(source.entry).map_err(|_| gpu::Error::Invalid)?;
    let image_bytes = module.image_bytes()?;
    let (template_bytes, function_address) = if source.function_only {
        (
            0,
            base.checked_add(module.function_offset(name)? as u64)
                .ok_or(gpu::Error::Bounds)?,
        )
    } else {
        (gpu::entry::requirements(module, name)?.constant0_bytes, 0)
    };
    Ok(ModuleInfo {
        source,
        staging_offset: offset,
        image_bytes,
        template_bytes,
        function_address,
    })
}
impl Layout {
    /// Size only: reserve no Objects, invent no VA and publish no Ready state.
    pub fn for_image(directory: &Programs<'_>, payload: ProgramPayload<'_>) -> Result<Self> {
        let mut layout = Self {
            staging_bytes: 0,
            modules: 0,
            entries: 0,
            template_bytes: 0,
            functions: 0,
            copies: 0,
            push_words: 0,
            local_bytes: 0,
            copy_offset: 0,
        };
        for (index, source) in directory.iter().enumerate() {
            let source = source.map_err(|_| gpu::Error::Invalid)?;
            let info = describe(source, payload, 0, 0)?;
            let shared = owner(directory, index)? != index;
            layout.modules = layout.modules.checked_add(1).ok_or(gpu::Error::Bounds)?;
            if source.function_only {
                layout.functions += 1;
            } else {
                layout.entries += 1;
                layout.template_bytes = aligned(layout.template_bytes, 256)?
                    .checked_add(info.template_bytes)
                    .ok_or(gpu::Error::Bounds)?;
                let module =
                    Cubin::parse(payload.module(source).map_err(|_| gpu::Error::Invalid)?)?;
                let local = gpu::entry::requirements(
                    module,
                    str::from_utf8(source.entry).map_err(|_| gpu::Error::Invalid)?,
                )?
                .local_bytes;
                let local = local.checked_add(15).ok_or(gpu::Error::Bounds)? & !15;
                layout.local_bytes = layout.local_bytes.max(local);
            }
            if shared {
                continue;
            }
            layout.staging_bytes = aligned(layout.staging_bytes, 256)?
                .checked_add(info.image_bytes)
                .ok_or(gpu::Error::Bounds)?;
            layout.copies = layout
                .copies
                .checked_add(info.image_bytes.div_ceil(u32::MAX as usize))
                .ok_or(gpu::Error::Bounds)?;
        }
        layout.copy_offset = aligned(layout.staging_bytes, align_of::<DmaCopy>())?;
        layout.staging_bytes = layout
            .copy_offset
            .checked_add(
                layout
                    .copies
                    .checked_mul(size_of::<DmaCopy>())
                    .ok_or(gpu::Error::Bounds)?,
            )
            .ok_or(gpu::Error::Bounds)?;
        layout.push_words = layout
            .copies
            .checked_mul(11)
            .and_then(|n| n.checked_add(6))
            .filter(|n| *n < 1 << 21)
            .ok_or(gpu::Error::Bounds)?;
        if layout.modules == 0 || layout.staging_bytes > isize::MAX as usize {
            return Err(gpu::Error::Bounds);
        }
        Ok(layout)
    }
}
/// Every code Mapping is an actual non-Copy MMU-fenced owner. The complete
/// immutable source set and all external function targets stay borrowed.
pub struct Modules<'a, 'image> {
    directory: Programs<'image>,
    payload: ProgramPayload<'image>,
    code: &'a [&'a Mapping],
    layout: Layout,
}
impl<'a, 'image> Modules<'a, 'image> {
    /// Bind exact code Objects in Image order, after their mapping fences.
    pub fn new(
        directory: Programs<'image>,
        payload: ProgramPayload<'image>,
        code: &'a [&'a Mapping],
    ) -> Result<Self> {
        let layout = Layout::for_image(&directory, payload)?;
        if code.len() != layout.modules {
            return Err(gpu::Error::Invalid);
        }
        let modules = Self {
            directory,
            payload,
            code,
            layout,
        };
        for i in 0..code.len() {
            let info = modules.module(i)?;
            let range = MappedRange::new(code[i], 0, info.image_bytes as u64)?;
            if range.address() & 4095 != 0 {
                return Err(gpu::Error::Bounds);
            }
            // A shared module binds through its first program's one mapping.
            let first = owner(&directory, i)?;
            if first != i {
                if !core::ptr::eq(code[i], code[first]) {
                    return Err(gpu::Error::Invalid);
                }
                continue;
            }
            for previous in &code[..i] {
                if overlap(
                    MappedRange::new(code[i], 0, code[i].bytes())?,
                    MappedRange::new(previous, 0, previous.bytes())?,
                ) {
                    return Err(gpu::Error::Invalid);
                }
            }
            if info.source.function_only {
                for (j, previous) in directory.iter().take(i).enumerate() {
                    let previous = previous.map_err(|_| gpu::Error::Invalid)?;
                    if previous.function_only && previous.entry == info.source.entry {
                        let target = describe(previous, payload, code[j].virtual_address(), 0)?
                            .function_address;
                        if target != info.function_address {
                            return Err(gpu::Error::Invalid);
                        }
                    }
                }
            }
        }
        Ok(modules)
    }
    /// Program identity from this SAME selected Image.
    pub fn image_key(&self) -> u64 {
        self.directory.key()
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
        // A shared module's staging bytes are its first program's.
        let first = owner(&self.directory, index)?;
        let mut offset = 0;
        for (i, source) in self.directory.iter().enumerate() {
            let source = source.map_err(|_| gpu::Error::Invalid)?;
            if owner(&self.directory, i)? != i {
                continue;
            }
            offset = aligned(offset, 256)?;
            if i == first {
                let target = self
                    .directory
                    .program(index as u32)
                    .map_err(|_| gpu::Error::Invalid)?;
                return describe(
                    target,
                    self.payload,
                    self.code
                        .get(index)
                        .ok_or(gpu::Error::Bounds)?
                        .virtual_address(),
                    offset,
                );
            }
            // Only the preceding full image extents determine this offset;
            // another kernel's entry/parameter ABI cannot affect this module.
            let cubin = Cubin::parse(
                self.payload
                    .module(source)
                    .map_err(|_| gpu::Error::Invalid)?,
            )?;
            offset = offset
                .checked_add(cubin.image_bytes()?)
                .ok_or(gpu::Error::Bounds)?;
        }
        Err(gpu::Error::Bounds)
    }
    fn resolve(&self, name: &str) -> Option<u64> {
        for (i, source) in self.directory.iter().enumerate() {
            let source = source.ok()?;
            if source.function_only && source.entry == name.as_bytes() {
                // Resolve only this admitted callable module. Its exact target
                // was checked against all competing definitions at admission.
                let cubin = Cubin::parse(self.payload.module(source).ok()?).ok()?;
                let offset = cubin.function_offset(name).ok()? as u64;
                return self.code.get(i)?.virtual_address().checked_add(offset);
            }
        }
        None
    }
    /// Relocate with the ONE Cubin loader and encode the ONE existing CAB5 batch.
    /// Errors may change private unpublished staging, never code, a queue or
    /// registry. No upload, device polling or readiness transition occurs here.
    /// # Safety
    /// Storage slices are the EXACT private coherent CPU aliases of their
    /// mapped RAM ranges, after actual initialization/MMU fences. No unrelated
    /// writer/move may race the source/code/command/release until every accepted
    /// reader drains, including cancellation/quarantine. Retain this Prepared
    /// owner while posted. Drive its EXACT GPU Op on the original GpuDevice in
    /// the same address space; a fake Device/Step cannot supply the copy proof.
    pub unsafe fn prepare<'s>(
        self,
        storage: UploadStorage<'s>,
        retained: &'s [&'s Mapping],
        key: Key,
    ) -> Result<Prepared<'a, 'image, 's>> {
        let l = self.layout;
        if key.program != self.directory.key()
            || key.bindings == 0
            || storage.value == 0
            || storage.source_bytes.len() < l.staging_bytes
            || storage.source_bytes.len() as u64 > storage.source.bytes()
            || storage.source_bytes.as_ptr() as usize % align_of::<DmaCopy>() != 0
            || storage.push_words.len() < l.push_words
            || storage.push_words.len() as u64 * 4 > storage.push.bytes()
            || storage.push.address() & 3 != 0
            || storage
                .push
                .address()
                .checked_add(l.push_words as u64 * 4)
                .is_none_or(|n| n > 1 << 40)
            || storage.signal.bytes() != 4
            || storage.signal.address() & 3 != 0
            || overlap(storage.source, storage.push)
            || overlap(storage.source, storage.signal)
            || overlap(storage.push, storage.signal)
        {
            return Err(gpu::Error::Invalid);
        }
        for map in self.code.iter().copied().chain([
            storage.source.mapping(),
            storage.push.mapping(),
            storage.signal.mapping(),
        ]) {
            if !retained.iter().any(|m| core::ptr::eq(*m, map)) {
                return Err(gpu::Error::Missing);
            }
        }
        for (i, code) in self.code.iter().enumerate() {
            let info = self.module(i)?;
            let target = MappedRange::new(code, 0, info.image_bytes as u64)?;
            if [storage.source, storage.push, storage.signal]
                .into_iter()
                .any(|r| overlap(r, target))
            {
                return Err(gpu::Error::Invalid);
            }
        }
        // All extents/identities are validated before the first private write.
        // Undefined functions resolve only to this Image's retained full modules.
        for i in 0..l.modules {
            if owner(&self.directory, i)? != i {
                continue;
            }
            let info = self.module(i)?;
            let cubin = Cubin::parse(
                self.payload
                    .module(info.source)
                    .map_err(|_| gpu::Error::Invalid)?,
            )?;
            cubin.load_with(
                &mut storage.source_bytes
                    [info.staging_offset..info.staging_offset + info.image_bytes],
                self.code[i].virtual_address(),
                |name| self.resolve(name),
            )?;
        }
        let copies = core::slice::from_raw_parts_mut(
            storage
                .source_bytes
                .as_mut_ptr()
                .add(l.copy_offset)
                .cast::<DmaCopy>(),
            l.copies,
        );
        let mut next = 0;
        for i in 0..l.modules {
            if owner(&self.directory, i)? != i {
                continue;
            }
            let info = self.module(i)?;
            let mut offset = 0;
            while offset < info.image_bytes {
                let bytes = (info.image_bytes - offset).min(u32::MAX as usize);
                copies[next] = DmaCopy {
                    source: storage.source.address() + info.staging_offset as u64 + offset as u64,
                    destination: self.code[i].virtual_address() + offset as u64,
                    release: storage.signal.address(),
                    bytes: bytes as u32,
                    value: storage.value,
                };
                next += 1;
                offset += bytes;
            }
        }
        let words = dma::batch(copies, storage.push_words)?;
        debug_assert_eq!(words, l.push_words);
        fence(Ordering::Release);
        Ok(Prepared {
            modules: self,
            storage,
            retained,
            key,
        })
    }
}
/// Caller-charged upload source, commands and coherent final release. This
/// uses the SAME Mapping/CPU-alias contract as ordinary Program storage; no
/// dummy compute windows or local memory are needed for a pure CE upload.
pub struct UploadStorage<'a> {
    /// Private relocated source bytes plus CPU-only copy records.
    pub source: MappedRange<'a>,
    /// Exclusive initialized CPU alias of source; no device address cast.
    pub source_bytes: &'a mut [u8],
    /// One original CE command list in coherent RAM.
    pub push: MappedRange<'a>,
    /// Exclusive coherent CPU alias of the mapped command words.
    pub push_words: &'a mut [u32],
    /// Exact final SYS release, with an actual coherent CPU alias.
    pub signal: MappedRange<'a>,
    /// Actual coherent CPU alias used by the original Channel poll.
    pub signal_cpu: &'a UnsafeCell<u32>,
    /// Nonzero exact final release value; a timer/cursor cannot replace it.
    pub value: u32,
}
/// Retain this non-Copy owner through the exact original native upload fence.
#[must_use = "An upload owner is retained through every accepted Op, including recovery"]
pub struct Prepared<'a, 'image, 's> {
    modules: Modules<'a, 'image>,
    storage: UploadStorage<'s>,
    retained: &'s [&'s Mapping],
    key: Key,
}
impl<'a, 'image, 's> Prepared<'a, 'image, 's> {
    /// One upload Op for the SAME owner-built activation Step.
    pub fn node<'n>(&self, device: usize, after: &'n [u16]) -> Node<'n> {
        Node {
            device,
            op: Op::Gpu {
                program: self.key.program,
                segment: self.key.segment,
                bindings: self.key.bindings,
            },
            after,
        }
    }
    /// Original GpuDevice submission. Its borrow holds this owner while posted.
    pub fn submission(&self) -> crate::Result<Submission<'_>> {
        unsafe {
            Submission::copy(
                self.key,
                self.storage.push.address(),
                self.modules.layout.push_words as u32,
                self.storage.signal_cpu,
                self.storage.value,
                self.retained,
            )
        }
    }
    /// Exact unpublished commands, for the original native post.
    pub fn commands(&self) -> &[u32] {
        &self.storage.push_words[..self.modules.layout.push_words]
    }
    fn check<const N: usize, const B: usize>(
        &self,
        step: &Step<'_, N, B>,
        index: u16,
        device: usize,
    ) -> crate::Result<()> {
        if step.id() != self.key.bindings || !step.batch().is_empty() {
            return Err(crate::Error::State);
        }
        let node = step.drained_node(index)?;
        match node.op {
            Op::Gpu {
                program,
                segment,
                bindings,
            } if node.device == device
                && Key {
                    program,
                    segment,
                    bindings,
                } == self.key =>
            {
                Ok(())
            }
            _ => Err(crate::Error::Stale),
        }
    }
    /// `check` for one fenced node, while the rest of the Step may run.
    fn check_node<const N: usize, const B: usize>(
        &self,
        step: &Step<'_, N, B>,
        index: u16,
        device: usize,
    ) -> crate::Result<()> {
        if step.id() != self.key.bindings || !step.batch().is_empty() {
            return Err(crate::Error::State);
        }
        let node = step.completed_node(index)?;
        match node.op {
            Op::Gpu {
                program,
                segment,
                bindings,
            } if node.device == device
                && Key {
                    program,
                    segment,
                    bindings,
                } == self.key =>
            {
                Ok(())
            }
            _ => Err(crate::Error::Stale),
        }
    }
    /// Reclaim private upload storage after THIS whole Step has drained,
    /// including cancellation/failure. Returns the original plan for retry;
    /// unlike finish, it creates no kernel/function readiness capability.
    pub fn discard<const N: usize, const B: usize>(
        self,
        step: &Step<'_, N, B>,
        index: u16,
        device: usize,
    ) -> core::result::Result<(Modules<'a, 'image>, UploadStorage<'s>), (crate::Error, Self)> {
        if let Err(error) = self.check(step, index, device) {
            return Err((error, self));
        }
        Ok((self.modules, self.storage))
    }
    /// Admit kernel/function constructors only after THIS exact GPU Op fenced
    /// in an empty-batch activation Step that has not failed: the Step may go
    /// on with later stages' nodes, which cannot change what this Op wrote.
    /// Any error returns the same owner; cancelled/failed/pending Ops never
    /// publish a Registry. Storage
    /// returns only at that fence, so it can be reused by the next original
    /// Program. Module/code/source leases stay with Uploaded.
    pub fn finish<const N: usize, const B: usize>(
        self,
        step: &Step<'_, N, B>,
        index: u16,
        device: usize,
    ) -> core::result::Result<(Uploaded<'a, 'image>, UploadStorage<'s>), (crate::Error, Self)> {
        let failed = step.failure().is_some()
            || matches!(
                step.status(),
                Status::Cancelled | Status::Failed(_) | Status::Quarantined
            );
        let valid = if failed {
            Err(crate::Error::State)
        } else {
            self.check_node(step, index, device)
        };
        if let Err(e) = valid {
            return Err((e, self));
        }
        Ok((
            Uploaded {
                modules: self.modules,
            },
            self.storage,
        ))
    }
}
/// Actual upload-fenced modules. Only the exact admitted source/code set can
/// produce kernel/function bindings; no integer/empty-Step Ready constructor.
pub struct Uploaded<'a, 'image> {
    modules: Modules<'a, 'image>,
}
impl Uploaded<'_, '_> {
    /// Source/count/footprint view of the same modules, without new ownership.
    pub fn layout(&self) -> Layout {
        self.modules.layout
    }
    /// Exact source in the original Image order.
    pub fn module(&self, index: usize) -> Result<ModuleInfo<'_>> {
        self.modules.module(index)
    }
    /// Build a zero-parameter template using the ORIGINAL entry constructor.
    /// The caller retains charged template RAM and its actual constant VA.
    pub fn entry<'a>(
        &'a self,
        index: usize,
        template: &'a mut [u8],
        template_va: u64,
        windows: &DriverWindows,
    ) -> Result<Entry<'a>> {
        let source = self.modules.module(index)?.source;
        unsafe {
            Entry::after_module_upload(
                source,
                self.modules.payload,
                self.modules.code[index],
                template,
                template_va,
                windows,
            )
        }
    }
    /// Bind the actual uploaded callable implementation, using the SAME loader.
    pub fn function(&self, index: usize) -> Result<Function<'_>> {
        let source = self.modules.module(index)?.source;
        unsafe {
            Function::after_module_upload(source, self.modules.payload, self.modules.code[index])
        }
    }
}
