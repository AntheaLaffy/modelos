// SPDX-License-Identifier: MIT
//! The serving owner's x86-64 ELF TLS block. The immutable linker template is
//! copied once into the same charged RAM allocator after Memory is available.
//! FS points AFTER the aligned template, at a TCB whose first word points to
//! itself. Local-exec negative offsets and dynamic offsets address one block.
//! AP numerical kernels do not use this std component or share its TLS state.
use crate::{Error, Result};

/// The linker's ELF template, excluding the uninitialized TLS tail.
struct Template<'a> {
    data: &'a [u8],
    memory_bytes: usize,
    alignment: usize,
}
impl Template<'_> {
    fn payload_bytes(&self) -> usize {
        (self.memory_bytes + self.alignment - 1) & !(self.alignment - 1)
    }
    fn bytes(&self) -> usize {
        self.payload_bytes() + 3 * core::mem::size_of::<usize>()
    }
    /// Initialize caller-owned, exclusive backing. No CPU register is touched.
    fn initialize(&self, backing: &mut [u8]) -> *mut u8 {
        let payload = self.payload_bytes();
        let bytes = self.bytes();
        backing[..bytes].fill(0);
        backing[..self.data.len()].copy_from_slice(self.data);
        // The three TCB words are self, DTV, self. Dynamic TLS resolves through
        // the same owner below; there is no shared libc DTV or second module.
        let thread = unsafe { backing.as_mut_ptr().add(payload) };
        unsafe {
            thread.cast::<usize>().write(thread as usize);
            thread
                .add(2 * core::mem::size_of::<usize>())
                .cast::<usize>()
                .write(thread as usize);
        }
        thread
    }
}

#[cfg(all(feature = "kernel", not(test)))]
mod kernel {
    use super::*;
    use crate::memory::{CoherentRam, MemoryRegion};
    use core::sync::atomic::{AtomicUsize, Ordering};
    static BASE: AtomicUsize = AtomicUsize::new(0);
    static MEMORY_BYTES: AtomicUsize = AtomicUsize::new(0);
    // One retained serving owner. Its Object/pin is never freed while the std
    // component or any of its destructors could still access this TLS block.
    static mut STORAGE: Option<MemoryRegion<CoherentRam>> = None;
    /// Install on the serialized serving core after original Memory setup,
    /// before any std call. Does not pretend an AP owns this component.
    pub(crate) unsafe fn initialize() -> Result<()> {
        if BASE.load(Ordering::Acquire) != 0 {
            return Ok(());
        }
        extern "C" {
            static __tdata_start: u8;
            static __tdata_end: u8;
            static __tls_end: u8;
            static __tls_alignment: u8;
        }
        let begin = core::ptr::addr_of!(__tdata_start) as usize;
        let initialized = (core::ptr::addr_of!(__tdata_end) as usize)
            - begin;
        let memory_bytes = core::ptr::addr_of!(__tls_end) as usize - begin;
        let template = Template {
            data: core::slice::from_raw_parts(begin as *const u8, initialized),
            memory_bytes,
            alignment: core::ptr::addr_of!(__tls_alignment) as usize,
        };
        let bytes = template.bytes();
        let held = MemoryRegion::allocate(crate::memory::Kind::Tensor, bytes as u64, template.alignment as u64)
            .map_err(|_| Error::Capacity)?;
        let base = held.pointer();
        let thread = template.initialize(core::slice::from_raw_parts_mut(base, bytes)) as u64;
        *core::ptr::addr_of_mut!(STORAGE) = Some(held);
        MEMORY_BYTES.store(memory_bytes, Ordering::Release);
        BASE.store(base as usize, Ordering::Release);
        const IA32_FS_BASE: u32 = 0xc000_0100;
        core::arch::asm!("wrmsr",in("ecx") IA32_FS_BASE,in("eax") thread as u32,
            in("edx") (thread>>32) as u32,options(nostack,preserves_flags));
        Ok(())
    }
    pub(crate) fn address(offset: usize) -> *mut u8 {
        let base = BASE.load(Ordering::Acquire);
        if base == 0 || offset >= MEMORY_BYTES.load(Ordering::Acquire) {
            return core::ptr::null_mut();
        }
        (base + offset) as *mut u8
    }
}
#[cfg(all(feature = "kernel", not(test)))]
pub(crate) use kernel::address;
#[cfg(all(feature = "kernel", target_os = "none", not(test)))]
pub(crate) use kernel::initialize;

#[cfg(test)]
mod tests {
    use super::*;
    #[repr(align(64))]
    struct Block([u8; 256]);
    #[test]
    fn actual_template_tail_and_tcb_support_negative_and_dynamic_offsets() {
        let template = Template {
            data: &[0x73, 0x4a, 0x10],
            memory_bytes: 97,
            alignment: 64,
        };
        let mut first = Block([0xff; 256]);
        let mut second = Block([0x55; 256]);
        let a = template.initialize(&mut first.0);
        let b = template.initialize(&mut second.0);
        assert_eq!(unsafe { a.cast::<usize>().read() }, a as usize);
        assert_eq!(unsafe { b.cast::<usize>().read() }, b as usize);
        // ELF local-exec uses symbol offset minus the rounded TLS span.
        for (offset, value) in [0x73, 0x4a, 0x10].into_iter().enumerate() {
            assert_eq!(unsafe { *a.offset(offset as isize - 128) }, value);
        }
        assert!(first.0[3..128].iter().all(|b| *b == 0));
        unsafe {
            a.offset(96 - 128).write(0x99);
        }
        assert_eq!(first.0[96], 0x99);
        assert_eq!(second.0[96], 0);
        assert!(first.0[template.bytes()..]
            .iter()
            .all(|b| *b == 0xff));
    }
}
