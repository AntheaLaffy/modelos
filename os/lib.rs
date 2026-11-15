// SPDX-License-Identifier: MIT
//! One runtime crate owns Image, memory, execution, model adapters and GPU state.
#![no_std]
pub mod image;
pub mod resources;
#[path = "mem/mod.rs"]
pub mod memory;
pub mod engine;
/// The names a module writes as `crate::…` rather than by its own path: the
/// Instance and Step contract, its failure class, and the placement policy.
pub use engine::objects::{
    Accounting, ActivationState, ActivationStep, Admission, Engine, Envelope, Error, Event,
    Handle, Identity, Image, ImageState, Instance, InstanceState, InstanceWorkspace,
    InstanceWorkspaceLayout, Phase, Policy, ReadyWork, RequestState, Result, StepBudget, Work,
};
pub use engine::{policy, step, training, worker};
#[path = "dev/disk/mod.rs"]
pub mod disk;
/// The NIC and the stack over it are the kernel build's: they map device
/// BARs and poll real rings. A lib test supplies its own transport.
#[cfg(feature = "kernel")]
#[path = "dev/nic/mod.rs"]
pub mod nic;
#[cfg(feature = "kernel")]
#[path = "dev/net/mod.rs"]
pub mod net;
#[path = "dev/pci.rs"]
pub mod pci;
pub mod server;
pub mod platform;
#[path = "../models/mod.rs"]
pub mod models;
#[path = "dev/gpu/mod.rs"]
pub mod gpu;
/// A panic in the runtime prints and halts on the booting core. The kernel
/// envelope supplies both halves: `role_puts` writes to the serial line and
/// `role_halt` stops with interrupts off. Nothing unwinds, because there is no
/// unwinder in the archive and no thread to unwind to.
#[cfg(all(feature = "kernel", not(test)))]
#[panic_handler]
fn panic(info: &core::panic::PanicInfo<'_>) -> ! {
    extern "C" {
        fn role_puts(text: *const core::ffi::c_char);
    }
    // `role_halt` is a static inline in the kernel envelope, so it has no
    // symbol to call; interrupts off, then hlt until something fires.
    fn halt() -> ! {
        loop {
            // Safety: `hlt` is unprivileged-safe only in ring 0, which is the
            // only place this archive runs.
            unsafe {
                core::arch::asm!("cli", "hlt", options(nomem, nostack, preserves_flags));
            }
        }
    }
    const PREFIX: &core::ffi::CStr = c"ROLE_PANIC ";
    const TAIL: &core::ffi::CStr = c"\n";
    // Safety: both strings are static and terminated; the kernel side only
    // reads them. Printing is best effort, and the halt is what must happen.
    unsafe {
        role_puts(PREFIX.as_ptr());
        if let Some(message) = info.message().as_str() {
            let mut buffer = [0u8; 192];
            let bytes = message.as_bytes();
            let taken = bytes.len().min(buffer.len() - 1);
            buffer[..taken].copy_from_slice(&bytes[..taken]);
            buffer[taken] = 0;
            role_puts(buffer.as_ptr() as *const core::ffi::c_char);
        }
        role_puts(TAIL.as_ptr());
    }
    halt()
}

#[cfg(test)]mod ownership_tests {
    #[test]fn resources_have_one_definition(){
        let value=crate::resources::ObjectId{namespace:1,slot:2,generation:3};
        let same:crate::memory::ObjectId=value;assert_eq!(same,value);
        assert_eq!(crate::resources::Error::Stale,crate::memory::Error::Stale);
    }
}
