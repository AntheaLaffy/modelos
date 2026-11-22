// SPDX-License-Identifier: MIT
//! OS mechanisms own Image, memory, execution and GPU state. Model semantics
//! implement the public model interfaces from their own crate.
#![no_std]
// The role already has one GlobalAlloc over original ObjectMemory-backed RAM.
extern crate alloc;
pub mod engine;
pub mod image;
/// The shared owner-core diagnostic output and deferred log interface.
pub mod log;
pub mod memory;
pub mod resources;
/// The names a module writes as `crate::…` rather than by its own path: the
/// Instance and Step contract, its failure class, and the placement policy.
pub use engine::objects::{
    Accounting, ActivationState, ActivationStep, Admission, Engine, Envelope, Event, Handle,
    Identity, Image, ImageState, Instance, InstanceState, InstanceWorkspace,
    InstanceWorkspaceLayout, Phase, Policy, ReadyWork, RequestState, StepBudget,
};
pub use engine::{policy, step, training, worker};
pub use gpu::channel::Channel;
#[cfg(feature = "kernel")]
pub use image::activation::body::WeightReader;
pub use image::{Directory, KernelBinding};
pub use resources::Device;
pub use resources::{ExecutionError as Error, ExecutionResult as Result, Work};
/// The Step contract a model's own device implements, and the two names a
/// model's activation signature carries: the parsed directory it binds
/// against, its kernel bindings, and the reader of its own weights.
pub use step::Step;
pub mod disk;
pub mod gpu;
/// Architecture interfaces consumed by the OS and implemented by models.
pub mod model;
/// The serving pass's `Transport`, which the kernel build implements over
/// the NIC. Only the trait is device-free, so the module is in every build.
pub mod net;
/// The NIC and the stack over it are the kernel build's: they map device
/// BARs and poll real rings. A lib test supplies its own transport.
#[cfg(feature = "kernel")]
pub mod nic;
pub mod pci;
pub mod platform;
pub mod server;
/// A panic in the runtime prints and halts on the booting core. The kernel
/// envelope supplies the serial writer as a Rust function; this handler
/// stops with interrupts off. Nothing unwinds, because there is no
/// unwinder in the archive and no thread to unwind to.
#[cfg(all(feature = "kernel", not(test)))]
#[panic_handler]
fn panic(info: &core::panic::PanicInfo<'_>) -> ! {
    use crate::log::role_puts;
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
        if let Some(at) = info.location() {
            let mut file = [0u8; 160];
            let bytes = at.file().as_bytes();
            let taken = bytes.len().min(file.len() - 1);
            file[..taken].copy_from_slice(&bytes[..taken]);
            file[taken] = 0;
            role_puts(c" at ".as_ptr());
            role_puts(file.as_ptr() as *const core::ffi::c_char);
            // The line as decimal, without formatting machinery.
            let mut digits = [0u8; 20];
            let mut n = at.line();
            let mut i = digits.len();
            loop {
                i -= 1;
                digits[i] = b'0' + (n % 10) as u8;
                n /= 10;
                if n == 0 {
                    break;
                }
            }
            let mut line = [0u8; 21];
            let len = digits.len() - i;
            line[..len].copy_from_slice(&digits[i..]);
            line[len] = 0;
            role_puts(c":".as_ptr());
            role_puts(line.as_ptr() as *const core::ffi::c_char);
        }
        role_puts(TAIL.as_ptr());
    }
    halt()
}

#[cfg(test)]
mod ownership_tests {
    #[test]
    fn resources_have_one_definition() {
        let value = crate::resources::ObjectId {
            namespace: 1,
            slot: 2,
            generation: 3,
        };
        let same: crate::memory::ObjectId = value;
        assert_eq!(same, value);
        assert_eq!(crate::resources::Error::Stale, crate::memory::Error::Stale);
    }
}
