// SPDX-License-Identifier: MIT
//! The two symbols the entry assembly calls: `start_kernel` and `role_fault`.
//!
//! `head.S` sets the boot stack and jumps here with the physical address of
//! the zero page in `%rdi`; an exception lands in `role_fault_stubs`, which
//! pushes the frame and calls `role_fault` with `%rsp`. Both are `noreturn`:
//! this profile has no task, no initcall and no scheduler to return to, so the
//! boot ends inside `role_service`, the owner loop.
//!
//! Everything this module writes is a sequence of calls into the kernel
//! envelope (`role_core_init`, `role_start_aps`, `role_puts`, `role_hex`).
//! The envelope, machine resource owners and order are Rust's.

/// The zero page, at the offsets Linux fixes for it. Only the E820 map and the
/// ACPI pointer are read here.
pub mod zero_page {
    /// Entries in the E820 map, `u8`.
    pub const E820_ENTRIES: usize = 0x1e8;
    /// The E820 table: `[u64 addr, u64 size, u32 type; 20]`.
    pub const E820_TABLE: usize = 0x2d0;
    /// One E820 entry is 20 bytes: two `u64` then the `u32` type.
    pub const E820_STRIDE: usize = 20;
    /// The most entries the map can hold.
    pub const E820_MAX: usize = 128;
    /// Address of the ACPI RSDP, when the loader supplied one.
    pub const RSDP: usize = 0x70;
    /// The direct map: physical addresses above this are already virtual.
    pub const DIRECT: u64 = 0xffff_8880_0000_0000;
}

/// A RAM range from the E820 map, as bytes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Range {
    pub start: u64,
    pub bytes: u64,
}

/// Sum the type-1 (usable) entries of an E820 map. The boot prints this
/// figure, so it is kept separate from the map's own storage and testable
/// without a machine.
pub fn usable_bytes(map: &[Range]) -> u64 {
    map.iter()
        .fold(0u64, |total, range| total.saturating_add(range.bytes))
}

/// Read the E820 map from a zero page at `zero_page`, which must already be
/// mapped at its virtual address. Only type-1 entries are returned; the
/// caller decides what to reserve out of them.
///
/// # Safety
/// `zero_page` must point at a readable `boot_params` of at least 0xd00 bytes
/// and `out` must have room for `E820_MAX` ranges.
pub unsafe fn read_e820(zero_page: *const u8, out: &mut [Range; zero_page::E820_MAX]) -> usize {
    let entries = core::ptr::read_volatile(zero_page.add(zero_page::E820_ENTRIES)) as usize;
    let entries = entries.min(zero_page::E820_MAX);
    let mut kept = 0usize;
    for index in 0..entries {
        let entry = zero_page.add(zero_page::E820_TABLE + index * zero_page::E820_STRIDE);
        let start = core::ptr::read_unaligned(entry as *const u64);
        let bytes = core::ptr::read_unaligned(entry.add(8) as *const u64);
        let kind = core::ptr::read_unaligned(entry.add(16) as *const u32);
        if kind == 1 && bytes != 0 {
            out[kept] = Range { start, bytes };
            kept += 1;
        }
    }
    kept
}

/// The two symbols the boot path enters: the kernel entry the boot protocol
/// jumps to, and the fault handler every exception vector points at. Named
/// rather than globbed, so a helper added inside the module is not silently
/// part of the platform's surface.
#[cfg(feature = "kernel")]
pub use kernel_entry::{role_fault, start_kernel};

#[cfg(feature = "kernel")]
mod kernel_entry {
    use super::{read_e820, usable_bytes, zero_page, Range};

    use crate::platform::{envelope, processor};

    // The whole envelope is Rust: `platform::envelope` has the serial line,
    // the clock, the zero page and the RAM pool; `platform::processor` has the
    // GDT, IDT, APIC and the AP startup sequence. The C that owned them is out
    // of the tree (quotes 292/293) and is never restored.

    /// The first frame `role_fault_stubs` pushes: `vector/error`, then `rip`,
    /// then `cr2` is read from the register rather than the frame.
    const FRAME_VECTOR: usize = 0;
    const FRAME_RIP: usize = 2;

    use crate::log::puts;

    /// The owner loop's entry. `physical_boot_params` arrives in `%rdi` from
    /// `head.S`; the direct map makes it readable at `DIRECT + physical`.
    ///
    /// # Safety
    /// Called once, on the booting core, before any other Rust code runs.
    pub unsafe fn start_kernel(
        physical_boot_params: u64,
        models: &'static dyn crate::model::activation::Factory,
    ) -> ! {
        core::arch::asm!("cli", options(nomem, nostack, preserves_flags));
        let zero_page = (zero_page::DIRECT + physical_boot_params) as *const u8;
        // The zero page's C layout lives with the envelope, which also reads it
        // later (`role_rsdp_address`, `role_memory_init`), so one copy is kept
        // there and this side only sums what is in it.
        envelope::role_boot_params_store(zero_page as *mut core::ffi::c_void);
        // Core 0 first: it installs the GDT, IDT and its own stack, so every
        // later call is safe to make.
        processor::role_core_init(0);
        puts(c"ROLE_BOOT rust entry; boot envelope; no rest_init\n");

        let mut map = [Range { start: 0, bytes: 0 }; zero_page::E820_MAX];
        let kept = read_e820(zero_page, &mut map);
        let ram = usable_bytes(&map[..kept]);
        puts(c"ROLE_RAM bytes=");
        envelope::role_hex(ram);
        puts(c"\n");

        // What the loader actually handed over, before anything walks to it.
        // A zero RSDP with a zero system table is a boot that published no
        // ACPI anywhere; a zero RSDP with a signature is a UEFI handoff whose
        // root is in the configuration table.
        let loader = crate::platform::acpi::loader();
        puts(c"ROLE_ACPI rsdp=");
        envelope::role_hex(loader.rsdp);
        puts(c" sig=");
        envelope::role_hex(loader.signature as u64);
        puts(c" systab=");
        envelope::role_hex(loader.system_table);
        puts(c" entries=");
        envelope::role_hex(loader.entries);
        puts(c" config=");
        envelope::role_hex(loader.config);
        puts(c"\n");
        processor::role_start_aps();
        puts(c"ROLE_READY cores started\n");
        owner_loop(models)
    }

    /// The owner loop `head.S` boots into. It replaces the C `role_service`.
    ///
    /// The envelope C that used to own this function is gone from the kernel
    /// tree (`gpu-service.c` includes a `gpu/service.c` that does not exist),
    /// so the loop starts from what Rust can do alone: bring memory up, then
    /// run the owner's pass until it has nothing left to poll. Each stage is
    /// reported through `platform::boot`, under the names the C log used.
    unsafe fn owner_loop(models: &'static dyn crate::model::activation::Factory) -> ! {
        envelope::role_memory_init();
        // The catalogue/Scope must not move after `parts` borrows it, so the
        // System lives in this frame and `Owner` only ever names it. The
        // driver never writes it again after the handoff.
        let mut system = core::pin::pin!(core::mem::MaybeUninit::<
            crate::platform::system::System<crate::disk::nvme_device::Disk>,
        >::uninit());
        // Reuse the existing heap's original initial-region policy before
        // Rust IO tables make the first allocation. Its RAM fallback remains
        // the original ObjectMemory resource admission.
        crate::server::text_binding::reserve_heap(0).expect("role allocator RAM");
        // The original ObjectMemory-backed allocator owns serving storage;
        // the same stage grows it as registered Image envelopes become known.
        let mut stage = crate::server::stage::Live::new();
        let mut activation = Owner::new(system.as_mut().get_unchecked_mut().as_mut_ptr(), models);
        // Move the owner into its one stable heap allocation before its first
        // poll can create internal borrows. This is a serving-loop callback;
        // only a real fenced Step implements the activation completion proof.
        if stage
            .engine
            .install_activation_with_scheduling(alloc::boxed::Box::new(
                move |_now, runlists, copy, schedule| {
                    activation.set_schedule_table(*schedule);
                    activation.set_copy_table(*copy);
                    let moved = activation.poll();
                    if let Some(actual) = activation.runlists() {
                        *runlists = actual;
                    }
                    // ModelOS's own runlist schedule from the priority
                    // table, posted when it differs from the acknowledged one.
                    if let Some(plan) = crate::engine::owner_loop::schedule_plan(schedule, runlists)
                    {
                        activation.post_schedule(&plan);
                    }
                    moved
                },
            ))
            .is_err()
        {
            unreachable!("one activation owner at startup");
        }
        loop {
            // Admission, activation, model Steps and output drainage all
            // advance through this one owner pass.
            let served =
                unsafe { crate::server::stage::pass_once(&mut stage, envelope::role_now_ns()) };
            if served {
                continue;
            }
            core::hint::spin_loop();
        }
    }

    use crate::engine::boot::Owner;

    /// The fault path. A hold on a static keeps two cores from interleaving
    /// the print when both fault at once; the halt is the same either way.
    ///
    /// # Safety
    /// Called from `head.S` with `%rsp` pointing at the pushed frame.
    #[no_mangle]
    pub unsafe extern "C" fn role_fault(frame: *const u64) -> ! {
        static HOLD: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
        while HOLD
            .compare_exchange(
                false,
                true,
                core::sync::atomic::Ordering::Acquire,
                core::sync::atomic::Ordering::Relaxed,
            )
            .is_err()
        {
            core::hint::spin_loop();
        }
        let vector = core::ptr::read_volatile(frame.add(FRAME_VECTOR));
        let rip = core::ptr::read_volatile(frame.add(FRAME_RIP));
        let cr2: u64;
        core::arch::asm!("mov {}, cr2", out(reg) cr2, options(nomem, nostack, preserves_flags));
        puts(c"ROLE_EXCEPTION vector/error/rip/cr2=");
        envelope::role_hex(vector);
        envelope::role_hex(rip);
        envelope::role_hex(cr2);
        puts(c" halted\n");
        HOLD.store(false, core::sync::atomic::Ordering::Release);
        loop {
            core::arch::asm!("cli", "hlt", options(nomem, nostack, preserves_flags));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usable_bytes_sums_only_what_it_is_given() {
        let map = [
            Range {
                start: 0x100000,
                bytes: 0x1000,
            },
            Range {
                start: 0x200000,
                bytes: 0x2000,
            },
        ];
        assert_eq!(usable_bytes(&map), 0x3000);
        assert_eq!(usable_bytes(&[]), 0);
    }

    #[test]
    fn usable_bytes_saturates_rather_than_wraps() {
        let map = [
            Range {
                start: 0,
                bytes: u64::MAX,
            },
            Range {
                start: 0,
                bytes: 0x1000,
            },
        ];
        assert_eq!(usable_bytes(&map), u64::MAX);
    }

    #[test]
    fn the_zero_page_offsets_are_the_ones_linux_fixes() {
        // 0x2d0 is where boot_params puts e820_table and 0x1e8 its count;
        // both are part of the boot protocol, so a change here is a bug.
        assert_eq!(zero_page::E820_ENTRIES, 0x1e8);
        assert_eq!(zero_page::E820_TABLE, 0x2d0);
        assert_eq!(zero_page::E820_STRIDE, 20);
    }
}
