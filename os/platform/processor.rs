// SPDX-License-Identifier: MIT
//! Processor state the boot installs: the GDT and TSS, the IDT, the local
//! APIC, and bringing the application processors up and parking them.
//!
//! This is `role_core_init` and `role_start_aps` from the C envelope, written
//! here because the C is out of the tree. The order and the constants are the
//! ones the C used: the kernel's own segments and a 64-bit code segment, an
//! IDT whose every vector is the fault stub and whose wake/spurious vectors
//! are the assembly handlers, and APs woken one at a time by their INIT and
//! two SIPIs, each park in `role_ap_entry` waiting for a mailbox command.
//!
//! Nothing here allocates, and nothing here is re-entrant: the booting core
//! runs it once, before the owner loop starts.

use crate::platform::envelope;
use core::sync::atomic::{AtomicU32, Ordering};

/// How long one idle mailbox wait may sleep, in TSC ticks: the same bound a
/// row worker uses, about 50 microseconds at 3 GHz.
const IDLE_CYCLES: u32 = 150_000;
/// Cores this runtime will start. A bound, not a layout: `role_cpus` grows as
/// each AP answers.
pub const MAX_CPUS: usize = 32;
/// One 2 MiB AP stack per core, as the C had, so the AP's own frames and any
/// worker it runs have room without a heap.
const AP_STACK: usize = 512 * 1024;
/// One fault stack per core: 8 KiB is what the C reserved for an exception
/// frame and the print that follows it.
const FAULT_STACK: usize = 8 * 1024;
/// The AP trampoline is copied below 1 MiB and entered in real mode, so its
/// address is fixed by the CPU, not chosen here.
const TRAMPOLINE: u64 = 0x8000;
/// The SIPI handoff words, in the same page as the trampoline.
const HANDOFF_CR3: u64 = 0x8f00;
const HANDOFF_STACK: u64 = 0x8f08;
const HANDOFF_ENTRY: u64 = 0x8f10;
const HANDOFF_SLOT: u64 = 0x8f18;
/// The local APIC, reached through the direct map.
const LAPIC: u64 = 0xfee0_0000;
/// Its registers, by the offsets the C used.
const LAPIC_ID: u64 = 0x20;
const LAPIC_SPURIOUS: u64 = 0xf0;
const LAPIC_ICR_LOW: u64 = 0x300;
const LAPIC_ICR_HIGH: u64 = 0x310;
/// The TSC deadline timer's registers.
const LAPIC_LVT_TIMER: u64 = 0x320;
const LAPIC_INITIAL_COUNT: u64 = 0x380;
const LAPIC_DIVIDE: u64 = 0x3e0;
const LAPIC_CURRENT_COUNT: u64 = 0x390;
/// The direct map base; `role_va` in the C was this plus the physical address.
const DIRECT: u64 = 0xffff_8880_0000_0000;

/// The flat segments and the code segment the boot switches to. Indices are
/// the selectors: 8 kernel code, 16 kernel data, 24 the TSS, as the C used.
const KERNEL_CS: u16 = 8;
const KERNEL_DS: u16 = 16;
const TSS_SELECTOR: u16 = 24;

/// A 64-bit task state segment, only for its IST stacks and its I/O map base.
#[repr(C, packed)]
struct Tss {
    reserved: u32,
    rsp: [u64; 3],
    reserved2: u64,
    ist: [u64; 7],
    reserved3: u64,
    reserved4: u16,
    iomap: u16,
}

/// One IDT gate: offset, selector, IST index, type/attributes.
#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Gate {
    low: u16,
    selector: u16,
    ist: u8,
    kind: u8,
    middle: u16,
    high: u32,
    zero: u32,
}

const GATE_EMPTY: Gate = Gate {
    low: 0,
    selector: 0,
    ist: 0,
    kind: 0,
    middle: 0,
    high: 0,
    zero: 0,
};

/// A descriptor-table register, as `lgdt`/`lidt` read it.
#[repr(C, packed)]
struct TableRegister {
    limit: u16,
    base: u64,
}

/// One core's GDT: null, kernel code, kernel data, TSS low, TSS high.
static mut GDT: [[u64; 5]; MAX_CPUS] = [[0; 5]; MAX_CPUS];
static mut TSS: [Tss; MAX_CPUS] = [const {
    Tss {
        reserved: 0,
        rsp: [0; 3],
        reserved2: 0,
        ist: [0; 7],
        reserved3: 0,
        reserved4: 0,
        iomap: 0,
    }
}; MAX_CPUS];
static mut FAULT_STACKS: [[u8; FAULT_STACK]; MAX_CPUS] = [[0; FAULT_STACK]; MAX_CPUS];
static mut AP_STACKS: [[u8; AP_STACK]; MAX_CPUS] = [[0; AP_STACK]; MAX_CPUS];
/// One table for the machine: every core loads the same IDT.
static mut IDT: [Gate; 256] = [GATE_EMPTY; 256];
/// Advance of the TSC deadline timer, in the C's own units: it configured
/// the timer once and left it armed for the role's wakes.
static mut DEADLINE_TIMER: bool = false;

/// The cores that have answered. One until an AP does.
pub static CPUS: AtomicU32 = AtomicU32::new(1);
/// The AP slot that last reported itself up. One AP runs at a time.
static AP_ONLINE: AtomicU32 = AtomicU32::new(0);
/// Set once every AP is in high virtual code and the low alias is gone.
static RELEASED: AtomicU32 = AtomicU32::new(0);
/// Each AP's local APIC id, for the ICR writes that wake it.
static mut APIC_IDS: [u8; MAX_CPUS] = [0; MAX_CPUS];

#[cfg(not(all(feature = "kernel", test)))]
extern "C" {
    /// The CPU's own pointer to the top-level page table, from `head.S`.
    static role_pml4: [u64; 512];
    /// The load delta `head.S` measured.
    static role_phys_delta: u64;
    /// The 16-bit trampoline and its end, from `head.S`.
    static role_ap_begin: u8;
    static role_ap_end: u8;
    /// The two assembly handlers the IDT names.
    fn role_wake_isr();
    fn role_spurious_isr();
    fn role_fault_stubs();
}
/// A host test build owns the same names (`platform::host_stubs`), which
/// exists only where the kernel's own `extern` blocks were skipped.
#[cfg(all(feature = "kernel", test))]
use super::host_stubs::{
    ROLE_AP_BEGIN as role_ap_begin, ROLE_AP_END as role_ap_end,
    ROLE_PHYS_DELTA as role_phys_delta,
};
/// `head.S` declares `role_pml4` as the table itself, so it is reached as a
/// `[u64; 512]`; the stub is the same array inside a page-aligned cell.
#[cfg(all(feature = "kernel", test))]
static mut PML4: [u64; 512] = [0; 512];
#[cfg(all(feature = "kernel", test))]
static role_pml4: &[u64; 512] = unsafe { &*core::ptr::addr_of!(PML4) };
#[cfg(all(feature = "kernel", test))]
use super::host_stubs::{role_fault_stubs, role_spurious_isr, role_wake_isr};

#[inline]
unsafe fn apic(offset: u64) -> *mut u32 {
    (DIRECT + LAPIC + offset) as *mut u32
}

unsafe fn apic_read(offset: u64) -> u32 {
    core::ptr::read_volatile(apic(offset))
}

unsafe fn apic_write(offset: u64, value: u32) {
    core::ptr::write_volatile(apic(offset), value);
}

/// The physical address of a kernel virtual one.
///
/// # Safety
/// `at` must be a kernel virtual address.
unsafe fn physical(at: *const u8) -> u64 {
    let address = at as u64;
    if address >= 0xffff_ffff_8000_0000 {
        address - 0xffff_ffff_8000_0000 + role_phys_delta
    } else {
        address - DIRECT
    }
}

/// Install one gate.
unsafe fn gate(number: usize, target: u64, ist: u8) {
    IDT[number] = Gate {
        low: target as u16,
        selector: KERNEL_CS,
        ist,
        // Present, DPL 0, 64-bit interrupt gate: 0x8e.
        kind: 0x8e,
        middle: (target >> 16) as u16,
        high: (target >> 32) as u32,
        zero: 0,
    };
}

/// `role_core_init`: the state every core needs before it can call Rust.
///
/// `slot` is the core's index in the GDT/TSS/stacks, zero for the boot core.
/// The boot core also builds the IDT, because the APs load the same one.
///
/// # Safety
/// Once per core, on that core, in ring 0 with interrupts off.
#[no_mangle]
pub unsafe extern "C" fn role_core_init(slot: u32) {
    let slot = slot as usize;
    if slot >= MAX_CPUS {
        return;
    }
    if slot == 0 {
        // The deadline timer is a CPU feature, not a device fact.
        let leaf = core::arch::x86_64::__cpuid_count(1, 0);
        DEADLINE_TIMER = leaf.ecx & (1 << 24) != 0;
    }
    let gdt = &mut GDT[slot];
    // Null: the CPU requires it.
    gdt[0] = 0;
    // 64-bit kernel code: present, DPL 0, code, long, 4 KiB granularity.
    gdt[1] = 0x00af_9a00_0000_ffff;
    // Data: present, DPL 0, writable, 4 KiB granularity.
    gdt[2] = 0x00cf_9200_0000_ffff;
    // The TSS: a 16-byte system segment across both entries.
    let tss = &mut TSS[slot];
    tss.ist[0] = (&raw mut FAULT_STACKS[slot] as *mut u8).add(FAULT_STACK) as u64;
    tss.iomap = core::mem::size_of::<Tss>() as u16;
    let base = tss as *mut Tss as u64;
    gdt[3] = 103 | ((base & 0xff_ffff) << 16) | (0x89u64 << 40) | ((base >> 24 & 0xff) << 56);
    gdt[4] = base >> 32;
    let register = TableRegister {
        limit: (core::mem::size_of_val(&*gdt) - 1) as u16,
        base: gdt.as_ptr() as u64,
    };
    core::arch::asm!("lgdt [{}]", in(reg) &register, options(nostack, preserves_flags));
    // Reload the segments through a far return, because `cs` cannot be
    // written any other way.
    // Intel syntax: push the target selector and return address, then a far
    // return, which is the only way `cs` can be loaded.
    // The two pushes below do write the stack, so this block must not claim
    // `nostack`; and the numeric label keeps the far return out of the named
    // label set that `deny(named_asm_labels)` forbids.
    core::arch::asm!(
        "lea rax, [rip + 2f]",
        "push {cs}",
        "push rax",
        "retfq",
        "2:",
        cs = in(reg) KERNEL_CS as u64,
        out("rax") _,
        options(preserves_flags),
    );
    core::arch::asm!(
        "mov ds, {ds:x}",
        "mov es, {ds:x}",
        "mov ss, {ds:x}",
        "ltr ax",
        ds = in(reg) KERNEL_DS,
        in("ax") TSS_SELECTOR,
        options(nostack, preserves_flags),
    );
    if slot == 0 {
        for vector in 0..256 {
            // The C gave every vector the general stub, then replaced the
            // first 32 with the vector-specific ones.
            gate(vector, role_fault_stubs as usize as u64 + 13 * 16, 1);
        }
        for vector in 0..32 {
            gate(
                vector,
                role_fault_stubs as usize as u64 + vector as u64 * 16,
                1,
            );
        }
        gate(0xf1, role_wake_isr as usize as u64, 0);
        gate(0xff, role_spurious_isr as usize as u64, 0);
    }
    let idt = TableRegister {
        limit: (core::mem::size_of_val(&*core::ptr::addr_of!(IDT)) - 1) as u16,
        base: core::ptr::addr_of!(IDT) as u64,
    };
    core::arch::asm!("lidt [{}]", in(reg) &idt, options(nostack, preserves_flags));
    // Each fixed role core owns its FPU permanently. Enable YMM before any
    // production CPU Op; there is no task/FPU state to save or restore.
    crate::engine::enable_role_fpu().expect("CPU lacks the production AVX2 kernel ISA");
    // PAT slot 4 is write-combining, for the GPU's BAR1 aperture, which the
    // direct map reaches with that attribute.
    const PAT_MSR: u32 = 0x277;
    let mut low: u32;
    let mut high: u32;
    core::arch::asm!("rdmsr", in("ecx") PAT_MSR, out("eax") low, out("edx") high);
    high = (high & !0xff) | 1;
    core::arch::asm!("wrmsr", in("ecx") PAT_MSR, in("eax") low, in("edx") high);
    // The APIC is enabled on every core, with its spurious vector at 0xff and
    // the role's wake vector at 0xf1; the boot core owns the timer.
    apic_write(LAPIC_SPURIOUS, 0x1ff);
    apic_write(0x350, if slot != 0 { 0x1_0000 } else { 0x7_0000 });
    apic_write(0x360, 0x400);
    // The text component is built over `std`, whose thread-locals the
    // compiler reaches through `FS:`. One core runs one thread, so `FS` points
    // at the initial values in `.tdata` for the life of the boot; there is no
    // thread switch to move it.
    set_thread_pointer();
}

/// Point `FS` at the Image's thread-local block.
///
/// `IA32_FS_BASE` is the whole of it: Rust's TLS model on x86-64 is one
/// offset from `FS`, so the base is the block's own address. `.tdata` holds
/// the initialized values and `.tbss` the zeroed tail the linker script
/// places after it.
///
/// # Safety
/// Once per core, after the GDT is loaded, before anything touches a
/// thread-local.
unsafe fn set_thread_pointer() {
    extern "C" {
        static __tdata_start: u8;
    }
    const FS_BASE: u32 = 0xc000_0100;
    let base = core::ptr::addr_of!(__tdata_start) as u64;
    core::arch::asm!(
        "wrmsr",
        in("ecx") FS_BASE,
        in("eax") base as u32,
        in("edx") (base >> 32) as u32,
        options(nostack, preserves_flags),
    );
}

/// `role_start_aps`: calibrate the TSC, then wake every other core and park it.
///
/// # Safety
/// Once, on the boot core, after `role_core_init(0)`.
#[no_mangle]
pub unsafe extern "C" fn role_start_aps() {
    calibrate_tsc();
    let madt = match acpi_madt() {
        Some(madt) => madt,
        None => {
            envelope::write_str(c"ROLE_NO_MADT\\n".as_ptr().cast());
            halt();
        }
    };
    // The trampoline runs in real mode below 1 MiB, so it is copied there.
    let begin = &role_ap_begin as *const u8;
    let bytes = (&role_ap_end as *const u8).offset_from(begin) as usize;
    let trampoline = (DIRECT + TRAMPOLINE) as *mut u8;
    core::ptr::copy_nonoverlapping(begin, trampoline, bytes);
    let bsp = (apic_read(LAPIC_ID) >> 24) as u8;
    let mut at = MADT_ENTRIES as u64;
    while at + 2 <= madt.bytes {
        let entry = (DIRECT + madt.address + at) as *const u8;
        let kind = core::ptr::read_volatile(entry);
        let length = core::ptr::read_volatile(entry.add(1)) as u64;
        if length < 2 || at + length > madt.bytes {
            break;
        }
        let flags = core::ptr::read_unaligned(entry.add(4) as *const u32);
        let id = core::ptr::read_volatile(entry.add(3));
        let slot = CPUS.load(Ordering::Acquire);
        if kind == 0 && length >= 8 && flags & 1 != 0 && id != bsp && (slot as usize) < MAX_CPUS {
            APIC_IDS[slot as usize] = id;
            core::ptr::write_volatile(
                (DIRECT + HANDOFF_CR3) as *mut u64,
                physical(role_pml4.as_ptr().cast()),
            );
            let stack = &raw mut AP_STACKS[slot as usize] as *mut u8;
            core::ptr::write_volatile(
                (DIRECT + HANDOFF_STACK) as *mut u64,
                stack.add(AP_STACK) as u64,
            );
            core::ptr::write_volatile(
                (DIRECT + HANDOFF_ENTRY) as *mut u64,
                role_ap_entry as usize as u64,
            );
            core::ptr::write_volatile((DIRECT + HANDOFF_SLOT) as *mut u32, slot);
            core::arch::asm!("mfence", options(nostack, preserves_flags));
            // INIT, then two SIPIs: the sequence the CPU requires, and the
            // delays it asks for between them.
            send_ipi(id, LAPIC_ICR_LOW, 0xc500);
            delay_us(10_000);
            send_ipi(id, LAPIC_ICR_LOW, 0x8500);
            delay_us(200);
            send_ipi(id, LAPIC_ICR_LOW, 0x608);
            delay_us(200);
            let deadline = envelope::tsc() + envelope::ticks_per_second();
            while AP_ONLINE.load(Ordering::Acquire) != slot && envelope::tsc() < deadline {
                core::arch::asm!("pause", options(nomem, nostack, preserves_flags));
            }
            if AP_ONLINE.load(Ordering::Acquire) != slot {
                envelope::write_str(c"ROLE_AP_FAILED\\n".as_ptr().cast());
                halt();
            }
            CPUS.store(slot + 1, Ordering::Release);
            envelope::write_str(c"ROLE_AP parked slot=".as_ptr().cast());
            envelope::role_hex(slot as u64);
            envelope::write_str(c"\\n".as_ptr().cast());
        }
        at += length;
    }
    // Every AP runs high virtual code now, so the boot-only low alias goes.
    core::ptr::write_volatile(role_pml4.as_ptr() as *mut u64, 0);
    core::arch::asm!("mov {}, cr3", in(reg) physical(role_pml4.as_ptr().cast()),
        options(nostack, preserves_flags));
    RELEASED.store(1, Ordering::Release);
}

/// Where the MADT's entry list starts: past its 44-byte fixed header.
const MADT_ENTRIES: u64 = 44;

struct Madt {
    address: u64,
    bytes: u64,
}

/// The SAME checked ACPI finder supplies topology and the live RTC facts.
unsafe fn acpi_madt() -> Option<Madt> {
    let table = super::acpi::find(*b"APIC")?;
    if table.bytes().len() < 44 {
        return None;
    }
    Some(Madt {
        address: table.physical(),
        bytes: table.bytes().len() as u64,
    })
}

/// Send one ICR command to `id`, high half first.
unsafe fn send_ipi(id: u8, register: u64, command: u32) {
    while apic_read(register) & (1 << 12) != 0 {
        core::arch::asm!("pause", options(nomem, nostack, preserves_flags));
    }
    apic_write(LAPIC_ICR_HIGH, (id as u32) << 24);
    apic_write(register, command);
}

/// Spin for a short, bounded time. The PIT and the TSC, not a timer.
unsafe fn delay_us(microseconds: u64) {
    let hz = envelope::ticks_per_second();
    if hz == 0 {
        return;
    }
    let cycles = hz / 1_000_000 * microseconds;
    let start = envelope::tsc();
    while envelope::tsc() - start < cycles {
        core::arch::asm!("pause", options(nomem, nostack, preserves_flags));
    }
}

/// Measure the TSC once against PIT channel 2. The C's sequence: latch the
/// PIT for about 10 ms and count the TSC across it, then scale by 100.
unsafe fn calibrate_tsc() {
    fn outb(port: u16, value: u8) {
        // Safety: port I/O in ring 0.
        unsafe {
            core::arch::asm!("out dx, al", in("dx") port, in("al") value,
                options(nomem, nostack, preserves_flags))
        }
    }
    unsafe fn inb(port: u16) -> u8 {
        let value: u8;
        unsafe {
            core::arch::asm!("in al, dx", out("al") value, in("dx") port,
                options(nomem, nostack, preserves_flags))
        }
        value
    }
    // Gate 2 on, then a one-shot count that runs to zero.
    outb(0x61, (unsafe { inb(0x61) } & !2) | 1);
    outb(0x43, 0xb0);
    outb(0x42, 0x9b);
    outb(0x42, 0x2e);
    let start = envelope::tsc();
    // Bit 5 of port 0x61 clears when the count reaches zero: about 10 ms.
    while unsafe { inb(0x61) } & 32 == 0 {
        core::arch::asm!("pause", options(nomem, nostack, preserves_flags));
    }
    let elapsed = envelope::tsc() - start;
    envelope::set_ticks_per_second(elapsed * 100);
}

/// `role_ap_entry`: what an AP runs after the trampoline jumps to it. It
/// installs its own GDT/TSS/IDT, reports itself up, waits for the release,
/// then services its mailbox for the rest of the boot.
///
/// # Safety
/// Entered by the trampoline with `slot` in `%edi`, on that AP, with the
/// boot core's page tables already loaded.
#[no_mangle]
pub unsafe extern "C" fn role_ap_entry(slot: u32) -> ! {
    role_core_init(slot);
    AP_ONLINE.store(slot, Ordering::Release);
    while RELEASED.load(Ordering::Acquire) == 0 {
        core::arch::asm!("pause", options(nomem, nostack, preserves_flags));
    }
    core::arch::asm!("mov {}, cr3", in(reg) physical(role_pml4.as_ptr().cast()),
        options(nostack, preserves_flags));
    loop {
        mailbox(slot);
    }
}

/// One core's mailbox: a posted command, its completion, and the boundary it
/// belongs to. Shared with the owner via ordinary atomics.
#[repr(C, align(64))]
pub struct Mailbox {
    /// The owner writes a command here; a non-zero value is work to take.
    pub posted: AtomicU32,
    /// The worker writes its result here; the owner polls it, never waits.
    pub done: AtomicU32,
    /// The Step boundary both sides agree the work belongs to.
    pub boundary: u64,
    /// Which Op the command names.
    pub operation: AtomicU32,
    /// Which role the worker runs the Op as, so it picks the same kernels.
    pub role: AtomicU32,
    /// The worker sets this before it parks, so the owner may idle it.
    pub sleeping: AtomicU32,
    /// Guest-physical source of the bytes the Op reads.
    pub source: u64,
    /// Guest-physical destination of the bytes the Op writes.
    pub destination: u64,
    /// Length of the transfer, in bytes.
    pub bytes: u64,
}

static MAILBOX: [Mailbox; MAX_CPUS] = [const {
    Mailbox {
        posted: AtomicU32::new(0),
        done: AtomicU32::new(0),
        boundary: 0,
        operation: AtomicU32::new(0),
        role: AtomicU32::new(0),
        sleeping: AtomicU32::new(0),
        source: 0,
        destination: 0,
        bytes: 0,
    }
}; MAX_CPUS];

// Same atomic generation mechanism used by the real mailbox and CPU tests.
static CACHE_TLB: crate::platform::mmio::fence::Rendezvous<MAX_CPUS> =
    crate::platform::mmio::fence::Rendezvous::new();
/// Every online core acknowledged its actual cache/TLB work for this generation.
/// # Safety
/// BSP/owner only after topology startup; not a model/device completion.
pub unsafe fn cache_tlb_ready() -> bool {
    CACHE_TLB.ready(CPUS.load(Ordering::Acquire) as usize)
}
unsafe fn local_cache_tlb() {
    core::sync::atomic::fence(Ordering::SeqCst);
    // Flush global as well as ordinary translations, as Linux __flush_tlb_all.
    let cr4: u64;
    core::arch::asm!("mov {}, cr4",out(reg)cr4,options(nostack,preserves_flags));
    if cr4 & (1 << 7) != 0 {
        core::arch::asm!("mov cr4, {}",in(reg)(cr4&!(1<<7)),options(nostack,preserves_flags));
        core::arch::asm!("mov cr4, {}",in(reg)cr4,options(nostack,preserves_flags));
    }
    core::arch::asm!("mov cr3, {}",in(reg)physical(role_pml4.as_ptr().cast()),options(nostack,preserves_flags));
    // Primary Linux cpa_flush_all orders all-TLB invalidation then WBINVD.
    core::arch::asm!("wbinvd", options(nostack, preserves_flags));
    core::sync::atomic::fence(Ordering::SeqCst);
}
unsafe fn service_cache_tlb(slot: u32) -> bool {
    let Some(request) = CACHE_TLB.pending(slot as usize).expect("online CPU slot") else {
        return false;
    };
    local_cache_tlb();
    CACHE_TLB
        .acknowledge(slot as usize, request)
        .expect("same current request");
    true
}
/// Actual synchronous privileged cache/TLB rendezvous after CPU PTE writes.
/// No model/device completion is inferred. Timeout leaves ownership uncertain.
/// # Safety
/// BSP only, topology fixed, affected aliases/users quiescent and no concurrent
/// mapper. Caller retains every published table even if an AP fails to reply.
pub unsafe fn cache_tlb_fence() -> crate::resources::Result<()> {
    use crate::resources::Error;
    if !cache_tlb_ready() {
        return Err(Error::Busy);
    }
    let count = CPUS.load(Ordering::Acquire) as usize;
    let hz = envelope::ticks_per_second();
    if count > 1 && hz == 0 {
        return Err(Error::Invalid);
    }
    let request = CACHE_TLB.begin(count)?;
    core::sync::atomic::fence(Ordering::SeqCst);
    local_cache_tlb();
    CACHE_TLB.acknowledge(0, request)?;
    let deadline = envelope::tsc().checked_add(hz).ok_or(Error::Uncertain)?;
    for i in 1..count {
        while apic_read(LAPIC_ICR_LOW) & (1 << 12) != 0 {
            if envelope::tsc() >= deadline {
                return Err(Error::Uncertain);
            }
            core::hint::spin_loop();
        }
        apic_write(LAPIC_ICR_HIGH, (APIC_IDS[i] as u32) << 24);
        apic_write(LAPIC_ICR_LOW, 0xf1);
    }
    while !cache_tlb_ready() {
        if envelope::tsc() >= deadline {
            return Err(Error::Uncertain);
        }
        core::hint::spin_loop();
    }
    Ok(())
}

/// Service one posted command, then wait for the next. The commands are the
/// C's three: change role, copy RAM, and run a function.
unsafe fn mailbox(slot: u32) {
    if service_cache_tlb(slot) {
        return;
    }
    let m = &MAILBOX[slot as usize];
    let posted = m.posted.load(Ordering::Acquire);
    if posted != m.done.load(Ordering::Relaxed) {
        match m.operation.load(Ordering::Relaxed) {
            // Change role: the payload is the new role.
            1 => m.role.store(m.bytes as u32, Ordering::Relaxed),
            // Copy RAM between two physical addresses.
            2 => core::ptr::copy_nonoverlapping(
                (DIRECT + m.source) as *const u8,
                (DIRECT + m.destination) as *mut u8,
                m.bytes as usize,
            ),
            // Run one function on this core.
            3 => {
                let function: extern "C" fn(*mut core::ffi::c_void) =
                    core::mem::transmute(m.source as usize);
                function(m.destination as *mut core::ffi::c_void);
            }
            _ => halt(),
        }
        m.done.store(posted, Ordering::Release);
        return;
    }
    // Idle: publish the intent, then recheck. The owner's post rechecks after
    // its own fence, so neither side can miss the other's store.
    m.sleeping.store(1, Ordering::Release);
    core::sync::atomic::fence(Ordering::SeqCst);
    if m.posted.load(Ordering::Acquire) == m.done.load(Ordering::Relaxed)
        && CACHE_TLB
            .pending(slot as usize)
            .expect("online CPU slot")
            .is_none()
    {
        // The same bounded wait a row worker uses, not `hlt`: one idle
        // algorithm for both cores. It returns on the next command's own
        // store, so a post needs no IPI to be seen, and it returns when the
        // bound expires, so a completion the word does not cover is still
        // noticed. Interrupts stay enabled across it, because the cache/TLB
        // rendezvous arrives as one; a wake inside the wait restarts the
        // wait, which is bounded, and the loop rechecks after it.
        core::arch::asm!("sti", options(nomem, nostack, preserves_flags));
        crate::platform::wait::mos_role_wait_word(
            m.posted.as_ptr().cast_const(),
            m.done.load(Ordering::Relaxed).wrapping_add(1),
            IDLE_CYCLES,
        );
        core::arch::asm!("cli", options(nomem, nostack, preserves_flags));
    }
    m.sleeping.store(0, Ordering::Release);
}

/// Stop this core with interrupts off.
pub fn halt() -> ! {
    loop {
        // Safety: `cli`/`hlt` in ring 0, and the loop has no exit.
        unsafe {
            core::arch::asm!("cli", "hlt", options(nomem, nostack, preserves_flags));
        }
    }
}
