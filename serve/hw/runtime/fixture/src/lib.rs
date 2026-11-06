// SPDX-License-Identifier: MIT
#![no_std]
use modelos_core::memory::{Error, Kind, Location, ObjectMemory, Range, Tier};
use modelos_gpu_memory::{
    kernel::KernelHardware, Hardware, PageTables, PendingMap, PendingUnmap, Quiescent,
};
static mut MEMORY: ObjectMemory<24, 48> = ObjectMemory::new(0x6877);
extern "C" {
    fn m3_gpu_translate(
        root: u64,
        tier: u32,
        va: u64,
        physical: *mut u64,
        aperture: *mut u32,
    ) -> i32;
    fn m3_gpu_cubin_at(va: u64, physical: u64, bytes: u64) -> i32;
}
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    loop {
        core::hint::spin_loop();
    }
}
fn mapped<const T: usize>(
    mut pending: PendingMap<u64>,
    tables: &mut PageTables<T>,
    hw: &mut KernelHardware,
) -> Result<modelos_gpu_memory::Mapping, Error> {
    for _ in 0..1000000 {
        match pending.finish(tables, hw) {
            Ok(m) => return Ok(m),
            Err((Error::Busy, p)) => pending = p,
            Err((e, _)) => return Err(e),
        }
    }
    Err(Error::Uncertain)
}
fn unmapped<const T: usize>(
    mut pending: PendingUnmap<u64>,
    tables: &mut PageTables<T>,
    memory: &mut ObjectMemory<24, 48>,
    hw: &mut KernelHardware,
) -> Result<(), Error> {
    for _ in 0..1000000 {
        match pending.finish(memory, tables, hw) {
            Ok(()) => return Ok(()),
            Err((Error::Busy, p)) => pending = p,
            Err((e, _)) => return Err(e),
        }
    }
    Err(Error::Uncertain)
}
fn check(root: u64, va: u64, expected: u64) -> Result<(), Error> {
    let (mut physical, mut aperture) = (0, 9);
    let status = unsafe { m3_gpu_translate(root, 1, va, &mut physical, &mut aperture) };
    if status != 0 || physical != expected || aperture != 1 {
        return Err(Error::Uncertain);
    }
    Ok(())
}
unsafe fn run(root: u64, pool: u64) -> Result<(), Error> {
    // Called once,after the persistent cubin's release fence. This pool is the
    // unused upper half of its already-owned contiguous2MiB local allocation.
    let memory = &mut *core::ptr::addr_of_mut!(MEMORY);
    memory.add_range(
        Tier::Vram,
        Range {
            address: pool,
            bytes: 1 << 20,
        },
    )?;
    let mut tables = PageTables::<12>::new(
        Location {
            tier: Tier::Vram,
            address: root,
        },
        Range {
            address: 0x4000000,
            bytes: 0x200000,
        },
    )?;
    let mut hw = KernelHardware::new();
    let q = Quiescent::after_work_fence();
    let a = tables.allocate(memory, Kind::KvBlock, 8192, 4096)?;
    let b = tables.allocate(memory, Kind::Expert, 4096, 4096)?;
    let old = memory.get(a)?.location;
    let pending = tables.map(memory, &mut hw, a, 0x4000000, &q)?;
    if memory.free(a) != Err(Error::Busy) {
        return Err(Error::Invalid);
    }
    let binding = mapped(pending, &mut tables, &mut hw)?;
    check(root, 0x4000000, old.address)?;
    check(root, 0x4001000, old.address + 4096)?;
    hw.write(old, 0x1020304050607080)?;
    hw.flush()?;
    if hw.read(old)? != 0x1020304050607080 {
        return Err(Error::Uncertain);
    }
    let pending = tables
        .unmap(memory, &mut hw, binding, &q)
        .map_err(|(e, _)| e)?;
    unmapped(pending, &mut tables, memory, &mut hw)?;
    memory.free(a)?;
    let second = memory.get(b)?.location;
    if second == old {
        return Err(Error::Invalid);
    }
    let binding = mapped(
        tables.map(memory, &mut hw, b, 0x4000000, &q)?,
        &mut tables,
        &mut hw,
    )?;
    check(root, 0x4000000, second.address)?;
    unmapped(
        tables
            .unmap(memory, &mut hw, binding, &q)
            .map_err(|(e, _)| e)?,
        &mut tables,
        memory,
        &mut hw,
    )?;
    memory.free(b)?;
    let program = tables.allocate(memory, Kind::Program, 4096, 4096)?;
    let physical = memory.get(program)?.location.address;
    let binding = mapped(
        tables.map(memory, &mut hw, program, 0x4000000, &q)?,
        &mut tables,
        &mut hw,
    )?;
    check(root, 0x4000000, physical)?;
    // Reuse the checked cubin bytes and launch body. C returns only after
    // its output and release fences;no GPU kernel is written here.
    if m3_gpu_cubin_at(0x4000000, physical, 4096) != 0 {
        return Err(Error::Uncertain);
    }
    unmapped(
        tables
            .unmap(memory, &mut hw, binding, &q)
            .map_err(|(e, _)| e)?,
        &mut tables,
        memory,
        &mut hw,
    )?;
    memory.free(program)?;
    let reused = tables.allocate(memory, Kind::Tensor, 8192, 4096)?;
    if memory.get(reused)?.location != old || memory.get(a) != Err(Error::Stale) {
        return Err(Error::Invalid);
    }
    memory.free(reused)?;
    Ok(())
}
#[no_mangle]
pub unsafe extern "C" fn m3_runtime_objects(root: u64, pool: u64) -> i32 {
    match run(root, pool) {
        Ok(()) => 0,
        Err(Error::Busy) => -16,
        Err(Error::Capacity) => -28,
        Err(Error::Invalid) => -22,
        Err(_) => -5,
    }
}
