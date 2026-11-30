// SPDX-License-Identifier: MIT
//! Original cubin entry resources and constant-bank binding. Direct Rust
//! slices replace the retired C pointer/count and model-owner wrappers.
use super::{
    cubin::{Cubin, Kernel},
    launch::ConstantBank,
    Error, Result,
};
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct DriverWindows {
    pub shared: u64,
    pub local: u64,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Prepared {
    pub program: u64,
    pub image_bytes: usize,
    pub constant0_bytes: usize,
    pub code_bytes: u32,
    pub registers: u32,
    pub barriers: u32,
    pub shared_section_bytes: u32,
    pub local_bytes: u32,
    pub parameter_base: u32,
    pub parameter_bytes: u32,
    pub constants: [ConstantBank; 8],
}
/// Constant bank 0 an entry needs: its declared bank, at least covering its
/// parameters. The registry's `Prepared::constant0_bytes` and the activation's
/// layout before Code (`Code::largest_constant_bank`) both read it here.
pub fn constant0_bytes(k: &Kernel<'_>) -> Result<usize> {
    Ok(k.constant(0)?
        .size
        .max(k.parameter_base as usize + k.parameter_bytes as usize))
}
/// The same descriptor over a module bound **in place**, where every
/// address is the module's own file offset rather than its loaded-image
/// layout. Both are the same numbers for a module that was uploaded; they
/// differ wherever a section's alignment moved it (`Cubin::file_offset`).
fn describe_in_place(
    c: Cubin<'_>,
    k: Kernel<'_>,
    program_va: u64,
    constant_va: u64,
) -> Result<Prepared> {
    let constant0_bytes = constant0_bytes(&k)?;
    let mut constants = [ConstantBank::default(); 8];
    constants[0] = ConstantBank {
        address: constant_va,
        bytes: u32::try_from(constant0_bytes).map_err(|_| Error::Bounds)?,
    };
    for (i, b) in constants.iter_mut().enumerate().skip(1) {
        match k.constant(i) {
            Ok(section) => {
                *b = ConstantBank {
                    address: program_va
                        .checked_add(c.file_offset(section)? as u64)
                        .ok_or(Error::Bounds)?,
                    bytes: u32::try_from(section.size).map_err(|_| Error::Bounds)?,
                }
            }
            Err(Error::Missing) => {}
            Err(e) => return Err(e),
        }
    }
    let mut prepared = describe(c, k, program_va, constant_va)?;
    prepared.program = program_va
        .checked_add(k.program_file_offset()? as u64)
        .ok_or(Error::Bounds)?;
    prepared.constants = constants;
    Ok(prepared)
}
fn describe(c: Cubin<'_>, k: Kernel<'_>, program_va: u64, constant_va: u64) -> Result<Prepared> {
    let constant0_bytes = constant0_bytes(&k)?;
    let mut constants = [ConstantBank::default(); 8];
    constants[0] = ConstantBank {
        address: constant_va,
        bytes: u32::try_from(constant0_bytes).map_err(|_| Error::Bounds)?,
    };
    for (i, b) in constants.iter_mut().enumerate().skip(1) {
        match k.constant(i) {
            Ok(section) => {
                *b = ConstantBank {
                    address: program_va
                        .checked_add(c.section_offset(section.index)? as u64)
                        .ok_or(Error::Bounds)?,
                    bytes: u32::try_from(section.size).map_err(|_| Error::Bounds)?,
                }
            }
            Err(Error::Missing) => {}
            Err(e) => return Err(e),
        }
    }
    Ok(Prepared {
        program: program_va
            .checked_add(k.program_offset()? as u64)
            .ok_or(Error::Bounds)?,
        image_bytes: c.image_bytes()?,
        constant0_bytes,
        code_bytes: u32::try_from(k.text.size - k.entry_offset).map_err(|_| Error::Bounds)?,
        registers: k.registers,
        barriers: k.barriers,
        shared_section_bytes: u32::try_from(k.shared_section_bytes).map_err(|_| Error::Bounds)?,
        local_bytes: k.local_bytes,
        parameter_base: k.parameter_base as u32,
        parameter_bytes: k.parameter_bytes as u32,
        constants,
    })
}
fn driver_bank(
    bank: &mut [u8],
    constant_va: u64,
    parameter_base: u32,
    parameter_bytes: u32,
    windows: &DriverWindows,
) -> Result<()> {
    if bank.len() < 0x380 || constant_va & 63 != 0 {
        return Err(Error::Invalid);
    }
    let parameter_begin = constant_va
        .checked_add(parameter_base as u64)
        .ok_or(Error::Bounds)?;
    let parameter_end = parameter_begin
        .checked_add(parameter_bytes as u64)
        .ok_or(Error::Bounds)?;
    if parameter_end >= 1 << 57 {
        return Err(Error::Bounds);
    }
    // SM120 grid-constant TMA readers take the global CB0 address here.
    // Original nvjet loads this pointer then adds its inline descriptor's
    // absolute constant-bank offset (0x400/0x440). Rebinding moves both.
    bank[0x110..0x118].copy_from_slice(&constant_va.to_le_bytes());
    bank[0x348..0x350].copy_from_slice(&parameter_begin.to_le_bytes());
    bank[0x350..0x358].copy_from_slice(&parameter_end.to_le_bytes());
    bank[0x358..0x360].fill(0); // witnessed flat global-memory descriptor
    bank[0x2f0..0x2f8].copy_from_slice(&windows.shared.to_le_bytes());
    bank[0x2f8..0x300].copy_from_slice(&windows.local.to_le_bytes());
    // Generated Launch QMDs use one CTA per cluster. CUTLASS's original
    // SM120 cluster builtins index these primary/fallback ABI slots with
    // SR_CgaSize (base 0x2a0, stride -0xa0). Its scheduler reads integer
    // dimensions and f32 reciprocals even for a single-CTA cluster. Leaving
    // them zero does not describe that launch. These 48 live bytes match
    // original CUDA driver controls; no opaque driver pointers are copied.
    for at in [0x200, 0x2a0] {
        for axis in 0..3 {
            bank[at + axis * 4..at + axis * 4 + 4].copy_from_slice(&1u32.to_le_bytes());
            bank[at + 16 + axis * 4..at + 20 + axis * 4]
                .copy_from_slice(&1f32.to_bits().to_le_bytes());
        }
    }
    bank[0x37c..0x380].copy_from_slice(&0xfffdc0u32.to_le_bytes());
    Ok(())
}
pub fn rebind(
    p: &Prepared,
    constant_va: u64,
    bank: &mut [u8],
    data: &[u8],
    windows: &DriverWindows,
) -> Result<Prepared> {
    let begin = p.parameter_base as usize;
    let end = begin
        .checked_add(p.parameter_bytes as usize)
        .ok_or(Error::Bounds)?;
    if begin < 0x380
        || end > p.constant0_bytes
        || p.constant0_bytes > bank.len()
        || p.constant0_bytes > 131056
        || data.len() != p.parameter_bytes as usize
        || constant_va == 0
        || constant_va & 63 != 0
        || constant_va
            .checked_add(p.constant0_bytes as u64)
            .is_none_or(|n| n > 1 << 57)
    {
        return Err(Error::Bounds);
    }
    // Validate pointer arithmetic before changing any caller staging bytes.
    let parameter_end = constant_va.checked_add(end as u64).ok_or(Error::Bounds)?;
    if parameter_end >= 1 << 57 {
        return Err(Error::Bounds);
    }
    bank[begin..end].copy_from_slice(data);
    driver_bank(
        bank,
        constant_va,
        p.parameter_base,
        p.parameter_bytes,
        windows,
    )?;
    let mut out = *p;
    out.constants[0].address = constant_va;
    Ok(out)
}

/// The module's base and extent inside its code owner.
///
/// The alignment this checks is the one the descriptor itself needs:
/// `launch::qmd_bound` refuses `program & 127 != 0`, and the program it
/// encodes is `base + kernel.program_offset()`. A native Image uploads every
/// module at offset 0 of its own staging, so its base is page aligned and
/// either gate passes; a graph Image's banks place module bodies at the
/// offsets the plan read them to, which are sector aligned, not page
/// aligned. Checking the base at 4096 refused those bodies for a reason the
/// hardware does not impose, so `template` checks the encoded program
/// address at the descriptor's own 128 bytes instead.
/// Where the last `template` refusal happened and the numbers it compared.
pub static ENTRY_SITE: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
pub static ENTRY_LEFT: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
pub static ENTRY_RIGHT: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
fn note(site: u64, left: u64, right: u64) {
    use core::sync::atomic::Ordering::Relaxed;
    ENTRY_SITE.store(site, Relaxed);
    ENTRY_LEFT.store(left, Relaxed);
    ENTRY_RIGHT.store(right, Relaxed);
}
fn program_range(c: Cubin<'_>, base: u64) -> Result<()> {
    if base == 0 {
        note(1, base, 0);
        return Err(Error::Bounds);
    }
    let bytes = c.image_bytes()? as u64;
    if base.checked_add(bytes).is_none_or(|end| end > 1 << 57) {
        note(2, base, bytes);
        return Err(Error::Bounds);
    }
    Ok(())
}
/// Resource sizes are queried before the owner reserves charged backing.
/// Program/constant addresses in this result are image-relative, not live VAs.
pub fn requirements(c: Cubin<'_>, name: &str) -> Result<Prepared> {
    describe(c, c.kernel(name)?, 0, 0)
}
/// Build an immutable zero-parameter entry template in unpublished staging.
pub fn template(
    c: Cubin<'_>,
    name: &str,
    program_va: u64,
    constant_va: u64,
    bank: &mut [u8],
    windows: &DriverWindows,
) -> Result<Prepared> {
    assemble(c, name, program_va, constant_va, bank, windows, describe)
}
/// The same template over a module bound where it lies, with no upload.
///
/// A graph Image's arena holds the module's own file bytes, so every
/// address the descriptor carries is a file offset; an uploaded module's
/// addresses are its laid-out image's. `template` is the uploaded case.
pub fn template_in_place(
    c: Cubin<'_>,
    name: &str,
    program_va: u64,
    constant_va: u64,
    bank: &mut [u8],
    windows: &DriverWindows,
) -> Result<Prepared> {
    assemble(
        c,
        name,
        program_va,
        constant_va,
        bank,
        windows,
        describe_in_place,
    )
}
fn assemble(
    c: Cubin<'_>,
    name: &str,
    program_va: u64,
    constant_va: u64,
    bank: &mut [u8],
    windows: &DriverWindows,
    describe: fn(Cubin<'_>, Kernel<'_>, u64, u64) -> Result<Prepared>,
) -> Result<Prepared> {
    program_range(c, program_va)?;
    let k = c.kernel(name)?;
    let prepared = describe(c, k, program_va, constant_va).inspect_err(|_| {
        note(3, program_va, constant_va);
    })?;
    // The address the descriptor will carry, at the descriptor's own
    // granularity (`launch::qmd_bound`). A distinct class, because a module
    // placed inside a shared bank can have a base that is only 16 aligned
    // (measured on the shipped Image: 112, 48, 80 mod 128), so this refusal
    // is what says whether the body's own `.text` offset compensates.
    if prepared.program & 127 != 0 {
        note(6, prepared.program, 128);
        return Err(Error::Arguments);
    }
    if constant_va == 0
        || constant_va & 63 != 0
        || constant_va
            .checked_add(prepared.constant0_bytes as u64)
            .is_none_or(|end| end > 1 << 57)
    {
        note(4, constant_va, prepared.constant0_bytes as u64);
        return Err(Error::Bounds);
    }
    k.constant_template(bank)
        .inspect_err(|_| note(5, constant_va, bank.len() as u64))?;
    for p in k.parameters() {
        let p = p?;
        let begin = k.parameter_base as usize + p.offset as usize;
        bank[begin..begin + p.bytes as usize].fill(0);
    }
    driver_bank(
        bank,
        constant_va,
        k.parameter_base as u32,
        k.parameter_bytes as u32,
        windows,
    )?;
    Ok(prepared)
}
/// Bind fresh semantic arguments to an already loaded original module.
/// The owner publishes staging only after success and retains every operand
/// through its actual channel release. This function posts no work.
pub fn bind(
    c: Cubin<'_>,
    name: &str,
    program_va: u64,
    constant_va: u64,
    bank: &mut [u8],
    args: &[&[u8]],
    windows: &DriverWindows,
) -> Result<Prepared> {
    let prepared = template(c, name, program_va, constant_va, bank, windows)?;
    let k = c.kernel(name)?;
    k.arguments_with(bank, args.len(), |i| {
        args.get(i).copied().ok_or(Error::Arguments)
    })?;
    driver_bank(
        bank,
        constant_va,
        k.parameter_base as u32,
        k.parameter_bytes as u32,
        windows,
    )?;
    Ok(prepared)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn driver_bank_supplies_original_single_cta_cluster_builtins() {
        // Original CUDA CB0 live spans, not a synthesized parameter packet.
        // Provenance and the CUTLASS SR_CgaSize def-use chain sit beside it.
        let original = include_bytes!("../../tests/fixtures/cuda-single-cta-cluster.bin");
        let mut bank = [0xa5; 0xc80];
        let windows = DriverWindows {
            shared: 0xb00000000,
            local: 0xa00000000,
        };
        driver_bank(&mut bank, 0xeb4b2700, 896, 2304, &windows).unwrap();
        for (i, at) in [0x200, 0x210, 0x2a0, 0x2b0].into_iter().enumerate() {
            assert_eq!(&bank[at..at + 12], &original[i * 12..(i + 1) * 12]);
            assert_eq!(
                &bank[at + 12..at + 16],
                &[0xa5; 4],
                "adjacent opaque driver fields stay untouched"
            );
        }
        assert_eq!(
            &bank[896..],
            &[0xa5; 2304],
            "no model parameter is overwritten"
        );
        // CUTLASS indexes either ABI slot by SR_CgaSize. Both describe the
        // generated QMD's single-CTA cluster and its nonzero divisors.
        for cga_size in [0, 1] {
            let at = 0x2a0 - 0xa0 * cga_size;
            let dim = u32::from_le_bytes(bank[at..at + 4].try_into().unwrap());
            let inv = f32::from_bits(u32::from_le_bytes(
                bank[at + 16..at + 20].try_into().unwrap(),
            ));
            assert_eq!(dim, 1);
            assert_eq!((169.0 * inv) as u32, 169);
        }
    }
}
