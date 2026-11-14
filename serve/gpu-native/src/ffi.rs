// SPDX-License-Identifier: MIT
//! C owner's bridge to the same cubin parser/packer/QMD builder; no second loader.
use crate::gpu::{
    launch::{self, ConstantBank, Launch},
    Cubin, Error, Kernel, Result,
};
use core::{ptr, slice};
#[repr(C)]
pub struct Argument {
    pub data: *const u8,
    pub bytes: usize,
}
#[repr(C)]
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
    pub shared_section_bytes: u32,
    pub local_bytes: u32,
    pub parameter_base: u32,
    pub parameter_bytes: u32,
    pub constants: [ConstantBank; 8],
}
fn describe(c: Cubin<'_>, k: Kernel<'_>, program_va: u64, constant_va: u64) -> Result<Prepared> {
    let constant0_bytes = k.constant(0)?.size.max(k.parameter_base as usize + k.parameter_bytes as usize);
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
        shared_section_bytes: u32::try_from(k.shared_section_bytes).map_err(|_| Error::Bounds)?,
        local_bytes: k.local_bytes,
        parameter_base: k.parameter_base as u32,
        parameter_bytes: k.parameter_bytes as u32,
        constants,
    })
}
/// Query allocation extents before allocating owner objects. Program and other
/// constant addresses in this result are image-relative offsets, not mappings.
/// # Safety
/// Input/name are immutable valid regions and out is aligned, writable/disjoint.
#[no_mangle]
pub unsafe extern "C" fn mos_native_requirements(
    cubin: *const u8,
    cubin_bytes: usize,
    name: *const u8,
    name_bytes: usize,
    out: *mut Prepared,
) -> i32 {
    status((|| {
        if out.is_null() {
            return Err(Error::Invalid);
        }
        let c = Cubin::parse(unsafe { input(cubin, cubin_bytes)? })?;
        let name = core::str::from_utf8(unsafe { input(name, name_bytes)? })
            .map_err(|_| Error::Invalid)?;
        let k = c.kernel(name)?;
        let result = describe(c, k, 0, 0)?;
        unsafe { ptr::write(out, result) };
        Ok(())
    })())
}
fn status(result: Result<()>) -> i32 {
    match result {
        Ok(()) => 0,
        Err(Error::Busy) => -11,
        Err(Error::Unsupported) => -95,
        Err(Error::Missing) => -2,
        Err(Error::Bounds) => -28,
        Err(_) => -22,
    }
}
unsafe fn input<'a>(p: *const u8, n: usize) -> Result<&'a [u8]> {
    if p.is_null() || n > isize::MAX as usize {
        return Err(Error::Invalid);
    }
    Ok(unsafe { slice::from_raw_parts(p, n) })
}
unsafe fn output<'a>(p: *mut u8, n: usize) -> Result<&'a mut [u8]> {
    if p.is_null() || n > isize::MAX as usize {
        return Err(Error::Invalid);
    }
    Ok(unsafe { slice::from_raw_parts_mut(p, n) })
}
fn program_range(c: Cubin<'_>, base: u64) -> Result<()> {
    if base == 0
        || base & 4095 != 0
        || base
            .checked_add(c.image_bytes()? as u64)
            .is_none_or(|end| end > 1 << 57)
    {
        return Err(Error::Bounds);
    }
    Ok(())
}
// The private implementation mirrors the public C binder's argument list.
#[allow(clippy::too_many_arguments)]
unsafe fn pack(
    c: Cubin<'_>,
    k: Kernel<'_>,
    program_va: u64,
    constant_va: u64,
    constant0: *mut u8,
    constant_capacity: usize,
    args: *const Argument,
    argc: usize,
    windows: *const DriverWindows,
    prepared: *mut Prepared,
) -> Result<()> {
    if (argc != 0 && args.is_null())
        || windows.is_null()
        || prepared.is_null()
        || argc > isize::MAX as usize / core::mem::size_of::<Argument>()
        || constant_va & 63 != 0
        || constant_va >= 1 << 57
    {
        return Err(Error::Invalid);
    }
    program_range(c, program_va)?;
    let args = if argc == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(args, argc) }
    };
    let bank = unsafe { output(constant0, constant_capacity)? };
    let constant0_bytes = k.arguments_with(bank, args.len(), |i| {
        let a = args.get(i).ok_or(Error::Arguments)?;
        unsafe { input(a.data, a.bytes) }
    })?;
    if constant0_bytes < 0x380 {
        return Err(Error::Invalid);
    }
    driver_bank(
        bank,
        constant_va,
        k.parameter_base as u32,
        k.parameter_bytes as u32,
        unsafe { &*windows },
    )?;
    let out = describe(c, k, program_va, constant_va)?;
    if out.constant0_bytes != constant0_bytes {
        return Err(Error::Invalid);
    }
    unsafe { ptr::write(prepared, out) };
    Ok(())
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
    bank[0x348..0x350].copy_from_slice(&parameter_begin.to_le_bytes());
    bank[0x350..0x358].copy_from_slice(&parameter_end.to_le_bytes());
    bank[0x358..0x360].fill(0); // witnessed flat global-memory descriptor
    bank[0x2f0..0x2f8].copy_from_slice(&windows.shared.to_le_bytes());
    bank[0x2f8..0x300].copy_from_slice(&windows.local.to_le_bytes());
    bank[0x37c..0x380].copy_from_slice(&0xfffdc0u32.to_le_bytes());
    Ok(())
}

/// # Safety
/// Same ownership and staging requirements as mos_native_bind. The owner
/// keeps the loaded module and immutable template alive. No argument values
/// are cached: this builds a zero-parameter template once per loaded entry.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn mos_native_entry_template(
    cubin: *const u8,
    cubin_bytes: usize,
    entry: *const u8,
    entry_bytes: usize,
    program_va: u64,
    constant_va: u64,
    constant0: *mut u8,
    constant_capacity: usize,
    windows: *const DriverWindows,
    prepared: *mut Prepared,
) -> i32 {
    status((|| {
        let c = Cubin::parse(unsafe { input(cubin, cubin_bytes)? })?;
        let name = core::str::from_utf8(unsafe { input(entry, entry_bytes)? })
            .map_err(|_| Error::Invalid)?;
        let k = c.kernel(name)?;
        if windows.is_null() || prepared.is_null() {
            return Err(Error::Invalid);
        }
        program_range(c, program_va)?;
        let bank = unsafe { output(constant0, constant_capacity)? };
        k.constant_template(bank)?;
        for parameter in k.parameters() {
            let parameter = parameter?;
            let begin = k.parameter_base as usize + parameter.offset as usize;
            bank[begin..begin + parameter.bytes as usize].fill(0);
        }
        driver_bank(bank, constant_va, k.parameter_base as u32,
                    k.parameter_bytes as u32, unsafe { &*windows })?;
        unsafe { ptr::write(prepared, describe(c, k, program_va, constant_va)?) };
        Ok(())
    })())
}

pub(crate) fn rebind(p: &Prepared, constant_va: u64, bank: &mut [u8],
                     data: &[u8], windows: &DriverWindows) -> Result<Prepared> {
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

/// # Safety
/// prototype is the owner-held descriptor returned by entry_template. bank
/// contains that immutable constant template and is writable for capacity
/// bytes. parameters is a fresh semantic factory's flat ABI block (including
/// zero padding), exactly parameter_bytes long. All buffers/descriptors are
/// valid, aligned and disjoint. Retain every referenced object through its
/// real GPU fence. No ELF reload, graph, object placement or post occurs here.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn mos_native_rebind(
    prototype: *const Prepared,
    constant_va: u64,
    bank: *mut u8,
    capacity: usize,
    parameters: *const u8,
    parameter_bytes: usize,
    windows: *const DriverWindows,
    prepared: *mut Prepared,
) -> i32 {
    status((|| {
        if prototype.is_null() || windows.is_null() || prepared.is_null() {
            return Err(Error::Invalid);
        }
        let out=rebind(unsafe { &*prototype },constant_va,
            unsafe { output(bank,capacity)? },unsafe { input(parameters,parameter_bytes)? },
            unsafe { &*windows })?;
        unsafe { ptr::write(prepared,out) };
        Ok(())
    })())
}

#[repr(C)]
pub struct Symbol {
    pub name: *const u8,
    pub name_bytes: usize,
    pub address: u64,
}
unsafe fn symbols<'a>(p: *const Symbol, count: usize) -> Result<&'a [Symbol]> {
    if count == 0 {
        return Ok(&[]);
    }
    if p.is_null() || count > isize::MAX as usize / core::mem::size_of::<Symbol>() {
        return Err(Error::Invalid);
    }
    let values = unsafe { slice::from_raw_parts(p, count) };
    for value in values {
        if value.address == 0
            || value.address & 15 != 0
            || value.address >= 1 << 57
        {
            return Err(Error::Invalid);
        }
        let name = unsafe { input(value.name, value.name_bytes)? };
        core::str::from_utf8(name).map_err(|_| Error::Invalid)?;
    }
    Ok(values)
}

/// # Safety
/// Immutable valid cubin bytes; bytes points to aligned writable size_t.
#[no_mangle]
pub unsafe extern "C" fn mos_native_module_bytes(
    cubin: *const u8,
    cubin_bytes: usize,
    bytes: *mut usize,
) -> i32 {
    status((|| {
        if bytes.is_null() {
            return Err(Error::Invalid);
        }
        let count = Cubin::parse(unsafe { input(cubin, cubin_bytes)? })?.image_bytes()?;
        unsafe { ptr::write(bytes, count) };
        Ok(())
    })())
}
/// # Safety
/// Inputs are immutable valid regions; offset is aligned writable storage.
/// Returns a module-relative function offset, not an already-owned GPU VA.
#[no_mangle]
pub unsafe extern "C" fn mos_native_function_offset(
    cubin: *const u8,
    cubin_bytes: usize,
    name: *const u8,
    name_bytes: usize,
    offset: *mut usize,
) -> i32 {
    status((|| {
        if offset.is_null() {
            return Err(Error::Invalid);
        }
        let c = Cubin::parse(unsafe { input(cubin, cubin_bytes)? })?;
        let name = core::str::from_utf8(unsafe { input(name, name_bytes)? })
            .map_err(|_| Error::Invalid)?;
        let value = c.function_offset(name)?;
        unsafe { ptr::write(offset, value) };
        Ok(())
    })())
}
/// Load a module ONCE; every subsequent launch binds fresh arguments below.
/// # Safety
/// Inputs/output are valid disjoint regions. Every external address names a
/// real owner-loaded device function, whose mapping remains leased through
/// ALL dependent launches. Bindings are ordered: the first matching name is
/// used, as in the loader's existing lookup. A guessed address or success stub is not admitted
/// by this contract. Partial staging writes on error must never be published.
#[no_mangle]
pub unsafe extern "C" fn mos_native_load(
    cubin: *const u8,
    cubin_bytes: usize,
    program_va: u64,
    image: *mut u8,
    image_capacity: usize,
    bindings: *const Symbol,
    count: usize,
) -> i32 {
    status((|| {
        let c = Cubin::parse(unsafe { input(cubin, cubin_bytes)? })?;
        program_range(c, program_va)?;
        let bindings = unsafe { symbols(bindings, count)? };
        c.load_with(
            unsafe { output(image, image_capacity)? },
            program_va,
            |name| {
                bindings.iter().find_map(|s| {
                    let bytes = unsafe { input(s.name, s.name_bytes).ok()? };
                    (bytes == name.as_bytes()).then_some(s.address)
                })
            },
        )
    })())
}
/// Bind live arguments to an already owner-loaded module; no code reload.
/// # Safety
/// Inputs/output are valid and disjoint with declared alignment. The module
/// and external functions remain mapped at their original VAs, under leases.
/// Publish the bank only on success, then retain it through the actual fence.
#[no_mangle]
pub unsafe extern "C" fn mos_native_bind(
    cubin: *const u8,
    cubin_bytes: usize,
    name: *const u8,
    name_bytes: usize,
    program_va: u64,
    constant_va: u64,
    constant0: *mut u8,
    constant_capacity: usize,
    args: *const Argument,
    argc: usize,
    windows: *const DriverWindows,
    prepared: *mut Prepared,
) -> i32 {
    status((|| {
        let c = Cubin::parse(unsafe { input(cubin, cubin_bytes)? })?;
        let name = core::str::from_utf8(unsafe { input(name, name_bytes)? })
            .map_err(|_| Error::Invalid)?;
        let k = c.kernel(name)?;
        unsafe {
            pack(
                c,
                k,
                program_va,
                constant_va,
                constant0,
                constant_capacity,
                args,
                argc,
                windows,
                prepared,
            )
        }
    })())
}
/// Convenience adapter over the SAME loader/binder for simple components.
/// # Safety
/// All pointers describe valid, disjoint caller-owned regions. Data remains
/// immutable; GPU objects stay leased. No output is published before success.
#[no_mangle]
pub unsafe extern "C" fn mos_native_prepare(
    cubin: *const u8,
    cubin_bytes: usize,
    name: *const u8,
    name_bytes: usize,
    program_va: u64,
    image: *mut u8,
    image_capacity: usize,
    constant_va: u64,
    constant0: *mut u8,
    constant_capacity: usize,
    args: *const Argument,
    argc: usize,
    windows: *const DriverWindows,
    prepared: *mut Prepared,
) -> i32 {
    status((|| {
        let c = Cubin::parse(unsafe { input(cubin, cubin_bytes)? })?;
        let name = core::str::from_utf8(unsafe { input(name, name_bytes)? })
            .map_err(|_| Error::Invalid)?;
        let k = c.kernel(name)?;
        program_range(c, program_va)?;
        c.load(unsafe { output(image, image_capacity)? }, program_va)?;
        unsafe {
            pack(
                c,
                k,
                program_va,
                constant_va,
                constant0,
                constant_capacity,
                args,
                argc,
                windows,
                prepared,
            )
        }
    })())
}
/// # Safety
/// launch is a valid aligned Launch pointer, qmd points to at least 96 writable
/// u32s, constant0 is writable, and these regions do not overlap. Geometry is
/// written to bank 0 and QMD from the same Launch. Publish both before posting.
#[no_mangle]
pub unsafe extern "C" fn mos_native_qmd(
    config: *const Launch,
    qmd: *mut u32,
    constant0: *mut u8,
    constant0_bytes: usize,
) -> i32 {
    status((|| {
        if config.is_null() || qmd.is_null() {
            return Err(Error::Invalid);
        }
        let config = unsafe { &*config };
        let words = launch::qmd(config)?;
        let bank = unsafe { output(constant0, constant0_bytes)? };
        launch::constant_geometry(bank, config)?;
        unsafe { ptr::copy_nonoverlapping(words.as_ptr(), qmd, words.len()) };
        Ok(())
    })())
}

/// # Safety
/// prototype names 96 immutable words from mos_native_qmd(), never a live or
/// chained descriptor. Programs/resources and all banks except bank0 retain
/// their original leases. prototype, qmd (96 writable words), and constant0
/// (constant0_bytes writable bytes) are valid/aligned/disjoint owner regions.
#[no_mangle]
pub unsafe extern "C" fn mos_native_qmd_reuse(
    prototype: *const u32, bank0: u64, release: u32, qmd: *mut u32,
    constant0: *mut u8, constant0_bytes: usize,
) -> i32 {
    status((|| {
        if prototype.is_null() || qmd.is_null() { return Err(Error::Invalid); }
        let a=(prototype as usize).checked_add(384).ok_or(Error::Bounds)?;
        let b=(qmd as usize).checked_add(384).ok_or(Error::Bounds)?;
        if (prototype as usize)<b && (qmd as usize)<a { return Err(Error::Invalid); }
        let bank=unsafe {output(constant0,constant0_bytes)?};
        let words=launch::reuse(unsafe {&*prototype.cast::<[u32;96]>()},bank0,release,bank)?;
        unsafe {ptr::copy_nonoverlapping(words.as_ptr(),qmd,96)};
        Ok(())
    })())
}

/// # Safety
/// qmd names 96 writable u32s in unpublished owner staging. The caller owns
/// the consumer QMD at the aligned GPU VA and retains both descriptors,
/// programs and bindings until the tail's real GPU release. dependent is a
/// disjoint 96-word writable consumer QMD at consumer's GPU VA. Set
/// system_dependency=1 for any producer writes to RAM, 0 only for GPU data.
#[no_mangle]
pub unsafe extern "C" fn mos_native_chain_qmd(
    qmd: *mut u32,
    consumer: u64,
    dependent: *mut u32,
    system_dependency: u32,
) -> i32 {
    status((|| {
        if qmd.is_null() || dependent.is_null() || system_dependency > 1 {
            return Err(Error::Invalid);
        }
        let a = (qmd as usize).checked_add(384).ok_or(Error::Bounds)?;
        let b = (dependent as usize).checked_add(384).ok_or(Error::Bounds)?;
        if (qmd as usize) < b && (dependent as usize) < a {
            return Err(Error::Invalid);
        }
        let child = unsafe { &mut *dependent.cast::<[u32; 96]>() };
        launch::chain_dependent(unsafe { &mut *qmd.cast::<[u32;96]>() },consumer,
                                child,system_dependency!=0)?;
        Ok(())
    })())
}

/// # Safety
/// Same disjoint writable regions as mos_native_qmd. The caller holds an
/// exclusive channel and local's actually allocated/mapped backing lease
/// until the final GPU release, and binds local before publishing this QMD.
#[no_mangle]
pub unsafe extern "C" fn mos_native_qmd_with_local(
    config: *const Launch,
    local: *const launch::LocalStorage,
    qmd: *mut u32,
    constant0: *mut u8,
    constant0_bytes: usize,
) -> i32 {
    status((|| {
        if config.is_null() || local.is_null() || qmd.is_null() {
            return Err(Error::Invalid);
        }
        let config = unsafe { &*config };
        let words = launch::qmd_with_local(config, unsafe { &*local })?;
        let bank = unsafe { output(constant0, constant0_bytes)? };
        launch::constant_geometry(bank, config)?;
        // CUDA's R1 prologue loads initial SP from c0[0x37c] then subtracts
        // this kernel's declared frame. Place that frame in the owned LOW
        // local interval [0, aligned bytes), rather than inherit the producer's
        // 0xfffdc0 stack origin which requires a separate HIGH allocation.
        let stack_top = config.local_bytes.div_ceil(16) * 16;
        bank[0x37c..0x380].copy_from_slice(&stack_top.to_le_bytes());
        unsafe { ptr::copy_nonoverlapping(words.as_ptr(), qmd, words.len()) };
        Ok(())
    })())
}
/// # Safety
/// local is valid and describes actually owned mapped storage. push has seven
/// writable u32s; caller retains local backing through its final GPU release.
#[no_mangle]
pub unsafe extern "C" fn mos_native_local_pushbuffer(
    local: *const launch::LocalStorage,
    push: *mut u32,
) -> i32 {
    status((|| {
        if local.is_null() || push.is_null() {
            return Err(Error::Invalid);
        }
        let words = launch::local_pushbuffer(unsafe { &*local })?;
        unsafe { ptr::copy_nonoverlapping(words.as_ptr(), push, words.len()) };
        Ok(())
    })())
}

/// # Safety
/// push points to at least 8 writable u32s, retained through the GPU work fence.
#[no_mangle]
pub unsafe extern "C" fn mos_native_pushbuffer(qmd_address: u64, push: *mut u32) -> i32 {
    status((|| {
        if push.is_null() {
            return Err(Error::Invalid);
        }
        let words = launch::pushbuffer(qmd_address)?;
        unsafe { ptr::copy_nonoverlapping(words.as_ptr(), push, words.len()) };
        Ok(())
    })())
}

/// # Safety
/// out and aliases are valid/aligned and disjoint. The caller holds the
/// platform's exclusive channel lease after actual GPU fences for ALL earlier
/// submissions, and preserves every mapping lifetime. USERD cursors alone do
/// not prove completion; no GPGet writeback is assumed.
#[no_mangle]
pub unsafe extern "C" fn mos_native_channel_init(
    out: *mut crate::gpu::channel::Channel,
    aliases: *const crate::gpu::channel::Aliases,
) -> i32 {
    status((|| {
        if out.is_null() || aliases.is_null() {
            return Err(Error::Invalid);
        }
        let channel = unsafe { crate::gpu::channel::Channel::inherit_fenced(ptr::read(aliases)) }?;
        unsafe { ptr::write(out, channel) };
        Ok(())
    })())
}
/// # Safety
/// The initialized Channel is exclusively borrowed; see Channel::post for all
/// GPU object and release-word lease requirements. ticket is writable/aligned.
#[no_mangle]
pub unsafe extern "C" fn mos_native_post(
    channel: *mut crate::gpu::channel::Channel,
    push: u64,
    words: u32,
    release: *mut u32,
    value: u32,
    ticket: *mut u64,
) -> i32 {
    status((|| {
        if channel.is_null() || ticket.is_null() {
            return Err(Error::Invalid);
        }
        let posted = unsafe { (&mut *channel).post(push, words, release, value) }?;
        unsafe { ptr::write(ticket, posted) };
        Ok(())
    })())
}
/// # Safety
/// channel is valid, initialized, exclusively borrowed and its leases remain
/// held. Returns 0 pending,1 complete,negative errno; timeout does not retire it.
#[no_mangle]
pub unsafe extern "C" fn mos_native_poll(
    channel: *mut crate::gpu::channel::Channel,
    ticket: u64,
) -> i32 {
    if channel.is_null() {
        return -22;
    }
    match unsafe { (&mut *channel).poll(ticket) } {
        Ok(false) => 0,
        Ok(true) => 1,
        Err(e) => status(Err(e)),
    }
}
/// The address the GPU writes when `ticket`'s release completes, and the value
/// it writes there. Null when this channel has no pending release. A caller
/// waits on that ADDRESS (see `mos_role_wait_word`), which is how the owner
/// sleeps rather than spinning between polls.
///
/// # Safety
/// channel is a valid initialized Channel on the serialized owner.
#[no_mangle]
pub unsafe extern "C" fn mos_native_release_word(
    channel: *const crate::gpu::channel::Channel,
    word: *mut *mut u32,
    value: *mut u32,
) -> i32 {
    if channel.is_null() || word.is_null() || value.is_null() {
        return -22;
    }
    let (address, expected) = unsafe { (&*channel).release_word() };
    unsafe {
        word.write(address);
        value.write(expected);
    }
    if address.is_null() { 0 } else { 1 }
}

/// # Safety
/// channel is a valid initialized Channel. Pass the result to the platform's
/// fenced channel return; this read alone does not release the platform lease.
#[no_mangle]
pub unsafe extern "C" fn mos_native_put(channel: *const crate::gpu::channel::Channel) -> u32 {
    unsafe { (&*channel).put() }
}

/// Build the witnessed cuBLAS WMMA TN/align8 ABI from live dimensions/pointers.
/// # Safety
/// config is valid/aligned; params(360B), grid(3u32) and workspace_bytes are
/// writable, aligned where typed, and disjoint from each other/config.
#[no_mangle]
pub unsafe extern "C" fn mos_native_wmma_parameters(
    config: *const crate::gpu::gemm::WmmaGemm,
    params: *mut u8,
    grid: *mut u32,
    workspace_bytes: *mut u64,
) -> i32 {
    status((|| {
        if config.is_null() || params.is_null() || grid.is_null() || workspace_bytes.is_null() {
            return Err(Error::Invalid);
        }
        let launch = unsafe { &*config }.build()?;
        unsafe {
            ptr::copy_nonoverlapping(launch.parameters.as_ptr(), params, launch.parameters.len());
            ptr::copy_nonoverlapping(launch.grid.as_ptr(), grid, 3);
            ptr::write(workspace_bytes, launch.workspace_bytes);
        }
        Ok(())
    })())
}

/// Build live Qwen helper arguments. Caller selects the matching compiled entry.
/// # Safety
/// config/out are valid aligned disjoint objects; out is writable. A failed
/// call leaves out unchanged. This does not publish or launch GPU work.
#[no_mangle]
pub unsafe extern "C" fn mos_native_helper_parameters(
    config: *const crate::gpu::helpers::Helper,
    out: *mut crate::gpu::helpers::HelperLaunch,
) -> i32 {
    status((|| {
        if config.is_null() || out.is_null() {
            return Err(Error::Invalid);
        }
        let launch = unsafe { &*config }.build()?;
        unsafe {
            ptr::write(out, launch);
        }
        Ok(())
    })())
}

/// # Safety
/// config, params(224 bytes), grid(3 words) are valid aligned/disjoint regions.
/// Config is the preceding split-K WMMA; its source is the final output,
/// output the partial workspace. Failed calls leave both outputs unchanged.
#[no_mangle]
pub unsafe extern "C" fn mos_native_splitk_parameters(
    config: *const crate::gpu::gemm::WmmaGemm,
    params: *mut u8,
    grid: *mut u32,
) -> i32 {
    status((|| {
        if config.is_null() || params.is_null() || grid.is_null() {
            return Err(Error::Invalid);
        }
        let launch = unsafe { &*config }.reduction()?;
        unsafe {
            ptr::copy_nonoverlapping(launch.parameters.as_ptr(), params, 224);
            ptr::copy_nonoverlapping(launch.grid.as_ptr(), grid, 3);
        }
        Ok(())
    })())
}

/// # Safety
/// config/out are valid aligned/disjoint objects, out writable. Stage1/2 must
/// use the documented matching Qwen Triton specialization. Failed calls leave
/// out unchanged. Data buffers/fences remain the owner responsibility.
#[no_mangle]
pub unsafe extern "C" fn mos_native_attention_parameters(
    config: *const crate::gpu::attention::DecodeAttention,
    stage: u32,
    out: *mut crate::gpu::attention::AttentionLaunch,
) -> i32 {
    status((|| {
        if config.is_null() || out.is_null() {
            return Err(Error::Invalid);
        }
        let launch = unsafe { &*config }.build(stage)?;
        unsafe {
            ptr::write(out, launch);
        }
        Ok(())
    })())
}

/// # Safety
/// config and params(64B) are valid aligned/disjoint objects. The selected
/// engine-source metadata program must have the declared MAX_NUM_SEQ capacity;
/// its compiler receipt supplies dynamic shared, rather than a shape guess.
#[no_mangle]
pub unsafe extern "C" fn mos_native_metadata_parameters(
    config: *const crate::gpu::attention::Metadata,
    params: *mut u8,
) -> i32 {
    status((|| {
        if config.is_null() || params.is_null() {
            return Err(Error::Invalid);
        }
        let data = unsafe { &*config }.parameters()?;
        unsafe {
            ptr::copy_nonoverlapping(data.as_ptr(), params, 64);
        }
        Ok(())
    })())
}

/// # Safety
/// config/out are valid aligned/disjoint objects. Caller owns complete buffer
/// extents, initializes any required semaphore buffer to zero, and retains
/// workspace/mappings until the actual GPU release. Failed output is unchanged.
#[no_mangle]
pub unsafe extern "C" fn mos_native_tensor_parameters(
    config: *const crate::gpu::tensor::TensorKernel,
    out: *mut crate::gpu::tensor::TensorLaunch,
) -> i32 {
    status((|| {
        if config.is_null() || out.is_null() {
            return Err(Error::Invalid);
        }
        let launch = unsafe { &*config }.build()?;
        unsafe {
            ptr::write(out, launch);
        }
        Ok(())
    })())
}

/// # Safety
/// config/out are valid aligned disjoint objects, out writable. Both tensor
/// bindings cover rows*8 bytes and remain owned until the actual GPU fence.
/// This prepares only the selected int64 counter-copy specialization; source
/// bytes must already contain the intended reset values. Failure leaves out
/// unchanged, and this call neither publishes nor launches any GPU work.
#[no_mangle]
pub unsafe extern "C" fn mos_native_copy_parameters(
    config: *const crate::gpu::copy::CounterCopy,
    out: *mut crate::gpu::copy::CopyLaunch,
) -> i32 {
    status((|| {
        if config.is_null() || out.is_null() {
            return Err(Error::Invalid);
        }
        let launch = unsafe { &*config }.build()?;
        unsafe { ptr::write(out, launch) };
        Ok(())
    })())
}

/// # Safety
/// config is aligned/readable and disjoint from 17 writable words at out.
/// All bound objects remain mapped and exclusively owned until GPU completion.
/// Failure leaves out unchanged. This does not post work or establish leases.
#[no_mangle]
pub unsafe extern "C" fn mos_native_dma_pushbuffer(
    config: *const crate::gpu::dma::DmaCopy,
    out: *mut u32,
) -> i32 {
    status((|| {
        if config.is_null() || out.is_null() {
            return Err(Error::Invalid);
        }
        let words = unsafe { &*config }.build()?;
        unsafe { ptr::copy_nonoverlapping(words.as_ptr(), out, words.len()) };
        Ok(())
    })())
}

/// # Safety
/// copies contains count immutable descriptors. out contains capacity disjoint
/// writable words; written is writable and disjoint from both. All mappings,
/// descriptors and commands remain leased until the final GPU release.
#[no_mangle]
pub unsafe extern "C" fn mos_native_dma_batch_pushbuffer(
    copies: *const crate::gpu::dma::DmaCopy, count: usize,
    out: *mut u32, capacity: usize, written: *mut usize,
) -> i32 {
    status((|| {
        if copies.is_null() || out.is_null() || written.is_null() {
            return Err(Error::Invalid);
        }
        let copies = unsafe { slice::from_raw_parts(copies, count) };
        let output = unsafe { slice::from_raw_parts_mut(out, capacity) };
        let words = crate::gpu::dma::batch(copies, output)?;
        unsafe { written.write(words) };
        Ok(())
    })())
}

/// Independent transfers (see dma::batch_pipelined).
///
/// # Safety
/// copies contains count immutable descriptors. out contains capacity disjoint
/// writable words; written is writable and disjoint from both. All mappings,
/// descriptors and commands remain leased until the final GPU release.
#[no_mangle]
pub unsafe extern "C" fn mos_native_dma_batch_pipelined_pushbuffer(
    copies: *const crate::gpu::dma::DmaCopy, count: usize,
    out: *mut u32, capacity: usize, written: *mut usize,
) -> i32 {
    status((|| {
        if copies.is_null() || out.is_null() || written.is_null() {
            return Err(Error::Invalid);
        }
        let copies = unsafe { slice::from_raw_parts(copies, count) };
        let output = unsafe { slice::from_raw_parts_mut(out, capacity) };
        let words = crate::gpu::dma::batch_pipelined(copies, output)?;
        unsafe { written.write(words) };
        Ok(())
    })())
}

/// # Safety
/// windows is readable/aligned, push points to 14 disjoint writable words.
/// Both 4-GiB windows are reserved and excluded from global object mappings.
/// This prepares words only. Failure leaves push unchanged.
#[no_mangle]
pub unsafe extern "C" fn mos_native_pushbuffer_with_windows(
    qmd_address: u64,
    windows: *const DriverWindows,
    push: *mut u32,
) -> i32 {
    status((|| {
        if windows.is_null() || push.is_null() {
            return Err(Error::Invalid);
        }
        let windows = unsafe { &*windows };
        let words = launch::pushbuffer_with_windows(qmd_address, windows.local, windows.shared)?;
        unsafe { ptr::copy_nonoverlapping(words.as_ptr(), push, words.len()) };
        Ok(())
    })())
}

/// # Safety
/// config is readable/aligned and parameters points to 24 disjoint writable
/// bytes. Own input rows*columns*2 and output rows*8 bytes through completion.
/// Launch modelos_argmax_bf16 with grid [rows,1,1], block [256,1,1], no dynamic
/// shared memory. No work is posted; failure preserves parameters.
#[no_mangle]
pub unsafe extern "C" fn mos_native_argmax_parameters(
    config: *const crate::gpu::tensor::Bf16Argmax,
    parameters: *mut u8,
) -> i32 {
    status((|| {
        if config.is_null() || parameters.is_null() {
            return Err(Error::Invalid);
        }
        let data = unsafe { &*config }.parameters()?;
        unsafe { ptr::copy_nonoverlapping(data.as_ptr(), parameters, data.len()) };
        Ok(())
    })())
}

/// # Safety
/// push points to six writable words, separate from all other live inputs.
/// The owner holds the mapped semaphore object and the preceding work's real
/// SYS release dependency. This builds words only; no work is posted/polled.
#[no_mangle]
pub unsafe extern "C" fn mos_native_acquire_pushbuffer(
    address: u64,
    value: u32,
    push: *mut u32,
) -> i32 {
    status((|| {
        if push.is_null() {
            return Err(Error::Invalid);
        }
        let words = launch::acquire_pushbuffer(address, value)?;
        unsafe {
            ptr::copy_nonoverlapping(words.as_ptr(), push, words.len());
        }
        Ok(())
    })())
}

/// # Safety
/// push points to six writable words. The flag is a live mapped external
/// producer signal, bounded to 0..2^31 until all consumer work is fenced.
/// Caller supplies the consumer QMD's SYS barrier and retains every operand.
/// Words only: no work is posted, no mapping is acquired, no fence is ended.
#[no_mangle]
pub unsafe extern "C" fn mos_native_acquire_external_pushbuffer(
    address: u64,
    value: u32,
    push: *mut u32,
) -> i32 {
    status((|| {
        if push.is_null() {
            return Err(Error::Invalid);
        }
        let words = launch::acquire_external_pushbuffer(address, value)?;
        unsafe {
            ptr::copy_nonoverlapping(words.as_ptr(), push, words.len());
        }
        Ok(())
    })())
}

/// # Safety
/// All extents are live caller-owned CPU staging, valid for their full
/// declared sizes. They must be disjoint. Nothing is submitted by this API.
#[no_mangle]
pub unsafe extern "C" fn mos_native_wait_chain_ranked(
    qmds: *mut u8, count: u32, qmd_va: u64,
    commands: *mut u32, used: usize, capacity: usize,
    signals: *mut u8, signal_bytes: usize, signal_va: u64,
    ranks: *const u32, cuts: *const crate::gpu::wait_chain::Cut, cut_count: usize, words: *mut usize,
) -> i32 {
    status((|| {
        if commands as usize%4!=0 || ranks as usize%4!=0 || cuts as usize%8!=0 ||
            words as usize%core::mem::align_of::<usize>()!=0 {
            return Err(Error::Invalid);
        }
        let qbytes=(count as usize).checked_mul(512).ok_or(Error::Bounds)?;
        let pbytes=capacity.checked_mul(4).ok_or(Error::Bounds)?;
        let cbytes=cut_count.checked_mul(core::mem::size_of::<crate::gpu::wait_chain::Cut>()).ok_or(Error::Bounds)?;
        let rbytes=(count as usize).checked_mul(4).ok_or(Error::Bounds)?;
        let ranges=[(qmds as usize,qbytes),(commands as usize,pbytes),
            (signals as usize,signal_bytes),(cuts as usize,cbytes),
            (words as usize,core::mem::size_of::<usize>()),(ranks as usize,rbytes)];
        for (i,&(a,n)) in ranges.iter().enumerate() {
            if a==0 || n==0 || n>isize::MAX as usize || a.checked_add(n).is_none() {
                return Err(Error::Invalid);
            }
            for &(b,m) in &ranges[..i] {
                if a<b+m && b<a+n {return Err(Error::Invalid);}
            }
        }
        let result=crate::gpu::wait_chain::apply(
            unsafe {slice::from_raw_parts_mut(qmds,qbytes)},count as usize,qmd_va,
            unsafe {slice::from_raw_parts_mut(commands,capacity)},used,
            unsafe {slice::from_raw_parts_mut(signals,signal_bytes)},signal_va,
            unsafe {slice::from_raw_parts(ranks,count as usize)},
            unsafe {slice::from_raw_parts(cuts,cut_count)})?;
        unsafe {words.write(result)};
        Ok(())
    })())
}

/// One private staging record emitted by the source model forward builder.
/// kind0=kernel, kind1=CAB5 copy, kind2=bounded owner metadata write. No post occurs.
#[repr(C)]
pub struct ModelOp {
    pub kind: u32,
    pub role: u32,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared: u32,
    pub parameter_bytes: u32,
    pub source: u64,
    pub destination: u64,
    pub copy_bytes: u32,
    pub reserved: u32,
    pub parameters: [u8; 1064],
}
/// # Safety
/// forward/last_rows are owner-held current-round inputs; emit synchronously
/// copies the borrowed record into unpublished owner staging. All referenced
/// complete object extents and causal indices are validated by that owner.
/// On ANY error discard the staged round: never post a partial forward graph.
#[no_mangle]
pub unsafe extern "C" fn mos_native_model_forward_image(
    forward: *const crate::gpu::model::ForwardImage,
    last_rows: *const u32,
    outputs: usize,
    context: *mut core::ffi::c_void,
    emit: Option<unsafe extern "C" fn(*mut core::ffi::c_void, *const ModelOp) -> i32>,
) -> i32 {
    unsafe {
        model_forward(
            forward,
            core::ptr::null(),
            core::ptr::null(),
            last_rows,
            outputs,
            context,
            emit,
        )
    }
}
/// # Safety
/// Same private staging contract as mos_native_model_forward_image. The caller also
/// owns/validates every adapter and scratch extent for the fixed64-row kernels.
/// `outputs` counts selected logits; forward.outputs remains causal Requests.
#[no_mangle]
pub unsafe extern "C" fn mos_native_model_lora_forward_image(
    forward: *const crate::gpu::model::ForwardImage,
    lora: *const crate::gpu::model::Lora,
    last_rows: *const u32,
    outputs: usize,
    context: *mut core::ffi::c_void,
    emit: Option<unsafe extern "C" fn(*mut core::ffi::c_void, *const ModelOp) -> i32>,
) -> i32 {
    if lora.is_null() {
        return -22;
    }
    unsafe { model_forward(forward, lora, core::ptr::null(), last_rows, outputs, context, emit) }
}
/// # Safety
/// Same complete-object/private-staging contract as the LoRA entry, plus an
/// owner-held, disjoint activation Tensor that lives through all consumers.
#[no_mangle]
pub unsafe extern "C" fn mos_native_model_lora_tape_forward_image(
    forward: *const crate::gpu::model::ForwardImage,
    lora: *const crate::gpu::model::Lora,
    tape: *const crate::gpu::model::LoraTape,
    last_rows: *const u32,
    outputs: usize,
    context: *mut core::ffi::c_void,
    emit: Option<unsafe extern "C" fn(*mut core::ffi::c_void, *const ModelOp) -> i32>,
) -> i32 {
    if lora.is_null() || tape.is_null() { return -22; }
    unsafe { model_forward(forward, lora, tape, last_rows, outputs, context, emit) }
}
unsafe fn model_forward(
    forward: *const crate::gpu::model::ForwardImage,
    lora: *const crate::gpu::model::Lora,
    tape: *const crate::gpu::model::LoraTape,
    last_rows: *const u32,
    outputs: usize,
    context: *mut core::ffi::c_void,
    emit: Option<unsafe extern "C" fn(*mut core::ffi::c_void, *const ModelOp) -> i32>,
) -> i32 {
    if forward.is_null() || last_rows.is_null() || emit.is_none() {
        return -22;
    }
    let f = match unsafe { (&*forward).view() } {Ok(f)=>f,Err(_)=>return -22};
    if (lora.is_null() && outputs != f.outputs as usize) || outputs > f.max_sequences as usize {
        return -22;
    }
    let rows = unsafe { core::slice::from_raw_parts(last_rows, outputs) };
    let mut rejected = 0;
    // The callback borrows one synchronous record. Initialize its full ABI
    // payload once per Step, then clear only a preceding payload's exposed
    // tail. Fresh semantic bytes replace the active prefix on every kernel.
    let mut record = ModelOp {
        kind: 0,
        role: 0,
        grid: [0; 3],
        block: [0; 3],
        shared: 0,
        parameter_bytes: 0,
        source: 0,
        destination: 0,
        copy_bytes: 0,
        reserved: 0,
        parameters: [0; 1064],
    };
    let mut previous_bytes = 0;
    let adapters = unsafe { lora.as_ref() };
    let rc = status(f.build_with_lora_tape(rows, adapters, unsafe { tape.as_ref() }, |op| {
        record.kind = 0;
        record.role = 0;
        record.grid = [0; 3];
        record.block = [0; 3];
        record.shared = 0;
        record.parameter_bytes = 0;
        record.source = 0;
        record.destination = 0;
        record.copy_bytes = 0;
        let used = match op {
            crate::gpu::model::Op::Write { destination, bytes } => {
                if bytes.is_empty() || bytes.len() > record.parameters.len() {
                    return Err(Error::Bounds);
                }
                record.kind = 2;
                record.destination = destination;
                record.copy_bytes = bytes.len() as u32;
                record.parameters[..bytes.len()].copy_from_slice(bytes);
                bytes.len()
            }
            crate::gpu::model::Op::Kernel(k) => {
                record.role = k.role as u32;
                record.grid = k.grid;
                record.block = k.block;
                record.shared = k.shared;
                if k.parameters.len() > record.parameters.len() {
                    return Err(Error::Bounds);
                }
                record.parameter_bytes = k.parameters.len() as u32;
                record.parameters[..k.parameters.len()].copy_from_slice(k.parameters);
                k.parameters.len()
            }
            crate::gpu::model::Op::Copy {
                source,
                destination,
                bytes,
            } => {
                record.kind = 1;
                record.source = source;
                record.destination = destination;
                record.copy_bytes = bytes;
                0
            }
        };
        if used < previous_bytes {
            record.parameters[used..previous_bytes].fill(0);
        }
        previous_bytes = used;
        rejected = unsafe { emit.unwrap()(context, &record) };
        if rejected == 0 {
            Ok(())
        } else {
            Err(Error::Busy)
        }
    }));
    if rejected != 0 {
        rejected
    } else {
        rc
    }
}

/// Build only the source loss-gradient Step into private owner staging.
/// The owner leases all operands until the real final GPU/readback fence.
#[no_mangle]
pub unsafe extern "C" fn mos_native_training_loss_gradient(
    loss: *const crate::gpu::loss::LossGradient,
    context: *mut core::ffi::c_void,
    emit: Option<unsafe extern "C" fn(*mut core::ffi::c_void, *const ModelOp) -> i32>,
) -> i32 {
    if loss.is_null() || emit.is_none() {return -22;}
    let mut rejected = 0;
    let rc = status(unsafe {&*loss}.build(|k| {
        let mut record = ModelOp {kind:0,role:k.role as u32,grid:k.grid,block:k.block,
            shared:k.shared,parameter_bytes:k.parameters.len() as u32,
            source:0,destination:0,copy_bytes:0,reserved:0,parameters:[0;1064]};
        record.parameters[..k.parameters.len()].copy_from_slice(k.parameters);
        rejected = unsafe {emit.unwrap()(context,&record)};
        if rejected == 0 {Ok(())} else {Err(Error::Busy)}
    }));
    if rejected != 0 {rejected} else {rc}
}
/// Build only the source head-gradient Step into private owner staging.
/// The owner leases all operands until the real final GPU/readback fence.
#[no_mangle]
pub unsafe extern "C" fn mos_native_training_head_gradient(
    loss: *const crate::gpu::loss::HeadGradient,
    context: *mut core::ffi::c_void,
    emit: Option<unsafe extern "C" fn(*mut core::ffi::c_void, *const ModelOp) -> i32>,
) -> i32 {
    if loss.is_null() || emit.is_none() {return -22;}
    let mut rejected = 0;
    let rc = status(unsafe {&*loss}.build(|k| {
        let mut record = ModelOp {kind:0,role:k.role as u32,grid:k.grid,block:k.block,
            shared:k.shared,parameter_bytes:k.parameters.len() as u32,
            source:0,destination:0,copy_bytes:0,reserved:0,parameters:[0;1064]};
        record.parameters[..k.parameters.len()].copy_from_slice(k.parameters);
        rejected = unsafe {emit.unwrap()(context,&record)};
        if rejected == 0 {Ok(())} else {Err(Error::Busy)}
    }));
    if rejected != 0 {rejected} else {rc}
}
/// Build only the source final RMSNorm-gradient Step into private owner staging.
/// The owner leases all operands until the real final GPU/readback fence.
#[no_mangle]
pub unsafe extern "C" fn mos_native_training_norm_gradient(
    loss: *const crate::gpu::loss::FinalNormGradient,
    context: *mut core::ffi::c_void,
    emit: Option<unsafe extern "C" fn(*mut core::ffi::c_void, *const ModelOp) -> i32>,
) -> i32 {
    if loss.is_null() || emit.is_none() {return -22;}
    let mut rejected = 0;
    let rc = status(unsafe {&*loss}.build(|k| {
        let mut record = ModelOp {kind:0,role:k.role as u32,grid:k.grid,block:k.block,
            shared:k.shared,parameter_bytes:k.parameters.len() as u32,
            source:0,destination:0,copy_bytes:0,reserved:0,parameters:[0;1064]};
        record.parameters[..k.parameters.len()].copy_from_slice(k.parameters);
        rejected = unsafe {emit.unwrap()(context,&record)};
        if rejected == 0 {Ok(())} else {Err(Error::Busy)}
    }));
    if rejected != 0 {rejected} else {rc}
}
/// Build only the source MLP down-gradient Step into private owner staging.
/// The owner leases all operands until the real final GPU/readback fence.
#[no_mangle]
pub unsafe extern "C" fn mos_native_training_down_gradient(
    loss: *const crate::gpu::loss::MlpDownGradient,
    context: *mut core::ffi::c_void,
    emit: Option<unsafe extern "C" fn(*mut core::ffi::c_void, *const ModelOp) -> i32>,
) -> i32 {
    if loss.is_null() || emit.is_none() {return -22;}
    let mut rejected = 0;
    let rc = status(unsafe {&*loss}.build(|k| {
        let mut record = ModelOp {kind:0,role:k.role as u32,grid:k.grid,block:k.block,
            shared:k.shared,parameter_bytes:k.parameters.len() as u32,
            source:0,destination:0,copy_bytes:0,reserved:0,parameters:[0;1064]};
        record.parameters[..k.parameters.len()].copy_from_slice(k.parameters);
        rejected = unsafe {emit.unwrap()(context,&record)};
        if rejected == 0 {Ok(())} else {Err(Error::Busy)}
    }));
    if rejected != 0 {rejected} else {rc}
}

/// Build only the source SiLU-gradient Step into private owner staging.
/// The owner leases all operands until the real final GPU/readback fence.
#[no_mangle]
pub unsafe extern "C" fn mos_native_training_silu_gradient(
    loss: *const crate::gpu::loss::SiluGradient,
    context: *mut core::ffi::c_void,
    emit: Option<unsafe extern "C" fn(*mut core::ffi::c_void, *const ModelOp) -> i32>,
) -> i32 {
    if loss.is_null() || emit.is_none() {return -22;}
    let mut rejected = 0;
    let rc = status(unsafe {&*loss}.build(|k| {
        let mut record = ModelOp {kind:0,role:k.role as u32,grid:k.grid,block:k.block,
            shared:k.shared,parameter_bytes:k.parameters.len() as u32,
            source:0,destination:0,copy_bytes:0,reserved:0,parameters:[0;1064]};
        record.parameters[..k.parameters.len()].copy_from_slice(k.parameters);
        rejected = unsafe {emit.unwrap()(context,&record)};
        if rejected == 0 {Ok(())} else {Err(Error::Busy)}
    }));
    if rejected != 0 {rejected} else {rc}
}

/// Build only the source gate/up-gradient Step into private owner staging.
/// The owner leases all operands until the real final GPU/readback fence.
#[no_mangle]
pub unsafe extern "C" fn mos_native_training_gate_up_gradient(
    loss: *const crate::gpu::loss::GateUpGradient,
    context: *mut core::ffi::c_void,
    emit: Option<unsafe extern "C" fn(*mut core::ffi::c_void, *const ModelOp) -> i32>,
) -> i32 {
    if loss.is_null() || emit.is_none() {return -22;}
    let mut rejected = 0;
    let rc = status(unsafe {&*loss}.build(|k| {
        let mut record = ModelOp {kind:0,role:k.role as u32,grid:k.grid,block:k.block,
            shared:k.shared,parameter_bytes:k.parameters.len() as u32,
            source:0,destination:0,copy_bytes:0,reserved:0,parameters:[0;1064]};
        record.parameters[..k.parameters.len()].copy_from_slice(k.parameters);
        rejected = unsafe {emit.unwrap()(context,&record)};
        if rejected == 0 {Ok(())} else {Err(Error::Busy)}
    }));
    if rejected != 0 {rejected} else {rc}
}

/// Compiler local-memory requirements for a complete owned channel arena.
/// # Safety
/// out points to one writable u64, disjoint from all active device inputs.
#[no_mangle]
pub unsafe extern "C" fn mos_native_local_requirements(per_thread:u32,tpc_slots:u32,out:*mut u64)->i32 {
    status((|| {
        if out.is_null(){return Err(Error::Invalid);}
        let (_,bytes)=launch::LocalStorage::requirements(per_thread,tpc_slots)?;
        unsafe {ptr::write(out,bytes)};
        Ok(())
    })())
}

/// # Safety
/// `push` names eight writable words in caller-owned unpublished storage.
#[no_mangle]
pub unsafe extern "C" fn mos_native_timestamp_pushbuffer(address: u64, push: *mut u32) -> i32 {
    status((|| {
        if push.is_null() { return Err(Error::Invalid); }
        let words=crate::gpu::dma::timestamp_pushbuffer(address)?;
        unsafe { ptr::copy_nonoverlapping(words.as_ptr(),push,words.len()); }
        Ok(())
    })())
}

/// # Safety
/// `qmd` names a caller-owned, unpublished, writable QMDv5 of 96 words.
#[no_mangle]
pub unsafe extern "C" fn mos_native_secondary_release(qmd: *mut u32, address: u64,
                                                     value: u32, timestamp: u32) -> i32 {
    status((|| {
        if qmd.is_null() || qmd as usize & 3 != 0 || timestamp>1 { return Err(Error::Invalid); }
        let qmd=unsafe { &mut *(qmd as *mut [u32;96]) };
        crate::gpu::dma::secondary_release(qmd,address,value,timestamp!=0)
    })())
}

/// # Safety
/// List and Op are aligned owner-held objects. Stage is exclusive unpublished
/// writable storage. Template/parameters/prototype and every pointed-to device
/// Object remain borrowed and disjoint from stage through final retirement.
#[no_mangle]
pub unsafe extern "C" fn mos_native_program_append(list: *mut crate::gpu::program::List,
    stage: *mut u8, capacity: usize, device_va: u64, op: *const crate::gpu::program::Append) -> i32 {
    status((|| {
        if list.is_null() || op.is_null() { return Err(Error::Invalid); }
        let op=unsafe { &*op };
        if op.prototype.is_null() { return Err(Error::Invalid); }
        crate::gpu::program::append(unsafe { &mut *list },unsafe { output(stage,capacity)? },device_va,
            unsafe { &*op.prototype },unsafe { input(op.bank_template,op.template_bytes)? },
            unsafe { input(op.parameters,op.parameter_capacity)? },op)
    })())
}

/// # Safety
/// Push names eight writable words; the root names a live, fully uploaded QMD.
#[no_mangle]
pub unsafe extern "C" fn mos_native_program_root(address:u64,first:u32,push:*mut u32)->i32 {
    status((|| {
        if push.is_null() || first>1 { return Err(Error::Invalid); }
        let words=crate::gpu::program::root(address,first!=0)?;
        unsafe { ptr::copy_nonoverlapping(words.as_ptr(),push,words.len()); }
        Ok(())
    })())
}
