// SPDX-License-Identifier: MIT
use core::{
    ffi::{c_char, c_void},
    mem::size_of,
    ptr, slice,
};
#[repr(C)]
#[derive(Clone, Copy)]
struct Header {
    magic: [u8; 8],
    version: u32,
    header: u32,
    bytes: u64,
    modules: u32,
    kernels: u32,
    mmq: u32,
    quantize: u32,
    module_at: u32,
    entry_at: u32,
    mmq_at: u32,
    quantize_at: u32,
    names: u32,
    payload: u32,
    nv_module: u32,
    nv_asm: u32,
    chunk: u32,
    flags: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PromptModule {
    pub offset: u64,
    pub bytes: u64,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Entry {
    module: u32,
    name: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PromptEntry {
    pub module: u32,
    pub reserved: u32,
    pub name: *const c_char,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PromptMmq {
    pub kind: u32,
    pub fallback: u32,
    pub j: u32,
    pub i: u32,
    pub threads: u32,
    pub stream_k: u32,
    pub shared: u32,
    pub layout: u32,
    pub kernel: u32,
    pub fixup: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PromptSource {
    pub raw: *const u8,
    pub bytes: u64,
    pub module: *const PromptModule,
    entry: *const Entry,
    pub mmq: *const PromptMmq,
    pub quantize: *const [u32; 2],
    pub modules: u32,
    pub kernels: u32,
    pub mmq_rows: u32,
    pub quantize_rows: u32,
    pub nv_module: u32,
    pub nv_asm: u32,
    pub chunk: u32,
    pub flags: u32,
}
fn read<T: Copy>(data: &[u8], at: u64) -> Result<T, i32> {
    let at = usize::try_from(at).map_err(|_| -22)?;
    let end = at.checked_add(size_of::<T>()).ok_or(-22)?;
    let bytes = data.get(at..end).ok_or(-22)?;
    Ok(unsafe { ptr::read_unaligned(bytes.as_ptr().cast()) })
}
fn parse(data: &[u8]) -> Result<PromptSource, i32> {
    let h: Header = read(data, 0)?;
    if data.as_ptr() as usize & 7 != 0
        || h.magic != *b"MOSPRM01"
        || h.version != 1
        || h.header as usize != size_of::<Header>()
        || h.bytes != data.len() as u64
        || h.modules < 2
        || h.kernels == 0
        || h.mmq == 0
        || h.quantize == 0
        || h.chunk == 0
        || h.flags & !1 != 0
        || h.nv_module >= h.modules
        || h.nv_asm >= h.modules
        || h.nv_module == h.nv_asm
    {
        return Err(-22);
    }
    let tables = [
        (h.module_at, h.modules, 16u64),
        (h.entry_at, h.kernels, 8),
        (h.mmq_at, h.mmq, 40),
        (h.quantize_at, h.quantize, 8),
    ];
    let mut cursor = size_of::<Header>() as u64;
    for (at, count, stride) in tables {
        if u64::from(at) != cursor {
            return Err(-22);
        }
        cursor = cursor.checked_add(u64::from(count) * stride).ok_or(-22)?;
    }
    if cursor != u64::from(h.names)
        || cursor > u64::from(h.payload)
        || h.payload as usize > data.len()
        || h.payload & 7 != 0
    {
        return Err(-22);
    }
    let present = |index: u32| -> Result<bool, i32> {
        if index >= h.kernels {
            return Err(-22);
        }
        let e: Entry = read(data, u64::from(h.entry_at) + u64::from(index) * 8)?;
        Ok(e.module != u32::MAX)
    };
    for k in 0..h.kernels {
        let e: Entry = read(data, u64::from(h.entry_at) + u64::from(k) * 8)?;
        if e.module == u32::MAX {
            if e.name != 0 {
                return Err(-22);
            }
            continue;
        }
        if e.module >= h.modules || u64::from(e.name) != cursor || cursor >= u64::from(h.payload) {
            return Err(-22);
        }
        let bytes = &data[cursor as usize..h.payload as usize];
        let n = bytes.iter().position(|&b| b == 0).ok_or(-22)?;
        if n == 0 || !bytes[..n].iter().all(|&b| b.is_ascii() && b != 0) {
            return Err(-22);
        }
        cursor += n as u64 + 1;
    }
    let padding = &data[cursor as usize..h.payload as usize];
    if padding.len() >= 8 || padding.iter().any(|&b| b != 0) {
        return Err(-22);
    }
    for n in 0..h.mmq {
        let row: PromptMmq = read(data, u64::from(h.mmq_at) + u64::from(n) * 40)?;
        if row.j == 0
            || row.i == 0
            || row.threads == 0
            || row.threads > 1024
            || row.fallback > 1
            || row.stream_k > 1
            || row.layout >= h.quantize
            || !present(row.kernel)?
            || !present(row.fixup)?
        {
            return Err(-22);
        }
    }
    for n in 0..h.quantize {
        let row: [u32; 2] = read(data, u64::from(h.quantize_at) + u64::from(n) * 8)?;
        for k in row {
            if k != h.kernels && !present(k)? {
                return Err(-22);
            }
        }
    }
    cursor = u64::from(h.payload);
    for n in 0..h.modules {
        let m: PromptModule = read(data, u64::from(h.module_at) + u64::from(n) * 16)?;
        if m.offset != cursor || m.bytes == 0 {
            return Err(-22);
        }
        let end = cursor.checked_add(m.bytes).ok_or(-22)?;
        cursor = end.checked_add(7).ok_or(-22)? & !7;
        if cursor > h.bytes || data[end as usize..cursor as usize].iter().any(|&b| b != 0) {
            return Err(-22);
        }
    }
    if cursor != h.bytes {
        return Err(-22);
    }
    Ok(PromptSource {
        raw: data.as_ptr(),
        bytes: h.bytes,
        module: unsafe { data.as_ptr().add(h.module_at as usize).cast() },
        entry: unsafe { data.as_ptr().add(h.entry_at as usize).cast() },
        mmq: unsafe { data.as_ptr().add(h.mmq_at as usize).cast() },
        quantize: unsafe { data.as_ptr().add(h.quantize_at as usize).cast() },
        modules: h.modules,
        kernels: h.kernels,
        mmq_rows: h.mmq,
        quantize_rows: h.quantize,
        nv_module: h.nv_module,
        nv_asm: h.nv_asm,
        chunk: h.chunk,
        flags: h.flags,
    })
}
/// Input is immutable readable RAM retained through the Instance borrower.
/// Failure leaves the disjoint output record unchanged.
#[no_mangle]
pub unsafe extern "C" fn mos_model_flash_prompt_parse(
    raw: *const c_void,
    bytes: u64,
    out: *mut PromptSource,
) -> i32 {
    if raw.is_null() || out.is_null() || bytes > isize::MAX as u64 {
        return -22;
    }
    match parse(slice::from_raw_parts(raw.cast(), bytes as usize)) {
        Ok(source) => {
            out.write(source);
            0
        }
        Err(e) => e,
    }
}
/// source is an unchanged parse result with its immutable backing still alive.
#[no_mangle]
pub unsafe extern "C" fn mos_model_flash_prompt_entry(
    source: *const PromptSource,
    index: u32,
    out: *mut PromptEntry,
) -> i32 {
    let Some(s) = source.as_ref() else {
        return -22;
    };
    if out.is_null() || index >= s.kernels {
        return -22;
    }
    let e = s.entry.add(index as usize).read();
    out.write(PromptEntry {
        module: e.module,
        reserved: 0,
        name: if e.module == u32::MAX {
            ptr::null()
        } else {
            s.raw.add(e.name as usize).cast()
        },
    });
    0
}
