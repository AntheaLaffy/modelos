use super::record as read;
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
    weights: u64,
    weight_bytes: u64,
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
    pub weights: super::weights::Weights,
}
fn parse(data: &[u8]) -> Result<PromptSource, i32> {
    let h: Header = read(data, 0)?;
    if data.as_ptr() as usize & 7 != 0
        || h.magic != *b"MOSPRM01"
        || h.version != 3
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
        || cursor > h.weights
        || h.weights > u64::from(h.payload)
        || h.weights & 7 != 0
        || h.weight_bytes != u64::from(h.payload) - h.weights
        || h.weight_bytes == 0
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
        if e.module >= h.modules || u64::from(e.name) != cursor || cursor >= h.weights {
            return Err(-22);
        }
        let bytes = &data[cursor as usize..h.weights as usize];
        let n = bytes.iter().position(|&b| b == 0).ok_or(-22)?;
        if n == 0 || !bytes[..n].iter().all(|&b| b.is_ascii() && b != 0) {
            return Err(-22);
        }
        cursor += n as u64 + 1;
    }
    let padding = &data[cursor as usize..h.weights as usize];
    if padding.len() >= 8 || padding.iter().any(|&b| b != 0) {
        return Err(-22);
    }
    let weights = super::weights::parse(&data[h.weights as usize..h.payload as usize])?;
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
        weights,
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

// The Engine supplies its actual native prepared-entry ABI. Model counts are
// admitted from the Image; allocation and its physical lifetime remain ports.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptLayout {
    pub bytes: u64,
    pub module_va: u64,
    pub module_offset: u64,
    pub entries: u64,
    pub kernels: u64,
    pub template_offset: u64,
    pub tokens: u64,
    pub share_cpu_ns: u64,
    pub share_gpu_ns: u64,
    pub share_cpu_n: u64,
    pub share_gpu_n: u64,
    pub share_take: u64,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PromptBound {
    pub module_va: *mut u64,
    pub module_offset: *mut u64,
    pub entries: *mut PromptEntry,
    pub kernels: *mut c_void,
    pub template_offset: *mut u64,
    pub tokens: *mut i32,
    pub share_cpu_ns: *mut u64,
    pub share_gpu_ns: *mut u64,
    pub share_cpu_n: *mut u32,
    pub share_gpu_n: *mut u32,
    pub share_take: *mut u16,
}
fn layout(source: &PromptSource, stride: u32, alignment: u32) -> Result<PromptLayout, i32> {
    let alignment = u64::from(alignment);
    if source.modules < 2
        || source.kernels == 0
        || source.chunk == 0
        || stride == 0
        || !alignment.is_power_of_two()
        || alignment > 4096
        || u64::from(stride) % alignment != 0
    {
        return Err(-22);
    }
    let mut end = 0u64;
    let mut carve = |count: u32, width: u64, align: u64| -> Result<u64, i32> {
        let at = end.checked_add(align - 1).ok_or(-22)? & !(align - 1);
        end = at
            .checked_add(u64::from(count).checked_mul(width).ok_or(-22)?)
            .ok_or(-22)?;
        Ok(at)
    };
    let module_va = carve(source.modules, 8, 8)?;
    let module_offset = carve(source.modules, 8, 8)?;
    let entries = carve(source.kernels, size_of::<PromptEntry>() as u64, 8)?;
    let kernels = carve(source.kernels, u64::from(stride), alignment)?;
    let template_offset = carve(source.kernels, 8, 8)?;
    let tokens = carve(source.chunk, 4, 4)?;
    let geometry = unsafe { source.weights.geometry.as_ref() }.ok_or(-22)?;
    let share_cpu_ns = carve(geometry.layers, 8, 8)?;
    let share_gpu_ns = carve(geometry.layers, 8, 8)?;
    let share_cpu_n = carve(geometry.layers, 4, 4)?;
    let share_gpu_n = carve(geometry.layers, 4, 4)?;
    let share_take = carve(geometry.layers, 2, 2)?;
    let bytes = end.checked_add(4095).ok_or(-22)? & !4095;
    if bytes > isize::MAX as u64 {
        return Err(-22);
    }
    Ok(PromptLayout {
        bytes,
        module_va,
        module_offset,
        entries,
        kernels,
        template_offset,
        tokens,
        share_cpu_ns,
        share_gpu_ns,
        share_cpu_n,
        share_gpu_n,
        share_take,
    })
}
/// source is an unchanged parse result. Output is disjoint writable storage.
#[no_mangle]
pub unsafe extern "C" fn mos_model_flash_prompt_layout(
    source: *const PromptSource,
    stride: u32,
    alignment: u32,
    out: *mut PromptLayout,
) -> i32 {
    let Some(source) = source.as_ref() else {
        return -22;
    };
    if out.is_null() {
        return -22;
    }
    match layout(source, stride, alignment) {
        Ok(v) => {
            out.write(v);
            0
        }
        Err(e) => e,
    }
}
/// RAM is one disjoint writable charged Object. It and the immutable Image
/// outlive all returned views and every Engine use of the prepared entries.
#[no_mangle]
pub unsafe extern "C" fn mos_model_flash_prompt_bind(
    source: *const PromptSource,
    stride: u32,
    alignment: u32,
    ram: *mut c_void,
    bytes: u64,
    out: *mut PromptBound,
) -> i32 {
    let Some(s) = source.as_ref() else {
        return -22;
    };
    if ram.is_null() || ram as usize & 4095 != 0 || out.is_null() || bytes > isize::MAX as u64 {
        return -22;
    }
    let l = match layout(s, stride, alignment) {
        Ok(v) => v,
        Err(e) => return e,
    };
    if bytes < l.bytes {
        return -22;
    }
    let ram = ram.cast::<u8>();
    let entries = ram.add(l.entries as usize).cast::<PromptEntry>();
    for k in 0..s.kernels {
        let e = s.entry.add(k as usize).read();
        entries.add(k as usize).write(PromptEntry {
            module: e.module,
            reserved: 0,
            name: if e.module == u32::MAX {
                ptr::null()
            } else {
                s.raw.add(e.name as usize).cast()
            },
        });
    }
    // These statistics lived in the zeroed inline owner before becoming a
    // charged variable tail. Initialize exactly their admitted layer spans.
    let layers = (*s.weights.geometry).layers as usize;
    ptr::write_bytes(ram.add(l.share_cpu_ns as usize), 0, layers * 8);
    ptr::write_bytes(ram.add(l.share_gpu_ns as usize), 0, layers * 8);
    ptr::write_bytes(ram.add(l.share_cpu_n as usize), 0, layers * 4);
    ptr::write_bytes(ram.add(l.share_gpu_n as usize), 0, layers * 4);
    ptr::write_bytes(ram.add(l.share_take as usize), 0, layers * 2);
    out.write(PromptBound {
        module_va: ram.add(l.module_va as usize).cast(),
        module_offset: ram.add(l.module_offset as usize).cast(),
        entries,
        kernels: ram.add(l.kernels as usize).cast(),
        template_offset: ram.add(l.template_offset as usize).cast(),
        tokens: ram.add(l.tokens as usize).cast(),
        share_cpu_ns: ram.add(l.share_cpu_ns as usize).cast(),
        share_gpu_ns: ram.add(l.share_gpu_ns as usize).cast(),
        share_cpu_n: ram.add(l.share_cpu_n as usize).cast(),
        share_gpu_n: ram.add(l.share_gpu_n as usize).cast(),
        share_take: ram.add(l.share_take as usize).cast(),
    });
    0
}
