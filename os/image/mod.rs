// SPDX-License-Identifier: MIT
//! Immutable model-disk directories. Offsets are checked before views are
//! published; directory bytes stay borrowed through Instance retirement.
//!
//! This module performs no allocation, GPU work or transport selection. The
//! bounded reader retains its original source and RAM even when a read fails.
use core::{
    ffi::{c_char, c_void},
    mem::size_of,
    ptr, slice,
};

const INVALID: i32 = -22;
const UNSUPPORTED: i32 = -95;
type Result<T> = core::result::Result<T, i32>;

#[repr(C, packed)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ModelHeader {
    magic: [u8; 8],
    version: u32,
    header_bytes: u32,
    bytes: u64,
    weights_offset: u64,
    weights_bytes: u64,
    rope_offset: u64,
    rope_bytes: u64,
    programs_offset: u64,
    programs_bytes: u64,
    reserved_weights: [u8; 32],
    reserved_rope: [u8; 32],
    reserved_programs: [u8; 32],
    tensors: u32,
    programs: u32,
    attention_backend: u32,
    attention_maximum: u32,
    reserved_numerical: [u8; 32],
}
#[repr(C, packed)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Locator {
    magic: [u8; 8],
    offset: u64,
    bytes: u64,
    version: u32,
    reserved: u32,
}
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct Header {
    magic: [u8; 8],
    version: u32,
    header_bytes: u32,
    bytes: u64,
    key: u64,
    family: u32,
    layers: u32,
    hidden: u32,
    intermediate: u32,
    query_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    vocab: u32,
    epsilon_bits: u32,
    sequence: u32,
    output: u32,
    batch: u32,
    rows: u32,
    kv_slots: u32,
    attention_backend: u32,
    attention_maximum: u32,
    name: u32,
    tensor_count: u32,
    program_count: u32,
    tensors: u32,
    programs: u32,
    strings: u32,
}
#[repr(C, packed)]
#[derive(Clone, Copy)]
struct TensorRecord {
    name: u32,
    flags: u32,
    offset: u64,
    bytes: u64,
    rows: u32,
    columns: u32,
    dtype: u32,
    reserved: u32,
}
#[repr(C, packed)]
#[derive(Clone, Copy)]
struct ProgramRecord {
    role: u32,
    entry: u32,
    origin: u32,
    flags: u32,
    offset: u64,
    bytes: u64,
    max_sequences: u32,
    dynamic_shared: u32,
    reserved: [u32; 2],
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Descriptor {
    header: Header,
    data: *const u8,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Tensor {
    name: *const c_char,
    offset: u64,
    bytes: u64,
    rows: u32,
    columns: u32,
    dtype: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Program {
    role: *const c_char,
    entry: *const c_char,
    offset: u64,
    bytes: u64,
    max_sequences: u32,
    dynamic_shared: u32,
    function_only: u32,
    origin: *const c_char,
}
#[repr(C)]
pub struct Reader {
    cursor: u64,
    reader: *mut c_void,
    ram: *mut c_void,
    image: ModelHeader,
    locator: Locator,
    view: Descriptor,
    bound: bool,
    done: bool,
}
pub type Read = unsafe extern "C" fn(*mut c_void, u64, *mut c_void, u32) -> i32;

fn record<T: Copy>(bytes: &[u8], at: usize) -> Result<T> {
    let end = at.checked_add(size_of::<T>()).ok_or(INVALID)?;
    let data = bytes.get(at..end).ok_or(INVALID)?;
    // T is a disk record consisting solely of integers and byte arrays.
    Ok(unsafe { ptr::read_unaligned(data.as_ptr().cast::<T>()) })
}
fn extent(at: u64, bytes: u64, lo: u64, hi: u64) -> bool {
    bytes != 0 && lo <= hi && at >= lo && at <= hi && bytes <= hi - at
}
fn locate(page: &[u8], disk_bytes: u64) -> Result<Locator> {
    let h: ModelHeader = record(page, 0)?;
    if h.magic != *b"MOSNAT01" {
        return Err(INVALID);
    }
    if h.version == 2 {
        return Err(UNSUPPORTED);
    }
    if h.version != 3
        || h.header_bytes != 4096
        || h.bytes != disk_bytes
        || disk_bytes & 4095 != 0
        || h.tensors == 0
        || h.programs == 0
        || h.weights_offset < 4096
        || h.weights_offset & 4095 != 0
        || h.rope_offset & 4095 != 0
        || h.programs_offset & 4095 != 0
        || !extent(h.weights_offset, h.weights_bytes, 4096, h.rope_offset)
        || !extent(
            h.rope_offset,
            h.rope_bytes,
            h.rope_offset,
            h.programs_offset,
        )
        || !extent(
            h.programs_offset,
            h.programs_bytes,
            h.programs_offset,
            h.bytes,
        )
        || h.reserved_weights != [0; 32]
        || h.reserved_rope != [0; 32]
        || h.reserved_programs != [0; 32]
        || h.reserved_numerical != [0; 32]
    {
        return Err(INVALID);
    }
    let d: Locator = record(page, size_of::<ModelHeader>())?;
    let end = h
        .programs_offset
        .checked_add(h.programs_bytes)
        .ok_or(INVALID)?;
    let aligned = end.checked_add(4095).ok_or(INVALID)? & !4095;
    let tables = size_of::<Header>() as u64
        + u64::from(h.tensors) * size_of::<TensorRecord>() as u64
        + u64::from(h.programs) * size_of::<ProgramRecord>() as u64;
    if d.magic != *b"MOSDESC1"
        || d.version != 1
        || d.reserved != 0
        || d.offset != aligned
        || d.bytes < size_of::<Header>() as u64
        || tables >= d.bytes
        || d.bytes > u32::MAX as u64
        || !extent(d.offset, d.bytes, d.offset, h.bytes)
        || h.bytes - d.offset - d.bytes >= 4096
    {
        return Err(INVALID);
    }
    Ok(d)
}
/// A checked, allocation-free borrowed view. Integer/string lookups remain
/// bounds checked; raw pointers appear only at the existing Linux C ABI.
struct View<'a> {
    header: Header,
    data: &'a [u8],
}
impl<'a> View<'a> {
    fn string(&self, at: u32) -> Result<&'a [u8]> {
        if at == 0 || at < self.header.strings {
            return Err(INVALID);
        }
        let data = self.data.get(at as usize..).ok_or(INVALID)?;
        let n = data.iter().position(|&b| b == 0).ok_or(INVALID)?;
        if n == 0 {
            return Err(INVALID);
        }
        Ok(&data[..n])
    }
    fn tensor_record(&self, index: u32) -> Result<TensorRecord> {
        if index >= self.header.tensor_count {
            return Err(INVALID);
        }
        record(
            self.data,
            self.header.tensors as usize + index as usize * size_of::<TensorRecord>(),
        )
    }
    fn program_record(&self, index: u32) -> Result<ProgramRecord> {
        if index >= self.header.program_count {
            return Err(INVALID);
        }
        record(
            self.data,
            self.header.programs as usize + index as usize * size_of::<ProgramRecord>(),
        )
    }
    fn tensor(&self, index: u32) -> Result<Tensor> {
        let t = self.tensor_record(index)?;
        Ok(Tensor {
            name: self.string(t.name)?.as_ptr().cast(),
            offset: t.offset,
            bytes: t.bytes,
            rows: t.rows,
            columns: t.columns,
            dtype: t.dtype,
        })
    }
    fn program(&self, index: u32) -> Result<Program> {
        let p = self.program_record(index)?;
        Ok(Program {
            role: self.string(p.role)?.as_ptr().cast(),
            entry: self.string(p.entry)?.as_ptr().cast(),
            offset: p.offset,
            bytes: p.bytes,
            max_sequences: p.max_sequences,
            dynamic_shared: p.dynamic_shared,
            function_only: p.flags & 1,
            origin: if p.origin == 0 {
                ptr::null()
            } else {
                self.string(p.origin)?.as_ptr().cast()
            },
        })
    }
    fn parse(data: &'a [u8], image: &ModelHeader) -> Result<Self> {
        let h: Header = record(data, 0)?;
        let d = Self { header: h, data };
        let epsilon = h.epsilon_bits;
        let programs =
            u64::from(h.tensors) + u64::from(h.tensor_count) * size_of::<TensorRecord>() as u64;
        let strings =
            u64::from(h.programs) + u64::from(h.program_count) * size_of::<ProgramRecord>() as u64;
        if h.magic != *b"MOSNDS01"
            || h.version != 1
            || h.header_bytes != size_of::<Header>() as u32
            || h.bytes != data.len() as u64
            || h.bytes > u32::MAX as u64
            || h.key == 0
            || h.family > 1
            || h.layers == 0
            || h.hidden == 0
            || h.intermediate == 0
            || h.query_heads == 0
            || h.kv_heads == 0
            || h.query_heads % h.kv_heads != 0
            || h.head_dim == 0
            || h.vocab == 0
            || epsilon == 0
            || epsilon >> 31 != 0
            || epsilon & 0x7f800000 == 0x7f800000
            || h.sequence < 2
            || h.output == 0
            || h.output >= h.sequence
            || h.batch == 0
            || h.rows == 0
            || h.kv_slots < 17
            || (h.kv_slots - 1) % 16 != 0
            || h.attention_backend != h.family + 1
            || h.attention_backend != image.attention_backend
            || h.attention_maximum == 0
            || h.attention_maximum != image.attention_maximum
            || h.tensor_count != image.tensors
            || h.program_count != image.programs
            || h.tensor_count == 0
            || h.program_count == 0
            || h.tensors != size_of::<Header>() as u32
            || u64::from(h.programs) != programs
            || u64::from(h.strings) != strings
            || data.get(h.strings as usize) != Some(&0)
        {
            return Err(INVALID);
        }
        d.string(h.name)?;
        if image.weights_offset > image.rope_offset
            || image.rope_offset > image.programs_offset
            || image.programs_offset > image.bytes
            || image.programs_bytes > image.bytes - image.programs_offset
            || image.rope_bytes > image.programs_offset - image.rope_offset
            || image.weights_bytes > image.rope_offset - image.weights_offset
        {
            return Err(INVALID);
        }
        for i in 0..h.tensor_count {
            let t = d.tensor_record(i)?;
            let name = d.string(t.name)?;
            let width = match t.dtype {
                0 => 2u64,
                1 => 4,
                _ => return Err(INVALID),
            };
            let bytes = u64::from(t.rows)
                .checked_mul(u64::from(t.columns))
                .and_then(|v| v.checked_mul(width))
                .ok_or(INVALID)?;
            if t.flags != 0
                || t.reserved != 0
                || t.rows == 0
                || t.columns == 0
                || t.bytes != bytes
                || !(extent(
                    t.offset,
                    t.bytes,
                    image.weights_offset,
                    image.weights_offset + image.weights_bytes,
                ) || extent(
                    t.offset,
                    t.bytes,
                    image.rope_offset,
                    image.rope_offset + image.rope_bytes,
                ))
            {
                return Err(INVALID);
            }
            for j in 0..i {
                if name == d.string(d.tensor_record(j)?.name)? {
                    return Err(INVALID);
                }
            }
        }
        for i in 0..h.program_count {
            let p = d.program_record(i)?;
            d.program(i)?;
            let reserved = p.reserved;
            if p.flags & !1 != 0
                || reserved != [0; 2]
                || !extent(
                    p.offset,
                    p.bytes,
                    image.programs_offset,
                    image.programs_offset + image.programs_bytes,
                )
            {
                return Err(INVALID);
            }
            for j in 0..i {
                if d.string(p.role)? == d.string(d.program_record(j)?.role)? {
                    return Err(INVALID);
                }
            }
        }
        Ok(d)
    }
    fn shape(&self, name: &[u8], rows: u64, columns: u64, dtype: u32) -> Result<()> {
        for i in 0..self.header.tensor_count {
            let t = self.tensor_record(i)?;
            if self.string(t.name)? == name {
                return if u64::from(t.rows) == rows
                    && u64::from(t.columns) == columns
                    && t.dtype == dtype
                {
                    Ok(())
                } else {
                    Err(INVALID)
                };
            }
        }
        Err(INVALID)
    }
    fn qwen(&self) -> Result<()> {
        let h = self.header;
        if u64::from(h.tensor_count) != u64::from(h.layers) * 8 + 4 {
            return Err(INVALID);
        }
        self.shape(
            b"model.embed_tokens.weight",
            h.vocab as u64,
            h.hidden as u64,
            0,
        )?;
        self.shape(b"lm_head.weight", h.vocab as u64, h.hidden as u64, 0)?;
        self.shape(b"model.norm.weight", 1, h.hidden as u64, 0)?;
        for layer in 0..h.layers {
            use core::fmt::Write;
            let mut name = Name {
                data: [0; 96],
                used: 0,
            };
            write!(&mut name, "model.layers.{layer}.").map_err(|_| INVALID)?;
            let prefix = name.used;
            let shapes = [
                ("input_layernorm.weight", 1, h.hidden as u64),
                ("post_attention_layernorm.weight", 1, h.hidden as u64),
                ("self_attn.q_norm.weight", 1, h.head_dim as u64),
                ("self_attn.k_norm.weight", 1, h.head_dim as u64),
                (
                    "self_attn.o_proj.weight",
                    h.hidden as u64,
                    u64::from(h.query_heads) * u64::from(h.head_dim),
                ),
                (
                    "mlp.down_proj.weight",
                    h.hidden as u64,
                    h.intermediate as u64,
                ),
                (
                    "self_attn.qkv_proj.weight",
                    (u64::from(h.query_heads) + 2 * u64::from(h.kv_heads)) * u64::from(h.head_dim),
                    h.hidden as u64,
                ),
                (
                    "mlp.gate_up_proj.weight",
                    2 * u64::from(h.intermediate),
                    h.hidden as u64,
                ),
            ];
            for (suffix, rows, columns) in shapes {
                name.used = prefix;
                name.write_str(suffix).map_err(|_| INVALID)?;
                self.shape(&name.data[..name.used], rows, columns, 0)?;
            }
        }
        for i in 0..h.tensor_count {
            let t = self.tensor_record(i)?;
            if self.string(t.name)? == b"rotary.cos_sin" {
                return if t.rows >= h.sequence
                    && t.columns == h.head_dim
                    && t.dtype == u32::from(h.family == 0)
                {
                    Ok(())
                } else {
                    Err(INVALID)
                };
            }
        }
        Err(INVALID)
    }
}
struct Name {
    data: [u8; 96],
    used: usize,
}
impl core::fmt::Write for Name {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let end = self.used.checked_add(s.len()).ok_or(core::fmt::Error)?;
        self.data
            .get_mut(self.used..end)
            .ok_or(core::fmt::Error)?
            .copy_from_slice(s.as_bytes());
        self.used = end;
        Ok(())
    }
}
// The C ABI borrows caller-owned input. All output records are assigned only
// on success. Callers keep directory memory immutable and valid until retired.
// Input, cursor and output memory must be valid, aligned to their ABI types,
// and disjoint for every call. The page argument always names 4096 bytes.
unsafe fn view<'a>(d: *const Descriptor) -> Result<View<'a>> {
    let d = d.as_ref().ok_or(INVALID)?;
    if d.data.is_null() || d.header.bytes > isize::MAX as u64 {
        return Err(INVALID);
    }
    Ok(View {
        header: d.header,
        data: slice::from_raw_parts(d.data, d.header.bytes as usize),
    })
}
#[no_mangle]
pub unsafe extern "C" fn mos_native_descriptor_locate(
    page: *const c_void,
    disk_bytes: u64,
    out: *mut Locator,
) -> i32 {
    if page.is_null() || out.is_null() {
        return INVALID;
    }
    match locate(slice::from_raw_parts(page.cast(), 4096), disk_bytes) {
        Ok(d) => {
            out.write(d);
            0
        }
        Err(e) => e,
    }
}
#[no_mangle]
pub unsafe extern "C" fn mos_native_descriptor_parse(
    data: *const c_void,
    bytes: u64,
    image: *const ModelHeader,
    out: *mut Descriptor,
) -> i32 {
    if data.is_null() || image.is_null() || out.is_null() || bytes > isize::MAX as u64 {
        return INVALID;
    }
    let image = ptr::read_unaligned(image);
    match View::parse(slice::from_raw_parts(data.cast(), bytes as usize), &image) {
        Ok(d) => {
            out.write(Descriptor {
                header: d.header,
                data: d.data.as_ptr(),
            });
            0
        }
        Err(e) => e,
    }
}
#[no_mangle]
pub unsafe extern "C" fn mos_native_descriptor_string(
    d: *const Descriptor,
    at: u32,
) -> *const c_char {
    match view(d).and_then(|d| d.string(at)) {
        Ok(s) => s.as_ptr().cast(),
        Err(_) => ptr::null(),
    }
}
#[no_mangle]
pub unsafe extern "C" fn mos_native_descriptor_tensor(
    d: *const Descriptor,
    index: u32,
    out: *mut Tensor,
) -> i32 {
    if out.is_null() {
        return INVALID;
    }
    match view(d).and_then(|d| d.tensor(index)) {
        Ok(t) => {
            out.write(t);
            0
        }
        Err(e) => e,
    }
}
#[no_mangle]
pub unsafe extern "C" fn mos_native_descriptor_program(
    d: *const Descriptor,
    index: u32,
    out: *mut Program,
) -> i32 {
    if out.is_null() {
        return INVALID;
    }
    match view(d).and_then(|d| d.program(index)) {
        Ok(p) => {
            out.write(p);
            0
        }
        Err(e) => e,
    }
}
#[no_mangle]
pub unsafe extern "C" fn mos_native_descriptor_qwen(d: *const Descriptor) -> i32 {
    match view(d).and_then(|d| d.qwen()) {
        Ok(()) => 0,
        Err(e) => e,
    }
}
#[no_mangle]
pub unsafe extern "C" fn mos_native_descriptor_read_poll(
    read: *mut Reader,
    reader: *mut c_void,
    page: *const c_void,
    disk_bytes: u64,
    ram: *mut c_void,
    capacity: u64,
    out: *mut Descriptor,
    transport: Option<Read>,
) -> i32 {
    if read.is_null()
        || reader.is_null()
        || page.is_null()
        || ram.is_null()
        || out.is_null()
        || transport.is_none()
    {
        return INVALID;
    }
    let read = &mut *read;
    let image: ModelHeader = ptr::read_unaligned(page.cast());
    let loc = match locate(slice::from_raw_parts(page.cast(), 4096), disk_bytes) {
        Ok(d) => d,
        Err(e) => return e,
    };
    let bytes = (loc.bytes + 511) & !511;
    if capacity < bytes || read.cursor > bytes || read.cursor & 511 != 0 {
        return INVALID;
    }
    if !read.bound {
        if read.cursor != 0 || read.done {
            return INVALID;
        }
        read.reader = reader;
        read.ram = ram;
        read.image = image;
        read.locator = loc;
        read.bound = true;
    } else if read.reader != reader || read.ram != ram || read.image != image || read.locator != loc
    {
        return INVALID;
    }
    if read.done {
        if read.view.data != ram.cast()
            || read.view.header.bytes != loc.bytes
            || read.cursor != bytes
        {
            return INVALID;
        }
        out.write(read.view);
        return 1;
    }
    if read.cursor < bytes {
        let count = (bytes - read.cursor).min(1 << 20) as u32;
        let rc = transport.unwrap()(
            reader,
            loc.offset + read.cursor,
            ram.cast::<u8>().add(read.cursor as usize).cast(),
            count,
        );
        if rc != 0 {
            return if rc < 0 { rc } else { -5 };
        }
        read.cursor += u64::from(count);
        if read.cursor < bytes {
            return 0;
        }
    }
    match View::parse(
        slice::from_raw_parts(ram.cast(), loc.bytes as usize),
        &image,
    ) {
        Ok(d) => {
            read.view = Descriptor {
                header: d.header,
                data: d.data.as_ptr(),
            };
            read.done = true;
            out.write(read.view);
            1
        }
        Err(e) => e,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn disk_and_c_abi_sizes_remain_explicit() {
        assert_eq!(size_of::<ModelHeader>(), 216);
        assert_eq!(size_of::<Locator>(), 32);
        assert_eq!(size_of::<Header>(), 120);
        assert_eq!(size_of::<TensorRecord>(), 40);
        assert_eq!(size_of::<ProgramRecord>(), 48);
        assert_eq!(size_of::<Descriptor>(), 128);
        assert_eq!(size_of::<Tensor>(), 40);
        assert_eq!(size_of::<Program>(), 56);
        assert_eq!(size_of::<Reader>(), 408);
    }
    #[test]
    fn untrusted_offsets_and_overflow_do_not_construct_records() {
        assert!(record::<Header>(&[0; 119], 0).is_err());
        assert!(record::<u64>(&[0; 8], usize::MAX).is_err());
        assert!(!extent(u64::MAX, 1, 0, u64::MAX));
        assert!(locate(&[0; 4096], u64::MAX).is_err());
    }
}

mod layout;

mod directory;

mod activation;

mod tensors;

mod loader;

mod graphs;

// The module root is the Rust interface; implementations remain private.
pub use directory::{Directory, Description, OwnerBinding,
    mos_image_directory_describe, mos_image_owner_layout};
pub use activation::{Activation, Ports as ActivationPorts, mos_image_activate_poll};
pub use layout::{Geometry, Limits, Layout, mos_native_layout_derive};
pub use graphs::{Abi as GraphAbi, View as GraphView, Context as ProgramContext,
    Workspace as GraphWorkspace, mos_image_graph_bind};
pub use tensors::{Bank as TensorBank, Span as TensorSpan, Source as TensorSource};
pub use loader::{Ports as LoaderPorts, Resident, Mapping, Extent,
    mos_image_activation_post, mos_image_activation_poll, mos_image_activation_view,
    mos_image_activation_memory, mos_image_activation_retire};
