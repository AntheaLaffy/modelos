// SPDX-License-Identifier: MIT
//! Immutable model-disk directories. Offsets are checked before views are
//! published; directory bytes stay borrowed through Instance retirement.
//!
//! Parsed metadata remains allocation-free. `activation` owns the one runtime
//! reader, retained RAM/mappings and initialization Steps; failures preserve
//! every original owner until actual drainage/reset. Parsing alone is not Ready.
use core::{mem::size_of, ptr};

/// Image admission and binding failure, independent of a caller's transport.
/// Discriminants preserve existing control/boot status values at the few
/// legacy numeric boundaries; Rust callers keep the named failure class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Error {
    /// A metadata field, extent or binding fails its existing admission rule.
    Invalid = -22,
    /// The selected on-disk format/version is unsupported.
    Unsupported = -95,
    /// A required bank span or retained owner is absent.
    Missing = -2,
    /// The retained Object identity disagrees with its actual Mapping.
    Stale = -116,
    /// The selected Image partition is not present.
    NoDevice = -19,
}
impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Invalid => "invalid Image metadata or binding",
            Self::Unsupported => "unsupported Image format",
            Self::Missing => "missing Image entry or mapping",
            Self::Stale => "stale Image mapping identity",
            Self::NoDevice => "Image partition not found",
        })
    }
}
impl core::error::Error for Error {}

/// An Image parse failure as the crate's result, keeping its class: a field
/// that failed admission, a format this build does not read, a span that is
/// absent, an identity that disagrees with its mapping, or a partition not on
/// the disk. Declared here, beside the error it translates, so every caller
/// keeps the class without a local copy.
impl From<Error> for crate::Error {
    fn from(error: Error) -> Self {
        match error {
            Error::Invalid => crate::Error::Invalid,
            Error::Unsupported => crate::Error::Engine,
            Error::Missing => crate::Error::State,
            Error::Stale => crate::Error::Stale,
            Error::NoDevice => crate::Error::State,
        }
    }
}

const INVALID: Error = Error::Invalid;
const UNSUPPORTED: Error = Error::Unsupported;
/// Image metadata/binding result; device execution keeps its own completion.
pub type Result<T> = core::result::Result<T, Error>;

/// Opaque immutable bytes. Arithmetic dtype, rank and strides belong to the
/// model's own schema; the common directory carries only the exact extent.
pub const RAW_BYTES: u32 = 2;
/// RAW inputs may additionally retain a CPU-readable view inside the same
/// immutable directory. Their original bank/file extent remains authoritative.
const INLINE_BYTES: u32 = 1;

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
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Header {
    pub magic: [u8; 8],
    pub version: u32,
    pub header_bytes: u32,
    pub bytes: u64,
    pub key: u64,
    pub family: u32,
    pub layers: u32,
    pub hidden: u32,
    pub intermediate: u32,
    pub query_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub vocab: u32,
    pub epsilon_bits: u32,
    pub sequence: u32,
    pub output: u32,
    pub batch: u32,
    pub rows: u32,
    pub kv_slots: u32,
    pub attention_backend: u32,
    pub attention_maximum: u32,
    pub name: u32,
    pub tensor_count: u32,
    pub program_count: u32,
    pub tensors: u32,
    pub programs: u32,
    pub strings: u32,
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
/// Immutable tensor source; its name borrows the admitted directory.
#[derive(Clone, Copy, Debug)]
pub struct Tensor<'a> {
    pub name: &'a [u8],
    pub offset: u64,
    pub bytes: u64,
    pub rows: u32,
    pub columns: u32,
    pub dtype: u32,
}
/// Where a graph Image's own ELF module bodies begin inside its admitted
/// bytes: one constant for the whole Image.
///
/// The runtime's `programs` container indexes the model's modules from its
/// own origin, one constant before the bodies. Measured against the shipped
/// Image: all 24 modules' bodies sit at `prog_offset + 584,451,752`, and
/// each one's next body starts exactly one module size later. It lives here,
/// not with the activation, because the model names its own modules and the
/// model crate builds without the kernel feature.
pub const MODULE_BASE: u64 = 584_451_752;
/// One dispatchable kernel in a graph Image: which program bank holds it and
/// the original mangled symbol to bind.
///
/// A native Image's directory names a `Program` per module, so the Image
/// itself says which entry to bind. A graph Image's directory names only its
/// banks, so the model's prompt names the symbol and this pair carries it
/// across the trait without `os` parsing a prompt format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelBinding<'a> {
    /// Which program bank the kernel's module lives in, 0-based.
    pub bank: u32,
    /// The module's own body inside the Image's admitted bytes: its file
    /// offset and length. A graph Image's `programs` container indexes the
    /// modules differently from where their ELF bodies actually sit, so the
    /// model names the real bytes rather than `os` deriving them.
    pub offset: u64,
    pub bytes: u64,
    /// The module has no dispatchable entry, so it binds as a `Function`.
    pub function_only: bool,
    pub symbol: &'a [u8],
}
impl<'a> KernelBinding<'a> {
    /// The program record an activation loads for this binding. A graph
    /// Image's model names its programs this way, so the role is `graph`,
    /// with no per-sequence limit, dynamic shared memory or origin. The boot
    /// route and the model's own recorder use this one record.
    pub fn program(&self) -> Program<'a> {
        Program {
            role: b"graph",
            entry: self.symbol,
            offset: self.offset,
            bytes: self.bytes,
            max_sequences: 0,
            dynamic_shared: 0,
            function_only: self.function_only,
            origin: None,
        }
    }
}
/// Original module and entry point, with an explicit source identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Program<'a> {
    pub role: &'a [u8],
    pub entry: &'a [u8],
    pub offset: u64,
    pub bytes: u64,
    pub max_sequences: u32,
    pub dynamic_shared: u32,
    pub function_only: bool,
    pub origin: Option<&'a [u8]>,
}

/// The programs one activation uploads. A native Image's directory names
/// them itself; a graph Image's directory names only banks, so its model
/// names them (`Model::kernel_bindings`) and the activation lends that list
/// here. Both go through the same module loader, registry and Step.
#[derive(Clone, Copy)]
pub enum Programs<'a> {
    Native(NativeDirectory<'a>),
    Bound { list: &'a [Program<'a>], key: u64 },
}
impl<'a> Programs<'a> {
    pub fn count(&self) -> u32 {
        match self {
            Self::Native(d) => d.metadata().program_count,
            Self::Bound { list, .. } => list.len() as u32,
        }
    }
    pub fn program(&self, index: u32) -> Result<Program<'a>> {
        match self {
            Self::Native(d) => d.program(index),
            Self::Bound { list, .. } => list.get(index as usize).copied().ok_or(INVALID),
        }
    }
    pub fn iter(&self) -> impl Iterator<Item = Result<Program<'a>>> + Clone + '_ {
        (0..self.count()).map(move |i| self.program(i))
    }
    /// The Program identity a GPU Op carries.
    pub fn key(&self) -> u64 {
        match self {
            Self::Native(d) => d.metadata().key,
            Self::Bound { key, .. } => *key,
        }
    }
}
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
/// bounds checked; this view grants no initialization or Mapping ownership.
#[derive(Clone, Copy)]
pub struct NativeDirectory<'a> {
    header: Header,
    disk_bytes: u64,
    data: &'a [u8],
    strings_end: usize,
}
impl<'a> NativeDirectory<'a> {
    fn string(&self, at: u32) -> Result<&'a [u8]> {
        if at == 0 || at < self.header.strings {
            return Err(INVALID);
        }
        let data = self
            .data
            .get(at as usize..self.strings_end)
            .ok_or(INVALID)?;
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
    pub fn tensor(&self, index: u32) -> Result<Tensor<'a>> {
        let t = self.tensor_record(index)?;
        Ok(Tensor {
            name: self.string(t.name)?,
            offset: t.offset,
            bytes: t.bytes,
            rows: t.rows,
            columns: t.columns,
            dtype: t.dtype,
        })
    }
    /// All original modules in admitted Image order, including callable functions.
    pub fn programs(&self) -> impl Iterator<Item = Result<Program<'a>>> + '_ {
        (0..self.header.program_count).map(|i| self.program(i))
    }
    pub fn program(&self, index: u32) -> Result<Program<'a>> {
        let p = self.program_record(index)?;
        Ok(Program {
            role: self.string(p.role)?,
            entry: self.string(p.entry)?,
            offset: p.offset,
            bytes: p.bytes,
            max_sequences: p.max_sequences,
            dynamic_shared: p.dynamic_shared,
            function_only: p.flags & 1 != 0,
            origin: if p.origin == 0 {
                None
            } else {
                Some(self.string(p.origin)?)
            },
        })
    }
    fn parse(data: &'a [u8], image: &ModelHeader) -> Result<Self> {
        let h: Header = record(data, 0)?;
        let mut d = Self {
            header: h,
            data,
            disk_bytes: image.bytes,
            strings_end: data.len(),
        };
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
        // Inline data follows every string. Derive the text boundary from
        // declared spans before resolving names; a payload is never a name.
        for i in 0..h.tensor_count {
            let t = d.tensor_record(i)?;
            if t.flags & !INLINE_BYTES != 0 || t.flags == 0 && t.reserved != 0 {
                return Err(INVALID);
            }
            if t.flags & INLINE_BYTES != 0 {
                if t.dtype != RAW_BYTES
                    || t.reserved <= h.strings
                    || t.bytes == 0
                    || (t.reserved as u64)
                        .checked_add(t.bytes)
                        .is_none_or(|end| end > data.len() as u64)
                {
                    return Err(INVALID);
                }
                d.strings_end = d.strings_end.min(t.reserved as usize);
            }
        }
        // Recheck the catalogue name against the bounded text region too.
        d.string(h.name)?;
        for i in 0..h.tensor_count {
            let t = d.tensor_record(i)?;
            let name = d.string(t.name)?;
            let width = match t.dtype {
                0 => 2u64,
                1 => 4,
                RAW_BYTES => 1,
                _ => return Err(INVALID),
            };
            let bytes = if t.dtype == RAW_BYTES {
                if t.rows != 0 || t.columns != 0 {
                    return Err(INVALID);
                }
                t.bytes
            } else {
                u64::from(t.rows)
                    .checked_mul(u64::from(t.columns))
                    .and_then(|v| v.checked_mul(width))
                    .ok_or(INVALID)?
            };
            if t.dtype != RAW_BYTES && (t.rows == 0 || t.columns == 0)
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
    pub fn metadata(&self) -> Header {
        self.header
    }
    pub fn tensor_named(&self, name: &[u8]) -> Result<Tensor<'a>> {
        for i in 0..self.header.tensor_count {
            if self.string(self.tensor_record(i)?.name)? == name {
                return self.tensor(i);
            }
        }
        Err(INVALID)
    }
    /// Optional CPU-readable RAW bytes retained by this SAME directory owner.
    /// This neither maps the tensor nor initializes its bank or GPU view.
    /// Model code alone interprets the opaque payload.
    pub fn tensor_inline(&self, index: u32) -> Result<Option<&'a [u8]>> {
        let t = self.tensor_record(index)?;
        if t.flags & INLINE_BYTES == 0 {
            return Ok(None);
        }
        let start = t.reserved as usize;
        let bytes = usize::try_from(t.bytes).map_err(|_| INVALID)?;
        Ok(Some(
            self.data
                .get(start..start.checked_add(bytes).ok_or(INVALID)?)
                .ok_or(INVALID)?,
        ))
    }
    pub fn tensor_inline_named(&self, name: &[u8]) -> Result<Option<&'a [u8]>> {
        for i in 0..self.header.tensor_count {
            if self.string(self.tensor_record(i)?.name)? == name {
                return self.tensor_inline(i);
            }
        }
        Err(INVALID)
    }
}
/// Header admission precedes any live allocation. The actual opened disk's
/// capacity is authoritative, independently for every selected model.
#[derive(Clone, Copy)]
pub struct NativeHeader {
    raw: ModelHeader,
    directory: Locator,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileRange {
    pub offset: u64,
    pub bytes: u64,
}
/// Admitted catalogue key, whole model-disk size and declared capacity.
/// Directory length and disk size are not substitutes for model identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Envelope {
    pub key: u64,
    pub bytes: u64,
    pub layers: u32,
    pub hidden: u32,
    pub kv_heads: u32,
    pub vocab: u32,
    pub family: u32,
    pub programs: u32,
    pub sequence: u32,
    pub output: u32,
    pub batch: u32,
    pub rows: u32,
}
impl NativeHeader {
    pub fn parse(page: &[u8], disk_bytes: u64) -> Result<Self> {
        if page.len() != 4096 {
            return Err(INVALID);
        }
        Ok(Self {
            raw: record(page, 0)?,
            directory: locate(page, disk_bytes)?,
        })
    }
    pub fn directory(&self) -> FileRange {
        FileRange {
            offset: self.directory.offset,
            bytes: self.directory.bytes,
        }
    }
    pub fn weights(&self) -> FileRange {
        FileRange {
            offset: self.raw.weights_offset,
            bytes: self.raw.weights_bytes,
        }
    }
    pub fn rotary(&self) -> FileRange {
        FileRange {
            offset: self.raw.rope_offset,
            bytes: self.raw.rope_bytes,
        }
    }
    pub fn programs(&self) -> FileRange {
        FileRange {
            offset: self.raw.programs_offset,
            bytes: self.raw.programs_bytes,
        }
    }
    /// The declared capacity envelope, read from the Image's own header.
    /// These are the words the C engine took from the loaded source, and they
    /// come from the Image, so no context has to be asked.
    pub fn envelope(&self, directory: &[u8]) -> Result<Envelope> {
        self.bind(directory)?.envelope()
    }
    pub fn bind<'a>(&self, directory: &'a [u8]) -> Result<NativeDirectory<'a>> {
        if directory.len() as u64 != self.directory.bytes {
            return Err(INVALID);
        }
        NativeDirectory::parse(directory, &self.raw)
    }
}
impl<'a> NativeDirectory<'a> {
    /// The declared envelope, straight from the checked header. Nothing here
    /// is measured: it is what the Image says it holds.
    pub fn envelope(&self) -> Result<Envelope> {
        let h = self.header;
        if h.sequence == 0 || h.batch == 0 || h.rows == 0 || h.vocab == 0 {
            return Err(INVALID);
        }
        Ok(Envelope {
            key: h.key,
            bytes: self.disk_bytes,
            layers: h.layers,
            hidden: h.hidden,
            kv_heads: h.kv_heads,
            vocab: h.vocab,
            family: h.family,
            programs: h.program_count,
            sequence: h.sequence,
            output: h.output,
            batch: h.batch,
            rows: h.rows,
        })
    }
    pub fn name(&self) -> Result<&'a [u8]> {
        self.string(self.header.name)
    }
    pub fn program_named(&self, role: &[u8]) -> Result<Program<'a>> {
        for i in 0..self.header.program_count {
            let p = self.program(i)?;
            if p.role == role {
                return Ok(p);
            }
        }
        Err(INVALID)
    }
}

mod directory;

/// The sole retained runtime activation over original devices and Steps.
#[cfg(feature = "kernel")]
pub mod activation;
/// Pure source selection and logical staging composition for activation: one
/// checked load plan behind both Image formats.
pub mod loading;
pub use loading::{
    bank_base, class_extent, program_base, ImageLoad, ImageLoads, LoadBank, LoadSource, Loads,
    NativeLoads, BANK_ALIGN, BANK_GAP,
};

mod tensors;

mod graphs;

// The module root is the Rust interface. Parsed views borrow the immutable
// Image, while allocation, activation Steps and retirement belong to Engine.
pub use directory::{Alias, Description, Directory, Part, ProgramBank};
pub use graphs::{
    Context as ProgramContext, Counter as GraphCounter, Fence as GraphFence, Graphs,
    Push as GraphPush, Qmd as GraphQmd, Template as GraphTemplate, Wait as GraphWait,
    DRAFT as TEMPLATE_DRAFT, DRAFT_PROMPT as TEMPLATE_DRAFT_PROMPT, PREFILL as TEMPLATE_PREFILL,
    WINDOW as TEMPLATE_WINDOW, WINDOW_SLOTS as TEMPLATE_WINDOW_SLOTS,
};
pub use tensors::{Bank as TensorBank, InitSpan, Initialization, Span as TensorSpan, Tensors};

mod payload;
pub use payload::{NativePart, ProgramPayload};

mod binding;
pub use binding::{BoundTensor, MappedPart, NativeBinding, TensorBinding};

mod bank_binding;
pub use bank_binding::{retained_range, BankBinding, BankObject, BoundRange};

mod boot;
pub use boot::{
    Arena as BootArena, BootCatalogue, ModelSource, RamDescriptor as BootRamDescriptor,
    RamSource as BootRamSource, Segment as BootSegment,
};

mod sources;
pub use sources::{SourceObject, Sources};

/// Original system boot placements and payload Ops bound to canonical Memory/Step.
pub mod boot_memory;

/// Shared original Image checksum, including bounded payload verification.
pub mod checksum;
/// Checked original GPT partition geometry; no storage driver.
pub mod gpt;

/// Original uploaded module/source registry and its single upload capability.
pub mod modules;
