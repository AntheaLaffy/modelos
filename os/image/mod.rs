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
/// numeric boundaries; Rust callers keep the named failure class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Error {
    /// A metadata field, extent or binding fails its existing admission rule.
    Invalid = -22,
    /// A required bank span or retained owner is absent.
    Missing = -2,
    /// The selected Image partition is not present.
    NoDevice = -19,
}
impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Invalid => "invalid Image metadata or binding",
            Self::Missing => "missing Image entry or mapping",
            Self::NoDevice => "Image partition not found",
        })
    }
}
impl core::error::Error for Error {}

/// An Image parse failure as the crate's result, keeping its class: a field
/// that failed admission, a format this build does not read, a span that is
/// absent, or a partition not on
/// the disk. Declared here, beside the error it translates, so every caller
/// keeps the class without a local copy.
impl From<Error> for crate::Error {
    fn from(error: Error) -> Self {
        match error {
            Error::Invalid => crate::Error::Invalid,
            Error::Missing => crate::Error::State,
            Error::NoDevice => crate::Error::State,
        }
    }
}

const INVALID: Error = Error::Invalid;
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
impl Header {
    /// The capacity envelope this header declares. Native and graph Images
    /// are registered through this one description.
    pub fn envelope(&self) -> Envelope {
        Envelope {
            key: self.key,
            bytes: self.bytes,
            layers: self.layers,
            hidden: self.hidden,
            kv_heads: self.kv_heads,
            vocab: self.vocab,
            family: self.family,
            programs: self.program_count,
            sequence: self.sequence,
            output: self.output,
            batch: self.batch,
            rows: self.rows,
        }
    }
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
        let programs =
            u64::from(h.tensors) + u64::from(h.tensor_count) * size_of::<TensorRecord>() as u64;
        let strings =
            u64::from(h.programs) + u64::from(h.program_count) * size_of::<ProgramRecord>() as u64;
        if h.magic != *b"MOSNDS01"
            || h.version != 1
            || h.header_bytes != size_of::<Header>() as u32
            || h.bytes != data.len() as u64
            || h.bytes > u32::MAX as u64
            || h.kv_heads == 0
            || h.tensor_count == 0
            || h.program_count == 0
            || h.tensors != size_of::<Header>() as u32
            || u64::from(h.programs) != programs
            || u64::from(h.strings) != strings
            || data.get(h.strings as usize) != Some(&0)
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
            d.string(t.name)?;
            if !(extent(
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
        }
        for i in 0..h.program_count {
            let p = d.program_record(i)?;
            d.program(i)?;
            if !extent(
                    p.offset,
                    p.bytes,
                    image.programs_offset,
                    image.programs_offset + image.programs_bytes,
                )
            {
                return Err(INVALID);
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
    pub fn bind<'a>(&self, directory: &'a [u8]) -> Result<NativeDirectory<'a>> {
        if directory.len() as u64 != self.directory.bytes {
            return Err(INVALID);
        }
        NativeDirectory::parse(directory, &self.raw)
    }
}
impl<'a> NativeDirectory<'a> {
    /// The declared envelope, straight from the header; its bytes are the
    /// whole disk's.
    pub fn envelope(&self) -> Envelope {
        Envelope {
            bytes: self.disk_bytes,
            ..self.header.envelope()
        }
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
/// Pure source selection and logical staging composition for activation.
pub mod loading;
pub use loading::{
    bank_base, class_extent, program_base, ImageLoad, ImageLoads, LoadBank, LoadSource,
    BANK_ALIGN, BANK_GAP,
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
pub use tensors::{Bank, InitSpan, Initialization, Span, Tensors};

mod payload;
pub use payload::{NativePart, ProgramPayload};

mod binding;
pub use binding::{BoundTensor, MappedPart, NativeBinding, TensorBinding};

mod bank_binding;
pub use bank_binding::{retained_range, BankBinding};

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

#[cfg(test)]
mod tests {
    use super::*;

    const DIRECTORY_BYTES: u64 = 8192;

    /// A first page whose three extents are one page each, followed by a
    /// directory of `DIRECTORY_BYTES`; returns the page and the disk size.
    fn page() -> ([u8; 4096], u64) {
        let h = ModelHeader {
            magic: *b"MOSNAT01",
            version: 3,
            header_bytes: 4096,
            bytes: 4 * 4096 + DIRECTORY_BYTES,
            weights_offset: 4096,
            weights_bytes: 4096,
            rope_offset: 8192,
            rope_bytes: 4096,
            programs_offset: 12288,
            programs_bytes: 4096,
            reserved_weights: [0; 32],
            reserved_rope: [0; 32],
            reserved_programs: [0; 32],
            tensors: 1,
            programs: 1,
            attention_backend: 0,
            attention_maximum: 0,
            reserved_numerical: [0; 32],
        };
        let d = Locator {
            magic: *b"MOSDESC1",
            offset: 16384,
            bytes: DIRECTORY_BYTES,
            version: 1,
            reserved: 0,
        };
        let mut page = [0u8; 4096];
        let at = size_of::<ModelHeader>();
        // Both are packed integer-and-byte-array records.
        unsafe {
            ptr::write_unaligned(page.as_mut_ptr().cast::<ModelHeader>(), h);
            ptr::write_unaligned(page.as_mut_ptr().add(at).cast::<Locator>(), d);
        }
        (page, h.bytes)
    }

    fn mutate(edit: impl FnOnce(&mut ModelHeader, &mut Locator)) -> Result<NativeHeader> {
        let (mut page, disk) = page();
        let at = size_of::<ModelHeader>();
        let mut h: ModelHeader = record(&page, 0).unwrap();
        let mut d: Locator = record(&page, at).unwrap();
        edit(&mut h, &mut d);
        unsafe {
            ptr::write_unaligned(page.as_mut_ptr().cast::<ModelHeader>(), h);
            ptr::write_unaligned(page.as_mut_ptr().add(at).cast::<Locator>(), d);
        }
        NativeHeader::parse(&page, disk)
    }

    #[test]
    fn a_header_names_its_three_extents_and_directory() {
        let (page, disk) = page();
        let header = NativeHeader::parse(&page, disk).expect("a consistent header is admitted");
        let at = |offset, bytes| FileRange { offset, bytes };
        assert_eq!(header.weights(), at(4096, 4096));
        assert_eq!(header.rotary(), at(8192, 4096));
        assert_eq!(header.programs(), at(12288, 4096));
        assert_eq!(header.directory(), at(16384, DIRECTORY_BYTES));
    }

    #[test]
    fn a_header_page_must_be_one_whole_page_of_the_whole_disk() {
        let (page, disk) = page();
        assert!(NativeHeader::parse(&page[..4095], disk).is_err());
        assert!(NativeHeader::parse(&page, disk + 4096).is_err());
        assert!(NativeHeader::parse(&page, disk - 1).is_err());
    }

    #[test]
    fn a_header_with_a_wrong_identity_or_reserved_field_is_refused() {
        assert!(mutate(|h, _| h.magic = *b"MOSNAT02").is_err());
        assert!(mutate(|h, _| h.version = 2).is_err());
        assert!(mutate(|h, _| h.tensors = 0).is_err());
        assert!(mutate(|h, _| h.programs = 0).is_err());
        assert!(mutate(|h, _| h.reserved_rope[31] = 1).is_err());
        assert!(mutate(|_, d| d.magic = *b"MOSDESC2").is_err());
        assert!(mutate(|_, d| d.version = 2).is_err());
        assert!(mutate(|_, d| d.reserved = 1).is_err());
    }

    #[test]
    fn an_extent_outside_its_own_range_is_refused() {
        // The weights must start after the header page and end before the rotary.
        assert!(mutate(|h, _| h.weights_offset = 0).is_err());
        assert!(mutate(|h, _| h.weights_bytes = 8192).is_err());
        assert!(mutate(|h, _| h.weights_bytes = 0).is_err());
        // The programs must end inside the disk.
        assert!(mutate(|h, _| h.programs_bytes = u64::MAX).is_err());
        assert!(mutate(|h, _| h.rope_offset = 8193).is_err());
    }

    #[test]
    fn the_directory_must_follow_the_programs_and_hold_its_tables() {
        assert!(mutate(|_, d| d.offset = 12288).is_err());
        assert!(mutate(|_, d| d.bytes = 0).is_err());
        assert!(mutate(|_, d| d.bytes = size_of::<Header>() as u64).is_err());
        assert!(mutate(|_, d| d.bytes = u64::from(u32::MAX) + 1).is_err());
    }

    /// A directory of `DIRECTORY_BYTES` for `page()`: tensors "weights" (in the
    /// weights extent), "rope" (in the rotary extent) and "blob" (inline RAW
    /// bytes), and programs "decode" (a kernel with an origin) and "helper"
    /// (function-only). `edit` may change the header and records first.
    pub(super) fn directory_bytes(
        edit: impl FnOnce(&mut Header, &mut [TensorRecord; 3], &mut [ProgramRecord; 2]),
    ) -> std::vec::Vec<u8> {
        let mut text = std::vec![0u8];
        let mut add = |s: &[u8]| {
            let at = text.len() as u32;
            text.extend_from_slice(s);
            text.push(0);
            at
        };
        let (model, weights, rope, blob) = (add(b"model"), add(b"weights"), add(b"rope"), add(b"blob"));
        let (decode, entry, helper, origin) = (add(b"decode"), add(b"entry"), add(b"helper"), add(b"origin"));
        let tensors = size_of::<Header>() as u32;
        let programs = tensors + 3 * size_of::<TensorRecord>() as u32;
        let strings = programs + 2 * size_of::<ProgramRecord>() as u32;
        let inline = strings + text.len() as u32;
        let mut h = Header {
            magic: *b"MOSNDS01",
            version: 1,
            header_bytes: size_of::<Header>() as u32,
            bytes: DIRECTORY_BYTES,
            key: 77,
            family: 0,
            layers: 1,
            hidden: 1,
            intermediate: 1,
            query_heads: 1,
            kv_heads: 1,
            head_dim: 1,
            vocab: 1,
            epsilon_bits: 0,
            sequence: 1,
            output: 1,
            batch: 1,
            rows: 1,
            kv_slots: 1,
            attention_backend: 0,
            attention_maximum: 0,
            name: strings + model,
            tensor_count: 3,
            program_count: 2,
            tensors,
            programs,
            strings,
        };
        let tensor = |name: u32, offset, bytes, flags, reserved| TensorRecord {
            name: strings + name,
            flags,
            offset,
            bytes,
            rows: 1,
            columns: 1,
            dtype: RAW_BYTES,
            reserved,
        };
        let mut t = [
            tensor(weights, 4096, 2048, 0, 0),
            tensor(rope, 8192, 512, 0, 0),
            tensor(blob, 4096, 4, INLINE_BYTES, inline),
        ];
        let program = |role: u32, entry: u32, origin: u32, flags, offset| ProgramRecord {
            role: strings + role,
            entry: strings + entry,
            origin: if origin == 0 { 0 } else { strings + origin },
            flags,
            offset,
            bytes: 64,
            max_sequences: 2,
            dynamic_shared: 16,
            reserved: [0; 2],
        };
        let mut p = [
            program(decode, entry, origin, 0, 12288),
            program(helper, entry, 0, 1, 12288 + 64),
        ];
        edit(&mut h, &mut t, &mut p);
        let mut v = std::vec![0u8; DIRECTORY_BYTES as usize];
        // Packed integer-and-byte-array records, written at their table offsets.
        unsafe {
            ptr::write_unaligned(v.as_mut_ptr().cast::<Header>(), h);
            for (i, r) in t.iter().enumerate() {
                let at = tensors as usize + i * size_of::<TensorRecord>();
                ptr::write_unaligned(v.as_mut_ptr().add(at).cast::<TensorRecord>(), *r);
            }
            for (i, r) in p.iter().enumerate() {
                let at = programs as usize + i * size_of::<ProgramRecord>();
                ptr::write_unaligned(v.as_mut_ptr().add(at).cast::<ProgramRecord>(), *r);
            }
        }
        v[strings as usize..][..text.len()].copy_from_slice(&text);
        v[inline as usize..][..4].copy_from_slice(&[9, 8, 7, 6]);
        v
    }

    pub(super) fn native_header() -> NativeHeader {
        let (page, disk) = page();
        NativeHeader::parse(&page, disk).unwrap()
    }

    #[test]
    fn a_native_directory_names_its_tensors_programs_and_inline_bytes() {
        let data = directory_bytes(|_, _, _| {});
        let d = native_header().bind(&data).expect("a consistent directory is bound");
        assert_eq!(d.name().unwrap(), b"model");
        assert_eq!(d.metadata().key, 77);
        assert_eq!(d.envelope().bytes, 4 * 4096 + DIRECTORY_BYTES);

        let weights = d.tensor_named(b"weights").unwrap();
        assert_eq!((weights.name, weights.offset, weights.bytes), (&b"weights"[..], 4096, 2048));
        assert_eq!(d.tensor_named(b"rope").unwrap().offset, 8192);
        assert!(d.tensor_named(b"absent").is_err());
        assert!(d.tensor(3).is_err());

        // Only the RAW tensor flagged inline has CPU-readable bytes.
        assert_eq!(d.tensor_inline(0).unwrap(), None);
        assert_eq!(d.tensor_inline_named(b"blob").unwrap(), Some(&[9u8, 8, 7, 6][..]));
        assert!(d.tensor_inline_named(b"absent").is_err());

        let decode = d.program_named(b"decode").unwrap();
        assert_eq!((decode.entry, decode.origin, decode.function_only), (&b"entry"[..], Some(&b"origin"[..]), false));
        assert_eq!((decode.offset, decode.bytes, decode.max_sequences, decode.dynamic_shared), (12288, 64, 2, 16));
        let helper = d.program_named(b"helper").unwrap();
        assert!(helper.function_only && helper.origin.is_none());
        assert!(d.program_named(b"absent").is_err());
        assert_eq!(d.programs().count(), 2);
        assert!(d.program(2).is_err());

        let programs = Programs::Native(d);
        assert_eq!((programs.count(), programs.key()), (2, 77));
        assert_eq!(programs.program(1).unwrap().role, b"helper");
        assert!(programs.program(2).is_err());
        let list = [helper];
        let bound = Programs::Bound { list: &list, key: 5 };
        assert_eq!((bound.count(), bound.key()), (1, 5));
        assert_eq!(bound.iter().count(), 1);
        assert!(bound.program(1).is_err());
    }

    #[test]
    fn a_native_directory_with_a_bad_record_is_refused_at_bind() {
        let bind = |edit: fn(&mut Header, &mut [TensorRecord; 3], &mut [ProgramRecord; 2])| {
            native_header().bind(&directory_bytes(edit)).is_err()
        };
        assert!(bind(|h, _, _| h.magic = *b"MOSNDS02"));
        assert!(bind(|h, _, _| h.version = 2));
        assert!(bind(|h, _, _| h.kv_heads = 0));
        assert!(bind(|h, _, _| h.tensor_count = 0));
        assert!(bind(|h, _, _| h.program_count = 0));
        assert!(bind(|h, _, _| h.name = 0));
        // A tensor must lie in the weights or rotary extent, and be non-empty.
        assert!(bind(|_, t, _| t[0].offset = 12288));
        assert!(bind(|_, t, _| t[0].bytes = 0));
        assert!(bind(|_, t, _| t[1].bytes = u64::MAX));
        // A program must lie in the programs extent.
        assert!(bind(|_, _, p| p[0].offset = 8192));
        assert!(bind(|_, _, p| p[1].bytes = 4096));
        // Inline bytes are RAW, non-empty, inside the directory and after the strings.
        assert!(bind(|_, t, _| t[2].dtype = 0));
        assert!(bind(|_, t, _| t[2].bytes = 0));
        assert!(bind(|_, t, _| t[2].reserved = DIRECTORY_BYTES as u32 - 2));
        assert!(bind(|h, t, _| t[2].reserved = h.strings));
        assert!(bind(|_, t, _| t[0].flags = 2));
    }

    #[test]
    fn a_directory_of_the_wrong_length_is_not_bound() {
        let (page, disk) = page();
        let header = NativeHeader::parse(&page, disk).unwrap();
        assert!(header.bind(&[0u8; 16]).is_err());
    }
}
