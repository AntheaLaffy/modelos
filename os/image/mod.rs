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
            Error::Missing | Error::NoDevice => crate::Error::State,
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
    ordinal: u32,
    reserved: u32,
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
/// One dispatchable kernel in a graph Image: which program bank holds it and
/// the original mangled symbol to bind.
///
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

/// Read one bounded Image record.
///
/// # Safety
/// The selected bytes must be a valid initialized representation of `T`.
pub unsafe fn record<T: Copy>(bytes: &[u8], at: u64) -> Result<T> {
    let at = usize::try_from(at).map_err(|_| INVALID)?;
    let end = at.checked_add(size_of::<T>()).ok_or(INVALID)?;
    let data = bytes.get(at..end).ok_or(INVALID)?;
    Ok(unsafe { ptr::read_unaligned(data.as_ptr().cast::<T>()) })
}
fn extent(at: u64, bytes: u64, file_bytes: u64) -> bool {
    bytes != 0 && at <= file_bytes && bytes <= file_bytes - at
}
// Parse each table once; accessors borrow its bounded, unaligned records.
fn records<const N: usize>(data: &[u8], at: u64, count: u32) -> Result<&[[u8; N]]> {
    let end = at.checked_add(u64::from(count) * N as u64).ok_or(INVALID)?;
    Ok(data.get(usize::try_from(at).map_err(|_| INVALID)?..usize::try_from(end).map_err(|_| INVALID)?)
        .ok_or(INVALID)?.as_chunks().0)
}
/// An allocation-free borrowed view with records and strings admitted at entry.
/// This view grants no initialization or Mapping ownership.
#[derive(Clone, Copy)]
pub struct NativeDirectory<'a> {
    header: Header,
    disk_bytes: u64,
    data: &'a [u8],
    strings_end: usize,
    tensors: &'a [[u8; size_of::<TensorRecord>()]],
    programs: &'a [[u8; size_of::<ProgramRecord>()]],
}
impl<'a> NativeDirectory<'a> {
    fn string(&self, at: u32) -> &'a [u8] {
        let data = &self.data[at as usize..self.strings_end];
        &data[..data.iter().position(|&b| b == 0).unwrap()]
    }
    fn tensor_record(&self, index: u32) -> TensorRecord {
        unsafe { ptr::read_unaligned(self.tensors[index as usize].as_ptr().cast()) }
    }
    pub fn tensor(&self, index: u32) -> Tensor<'a> {
        let t = self.tensor_record(index);
        Tensor {
            name: self.string(t.name),
            offset: t.offset,
            bytes: t.bytes,
            rows: t.rows,
            columns: t.columns,
            dtype: t.dtype,
        }
    }
    /// All original modules in admitted Image order, including callable functions.
    pub fn programs(&self) -> impl Iterator<Item = Program<'a>> + '_ {
        (0..self.header.program_count).map(|i| self.program(i))
    }
    /// Published dispatchable Registry ordinal; callable-only records take no slot.
    pub fn program_ordinal(&self, index: u32) -> u32 {
        u32::from_le_bytes(self.programs[index as usize][40..44].try_into().unwrap())
    }
    pub fn program(&self, index: u32) -> Program<'a> {
        let p: ProgramRecord = unsafe { ptr::read_unaligned(self.programs[index as usize].as_ptr().cast()) };
        Program {
            role: self.string(p.role),
            entry: self.string(p.entry),
            offset: p.offset,
            bytes: p.bytes,
            max_sequences: p.max_sequences,
            dynamic_shared: p.dynamic_shared,
            function_only: p.flags & 1 != 0,
            origin: (p.origin != 0).then(|| self.string(p.origin)),
        }
    }
    /// A native directory, standalone or carried as a graph Image's
    /// `Part::Live`, with tensor and program offsets bounded by the Image file.
    pub fn embedded(data: &'a [u8], disk_bytes: u64) -> Result<Self> {
        let h: Header = unsafe { record(data, 0) }?;
        let mut d = Self {
            header: h,
            data,
            disk_bytes,
            strings_end: data.len(),
            tensors: records(data, h.tensors as u64, h.tensor_count)?,
            programs: records(data, h.programs as u64, h.program_count)?,
        };
        if h.magic != *b"MOSNDS01"
            || h.version != 2
            || h.header_bytes != size_of::<Header>() as u32
            || h.bytes != data.len() as u64
            || h.bytes > u32::MAX as u64
            || h.kv_heads == 0
            || h.tensor_count == 0
            || h.program_count == 0
            || data.get(h.strings as usize) != Some(&0)
        {
            return Err(INVALID);
        }
        // Inline data follows every string. Derive the text boundary from
        // declared spans before resolving names; a payload is never a name.
        for i in 0..h.tensor_count {
            let t = d.tensor_record(i);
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
        let string = |at: u32| -> Result<()> {
            if at <= h.strings { return Err(INVALID); }
            let text = data.get(at as usize..d.strings_end).ok_or(INVALID)?;
            match text.iter().position(|&b| b == 0) {
                Some(n) if n != 0 => Ok(()),
                _ => Err(INVALID),
            }
        };
        string(h.name)?;
        for i in 0..h.tensor_count {
            let t = d.tensor_record(i);
            string(t.name)?;
            if !extent(t.offset, t.bytes, disk_bytes) {
                return Err(INVALID);
            }
        }
        for i in 0..h.program_count {
            let p: ProgramRecord = unsafe { ptr::read_unaligned(d.programs[i as usize].as_ptr().cast()) };
            string(p.role)?;
            string(p.entry)?;
            if p.origin != 0 { string(p.origin)?; }
            if !extent(p.offset, p.bytes, disk_bytes) {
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
            if self.string(self.tensor_record(i).name) == name {
                return Ok(self.tensor(i));
            }
        }
        Err(INVALID)
    }
    /// Optional CPU-readable RAW bytes retained by this SAME directory owner.
    /// This neither maps the tensor nor initializes its bank or GPU view.
    /// Model code alone interprets the opaque payload.
    pub fn tensor_inline(&self, index: u32) -> Option<&'a [u8]> {
        let t = self.tensor_record(index);
        (t.flags & INLINE_BYTES != 0).then(|| {
            &self.data[t.reserved as usize..][..t.bytes as usize]
        })
    }
    pub fn tensor_inline_named(&self, name: &[u8]) -> Result<Option<&'a [u8]>> {
        for i in 0..self.header.tensor_count {
            if self.string(self.tensor_record(i).name) == name {
                return Ok(self.tensor_inline(i));
            }
        }
        Err(INVALID)
    }
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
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
impl<'a> NativeDirectory<'a> {
    /// The declared envelope, straight from the header; its bytes are the
    /// whole disk's.
    pub fn envelope(&self) -> Envelope {
        Envelope {
            bytes: self.disk_bytes,
            ..self.header.envelope()
        }
    }
    pub fn name(&self) -> &'a [u8] {
        self.string(self.header.name)
    }
    pub fn program_named(&self, role: &[u8]) -> Result<Program<'a>> {
        for i in 0..self.header.program_count {
            let p = self.program(i);
            if p.role == role {
                return Ok(p);
            }
        }
        Err(INVALID)
    }
}

mod directory;

/// The sole retained runtime activation over original devices and Steps.
pub mod activation;
/// Pure source selection and logical staging composition for activation.
pub mod loading;
pub use loading::{
    program_base, staged_banks, staging, ImageLoad, ImageLoads, LoadBank, LoadSource,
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
pub use payload::ProgramPayload;

mod binding;
pub use binding::{BoundTensor, MappedPart, NativeBinding, TensorBinding};

pub mod bank_binding;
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

    /// A model schema of `DIRECTORY_BYTES`: tensors "weights" (in the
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
            version: 2,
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
            ordinal: 0, reserved: 0,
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

    #[test]
    fn a_native_directory_names_its_tensors_programs_and_inline_bytes() {
        let data = directory_bytes(|_, _, programs| programs[0].ordinal = 17);
        let d = NativeDirectory::embedded(&data, 4 * 4096 + DIRECTORY_BYTES).expect("a consistent directory is bound");
        assert_eq!(d.name(), b"model");
        assert_eq!(d.metadata().key, 77);
        assert_eq!(d.envelope().bytes, 4 * 4096 + DIRECTORY_BYTES);

        let weights = d.tensor_named(b"weights").unwrap();
        assert_eq!((weights.name, weights.offset, weights.bytes), (&b"weights"[..], 4096, 2048));
        assert_eq!(d.tensor_named(b"rope").unwrap().offset, 8192);
        assert!(d.tensor_named(b"absent").is_err());
        assert!(std::panic::catch_unwind(|| d.tensor(3)).is_err());

        // Only the RAW tensor flagged inline has CPU-readable bytes.
        assert_eq!(d.tensor_inline(0), None);
        assert_eq!(d.tensor_inline_named(b"blob").unwrap(), Some(&[9u8, 8, 7, 6][..]));
        assert!(d.tensor_inline_named(b"absent").is_err());

        assert_eq!(d.program_ordinal(0), 17);
        let decode = d.program_named(b"decode").unwrap();
        assert_eq!((decode.entry, decode.origin, decode.function_only), (&b"entry"[..], Some(&b"origin"[..]), false));
        assert_eq!((decode.offset, decode.bytes, decode.max_sequences, decode.dynamic_shared), (12288, 64, 2, 16));
        let helper = d.program_named(b"helper").unwrap();
        assert!(helper.function_only && helper.origin.is_none());
        assert!(d.program_named(b"absent").is_err());
        assert_eq!(d.programs().count(), 2);
        assert!(std::panic::catch_unwind(|| d.program(2)).is_err());

        let list: alloc::vec::Vec<_> = d.programs().collect();
        let programs = &list;
        assert_eq!((programs.len(), d.metadata().key), (2, 77));
        assert_eq!(programs[1].role, b"helper");
        assert!(programs.get(2).is_none());
        let list = [helper];
        let bound = &list;
        assert_eq!(bound.len(), 1);
        assert_eq!(bound.iter().count(), 1);
        assert!(bound.get(1).is_none());
    }

    #[test]
    fn a_native_directory_with_a_bad_record_is_refused_at_bind() {
        let bind = |edit: fn(&mut Header, &mut [TensorRecord; 3], &mut [ProgramRecord; 2])| {
            NativeDirectory::embedded(&directory_bytes(edit), 4 * 4096 + DIRECTORY_BYTES).is_err()
        };
        assert!(bind(|h, _, _| h.magic = *b"MOSNDS02"));
        assert!(bind(|h, _, _| h.version = 3));
        assert!(bind(|h, _, _| h.kv_heads = 0));
        assert!(bind(|h, _, _| h.tensor_count = 0));
        assert!(bind(|h, _, _| h.program_count = 0));
        assert!(bind(|h, _, _| h.name = 0));
        assert!(bind(|h, _, _| h.tensor_count = u32::MAX));
        assert!(bind(|h, _, _| h.programs = u32::MAX));
        assert!(bind(|h, _, p| p[0].entry = h.strings));
        assert!(bind(|_, _, p| p[0].origin = u32::MAX));
        // Each tensor is bounded by the whole Image file and is non-empty.
        assert!(!bind(|_, t, _| t[0].offset = 12288));
        assert!(bind(|_, t, _| t[0].bytes = 0));
        assert!(bind(|_, t, _| t[1].bytes = u64::MAX));
        // Each program is also independent of sibling bank extents.
        assert!(!bind(|_, _, p| p[0].offset = 8192));
        assert!(bind(|_, _, p| p[1].bytes = u64::MAX));
        // Inline bytes are RAW, non-empty, inside the directory and after the strings.
        assert!(bind(|_, t, _| t[2].dtype = 0));
        assert!(bind(|_, t, _| t[2].bytes = 0));
        assert!(bind(|_, t, _| t[2].reserved = DIRECTORY_BYTES as u32 - 2));
        assert!(bind(|h, t, _| t[2].reserved = h.strings));
        assert!(bind(|_, t, _| t[0].flags = 2));
    }

    #[test]
    fn a_directory_of_the_wrong_length_is_not_bound() {
        assert!(NativeDirectory::embedded(&[0u8; 16], 4 * 4096 + DIRECTORY_BYTES).is_err());
    }
}
