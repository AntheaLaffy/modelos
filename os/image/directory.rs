// SPDX-License-Identifier: MIT
//! Initialized Image identity and original Program banks carried by initialized model data.
//! Every returned table/string borrows that immutable Image through retirement.
use super::{graphs::Graphs, record, records, tensors::Tensors};
use super::{Error, FileRange, Result};
use core::{mem::size_of, ptr};
const ROOT_BYTES: usize = 112;
const LOCATOR_BYTES: usize = 32;
#[repr(C)]
#[derive(Clone, Copy)]
struct Root {
    magic: [u8; 8],
    version: u32,
    header_bytes: u32,
    payload_bytes: u64,
    key: u64,
    context: u64,
    vocab: u32,
    name: u32,
    program_bytes: u64,
    bank_count: u32,
    map_count: u32,
    banks: u32,
    maps: u32,
    data: u32,
    controls: u32,
    graphs: u32,
    state: u32,
    text: u32,
    prompt: u32,
    catalog: u32,
    live: u32,
    experts: u32,
    architectures: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Locator {
    magic: [u8; 8],
    offset: u64,
    bytes: u64,
    version: u32,
    reserved: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ProgramBank {
    pub source: u64,
    pub bytes: u64,
    pub first: u32,
    pub count: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Alias {
    pub bank: u32,
    pub reserved: u32,
    pub va: u64,
}
#[derive(Clone, Copy, Debug)]
pub struct Description<'a> {
    pub name: &'a [u8],
    pub context: u64,
    pub vocab: u32,
    pub key: u64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    State,
    Tokenizer,
    Prompt,
    Catalogue,
    Live,
    Experts,
}
/// Checked metadata is independent of transport, allocation and GPU visibility.
/// Instance publication still requires its initialization and Program fences.
#[derive(Clone, Copy)]
pub struct Directory<'a> {
    input: &'a [u8],
    bytes: u64,
    directory_offset: u64,
    root: Root,
    directory: &'a [u8],
    banks: &'a [[u8; size_of::<ProgramBank>()]],
    aliases: &'a [[u8; size_of::<Alias>()]],
    name: &'a [u8],
    pub tensors: Tensors<'a>,
    controls: Tensors<'a>,
    pub graphs: Graphs<'a>,
    pub native: Option<super::NativeDirectory<'a>>,
    parts: [FileRange; 6],
}
impl<'a> Directory<'a> {
    pub fn parse(input: &'a [u8]) -> Result<Self> {
        Self::from_suffix(input, input.len() as u64)
    }
    /// Locate the directory from the Image's final sector before reading payload.
    pub fn directory_range(tail: &[u8], bytes: u64) -> Result<FileRange> {
        let loc: Locator = unsafe { record(tail, (tail.len().checked_sub(LOCATOR_BYTES).ok_or(Error::Invalid)?) as u64) }?;
        let locator_at = bytes.checked_sub(LOCATOR_BYTES as u64).ok_or(Error::Invalid)?;
        if loc.magic != *b"MOSFLEND"
            || loc.version != 1
            || loc.offset > locator_at
            || loc.bytes > locator_at - loc.offset
            || loc.bytes < ROOT_BYTES as u64
            || loc.offset & 7 != 0
            || bytes & 511 != 0
        {
            return Err(Error::Invalid);
        }
        Ok(FileRange { offset: loc.offset, bytes: bytes - loc.offset })
    }
    /// Parse retained bytes at their original Image offsets. Tensor payloads
    /// before this suffix remain on disk and are read by the activation Step.
    pub fn from_suffix(input: &'a [u8], bytes: u64) -> Result<Self> {
        let input_offset = bytes.checked_sub(input.len() as u64).ok_or(Error::Invalid)?;
        let range = Self::directory_range(input, bytes)?;
        let loc: Locator = unsafe { record(input, (input.len() - LOCATOR_BYTES) as u64) }?;
        let at = range.offset.checked_sub(input_offset).ok_or(Error::Invalid)? as usize;
        let directory = input.get(at..at + loc.bytes as usize).ok_or(Error::Invalid)?;
        let r: Root = unsafe { record(directory, 0) }?;
        if r.magic != *b"MOSFLS01" || r.version != 11 {
            return Err(Error::Invalid);
        }
        let tensors = Tensors::parse(directory, r.data)?;
        let controls = Tensors::parse(directory, r.controls)?;
        let graphs = Graphs::parse(directory, r.graphs)?;
        // One record per part, bounded inside the payload; `aligned` parts
        // are read as u64 words.
        let part = |at: u32, aligned: bool| -> Result<FileRange> {
            if at == 0 {
                return Ok(FileRange::default());
            }
            let part: FileRange = unsafe { record(directory, at as u64) }?;
            if part.bytes == 0
                || aligned && part.offset & 7 != 0
                || part.offset > r.payload_bytes
                || part.bytes > r.payload_bytes - part.offset
            {
                return Err(Error::Invalid);
            }
            Ok(part)
        };
        // Live and experts sit inside the directory, up to the next part.
        let inside = |at: u32, end: u32| -> Result<FileRange> {
            if at == 0 {
                return Ok(FileRange::default());
            }
            if at & 7 != 0 || end <= at {
                return Err(Error::Invalid);
            }
            Ok(FileRange {
                offset: loc.offset + u64::from(at),
                bytes: u64::from(end - at),
            })
        };
        let parts = [part(r.state, true)?, part(r.text, false)?, part(r.prompt, true)?,
            part(r.catalog, true)?, inside(r.live, if r.experts == 0 { r.name } else { r.experts })?,
            inside(r.experts, r.name)?];
        let strings = directory.get(r.name as usize..).ok_or(Error::Invalid)?;
        let end = strings.iter().position(|&b| b == 0).ok_or(Error::Invalid)?;
        if end == 0 || end + 1 != strings.len() {
            return Err(Error::Invalid);
        }
        let mut this = Self {
            input,
            bytes,
            directory_offset: loc.offset,
            root: r,
            directory,
            banks: records(directory, r.banks as u64, r.bank_count)?,
            aliases: records(directory, r.maps as u64, r.map_count)?,
            name: &strings[..end],
            tensors,
            controls,
            graphs,
            native: None,
            parts,
        };
        this.native = this.part(Part::Live)?.filter(|live| live.starts_with(b"MOSNDS01"))
            .map(|live| super::NativeDirectory::embedded(live, bytes)).transpose()?;
        Ok(this)
    }
    pub fn bank(&self, index: u32) -> ProgramBank {
        unsafe { ptr::read_unaligned(self.banks[index as usize].as_ptr().cast()) }
    }
    pub fn alias(&self, index: u32) -> Alias {
        unsafe { ptr::read_unaligned(self.aliases[index as usize].as_ptr().cast()) }
    }
    pub fn description(&self) -> Description<'a> {
        Description {
            name: self.name,
            context: self.root.context,
            vocab: self.root.vocab,
            key: self.root.key,
        }
    }
    pub fn program_banks(&self) -> u32 {
        self.root.bank_count
    }
    pub fn program_aliases(&self) -> u32 {
        self.root.map_count
    }
    pub fn initializer_bytes(&self) -> u64 {
        self.bytes
    }
    /// Read immutable retained data using its original Image file range.
    pub fn data(&self, offset: u64, bytes: u64) -> Result<&'a [u8]> {
        let start = offset.checked_sub(self.bytes - self.input.len() as u64).ok_or(Error::Invalid)?;
        let end = start.checked_add(bytes).ok_or(Error::Invalid)?;
        self.input.get(usize::try_from(start).map_err(|_| Error::Invalid)?..
            usize::try_from(end).map_err(|_| Error::Invalid)?).ok_or(Error::Invalid)
    }
    pub fn program_payload(&self) -> super::ProgramPayload<'a> {
        super::ProgramPayload::new(FileRange {
            offset: self.bytes - self.input.len() as u64, bytes: self.input.len() as u64,
        }, self.input)
    }
    /// The CPU metadata, retained bank initializers and module bodies. Other
    /// bank payloads stay on disk; their RAM copies live only through Copy.
    pub fn retained_range(&self) -> Result<FileRange> {
        let mut first = self.directory_offset;
        for span in self.parts {
            if span.bytes != 0 { first = first.min(span.offset); }
        }
        for tensors in [&self.tensors, &self.controls] {
            for bank in 0..tensors.banks() {
                let bank = tensors.bank(bank);
                if bank.keep_staging == 0 { continue; }
                for span in bank.first..bank.first + bank.count {
                    if let super::Initialization::Payload(at) = tensors.initialization(span)?.source {
                        first = first.min(at);
                    }
                }
            }
        }
        if let Some(native) = self.native {
            for program in native.programs() { first = first.min(program.offset); }
        }
        let offset = first & !511;
        Ok(FileRange { offset, bytes: self.bytes - offset })
    }
    /// A declaration graph retained in the Image directory, not GPU commands.
    pub fn architecture(&self, index: u32) -> Result<&'a [u8]> {
        let at = u64::from(self.root.architectures);
        if at == 0 || index >= unsafe { record::<u32>(self.directory, at) }? {
            return Err(Error::Invalid);
        }
        let [offset, bytes]: [u32; 2] = unsafe { record(self.directory, at + 4 + index as u64 * 8) }?;
        if bytes == 0 {
            return Err(Error::Invalid);
        }
        self.directory.get(offset as usize..offset as usize + bytes as usize).ok_or(Error::Invalid)
    }
    pub fn controls(&self) -> &Tensors<'a> {
        &self.controls
    }
    /// The prompt part's own file offset in this Image. Module bodies a
    /// prompt names are at this offset plus their prompt-relative offset;
    /// a constant would only hold for the Image it was measured on.
    pub fn prompt_offset(&self) -> u64 {
        self.parts[Part::Prompt as usize].offset
    }
    pub fn part(&self, part: Part) -> Result<Option<&'a [u8]>> {
        let span = self.parts[part as usize];
        if span.bytes == 0 {
            return Ok(None);
        }
        self.data(span.offset, span.bytes).map(Some)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use alloc::{vec, vec::Vec};
    #[test]
    fn disk_and_borrowed_program_abi_sizes_are_explicit() {
        assert_eq!(size_of::<Root>(), ROOT_BYTES);
        assert_eq!(size_of::<Locator>(), LOCATOR_BYTES);
        assert_eq!(size_of::<ProgramBank>(), 24);
        assert_eq!(size_of::<Alias>(), 16);
        assert_eq!(size_of::<FileRange>(), 16);
    }
    #[test]
    fn truncated_and_overflowing_directory_ranges_are_rejected() {
        assert!(Directory::parse(&[0; 31]).is_err());
        let mut raw = [0u8; 512];
        let locator = Locator {
            magic: *b"MOSFLEND",
            offset: u64::MAX,
            bytes: 96,
            version: 1,
            reserved: 0,
        };
        unsafe {
            core::ptr::write_unaligned(raw[480..].as_mut_ptr().cast(), locator);
        }
        assert!(Directory::parse(&raw).is_err());
        assert!(Directory::parse(&image(|r, _| { r.bank_count = 1; r.banks = u32::MAX; })).is_err());
        assert!(Directory::parse(&image(|r, _| { r.map_count = 1; r.maps = u32::MAX; })).is_err());
    }
    /// A graph Image with no tensors, banks or templates: a 4096-byte payload,
    /// then the directory (root, two tensor tables, graph header and context,
    /// the state part record, the name), padded to a sector, then the locator.
    fn image(edit: impl FnOnce(&mut Root, &mut [u8; 16])) -> Vec<u8> {
        let mut root = Root {
            magic: *b"MOSFLS01",
            version: 11,
            header_bytes: 0,
            payload_bytes: 4096,
            key: 7,
            context: 128,
            vocab: 32,
            name: 312,
            program_bytes: 0,
            bank_count: 0,
            map_count: 0,
            banks: 0,
            maps: 0,
            data: 112,
            controls: 160,
            graphs: 208,
            state: 296,
            text: 0,
            prompt: 0,
            catalog: 0,
            live: 0,
            experts: 0,
            architectures: 0,
        };
        let mut state = [0u8; 16];
        state[8..].copy_from_slice(&64u64.to_le_bytes());
        edit(&mut root, &mut state);
        let mut input = vec![0u8; 4608];
        let mut directory = vec![0u8; 314];
        unsafe { core::ptr::write_unaligned(directory.as_mut_ptr().cast(), root) };
        // Graph header: no templates, context directly after, templates after it.
        directory[208 + 4..208 + 8].copy_from_slice(&296u32.to_le_bytes());
        directory[208 + 8..208 + 12].copy_from_slice(&224u32.to_le_bytes());
        directory[296..312].copy_from_slice(&state);
        directory[312] = b'm';
        input[4096..4096 + 314].copy_from_slice(&directory);
        let locator = Locator {
            magic: *b"MOSFLEND",
            offset: 4096,
            bytes: 314,
            version: 1,
            reserved: 0,
        };
        unsafe { core::ptr::write_unaligned(input[4576..].as_mut_ptr().cast(), locator) };
        input
    }
    #[test]
    fn a_minimal_graph_directory_parses_and_names_its_state_part() {
        let input = image(|_, _| {});
        let directory = Directory::parse(&input).unwrap();
        let d = directory.description();
        assert_eq!((d.name, d.context, d.vocab, d.key), (&b"m"[..], 128, 32, 7));
        assert_eq!(directory.part(Part::State).unwrap(), Some(&input[..64]));
        assert_eq!(directory.part(Part::Prompt).unwrap(), None);
        assert_eq!(directory.initializer_bytes(), input.len() as u64);
    }
    #[test]
    fn a_large_image_reads_its_directory_then_only_the_required_suffix() {
        let base = 32u64 << 30;
        let mut raw = image(|r, state| {
            r.payload_bytes = base;
            state[..8].copy_from_slice(&(base - 512).to_le_bytes());
        });
        raw[4584..4592].copy_from_slice(&base.to_le_bytes());
        let suffix = &raw[4096..];
        let total = base + suffix.len() as u64;
        let range = Directory::directory_range(suffix, total).unwrap();
        assert_eq!((range.offset, range.bytes), (base, 512));
        let directory = Directory::from_suffix(suffix, total).unwrap();
        assert!(directory.part(Part::State).is_err());
        let retained = directory.retained_range().unwrap();
        assert_eq!((retained.offset, retained.bytes), (base - 512, 1024));
        let mut loaded = vec![0x6bu8; 512];
        loaded.extend_from_slice(suffix);
        let directory = Directory::from_suffix(&loaded, total).unwrap();
        assert_eq!(directory.part(Part::State).unwrap(), Some(&loaded[..64]));
        assert_eq!(directory.initializer_bytes(), total);
        assert!(directory.data(base - 513, 1).is_err());
        assert!(directory.data(total, 1).is_err());
        assert!(directory.data(base, u64::MAX).is_err());
        assert!(Directory::from_suffix(&suffix[8..], total).is_err());
        assert!(Directory::directory_range(&[0; 31], total).is_err());
    }
    #[test]
    fn a_part_record_outside_the_payload_or_unaligned_is_rejected() {
        let past = |offset: u64, bytes: u64| {
            image(|_, s| {
                s[..8].copy_from_slice(&offset.to_le_bytes());
                s[8..].copy_from_slice(&bytes.to_le_bytes());
            })
        };
        assert!(Directory::parse(&past(4096 - 63, 64)).is_err());
        assert!(Directory::parse(&past(u64::MAX - 7, 16)).is_err());
        assert!(Directory::parse(&past(4, 8)).is_err());
        assert!(Directory::parse(&past(0, 0)).is_err());
        assert!(Directory::parse(&past(4096 - 64, 64)).is_ok());
    }
    #[test]
    fn the_root_version_and_the_name_string_are_checked_once() {
        for edit in [
            (|r: &mut Root| r.version = 10) as fn(&mut Root),
            |r| r.name = 313,
            |r| r.name = 400,
        ] {
            assert!(Directory::parse(&image(|r, _| edit(r))).is_err());
        }
        // A name followed by more bytes is not the string table's end.
        let mut input = image(|_, _| {});
        input[4096 + 313] = b'x';
        assert!(Directory::parse(&input).is_err());
    }
    #[test]
    fn the_locator_must_match_and_the_image_must_be_whole_sectors() {
        let mut input = image(|_, _| {});
        input[4576] ^= 1;
        assert!(Directory::parse(&input).is_err());
        let mut input = image(|_, _| {});
        input[4576 + 16..4576 + 24].copy_from_slice(&4100u64.to_le_bytes());
        assert!(Directory::parse(&input).is_err());
        let input = image(|_, _| {});
        assert!(Directory::parse(&input[..input.len() - 1]).is_err());
    }
    /// The minimal Image with its name moved to 352 so 312..352 holds one bank
    /// record, one alias record and room for live and experts spans.
    fn wide(edit: impl FnOnce(&mut Root, &mut [u8])) -> Vec<u8> {
        let mut input = image(|r, _| r.name = 352);
        let mut directory = input[4096..4096 + 314].to_vec();
        directory.resize(354, 0);
        directory[352] = b'm';
        directory[313] = 0;
        let mut root: Root = unsafe { core::ptr::read_unaligned(directory.as_ptr().cast()) };
        edit(&mut root, &mut directory[312..352]);
        unsafe { core::ptr::write_unaligned(directory.as_mut_ptr().cast(), root) };
        input[4096..4096 + 354].copy_from_slice(&directory);
        let locator = Locator {
            magic: *b"MOSFLEND",
            offset: 4096,
            bytes: 354,
            version: 1,
            reserved: 0,
        };
        unsafe { core::ptr::write_unaligned(input[4576..].as_mut_ptr().cast(), locator) };
        input
    }
    fn bank_and_alias(bank: ProgramBank, alias: Alias) -> impl FnOnce(&mut Root, &mut [u8]) {
        move |r, rest| {
            r.bank_count = 1;
            r.map_count = 1;
            r.banks = 312;
            r.maps = 336;
            unsafe {
                core::ptr::write_unaligned(rest.as_mut_ptr().cast(), bank);
                core::ptr::write_unaligned(rest[24..].as_mut_ptr().cast(), alias);
            }
        }
    }
    #[test]
    fn program_banks_and_aliases_are_read_back_and_indexed_once() {
        use crate::image::{program_base, BootSegment, ImageLoads, ModelSource, BANK_ALIGN};
        let bank = ProgramBank { source: 8, bytes: 4096, first: 0, count: 1 };
        let alias = Alias { bank: 0, reserved: 0, va: 0x10_0000 };
        let input = wide(bank_and_alias(bank, alias));
        let directory = Directory::parse(&input).unwrap();
        assert_eq!((directory.program_banks(), directory.program_aliases()), (1, 1));
        let got = directory.bank(0);
        assert_eq!((got.source, got.bytes, got.first, got.count), (8, 4096, 0, 1));
        assert_eq!(directory.alias(0).va, 0x10_0000);
        assert_eq!(program_base(&directory, 0).unwrap(), BANK_ALIGN);
        assert!(program_base(&directory, 1).is_err());
        let _pool = crate::platform::objects::HostPool::new(1 << 20);
        let owner = unsafe { crate::memory::MemoryRegion::allocate_ram(crate::memory::Kind::Tensor, 8192, 4096).unwrap() };
        for (va, bytes, conflict) in [(alias.va, bank.bytes, true), (alias.va + bank.bytes - 1, 1, true),
            (alias.va - 4096, 4097, true), (0, bank.bytes, false), (1 << 62, 4096, false)] {
            let residency = unsafe { crate::image::activation::residency::Residency::new(1, |_| {
                Ok(crate::image::activation::residency::Part { object: owner.object(), offset: 0, bytes, va })
            }).ok().unwrap() };
            assert_eq!(residency.conflicts(&directory), conflict);
        }
        unsafe { owner.retire().ok().unwrap(); }

        // Two records in the unused Context area exercise the same aligned
        // offsets through alias placement and the load iterator.
        let mut input = image(|r, _| { r.bank_count = 2; r.banks = 224; });
        let align = BANK_ALIGN;
        for (i, bytes) in [align + 17, 4096].into_iter().enumerate() {
            unsafe { core::ptr::write_unaligned(input[4096 + 224 + i * 24..].as_mut_ptr().cast(),
                ProgramBank { bytes, ..bank }); }
        }
        let directory = Directory::parse(&input).unwrap();
        let source = ModelSource::Native { image: BootSegment {
            kind: 6, device: 1, physical: 0, bytes: 32 << 20, sector: 0, crc: 0, source_device: 0,
        } };
        let loads = ImageLoads::new(source, &directory, 32 << 20).unwrap();
        assert_eq!(loads.iter().count(), 2);
        for (i, load) in loads.iter().enumerate() {
            let offset = if i == 0 { align } else { 3 * align };
            assert_eq!(load.unwrap().destination_offset, offset);
            assert_eq!(program_base(&directory, i as u32).unwrap(), offset);
        }
    }
    #[test]
    fn architecture_records_borrow_the_image_and_reject_missing_or_truncated_extents() {
        let image = wide(|r, data| {
            r.architectures = 312;
            for (slot, value) in data.chunks_exact_mut(4).zip([1u32, 324, 4, 0x12345678]) {
                slot.copy_from_slice(&value.to_le_bytes());
            }
        });
        let directory = Directory::parse(&image).unwrap();
        let record = directory.architecture(0).unwrap();
        assert_eq!(record, &0x12345678u32.to_le_bytes());
        assert_eq!(record.as_ptr(), image[4096 + 324..].as_ptr());
        assert!(directory.architecture(1).is_err());
        let truncated = wide(|r, data| {
            r.architectures = 312;
            for (slot, value) in data.chunks_exact_mut(4).zip([1u32, 352, 4]) {
                slot.copy_from_slice(&value.to_le_bytes());
            }
        });
        assert!(Directory::parse(&truncated).unwrap().architecture(0).is_err());
        assert!(Directory::parse(&wide(|_, _| {})).unwrap().architecture(0).is_err());
    }
    #[test]
    fn live_and_experts_parts_are_directory_spans_ending_at_the_next_part() {
        let input = wide(|r, _| {
            r.live = 312;
            r.experts = 336;
        });
        let directory = Directory::parse(&input).unwrap();
        assert_eq!(directory.part(Part::Live).unwrap(), Some(&input[4096 + 312..4096 + 336]));
        assert_eq!(directory.part(Part::Experts).unwrap(), Some(&input[4096 + 336..4096 + 352]));
        // Live alone runs to the name.
        let input = wide(|r, _| r.live = 312);
        let directory = Directory::parse(&input).unwrap();
        assert_eq!(directory.part(Part::Live).unwrap().map(<[u8]>::len), Some(40));
        assert_eq!(directory.part(Part::Experts).unwrap(), None);
        // Unaligned, or not before the next part: rejected.
        assert!(Directory::parse(&wide(|r, _| r.live = 313)).is_err());
        assert!(Directory::parse(&wide(|r, _| {
            r.live = 336;
            r.experts = 312;
        }))
        .is_err());
    }
}
