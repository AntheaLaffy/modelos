// SPDX-License-Identifier: MIT
//! Initialized Image identity and original Program banks carried by initialized model data.
//! Every returned table/string borrows that immutable Image through retirement.
use super::{graphs::Graphs, record, tensors::Tensors};
use super::{Error, Result};
use core::mem::size_of;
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
    reserved: u32,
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
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct TextSource {
    pub offset: u64,
    pub bytes: u64,
}
/// Checked metadata is independent of transport, allocation and GPU visibility.
/// Instance publication still requires its initialization and Program fences.
#[derive(Clone, Copy)]
pub struct Directory<'a> {
    input: &'a [u8],
    root: Root,
    directory: &'a [u8],
    name: &'a [u8],
    pub tensors: Tensors<'a>,
    controls: Tensors<'a>,
    pub graphs: Graphs<'a>,
    text: TextSource,
    prompt: TextSource,
    state: TextSource,
    catalog: TextSource,
    live: TextSource,
    experts: TextSource,
}
fn align(n: u64, a: u64) -> Result<u64> {
    if !a.is_power_of_two() {
        return Err(Error::Invalid);
    }
    n.checked_add(a - 1)
        .map(|n| n & !(a - 1))
        .ok_or(Error::Invalid)
}
impl<'a> Directory<'a> {
    pub fn parse(input: &'a [u8]) -> Result<Self> {
        let locator_at = input
            .len()
            .checked_sub(LOCATOR_BYTES)
            .ok_or(Error::Invalid)?;
        let loc: Locator = record(input, locator_at)?;
        if loc.magic != *b"MOSFLEND"
            || loc.version != 1
            || loc.reserved != 0
            || loc.offset > locator_at as u64
            || loc.bytes > locator_at as u64 - loc.offset
            || loc.bytes < ROOT_BYTES as u64
            || loc.offset & 7 != 0
            || input.len() & 511 != 0
        {
            return Err(Error::Invalid);
        }
        let directory = &input[loc.offset as usize..(loc.offset + loc.bytes) as usize];
        let padding = &input[(loc.offset + loc.bytes) as usize..locator_at];
        if padding.len() >= 512 || padding.iter().any(|&b| b != 0) {
            return Err(Error::Invalid);
        }
        let r: Root = record(directory, 0)?;
        let maps = u64::from(r.banks) + u64::from(r.bank_count) * size_of::<ProgramBank>() as u64;
        let data = u64::from(r.maps) + u64::from(r.map_count) * size_of::<Alias>() as u64;
        if r.magic != *b"MOSFLS01"
            || r.version != 11
            || r.reserved != 0
            || r.header_bytes != ROOT_BYTES as u32
            || r.payload_bytes == 0
            || align(r.payload_bytes, 8)? != loc.offset
            || r.key == 0
            || !(2..=u32::MAX as u64).contains(&r.context)
            || r.vocab == 0
            || (r.program_bytes == 0) != (r.bank_count == 0)
            || (r.bank_count == 0) != (r.map_count == 0)
            || r.banks != ROOT_BYTES as u32
            || u64::from(r.maps) != maps
            || u64::from(r.data) != data
        {
            return Err(Error::Invalid);
        }
        let tensors = Tensors::parse(directory, r.data, input.len() as u64, r.payload_bytes)?;
        if tensors.banks() == 0 || u64::from(r.controls) != tensors.end() {
            return Err(Error::Invalid);
        }
        let controls = Tensors::parse(directory, r.controls, input.len() as u64, r.payload_bytes)?;
        if u64::from(r.graphs) != controls.end() || controls.pack_bytes() != tensors.pack_bytes() {
            return Err(Error::Invalid);
        }
        tensors.disjoint(&controls)?;
        let graphs = Graphs::parse(directory, r.graphs)?;
        if graphs.count() != 0
            && (r.bank_count == 0
                || controls.banks() == 0
                || tensors.unplaced()
                || controls.unplaced())
        {
            return Err(Error::Invalid);
        }
        let mut metadata_end = graphs.end();
        // Image owns the opaque immutable extent; Memory owns its state ABI.
        let state = if r.state == 0 {
            TextSource::default()
        } else {
            if u64::from(r.state) != metadata_end {
                return Err(Error::Invalid);
            }
            let state: TextSource = record(directory, r.state as usize)?;
            if state.bytes == 0
                || state.offset & 7 != 0
                || state.offset > r.payload_bytes
                || state.bytes > r.payload_bytes - state.offset
            {
                return Err(Error::Invalid);
            }
            metadata_end = metadata_end
                .checked_add(size_of::<TextSource>() as u64)
                .ok_or(Error::Invalid)?;
            state
        };
        let text = if r.text == 0 {
            TextSource::default()
        } else {
            if u64::from(r.text) != metadata_end {
                return Err(Error::Invalid);
            }
            let text: TextSource = record(directory, r.text as usize)?;
            if text.bytes == 0
                || text.offset > r.payload_bytes
                || text.bytes > r.payload_bytes - text.offset
            {
                return Err(Error::Invalid);
            }
            metadata_end = metadata_end
                .checked_add(size_of::<TextSource>() as u64)
                .ok_or(Error::Invalid)?;
            text
        };
        let prompt = if r.prompt == 0 {
            TextSource::default()
        } else {
            if u64::from(r.prompt) != metadata_end {
                return Err(Error::Invalid);
            }
            let prompt: TextSource = record(directory, r.prompt as usize)?;
            if prompt.bytes == 0
                || prompt.offset & 7 != 0
                || prompt.offset > r.payload_bytes
                || prompt.bytes > r.payload_bytes - prompt.offset
            {
                return Err(Error::Invalid);
            }
            metadata_end = metadata_end
                .checked_add(size_of::<TextSource>() as u64)
                .ok_or(Error::Invalid)?;
            prompt
        };
        let catalog = if r.catalog == 0 {
            TextSource::default()
        } else {
            if u64::from(r.catalog) != metadata_end {
                return Err(Error::Invalid);
            }
            let catalog: TextSource = record(directory, r.catalog as usize)?;
            if catalog.bytes == 0
                || catalog.offset & 7 != 0
                || catalog.offset > r.payload_bytes
                || catalog.bytes > r.payload_bytes - catalog.offset
            {
                return Err(Error::Invalid);
            }
            metadata_end = metadata_end
                .checked_add(size_of::<TextSource>() as u64)
                .ok_or(Error::Invalid)?;
            catalog
        };
        let live_end = if r.experts == 0 { r.name } else { r.experts };
        let live = if r.live == 0 {
            TextSource::default()
        } else {
            if u64::from(r.live) != metadata_end || r.live & 7 != 0 || live_end <= r.live {
                return Err(Error::Invalid);
            }
            metadata_end = u64::from(live_end);
            TextSource {
                offset: loc
                    .offset
                    .checked_add(u64::from(r.live))
                    .ok_or(Error::Invalid)?,
                bytes: u64::from(live_end - r.live),
            }
        };
        let experts = if r.experts == 0 {
            TextSource::default()
        } else {
            if u64::from(r.experts) != metadata_end || r.experts & 7 != 0 || r.name <= r.experts {
                return Err(Error::Invalid);
            }
            metadata_end = u64::from(r.name);
            TextSource {
                offset: loc
                    .offset
                    .checked_add(u64::from(r.experts))
                    .ok_or(Error::Invalid)?,
                bytes: u64::from(r.name - r.experts),
            }
        };
        if u64::from(r.name) != metadata_end {
            return Err(Error::Invalid);
        }
        let strings = directory.get(r.name as usize..).ok_or(Error::Invalid)?;
        let end = strings.iter().position(|&b| b == 0).ok_or(Error::Invalid)?;
        if end == 0 || end + 1 != strings.len() {
            return Err(Error::Invalid);
        }
        let image = Self {
            input,
            root: r,
            directory,
            name: &strings[..end],
            tensors,
            controls,
            graphs,
            text,
            prompt,
            state,
            catalog,
            live,
            experts,
        };
        let mut cursor = 0u64;
        let mut alias_cursor = 0u32;
        for n in 0..r.bank_count {
            let bank = image.bank(n)?;
            if bank.source != cursor
                || bank.bytes == 0
                || bank.bytes & 4095 != 0
                || bank.first != alias_cursor
                || bank.count == 0
                || bank.count > r.map_count - alias_cursor
            {
                return Err(Error::Invalid);
            }
            cursor = cursor.checked_add(bank.bytes).ok_or(Error::Invalid)?;
            for i in bank.first..bank.first + bank.count {
                let alias = image.alias(i)?;
                if alias.bank != n
                    || alias.reserved != 0
                    || alias.va == 0
                    || alias.va & 4095 != 0
                    || alias.va >= (1u64 << 47)
                    || bank.bytes > (1u64 << 47) - alias.va
                {
                    return Err(Error::Invalid);
                }
                for j in 0..i {
                    let other = image.alias(j)?;
                    let other_bank = image.bank(other.bank)?;
                    if alias.va < other.va + other_bank.bytes && other.va < alias.va + bank.bytes {
                        return Err(Error::Invalid);
                    }
                }
            }
            alias_cursor += bank.count;
        }
        if cursor != r.program_bytes || alias_cursor != r.map_count {
            return Err(Error::Invalid);
        }
        for group in [&image.tensors, &image.controls] {
            for n in 0..group.maps() {
                let alias = group.alias(n)?;
                let bank = group.bank(alias.bank)?;
                for i in 0..r.map_count {
                    let program = image.alias(i)?;
                    let program_bank = image.bank(program.bank)?;
                    if alias.va != 0
                        && alias.va < program.va + program_bank.bytes
                        && program.va < alias.va + bank.bytes
                    {
                        return Err(Error::Invalid);
                    }
                }
            }
        }
        Ok(image)
    }
    pub fn bank(&self, index: u32) -> Result<ProgramBank> {
        if index >= self.root.bank_count {
            return Err(Error::Invalid);
        }
        record(
            self.directory,
            self.root.banks as usize + index as usize * size_of::<ProgramBank>(),
        )
    }
    pub fn alias(&self, index: u32) -> Result<Alias> {
        if index >= self.root.map_count {
            return Err(Error::Invalid);
        }
        record(
            self.directory,
            self.root.maps as usize + index as usize * size_of::<Alias>(),
        )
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
    pub fn program_bytes(&self) -> u64 {
        self.root.program_bytes
    }
    pub fn initializer_bytes(&self) -> u64 {
        self.input.len() as u64
    }
    /// The admitted bytes this directory was parsed from. A graph model's own
    /// `parse` takes them, so a factory validates the Image the OS admitted
    /// rather than a second copy of it.
    pub fn input(&self) -> &'a [u8] {
        self.input
    }
    pub fn controls(&self) -> &Tensors<'a> {
        &self.controls
    }
    /// The prompt part's own file offset in this Image. Module bodies a
    /// prompt names are at this offset plus their prompt-relative offset;
    /// a constant would only hold for the Image it was measured on.
    pub fn prompt_offset(&self) -> u64 {
        self.prompt.offset
    }
    pub fn part(&self, part: Part) -> Result<Option<&'a [u8]>> {
        let span = match part {
            Part::State => self.state,
            Part::Tokenizer => self.text,
            Part::Prompt => self.prompt,
            Part::Catalogue => self.catalog,
            Part::Live => self.live,
            Part::Experts => self.experts,
        };
        if span.bytes == 0 {
            return Ok(None);
        }
        let start = usize::try_from(span.offset).map_err(|_| Error::Invalid)?;
        let end = usize::try_from(span.offset.checked_add(span.bytes).ok_or(Error::Invalid)?)
            .map_err(|_| Error::Invalid)?;
        self.input.get(start..end).map(Some).ok_or(Error::Invalid)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn disk_and_borrowed_program_abi_sizes_are_explicit() {
        assert_eq!(size_of::<Root>(), ROOT_BYTES);
        assert_eq!(size_of::<Locator>(), LOCATOR_BYTES);
        assert_eq!(size_of::<ProgramBank>(), 24);
        assert_eq!(size_of::<Alias>(), 16);
        assert_eq!(size_of::<TextSource>(), 16);
    }
    #[test]
    fn truncated_and_overflowing_directory_ranges_are_rejected() {
        assert!(Directory::parse(&[0; 31]).is_err());
        assert_eq!(align(u64::MAX, 8), Err(Error::Invalid));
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
    }
}
