// SPDX-License-Identifier: MIT
//! Allocation-free SM120 cubin loading. The owner supplies mapped Program storage.
//! `shared_section_bytes` preserves the ELF size; CUDA 13 SM120 includes a
//! 1024-byte reserved prefix, excluded from `static_shared` and CUDA attributes.
//!
//! The ELF headers, section names, symbol tables and relocations come from the
//! `object` crate (`read_core` + `elf`, no `std`). Only CUDA's own `.nv.info`
//! attribute records are read here; no crate knows them.

use super::{Error, Result};
use object::elf::{
    FileHeader64, Rel64, Rela64, SectionHeader64, Sym64, EM_CUDA, ET_EXEC, ET_REL, EV_CURRENT,
    SHF_ALLOC, SHF_EXECINSTR, SHN_ABS, SHN_UNDEF, SHT_NOBITS, SHT_REL, SHT_RELA, SHT_SYMTAB,
    STT_FUNC,
};
use object::read::elf::{FileHeader, SectionHeader, SectionTable, Sym};
use object::{LittleEndian, SectionIndex};

/// The one module kind this loader reads: little-endian 64-bit ELF.
type Elf = FileHeader64<LittleEndian>;
type Header = SectionHeader64<LittleEndian>;
type Symbol = Sym64<LittleEndian>;
type Relocation = Rel64<LittleEndian>;
type RelocationWithAddend = Rela64<LittleEndian>;

const ENDIAN: LittleEndian = LittleEndian;

/// Where a relocation should be applied, from its section's entry.
struct Relocated {
    at: usize,
    kind: u32,
    addend: Option<u64>,
    symbol: usize,
}

fn bytes(b: &[u8], o: usize, n: usize) -> Result<&[u8]> {
    b.get(o..o.checked_add(n).ok_or(Error::Bounds)?)
        .ok_or(Error::Bounds)
}
fn u16at(b: &[u8], o: usize) -> Result<u16> {
    Ok(u16::from_le_bytes(bytes(b, o, 2)?.try_into().unwrap()))
}
fn u32at(b: &[u8], o: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(bytes(b, o, 4)?.try_into().unwrap()))
}
/// Checked power-of-two alignment for Program image and parameter layouts.
pub fn align(n: usize, a: usize) -> Result<usize> {
    if !a.is_power_of_two() {
        return Err(Error::Invalid);
    }
    Ok(n.checked_add(a - 1).ok_or(Error::Bounds)? & !(a - 1))
}
#[derive(Clone, Copy)]
pub struct Cubin<'a> {
    blob: &'a [u8],
    headers: &'a [Header],
    sections: SectionTable<'a, Elf>,
}
/// A monotone walk retains the preceding placement; a backwards reference
/// restarts the same layout. Independent walks serve copying and relocations.
#[derive(Default)]
struct SectionLayout {
    index: usize,
    at: usize,
}
impl SectionLayout {
    fn offset(&mut self, cubin: Cubin<'_>, index: usize) -> Result<usize> {
        let (start, mut end) = if index < self.index {
            (0, 0)
        } else {
            (self.index, self.at)
        };
        for i in start..cubin.count() {
            let section = cubin.section(i)?;
            if !section.loaded() {
                continue;
            }
            let at = align(end, section.placement_alignment())?;
            if i == index {
                self.index = i;
                self.at = at;
                return Ok(at);
            }
            end = at.checked_add(section.size).ok_or(Error::Bounds)?;
        }
        Err(Error::Unsupported)
    }
}
#[derive(Clone, Copy)]
pub struct Section<'a> {
    pub index: usize,
    pub name: &'a str,
    pub kind: u32,
    pub flags: u64,
    pub size: usize,
    pub alignment: usize,
    pub link: usize,
    pub info: u32,
    offset: usize,
    data: &'a [u8],
    entry_size: usize,
}
impl<'a> Section<'a> {
    pub fn data(self) -> Result<&'a [u8]> {
        Ok(self.data)
    }
    fn loaded(self) -> bool {
        self.flags & u64::from(SHF_ALLOC) != 0 && !self.name.starts_with(".nv.shared")
    }
    /// Instructions take 256-byte boundaries and everything else 128, because
    /// the driver's own loaded copy places them so; a section asking for more
    /// keeps its own.
    fn placement_alignment(self) -> usize {
        self.alignment
            .max(if self.flags & u64::from(SHF_EXECINSTR) != 0 {
                256
            } else {
                128
            })
    }
    fn is_symbol_table(self) -> bool {
        self.kind == SHT_SYMTAB
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Parameter {
    pub ordinal: u16,
    pub offset: u16,
    pub bytes: u16,
}
#[derive(Clone, Copy)]
pub struct Kernel<'a> {
    cubin: Cubin<'a>,
    pub name: &'a str,
    pub text: Section<'a>,
    pub entry_offset: usize,
    pub registers: u32,
    pub barriers: u32,
    pub static_shared: usize,
    pub shared_section_bytes: usize,
    pub local_bytes: u32,
    pub parameter_symbol: u32,
    pub parameter_base: u16,
    pub parameter_bytes: u16,
    info: &'a [u8],
}
struct Attributes<'a> {
    rest: &'a [u8],
}
impl<'a> Iterator for Attributes<'a> {
    type Item = Result<(u8, u16, &'a [u8])>;
    fn next(&mut self) -> Option<Self::Item> {
        if self.rest.is_empty() {
            return None;
        }
        let parse = || -> Result<_> {
            let form = *self.rest.first().ok_or(Error::Bounds)?;
            let kind = *self.rest.get(1).ok_or(Error::Bounds)?;
            if !(1..=4).contains(&form) {
                return Err(Error::Unsupported);
            }
            let value = u16at(self.rest, 2)?;
            let n = if form == 4 { value as usize } else { 0 };
            Ok((kind, value, bytes(self.rest, 4, n)?, 4 + n))
        };
        match parse() {
            Ok((k, v, d, n)) => {
                self.rest = &self.rest[n..];
                Some(Ok((k, v, d)))
            }
            Err(e) => {
                self.rest = &[];
                Some(Err(e))
            }
        }
    }
}
impl<'a> Cubin<'a> {
    pub fn parse(blob: &'a [u8]) -> Result<Self> {
        let header = <Elf as FileHeader>::parse(blob).map_err(|_| Error::Unsupported)?;
        if !header.is_type_64()
            || !matches!(header.e_type(ENDIAN), ET_REL | ET_EXEC)
            || header.e_machine(ENDIAN) != EM_CUDA
            || header.e_version(ENDIAN) != u32::from(EV_CURRENT)
            || (header.e_flags(ENDIAN) >> 8) & 255 != 120
            || header.e_shentsize(ENDIAN) as usize != core::mem::size_of::<Header>()
        {
            return Err(Error::Unsupported);
        }
        let headers = header
            .section_headers(ENDIAN, blob)
            .map_err(|_| Error::Unsupported)?;
        if headers.len() < 2 {
            return Err(Error::Unsupported);
        }
        let sections = header
            .sections(ENDIAN, blob)
            .map_err(|_| Error::Unsupported)?;
        let s = Cubin {
            blob,
            headers,
            sections,
        };
        // Every section's names and data must lie in the blob now: the module
        // is bound in place, and a later walk must not fail.
        for i in 0..s.count() {
            s.section(i)?.data()?;
        }
        Ok(s)
    }
    fn count(self) -> usize {
        self.headers.len()
    }
    pub fn section(self, index: usize) -> Result<Section<'a>> {
        Section::of(index, self.headers, &self.sections, self.blob)
    }
    pub fn find(self, name: &str) -> Result<Section<'a>> {
        for i in 0..self.count() {
            let s = self.section(i)?;
            if s.name == name {
                return Ok(s);
            }
        }
        Err(Error::Missing)
    }
    /// Deterministic placement, preserving every allocated section and alignment.
    /// The returned size includes a zero prefetch guard page.
    pub fn image_bytes(self) -> Result<usize> {
        let mut end = 0;
        for i in 0..self.count() {
            let s = self.section(i)?;
            if s.loaded() {
                end = align(end, s.placement_alignment())?
                    .checked_add(s.size)
                    .ok_or(Error::Bounds)?;
            }
        }
        align(end, 4096)?.checked_add(4096).ok_or(Error::Bounds)
    }
    pub fn section_offset(self, index: usize) -> Result<usize> {
        SectionLayout::default().offset(self, index)
    }
    /// Where this section's bytes actually are in the module blob.
    ///
    /// `section_offset` is the *loaded image* layout: it re-aligns every
    /// loaded section from zero, so a section lands somewhere other than
    /// where the file put it (measured on the shipped Image's first module:
    /// all 109 loaded sections move, while 585,050 of 585,053 bytes of
    /// their content are identical - only the three relocated values
    /// differ). A module bound **in place**, as a graph Image's arena holds
    /// it, carries no loaded image at all, so every address in its
    /// descriptor must be a file offset.
    pub fn file_offset(self, section: Section<'_>) -> Result<usize> {
        // A NOBITS section occupies no file bytes, so it has no file offset.
        if section.kind == SHT_NOBITS {
            return Err(Error::Invalid);
        }
        Ok(section.offset)
    }
    fn symbols(self, table: Section<'_>) -> Result<&'a [Symbol]> {
        if !table.is_symbol_table() || table.entry_size != core::mem::size_of::<Symbol>() {
            return Err(Error::Invalid);
        }
        let symbols = self
            .sections
            .symbol_table_by_index(ENDIAN, self.blob, SectionIndex(table.index))
            .map_err(|_| Error::Invalid)?;
        let symbols = symbols.symbols();
        // A table whose declared size is not whole entries has no readable
        // last entry; the crate's own slice is the check.
        if table.size != symbols.len() * core::mem::size_of::<Symbol>() {
            return Err(Error::Invalid);
        }
        Ok(symbols)
    }
    /// The table's own row: name, raw section index (including `SHN_ABS`),
    /// value and type.
    fn symbol(self, table: Section<'a>, index: usize) -> Result<(&'a str, usize, u64, u8)> {
        let symbols = self.symbols(table)?;
        let symbol = symbols.get(index).ok_or(Error::Bounds)?;
        let name = self
            .sections
            .symbol_table_by_index(ENDIAN, self.blob, SectionIndex(table.index))
            .map_err(|_| Error::Invalid)?
            .symbol_name(ENDIAN, symbol)
            .map_err(|_| Error::Invalid)?;
        Ok((
            core::str::from_utf8(name).map_err(|_| Error::Invalid)?,
            symbol.st_shndx(ENDIAN) as usize,
            symbol.st_value(ENDIAN).into(),
            symbol.st_type(),
        ))
    }
    fn symbol_tables(self) -> usize {
        (0..self.count())
            .filter(|i| matches!(self.section(*i), Ok(s) if s.is_symbol_table()))
            .count()
    }
    /// Resolve a defined function within this module's loaded image. This is
    /// an offset, not a GPU mapping or a claim that a caller owns that VA.
    /// Undefined, data, absolute and ambiguous symbols are not call targets.
    pub fn function_offset(self, name: &str) -> Result<usize> {
        let mut found = None;
        for i in 0..self.count() {
            let table = self.section(i)?;
            if !table.is_symbol_table() {
                continue;
            }
            for j in 0..self.symbols(table)?.len() {
                let (symbol, section, value, kind) = self.symbol(table, j)?;
                if symbol != name || section == usize::from(SHN_UNDEF) {
                    continue;
                }
                if kind != STT_FUNC || section >= self.count() {
                    return Err(Error::Unsupported);
                }
                let text = self.section(section)?;
                if !text.loaded()
                    || text.flags & u64::from(SHF_EXECINSTR) == 0
                    || value >= text.size as u64
                    || value & 15 != 0
                {
                    return Err(Error::Invalid);
                }
                if found.is_some() {
                    return Err(Error::Invalid);
                }
                found = Some(
                    self.section_offset(section)?
                        .checked_add(value as usize)
                        .ok_or(Error::Bounds)?,
                );
            }
        }
        found.ok_or(Error::Missing)
    }
    pub fn kernel(self, name: &str) -> Result<Kernel<'a>> {
        let mut text = None;
        let mut info = &[][..];
        let mut shared = 0;
        for i in 0..self.count() {
            let s = self.section(i)?;
            if s.name.strip_prefix(".text.") == Some(name) {
                text = Some(s);
            }
            if s.name.strip_prefix(".nv.info.") == Some(name) {
                info = s.data()?;
            }
            if s.name.strip_prefix(".nv.shared.") == Some(name) {
                shared = s.size;
            }
        }
        let text = text.ok_or(Error::Missing)?;
        let mut entry = None;
        for i in 0..self.count() {
            let table = self.section(i)?;
            if !table.is_symbol_table() {
                continue;
            }
            for j in 0..self.symbols(table)?.len() {
                let (n, section, value, _) = self.symbol(table, j)?;
                if n == name && section == text.index {
                    entry = Some((table.index, j, value));
                }
            }
        }
        let (symbol_table, symbol, value) = entry.ok_or(Error::Missing)?;
        if value >= text.size as u64 || value & 15 != 0 {
            return Err(Error::Invalid);
        }
        let mut k = Kernel {
            cubin: self,
            name: text.name.strip_prefix(".text.").ok_or(Error::Invalid)?,
            text,
            entry_offset: value as usize,
            registers: 0,
            // Older entries without EIATTR_NUM_BARRIERS keep the existing
            // single-barrier launch default. An explicit zero stays zero.
            barriers: 1,
            static_shared: shared.saturating_sub(1024),
            shared_section_bytes: shared,
            local_bytes: 0,
            parameter_symbol: 0,
            parameter_base: 0,
            parameter_bytes: 0,
            info,
        };
        for a in (Attributes { rest: info }) {
            let (kind, v, d) = a?;
            match kind {
                // CUDA 13 EIATTR_NUM_BARRIERS is an immediate BVAL. Named
                // BAR.SYNC ids (CUTLASS uses 7) require this full allocation,
                // independent of the number of shared-memory mbarriers.
                0x4c => {
                    if !d.is_empty() {
                        return Err(Error::Invalid);
                    }
                    k.barriers = v as u32;
                }
                0x0a => {
                    if d.len() != 8 {
                        return Err(Error::Invalid);
                    }
                    k.parameter_symbol = u32at(d, 0)?;
                    k.parameter_base = u16at(d, 4)?;
                    k.parameter_bytes = u16at(d, 6)?;
                }
                0x19 => {
                    if !d.is_empty() {
                        return Err(Error::Unsupported);
                    }
                    if k.parameter_bytes != 0 && k.parameter_bytes != v {
                        return Err(Error::Invalid);
                    }
                    k.parameter_bytes = v;
                }
                _ => {}
            }
        }
        if let Ok(global) = self.find(".nv.info") {
            // Original nvjet SM120 modules leave this optional ELF link zero.
            // Their global records still index the sole SHT_SYMTAB. Without a
            // link, more than one symbol table has no unambiguous index scope.
            if global.link == 0 {
                if self.symbol_tables() != 1 {
                    return Err(Error::Unsupported);
                }
            } else if global.link != symbol_table {
                return Err(Error::Unsupported);
            }
            for a in (Attributes {
                rest: global.data()?,
            }) {
                let (kind, _, d) = a?;
                if [0x2f, 0x11, 0x12].contains(&kind) {
                    if d.len() != 8 {
                        return Err(Error::Invalid);
                    }
                    if u32at(d, 0)? as usize == symbol {
                        let n = u32at(d, 4)?;
                        match kind {
                            0x2f => k.registers = n,
                            _ => k.local_bytes = k.local_bytes.max(n),
                        }
                    }
                }
            }
        }
        if k.registers == 0 || k.registers > 255 {
            return Err(Error::Unsupported);
        }
        let mut count = 0;
        for p in k.parameters() {
            let p = p?;
            count += 1;
            if p.offset as u32 + p.bytes as u32 > k.parameter_bytes as u32 {
                return Err(Error::Invalid);
            }
        }
        for ordinal in 0..count {
            if k.parameters()
                .filter_map(core::result::Result::ok)
                .filter(|p| p.ordinal as usize == ordinal)
                .count()
                != 1
            {
                return Err(Error::Invalid);
            }
        }
        let bank = k.constant(0)?;
        let (_, bank_section, _, _) =
            self.symbol(self.section(symbol_table)?, k.parameter_symbol as usize)?;
        if bank_section != bank.index
            || k.parameter_base as usize + k.parameter_bytes as usize > bank.size
        {
            return Err(Error::Invalid);
        }
        Ok(k)
    }
    /// Load at a caller-owned GPU VA. Resolve internal CUDA64 and CUDA32_LO/HI
    /// relocations; undefined/external symbols and other relocation types fail.
    pub fn load(self, out: &mut [u8], gpu_base: u64) -> Result<()> {
        self.load_with(out, gpu_base, |_| None)
    }
    /// External device functions (e.g. __assertfail) must be explicitly bound
    /// to an owner-loaded implementation. No CUDA address is guessed or reused.
    pub fn load_with(
        self,
        out: &mut [u8],
        gpu_base: u64,
        mut resolve: impl FnMut(&str) -> Option<u64>,
    ) -> Result<()> {
        let n = self.image_bytes()?;
        if out.len() < n || gpu_base & 4095 != 0 || gpu_base.checked_add(n as u64).is_none() {
            return Err(Error::Bounds);
        }
        out[..n].fill(0);
        let mut layout = SectionLayout::default();
        for i in 0..self.count() {
            let s = self.section(i)?;
            if !s.loaded() || s.kind == SHT_NOBITS {
                continue;
            }
            let at = layout.offset(self, i)?;
            out[at..at + s.size].copy_from_slice(s.data()?);
        }
        let mut targets = SectionLayout::default();
        let mut symbols = SectionLayout::default();
        for i in 0..self.count() {
            let r = self.section(i)?;
            if ![SHT_RELA, SHT_REL].contains(&r.kind) || r.size == 0 {
                continue;
            }
            let target = self.section(r.info as usize)?;
            if !target.loaded() {
                continue;
            }
            let width = match r.kind {
                SHT_RELA => core::mem::size_of::<RelocationWithAddend>(),
                _ => core::mem::size_of::<Relocation>(),
            };
            if r.entry_size != width || r.data.len() % width != 0 {
                return Err(Error::Invalid);
            }
            let table = self.section(r.link)?;
            let target_at = targets.offset(self, target.index)?;
            for at in (0..r.data.len()).step_by(width) {
                let rel = relocation(r.kind, &r.data[at..at + width])?;
                let (name, section, value, _) = self.symbol(table, rel.symbol)?;
                let symbol = if section == usize::from(SHN_UNDEF) {
                    resolve(name).ok_or(Error::Unsupported)?
                } else if section == usize::from(SHN_ABS) {
                    value
                } else {
                    let s = self.section(section)?;
                    if value > s.size as u64 {
                        return Err(Error::Unsupported);
                    }
                    gpu_base
                        .checked_add(symbols.offset(self, section)? as u64)
                        .and_then(|a| a.checked_add(value))
                        .ok_or(Error::Bounds)?
                };
                if rel.kind == 0x4b {
                    // A call to a function: its absolute address in the 128-bit
                    // instruction at bits 24.., with bits 22 and 23 set, as the
                    // driver's own loaded copy shows (functions are 256-aligned,
                    // so the address's low byte is zero).
                    let a = symbol.wrapping_add(rel.addend.unwrap_or(0));
                    if a & 0xff != 0 || a >= 1 << 48 || rel.at + 16 > target.size {
                        return Err(Error::Unsupported);
                    }
                    let at = target_at + rel.at;
                    let mut w = u128::from_le_bytes(
                        out[at..at + 16].try_into().map_err(|_| Error::Bounds)?,
                    );
                    w |= (a as u128) << 24 | 0xc0u128 << 16;
                    out[at..at + 16].copy_from_slice(&w.to_le_bytes());
                    continue;
                }
                let (delta, size) = match rel.kind {
                    2 => (0, 8usize),
                    0x38 | 0x39 => (4, 4),
                    _ => return Err(Error::Unsupported),
                };
                if rel.at.checked_add(delta + size).ok_or(Error::Bounds)? > target.size {
                    return Err(Error::Bounds);
                }
                let at = target_at + rel.at + delta;
                let addend = match rel.addend {
                    Some(addend) => addend,
                    None if size == 8 => {
                        u64::from_le_bytes(out[at..at + 8].try_into().map_err(|_| Error::Bounds)?)
                    }
                    None => return Err(Error::Unsupported),
                };
                let result = symbol.wrapping_add(addend);
                if size == 8 {
                    out[at..at + 8].copy_from_slice(&result.to_le_bytes());
                } else {
                    let v = if rel.kind == 0x39 {
                        (result >> 32) as u32
                    } else {
                        result as u32
                    };
                    out[at..at + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        Ok(())
    }
}
impl<'a> Section<'a> {
    fn of(
        index: usize,
        headers: &'a [Header],
        sections: &SectionTable<'a, Elf>,
        blob: &'a [u8],
    ) -> Result<Self> {
        let header = headers.get(index).ok_or(Error::Bounds)?;
        let name = sections
            .section_name(ENDIAN, header)
            .map_err(|_| Error::Invalid)?;
        let alignment = usize::try_from(u64::from(header.sh_addralign(ENDIAN)))
            .map_err(|_| Error::Bounds)?
            .max(1);
        if !alignment.is_power_of_two() {
            return Err(Error::Invalid);
        }
        Ok(Section {
            index,
            name: core::str::from_utf8(name).map_err(|_| Error::Invalid)?,
            kind: header.sh_type(ENDIAN),
            flags: header.sh_flags(ENDIAN).into(),
            size: usize::try_from(u64::from(header.sh_size(ENDIAN))).map_err(|_| Error::Bounds)?,
            alignment,
            link: header.sh_link(ENDIAN) as usize,
            info: header.sh_info(ENDIAN),
            offset: usize::try_from(u64::from(header.sh_offset(ENDIAN)))
                .map_err(|_| Error::Bounds)?,
            data: header.data(ENDIAN, blob).map_err(|_| Error::Bounds)?,
            entry_size: usize::try_from(u64::from(header.sh_entsize(ENDIAN)))
                .map_err(|_| Error::Bounds)?,
        })
    }
}
impl<'a> Kernel<'a> {
    pub fn parameters(self) -> impl Iterator<Item = Result<Parameter>> + 'a {
        Attributes { rest: self.info }.filter_map(|a| match a {
            Ok((0x17, _, d)) => Some((|| {
                if d.len() != 12 {
                    return Err(Error::Invalid);
                }
                let size = u32at(d, 8)? >> 18;
                if size == 0 || size > u16::MAX as u32 {
                    return Err(Error::Unsupported);
                }
                Ok(Parameter {
                    ordinal: u16at(d, 4)?,
                    offset: u16at(d, 6)?,
                    bytes: size as u16,
                })
            })()),
            Err(e) => Some(Err(e)),
            _ => None,
        })
    }
    pub fn constant(self, bank: usize) -> Result<Section<'a>> {
        for i in 0..self.cubin.count() {
            let s = self.cubin.section(i)?;
            if let Some(tail) = s.name.strip_prefix(".nv.constant") {
                let mut parts = tail.splitn(2, '.');
                if parts.next().and_then(|n| n.parse::<usize>().ok()) == Some(bank) {
                    match parts.next() {
                        None => return Ok(s),
                        Some(name) if name == self.name => return Ok(s),
                        _ => {}
                    }
                }
            }
        }
        Err(Error::Missing)
    }
    pub fn program_offset(self) -> Result<usize> {
        self.cubin
            .section_offset(self.text.index)?
            .checked_add(self.entry_offset)
            .ok_or(Error::Bounds)
    }
    /// The same program address over the module's bytes in place, for a
    /// module a caller binds without an upload. See `Cubin::file_offset`.
    pub fn program_file_offset(self) -> Result<usize> {
        self.cubin
            .file_offset(self.text)?
            .checked_add(self.entry_offset)
            .ok_or(Error::Bounds)
    }
    /// Keep the compiler's constant bytes; write each supplied argument at its
    /// .nv.info offset, preserving padding instead of guessing pointer widths.
    pub fn arguments(self, out: &mut [u8], args: &[&[u8]]) -> Result<usize> {
        self.arguments_with(out, args.len(), |ordinal| {
            args.get(ordinal).copied().ok_or(Error::Arguments)
        })
    }
    /// Initialize the compiler-declared constant bank, including ABI padding.
    pub fn constant_template(self, out: &mut [u8]) -> Result<usize> {
        let cb = self.constant(0)?;
        let n = cb
            .size
            .max(self.parameter_base as usize + self.parameter_bytes as usize);
        if out.len() < n {
            return Err(Error::Bounds);
        }
        out[..n].fill(0);
        out[..cb.size].copy_from_slice(cb.data()?);
        Ok(n)
    }
    pub fn arguments_with<'b>(
        self,
        out: &mut [u8],
        count: usize,
        mut argument: impl FnMut(usize) -> Result<&'b [u8]>,
    ) -> Result<usize> {
        let n = self.constant_template(out)?;
        let mut written = 0;
        for p in self.parameters() {
            let p = p?;
            let value = argument(p.ordinal as usize)?;
            if value.len() != p.bytes as usize {
                return Err(Error::Arguments);
            }
            let at = self.parameter_base as usize + p.offset as usize;
            out[at..at + value.len()].copy_from_slice(value);
            written += 1;
        }
        if written != count {
            return Err(Error::Arguments);
        }
        Ok(n)
    }
}
/// One relocation entry, whichever table form the module uses.
fn relocation(kind: u32, entry: &[u8]) -> Result<Relocated> {
    let offset = |b: &[u8], o: usize| -> Result<usize> {
        Ok(
            usize::try_from(u64::from_le_bytes(bytes(b, o, 8)?.try_into().unwrap()))
                .map_err(|_| Error::Bounds)?,
        )
    };
    // `r_info` packs the symbol in the high 32 bits and the type in the low.
    let info =
        || -> Result<u64> { Ok(u64::from_le_bytes(bytes(entry, 8, 8)?.try_into().unwrap())) };
    if kind == SHT_RELA {
        Ok(Relocated {
            at: offset(entry, 0)?,
            kind: info()? as u32,
            addend: Some(u64::from_le_bytes(bytes(entry, 16, 8)?.try_into().unwrap())),
            symbol: (info()? >> 32) as usize,
        })
    } else {
        Ok(Relocated {
            at: offset(entry, 0)?,
            kind: info()? as u32,
            addend: None,
            symbol: (info()? >> 32) as usize,
        })
    }
}
