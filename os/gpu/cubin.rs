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
fn u64at(b: &[u8], o: usize) -> Result<u64> {
    Ok(u64::from_le_bytes(bytes(b, o, 8)?.try_into().unwrap()))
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
            let at = end.checked_next_multiple_of(section.placement_alignment()).ok_or(Error::Bounds)?;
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
    data: &'a [u8],
    entry_size: usize,
}
impl<'a> Section<'a> {
    pub fn data(self) -> &'a [u8] {
        self.data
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
            s.section(i)?;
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
        let mut end = 0usize;
        for i in 0..self.count() {
            let s = self.section(i)?;
            if s.loaded() {
                end = end.checked_next_multiple_of(s.placement_alignment()).ok_or(Error::Bounds)?
                    .checked_add(s.size)
                    .ok_or(Error::Bounds)?;
            }
        }
        end.checked_next_multiple_of(4096).and_then(|n| n.checked_add(4096)).ok_or(Error::Bounds)
    }
    pub fn section_offset(self, index: usize) -> Result<usize> {
        SectionLayout::default().offset(self, index)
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
                info = s.data();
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
                rest: global.data(),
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
            out[at..at + s.size].copy_from_slice(s.data());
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
    /// Keep the compiler's constant bytes; write each supplied argument at its
    /// .nv.info offset, preserving padding instead of guessing pointer widths.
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
        out[..cb.size].copy_from_slice(cb.data());
        Ok(n)
    }
    /// Keep the compiler's constant bytes; write each supplied argument at its
    /// .nv.info offset, preserving padding instead of guessing pointer widths.
    pub fn arguments(self, out: &mut [u8], args: &[&[u8]]) -> Result<usize> {
        let n = self.constant_template(out)?;
        let mut written = 0;
        for p in self.parameters() {
            let p = p?;
            let value = args.get(p.ordinal as usize).copied().ok_or(Error::Arguments)?;
            if value.len() != p.bytes as usize {
                return Err(Error::Arguments);
            }
            let at = self.parameter_base as usize + p.offset as usize;
            out[at..at + value.len()].copy_from_slice(value);
            written += 1;
        }
        if written != args.len() {
            return Err(Error::Arguments);
        }
        Ok(n)
    }
}
/// One relocation entry, whichever table form the module uses.
fn relocation(kind: u32, entry: &[u8]) -> Result<Relocated> {
    // `r_info` packs the symbol in the high 32 bits and the type in the low.
    let info = u64at(entry, 8)?;
    Ok(Relocated {
        at: usize::try_from(u64at(entry, 0)?).map_err(|_| Error::Bounds)?,
        kind: info as u32,
        addend: if kind == SHT_RELA { Some(u64at(entry, 16)?) } else { None },
        symbol: (info >> 32) as usize,
    })
}
#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::{vec, vec::Vec};

    struct Spec {
        name: &'static str,
        kind: u32,
        flags: u64,
        align: u64,
        link: u32,
        entsize: u64,
        data: Vec<u8>,
    }
    fn spec(name: &'static str, kind: u32, flags: u64, align: u64, data: Vec<u8>) -> Spec {
        Spec { name, kind, flags, align, link: 0, entsize: 0, data }
    }
    /// A little-endian 64-bit ELF with the given sections after the null one
    /// and the section-name table.
    fn elf(machine: u16, arch: u32, specs: Vec<Spec>) -> Vec<u8> {
        let mut names = vec![0u8];
        let mut at = Vec::new();
        for s in &specs {
            at.push(names.len() as u32);
            names.extend(s.name.bytes());
            names.push(0);
        }
        let shstr = names.len() as u32;
        names.extend(b".shstrtab\0");
        let mut out = vec![0u8; 64];
        let mut headers = vec![[0u8; 64]];
        let mut push = |out: &mut Vec<u8>, name: u32, s: &Spec, data: &[u8]| {
            while out.len() % 8 != 0 {
                out.push(0);
            }
            let mut h = [0u8; 64];
            h[0..4].copy_from_slice(&name.to_le_bytes());
            h[4..8].copy_from_slice(&s.kind.to_le_bytes());
            h[8..16].copy_from_slice(&s.flags.to_le_bytes());
            h[24..32].copy_from_slice(&(out.len() as u64).to_le_bytes());
            h[32..40].copy_from_slice(&(data.len() as u64).to_le_bytes());
            h[40..44].copy_from_slice(&s.link.to_le_bytes());
            h[48..56].copy_from_slice(&s.align.to_le_bytes());
            h[56..64].copy_from_slice(&s.entsize.to_le_bytes());
            out.extend(data);
            headers.push(h);
        };
        let table = spec(".shstrtab", 3, 0, 1, Vec::new());
        push(&mut out, shstr, &table, &names);
        for (s, name) in specs.iter().zip(&at) {
            push(&mut out, *name, s, &s.data);
        }
        while out.len() % 8 != 0 {
            out.push(0);
        }
        let shoff = out.len() as u64;
        for h in &headers {
            out.extend(h);
        }
        out[..4].copy_from_slice(b"\x7fELF");
        out[4] = 2;
        out[5] = 1;
        out[6] = 1;
        out[16..18].copy_from_slice(&1u16.to_le_bytes());
        out[18..20].copy_from_slice(&machine.to_le_bytes());
        out[20..24].copy_from_slice(&1u32.to_le_bytes());
        out[40..48].copy_from_slice(&shoff.to_le_bytes());
        out[48..52].copy_from_slice(&(arch << 8).to_le_bytes());
        out[58..60].copy_from_slice(&64u16.to_le_bytes());
        out[60..62].copy_from_slice(&(headers.len() as u16).to_le_bytes());
        out[62..64].copy_from_slice(&1u16.to_le_bytes());
        out
    }
    fn symbol(name: u32, info: u8, section: u16, value: u64) -> Vec<u8> {
        let mut s = Vec::new();
        s.extend(name.to_le_bytes());
        s.extend([info, 0]);
        s.extend(section.to_le_bytes());
        s.extend(value.to_le_bytes());
        s.extend(0u64.to_le_bytes());
        s
    }
    fn attribute(kind: u8, d: &[u8]) -> Vec<u8> {
        let mut a = vec![4, kind];
        a.extend((d.len() as u16).to_le_bytes());
        a.extend(d);
        a
    }
    fn parameter_record(ordinal: u16, offset: u16, bytes: u32) -> Vec<u8> {
        let mut d = vec![0u8; 4];
        d.extend(ordinal.to_le_bytes());
        d.extend(offset.to_le_bytes());
        d.extend((bytes << 18).to_le_bytes());
        attribute(0x17, &d)
    }
    /// Sections: 1 shstrtab, 2 strtab, 3 symtab, 4 .text.k, 5 .nv.info.k,
    /// 6 .nv.constant0.k, 7 .nv.info. Kernel `k` has one 8-byte parameter at
    /// constant offset 8 + 0 and 40 registers.
    fn module_with(info: Vec<u8>, global: Vec<u8>, entry: u64) -> Vec<u8> {
        let mut symtab = symbol(0, 0, 0, 0);
        symtab.extend(symbol(1, 0x12, 4, entry));
        symtab.extend(symbol(0, 3, 6, 0));
        let mut symbols = spec(".symtab", SHT_SYMTAB, 0, 8, symtab);
        symbols.link = 2;
        symbols.entsize = 24;
        let mut constant = vec![0xaa; 16];
        constant[8..].fill(0);
        elf(
            EM_CUDA,
            120,
            vec![
                spec(".strtab", 3, 0, 1, b"\0k\0".to_vec()),
                symbols,
                spec(".text.k", 1, 6, 128, vec![0x11; 32]),
                spec(".nv.info.k", 0x70000000, 0, 4, info),
                spec(".nv.constant0.k", 1, 2, 4, constant),
                spec(".nv.info", 0x70000000, 0, 4, global),
            ],
        )
    }
    fn good_info() -> Vec<u8> {
        let mut d = 2u32.to_le_bytes().to_vec();
        d.extend(8u16.to_le_bytes());
        d.extend(8u16.to_le_bytes());
        let mut info = attribute(0x0a, &d);
        info.extend(parameter_record(0, 0, 8));
        info
    }
    fn good_global() -> Vec<u8> {
        let mut d = 1u32.to_le_bytes().to_vec();
        d.extend(40u32.to_le_bytes());
        attribute(0x2f, &d)
    }
    fn good() -> Vec<u8> {
        module_with(good_info(), good_global(), 16)
    }

    #[test]
    fn parse_accepts_only_sm120_cuda_little_endian_elf() {
        assert!(Cubin::parse(&good()).is_ok());
        assert_eq!(Cubin::parse(b"not an elf").err(), Some(Error::Unsupported));
        let mut blob = good();
        blob[18] = 62;
        assert_eq!(Cubin::parse(&blob).err(), Some(Error::Unsupported));
        let mut blob = good();
        blob[49] = 90;
        assert_eq!(Cubin::parse(&blob).err(), Some(Error::Unsupported));
        let mut blob = good();
        blob[16] = 3;
        assert_eq!(Cubin::parse(&blob).err(), Some(Error::Unsupported));
        let mut blob = good();
        blob[58] = 32;
        assert_eq!(Cubin::parse(&blob).err(), Some(Error::Unsupported));
    }

    #[test]
    fn parse_rejects_sections_outside_the_blob_before_any_walk() {
        let blob = good();
        let shoff = u64::from_le_bytes(blob[40..48].try_into().unwrap()) as usize;
        // Section 4's data offset points past the end.
        let mut bad = blob.clone();
        let at = shoff + 4 * 64 + 24;
        bad[at..at + 8].copy_from_slice(&(blob.len() as u64).to_le_bytes());
        assert!(Cubin::parse(&bad).is_err());
        // A section table that does not fit.
        assert!(Cubin::parse(&blob[..shoff + 64]).is_err());
        // A non-power-of-two alignment.
        let mut bad = blob;
        let at = shoff + 4 * 64 + 48;
        bad[at..at + 8].copy_from_slice(&3u64.to_le_bytes());
        assert_eq!(Cubin::parse(&bad).err(), Some(Error::Invalid));
    }

    #[test]
    fn sections_are_found_by_name_with_their_fields() {
        let blob = good();
        let cubin = Cubin::parse(&blob).unwrap();
        let text = cubin.find(".text.k").unwrap();
        assert_eq!((text.index, text.size, text.alignment), (4, 32, 128));
        assert_eq!(text.data(), &[0x11; 32]);
        assert_eq!(cubin.find(".nope").err(), Some(Error::Missing));
        assert_eq!(cubin.section(99).err(), Some(Error::Bounds));
    }

    #[test]
    fn placement_aligns_code_to_256_and_data_to_128_and_adds_a_guard_page() {
        let blob = elf(
            EM_CUDA,
            120,
            vec![
                spec(".nv.constant0.a", 1, 2, 4, vec![1; 10]),
                spec(".text.a", 1, 6, 16, vec![2; 20]),
                spec(".nv.shared.a", SHT_NOBITS, 2, 16, Vec::new()),
                spec(".data.b", 1, 2, 512, vec![3; 4]),
                spec(".note", 1, 0, 1, vec![4; 7]),
            ],
        );
        let cubin = Cubin::parse(&blob).unwrap();
        // Section indices: 1 shstrtab, 2 constant, 3 text, 4 shared, 5 data, 6 note.
        assert_eq!(cubin.section_offset(2), Ok(0));
        assert_eq!(cubin.section_offset(3), Ok(256));
        // Out-of-order queries restart the same layout.
        assert_eq!(cubin.section_offset(5), Ok(512));
        assert_eq!(cubin.section_offset(3), Ok(256));
        // `.nv.shared` and non-allocated sections take no space.
        assert_eq!(cubin.section_offset(4), Err(Error::Unsupported));
        assert_eq!(cubin.section_offset(6), Err(Error::Unsupported));
        assert_eq!(cubin.image_bytes(), Ok(4096 + 4096));
    }

    #[test]
    fn image_bytes_of_an_exact_page_still_adds_the_guard() {
        let blob = elf(EM_CUDA, 120, vec![spec(".data", 1, 2, 4096, vec![0; 4096])]);
        assert_eq!(Cubin::parse(&blob).unwrap().image_bytes(), Ok(8192));
    }

    #[test]
    fn function_offset_resolves_defined_function_symbols_only() {
        let blob = good();
        let cubin = Cubin::parse(&blob).unwrap();
        // The text section is the first loaded one after the string tables.
        let base = cubin.section_offset(4).unwrap();
        assert_eq!(cubin.function_offset("k"), Ok(base + 16));
        assert_eq!(cubin.function_offset("other"), Err(Error::Missing));
        // A symbol past the end of its section or off a 16-byte boundary is not a target.
        for entry in [32, 8] {
            let blob = module_with(good_info(), good_global(), entry);
            let cubin = Cubin::parse(&blob).unwrap();
            assert_eq!(cubin.function_offset("k"), Err(Error::Invalid));
        }
    }

    #[test]
    fn kernel_reads_registers_parameters_and_defaults() {
        let blob = good();
        let cubin = Cubin::parse(&blob).unwrap();
        let k = cubin.kernel("k").unwrap();
        assert_eq!(k.name, "k");
        assert_eq!((k.registers, k.entry_offset), (40, 16));
        assert_eq!((k.parameter_base, k.parameter_bytes, k.parameter_symbol), (8, 8, 2));
        // Without EIATTR_NUM_BARRIERS one barrier; no shared section means none static.
        assert_eq!((k.barriers, k.static_shared, k.local_bytes), (1, 0, 0));
        let p: Vec<_> = k.parameters().collect::<Result<_>>().unwrap();
        assert_eq!(p, [Parameter { ordinal: 0, offset: 0, bytes: 8 }]);
        assert_eq!(cubin.kernel("missing").err(), Some(Error::Missing));
        assert_eq!(k.program_offset(), Ok(cubin.section_offset(4).unwrap() + 16));
    }

    #[test]
    fn kernel_reads_an_explicit_barrier_count_including_zero() {
        for n in [0u16, 7] {
            let mut info = good_info();
            info.extend([3, 0x4c]);
            info.extend(n.to_le_bytes());
            let blob = module_with(info, good_global(), 16);
            let k = Cubin::parse(&blob).unwrap().kernel("k").unwrap();
            assert_eq!(k.barriers, n as u32);
        }
    }

    #[test]
    fn kernel_rejects_missing_registers_and_inconsistent_parameters() {
        let no_registers = module_with(good_info(), Vec::new(), 16);
        assert_eq!(
            Cubin::parse(&no_registers).unwrap().kernel("k").err(),
            Some(Error::Unsupported)
        );
        let mut huge = 1u32.to_le_bytes().to_vec();
        huge.extend(256u32.to_le_bytes());
        let blob = module_with(good_info(), attribute(0x2f, &huge), 16);
        assert_eq!(Cubin::parse(&blob).unwrap().kernel("k").err(), Some(Error::Unsupported));
        // A parameter running past the declared parameter bytes.
        let mut d = 2u32.to_le_bytes().to_vec();
        d.extend(8u16.to_le_bytes());
        d.extend(8u16.to_le_bytes());
        let mut info = attribute(0x0a, &d);
        info.extend(parameter_record(0, 4, 8));
        let blob = module_with(info, good_global(), 16);
        assert_eq!(Cubin::parse(&blob).unwrap().kernel("k").err(), Some(Error::Invalid));
        // Two parameters with one ordinal, and a gap in ordinals.
        let mut info = good_info();
        info.extend(parameter_record(0, 0, 8));
        let blob = module_with(info, good_global(), 16);
        assert_eq!(Cubin::parse(&blob).unwrap().kernel("k").err(), Some(Error::Invalid));
        // A truncated attribute record.
        let mut info = good_info();
        info.extend([4, 0x0a, 8, 0]);
        let blob = module_with(info, good_global(), 16);
        assert_eq!(Cubin::parse(&blob).unwrap().kernel("k").err(), Some(Error::Bounds));
        // An unknown attribute form.
        let mut info = good_info();
        info.extend([9, 0, 0, 0]);
        let blob = module_with(info, good_global(), 16);
        assert_eq!(Cubin::parse(&blob).unwrap().kernel("k").err(), Some(Error::Unsupported));
    }

    #[test]
    fn arguments_fill_the_constant_bank_at_the_parameter_offsets() {
        let blob = good();
        let k = Cubin::parse(&blob).unwrap().kernel("k").unwrap();
        let mut out = [0u8; 16];
        assert_eq!(k.constant_template(&mut out), Ok(16));
        assert_eq!(out[..8], [0xaa; 8]);
        let value = 0x0102_0304_0506_0708u64.to_le_bytes();
        let mut out = [0xffu8; 16];
        assert_eq!(k.arguments(&mut out, &[&value]), Ok(16));
        assert_eq!(out[..8], [0xaa; 8], "compiler bytes before the parameters stay");
        assert_eq!(out[8..], value);
        assert_eq!(k.arguments(&mut out, &[]), Err(Error::Arguments));
        assert_eq!(k.arguments(&mut out, &[&value[..4]]), Err(Error::Arguments));
        assert_eq!(k.arguments(&mut out, &[&value, &value]), Err(Error::Arguments));
        assert_eq!(k.arguments(&mut [0u8; 8], &[&value]), Err(Error::Bounds));
    }

    #[test]
    fn constant_banks_match_by_number_and_optional_kernel_name() {
        let blob = elf(
            EM_CUDA,
            120,
            vec![
                spec(".nv.constant0", 1, 2, 4, vec![1; 4]),
                spec(".nv.constant2.k", 1, 2, 4, vec![2; 4]),
                spec(".nv.constant2.other", 1, 2, 4, vec![3; 4]),
            ],
        );
        let cubin = Cubin::parse(&blob).unwrap();
        let k = Kernel { cubin, name: "k", text: cubin.section(1).unwrap(), entry_offset: 0, registers: 1, barriers: 1, static_shared: 0, shared_section_bytes: 0, local_bytes: 0, parameter_symbol: 0, parameter_base: 0, parameter_bytes: 0, info: &[] };
        assert_eq!(k.constant(0).unwrap().data(), &[1; 4]);
        assert_eq!(k.constant(2).unwrap().data(), &[2; 4]);
        assert_eq!(k.constant(3).err(), Some(Error::Missing));
    }

    #[test]
    fn relocation_entries_unpack_offset_kind_symbol_and_addend() {
        let mut entry = Vec::new();
        entry.extend(0x40u64.to_le_bytes());
        entry.extend(((7u64 << 32) | 0x25).to_le_bytes());
        entry.extend(0x1000u64.to_le_bytes());
        let r = relocation(SHT_RELA, &entry).unwrap();
        assert_eq!((r.at, r.kind, r.symbol, r.addend), (0x40, 0x25, 7, Some(0x1000)));
        let r = relocation(SHT_REL, &entry[..16]).unwrap();
        assert_eq!((r.at, r.kind, r.symbol, r.addend), (0x40, 0x25, 7, None));
        assert_eq!(relocation(SHT_RELA, &entry[..16]).err(), Some(Error::Bounds));
    }
    fn rela(at: u64, symbol: u64, kind: u64, addend: u64) -> Vec<u8> {
        let mut e = at.to_le_bytes().to_vec();
        e.extend((symbol << 32 | kind).to_le_bytes());
        e.extend(addend.to_le_bytes());
        e
    }
    /// Sections: 4 `.data.d` (16 bytes), 5 `.text.k`, 6 `.rela.data` over the
    /// data. Symbol 1 is `k` in the text, 2 is the undefined `ext`.
    fn relocated(entries: Vec<Vec<u8>>) -> Vec<u8> {
        let mut symtab = symbol(0, 0, 0, 0);
        symtab.extend(symbol(1, 0x12, 5, 0));
        symtab.extend(symbol(3, 0x10, 0, 0));
        let mut symbols = spec(".symtab", SHT_SYMTAB, 0, 8, symtab);
        symbols.link = 2;
        symbols.entsize = 24;
        let mut relocations = spec(".rela.data", SHT_RELA, 0, 8, entries.concat());
        relocations.link = 3;
        relocations.entsize = 24;
        let mut blob = elf(
            EM_CUDA,
            120,
            vec![
                spec(".strtab", 3, 0, 1, b"\0k\0ext\0".to_vec()),
                symbols,
                spec(".data.d", 1, 2, 128, vec![0; 16]),
                spec(".text.k", 1, 6, 128, vec![0x11; 32]),
                relocations,
            ],
        );
        // `info` names the target section; `spec` has no field for it. The
        // relocation header is the last one before the end of the file.
        let shoff = u64::from_le_bytes(blob[40..48].try_into().unwrap()) as usize;
        let header = shoff + 64 * 6;
        blob[header + 44..header + 48].copy_from_slice(&4u32.to_le_bytes());
        blob
    }
    const BASE: u64 = 0x10000;

    #[test]
    fn load_copies_sections_and_resolves_a_64_bit_relocation_against_a_defined_symbol() {
        let blob = relocated(vec![rela(0, 1, 2, 8)]);
        let mut out = vec![0xffu8; 8192];
        Cubin::parse(&blob).unwrap().load_with(&mut out, BASE, |_| None).unwrap();
        // The text sits at 256 after the data, so `k` is BASE + 256.
        assert_eq!(out[..8], (BASE + 256 + 8).to_le_bytes());
        assert_eq!(out[8..16], [0; 8]);
        assert_eq!(out[256..288], [0x11; 32]);
        assert_eq!(out[288], 0);
    }

    #[test]
    fn load_splits_an_external_address_into_low_and_high_halves() {
        let blob = relocated(vec![rela(0, 2, 0x38, 0), rela(8, 2, 0x39, 0)]);
        let mut out = vec![0u8; 8192];
        let mut asked = Vec::new();
        Cubin::parse(&blob)
            .unwrap()
            .load_with(&mut out, BASE, |name| {
                asked.push(std::string::String::from(name));
                Some(0x1_2345_6780)
            })
            .unwrap();
        assert_eq!(asked, ["ext", "ext"]);
        assert_eq!(out[4..8], 0x2345_6780u32.to_le_bytes());
        assert_eq!(out[12..16], 1u32.to_le_bytes());
        assert_eq!(out[..4], [0; 4]);
    }

    #[test]
    fn load_fails_on_unbound_symbols_unknown_kinds_and_out_of_section_places() {
        let mut out = vec![0u8; 8192];
        let load = |entries: Vec<Vec<u8>>, out: &mut [u8], base: u64| {
            let blob = relocated(entries);
            Cubin::parse(&blob).unwrap().load_with(out, base, |_| None)
        };
        assert_eq!(load(vec![rela(0, 2, 2, 0)], &mut out, BASE), Err(Error::Unsupported));
        assert_eq!(load(vec![rela(0, 1, 0x77, 0)], &mut out, BASE), Err(Error::Unsupported));
        assert_eq!(load(vec![rela(12, 1, 2, 0)], &mut out, BASE), Err(Error::Bounds));
        assert_eq!(load(vec![rela(0, 9, 2, 0)], &mut out, BASE), Err(Error::Bounds));
        assert_eq!(load(vec![], &mut out, BASE + 1), Err(Error::Bounds));
        assert_eq!(load(vec![], &mut out[..8191], BASE), Err(Error::Bounds));
        assert_eq!(load(vec![], &mut out, u64::MAX & !4095), Err(Error::Bounds));
    }
}
