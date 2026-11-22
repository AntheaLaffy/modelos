// SPDX-License-Identifier: MIT
//! Allocation-free SM120 cubin loading. The owner supplies mapped Program storage.
//! `shared_section_bytes` preserves the ELF size; CUDA 13 SM120 includes a
//! 1024-byte reserved prefix, excluded from `static_shared` and CUDA attributes.

use super::{Error, Result};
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
fn usizeat(b: &[u8], o: usize) -> Result<usize> {
    usize::try_from(u64at(b, o)?).map_err(|_| Error::Bounds)
}
/// Checked power-of-two alignment for Program image and parameter layouts.
pub fn align(n: usize, a: usize) -> Result<usize> {
    if !a.is_power_of_two() {
        return Err(Error::Invalid);
    }
    Ok(n.checked_add(a - 1).ok_or(Error::Bounds)? & !(a - 1))
}
fn string(b: &[u8], at: usize) -> Result<&str> {
    let tail = b.get(at..).ok_or(Error::Bounds)?;
    let end = tail.iter().position(|&c| c == 0).ok_or(Error::Invalid)?;
    core::str::from_utf8(&tail[..end]).map_err(|_| Error::Invalid)
}
#[derive(Clone, Copy)]
pub struct Cubin<'a> {
    blob: &'a [u8],
    headers: usize,
    count: usize,
    names: usize,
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
        for i in start..cubin.count {
            let section = cubin.section(i)?;
            if !section.loaded() {
                continue;
            }
            let at = align(
                end,
                section
                    .alignment
                    .max(if section.flags & 4 != 0 { 256 } else { 128 }),
            )?;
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
    entry_size: usize,
    blob: &'a [u8],
}
impl<'a> Section<'a> {
    pub fn data(self) -> Result<&'a [u8]> {
        if self.kind == 8 {
            Ok(&[])
        } else {
            bytes(self.blob, self.offset, self.size)
        }
    }
    fn loaded(self) -> bool {
        self.flags & 2 != 0 && !self.name.starts_with(".nv.shared")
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
        if bytes(blob, 0, 7)? != b"\x7fELF\x02\x01\x01"
            || u16at(blob, 18)? != 190
            || u32at(blob, 20)? != 1
        {
            return Err(Error::Unsupported);
        }
        if ![1, 2].contains(&u16at(blob, 16)?)
            || (u32at(blob, 48)? >> 8) & 255 != 120
            || u16at(blob, 58)? != 64
        {
            return Err(Error::Unsupported);
        }
        let s = Self {
            blob,
            headers: usizeat(blob, 40)?,
            count: u16at(blob, 60)? as usize,
            names: u16at(blob, 62)? as usize,
        };
        if s.count == 0 || s.names >= s.count {
            return Err(Error::Unsupported);
        }
        bytes(
            blob,
            s.headers,
            s.count.checked_mul(64).ok_or(Error::Bounds)?,
        )?;
        for i in 0..s.count {
            let sec = s.section(i)?;
            sec.data()?;
        }
        Ok(s)
    }
    pub fn section(self, index: usize) -> Result<Section<'a>> {
        if index >= self.count {
            return Err(Error::Bounds);
        }
        let h = bytes(self.blob, self.headers + index * 64, 64)?;
        let nh = bytes(self.blob, self.headers + self.names * 64, 64)?;
        let names = bytes(self.blob, usizeat(nh, 24)?, usizeat(nh, 32)?)?;
        let alignment = usizeat(h, 48)?.max(1);
        if !alignment.is_power_of_two() {
            return Err(Error::Invalid);
        }
        Ok(Section {
            index,
            name: string(names, u32at(h, 0)? as usize)?,
            kind: u32at(h, 4)?,
            flags: u64at(h, 8)?,
            offset: usizeat(h, 24)?,
            size: usizeat(h, 32)?,
            link: u32at(h, 40)? as usize,
            info: u32at(h, 44)?,
            alignment,
            entry_size: usizeat(h, 56)?,
            blob: self.blob,
        })
    }
    pub fn find(self, name: &str) -> Result<Section<'a>> {
        for i in 0..self.count {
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
        for i in 0..self.count {
            let s = self.section(i)?;
            if s.loaded() {
                end = align(
                    end,
                    s.alignment.max(if s.flags & 4 != 0 { 256 } else { 128 }),
                )?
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
        (section.data()?.as_ptr() as usize)
            .checked_sub(self.blob.as_ptr() as usize)
            .ok_or(Error::Invalid)
    }
    fn symbol(self, table: Section<'a>, index: usize) -> Result<(&'a str, usize, u64)> {
        if table.kind != 2 || table.entry_size != 24 {
            return Err(Error::Invalid);
        }
        let s = bytes(
            table.data()?,
            index.checked_mul(24).ok_or(Error::Bounds)?,
            24,
        )?;
        Ok((
            string(self.section(table.link)?.data()?, u32at(s, 0)? as usize)?,
            u16at(s, 6)? as usize,
            u64at(s, 8)?,
        ))
    }
    /// Resolve a defined function within this module's loaded image. This is
    /// an offset, not a GPU mapping or a claim that a caller owns that VA.
    /// Undefined, data, absolute and ambiguous symbols are not call targets.
    pub fn function_offset(self, name: &str) -> Result<usize> {
        let mut found = None;
        for i in 0..self.count {
            let table = self.section(i)?;
            if table.kind != 2 {
                continue;
            }
            if table.entry_size != 24 || table.size % 24 != 0 {
                return Err(Error::Invalid);
            }
            for j in 0..table.size / 24 {
                let (symbol, section, value) = self.symbol(table, j)?;
                if symbol != name || section == 0 {
                    continue;
                }
                let info = bytes(table.data()?, j * 24, 24)?[4];
                if info & 15 != 2 || section >= self.count {
                    return Err(Error::Unsupported);
                }
                let text = self.section(section)?;
                if !text.loaded()
                    || text.flags & 4 == 0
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
        for i in 0..self.count {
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
        for i in 0..self.count {
            let t = self.section(i)?;
            if t.kind != 2 {
                continue;
            }
            if t.entry_size != 24 || t.size % 24 != 0 {
                return Err(Error::Invalid);
            }
            for j in 0..t.size / 24 {
                let (n, section, value) = self.symbol(t, j)?;
                if n == name && section == text.index {
                    entry = Some((t.index, j, value));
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
                let mut tables = 0;
                for i in 0..self.count {
                    if self.section(i)?.kind == 2 {
                        tables += 1;
                    }
                }
                if tables != 1 {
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
        let (_, bank_section, _) =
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
        for i in 0..self.count {
            let s = self.section(i)?;
            if !s.loaded() || s.kind == 8 {
                continue;
            }
            let at = layout.offset(self, i)?;
            out[at..at + s.size].copy_from_slice(s.data()?);
        }
        let mut targets = SectionLayout::default();
        let mut symbols = SectionLayout::default();
        for i in 0..self.count {
            let r = self.section(i)?;
            if ![4, 9].contains(&r.kind) || r.size == 0 {
                continue;
            }
            let target = self.section(r.info as usize)?;
            if !target.loaded() {
                continue;
            }
            let width = if r.kind == 4 { 24 } else { 16 };
            if r.entry_size != width || r.size % width != 0 {
                return Err(Error::Invalid);
            }
            let table = self.section(r.link)?;
            let target_at = targets.offset(self, target.index)?;
            for rel in r.data()?.chunks_exact(width) {
                let offset = usizeat(rel, 0)?;
                let info = u64at(rel, 8)?;
                let kind = info as u32;
                let (name, section, value) = self.symbol(table, (info >> 32) as usize)?;
                let symbol = if section == 0 {
                    resolve(name).ok_or(Error::Unsupported)?
                } else if section == 0xfff1 {
                    value
                } else {
                    let s = self.section(section)?;
                    if section == 0 || value > s.size as u64 {
                        return Err(Error::Unsupported);
                    }
                    gpu_base
                        .checked_add(symbols.offset(self, section)? as u64)
                        .and_then(|a| a.checked_add(value))
                        .ok_or(Error::Bounds)?
                };
                if kind == 0x4b {
                    // A call to a function: its absolute address in the 128-bit
                    // instruction at bits 24.., with bits 22 and 23 set, as the
                    // driver's own loaded copy shows (functions are 256-aligned,
                    // so the address's low byte is zero).
                    let addend = if r.kind == 4 { u64at(rel, 16)? } else { 0 };
                    let a = symbol.wrapping_add(addend);
                    if a & 0xff != 0 || a >= 1 << 48 || offset + 16 > target.size {
                        return Err(Error::Unsupported);
                    }
                    let at = target_at + offset;
                    let mut w = u128::from_le_bytes(
                        out[at..at + 16].try_into().map_err(|_| Error::Bounds)?,
                    );
                    w |= (a as u128) << 24 | 0xc0u128 << 16;
                    out[at..at + 16].copy_from_slice(&w.to_le_bytes());
                    continue;
                }
                let (delta, size) = match kind {
                    2 => (0, 8),
                    0x38 | 0x39 => (4, 4),
                    _ => {
                        return Err(Error::Unsupported);
                    }
                };
                if offset.checked_add(delta + size).ok_or(Error::Bounds)? > target.size {
                    return Err(Error::Bounds);
                }
                let at = target_at + offset + delta;
                let addend = if r.kind == 4 {
                    u64at(rel, 16)?
                } else if size == 8 {
                    u64at(out, at)?
                } else {
                    return Err(Error::Unsupported);
                };
                let result = symbol.wrapping_add(addend);
                if size == 8 {
                    out[at..at + 8].copy_from_slice(&result.to_le_bytes());
                } else {
                    let v = if kind == 0x39 {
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
        for i in 0..self.cubin.count {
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
