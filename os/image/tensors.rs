// SPDX-License-Identifier: MIT
//! Immutable Tensor/control initialization sources in a model directory.
//! These are exact extents and original aliases, not captured live contents.
use super::directory::Alias;
use super::record;
use super::{Error, Result};
use core::mem::size_of;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Bank {
    pub bytes: u64,
    pub first: u32,
    pub count: u32,
    pub alias: u32,
    pub aliases: u32,
    pub tier: u32,
    reserved: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Span {
    pub offset: u64,
    pub bytes: u64,
    pub source: u64,
    pub kind: u32,
    reserved: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Wire {
    raw_bytes: u64,
    pack_bytes: u64,
    initialized_bytes: u64,
    count: u32,
    parts: u32,
    maps: u32,
    banks: u32,
    spans: u32,
    aliases: u32,
}
/// Initialization reads a selected immutable Image payload or its source
/// disk; zero fill is an Op, never borrowed captured live memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Initialization {
    Zero,
    Payload(u64),
    Source(u64),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InitSpan {
    pub offset: u64,
    pub bytes: u64,
    pub source: Initialization,
}
#[derive(Clone, Copy)]
pub struct Tensors<'a> {
    wire: Wire,
    data: &'a [u8],
    end: u64,
}
impl<'a> Tensors<'a> {
    pub fn parse(data: &'a [u8], at: u32, raw_bytes: u64, payload_bytes: u64) -> Result<Self> {
        let w: Wire = record(data, at as usize)?;
        let banks = u64::from(at) + size_of::<Wire>() as u64;
        let spans = banks + u64::from(w.count) * size_of::<Bank>() as u64;
        let aliases = spans + u64::from(w.parts) * size_of::<Span>() as u64;
        let end = aliases + u64::from(w.maps) * size_of::<Alias>() as u64;
        if at & 7 != 0
            || w.raw_bytes != raw_bytes
            || payload_bytes > raw_bytes
            || (w.count == 0) != (w.parts == 0)
            || (w.count == 0) != (w.maps == 0)
            || u64::from(w.banks) != banks
            || u64::from(w.spans) != spans
            || u64::from(w.aliases) != aliases
            || end > data.len() as u64
        {
            return Err(Error::Invalid);
        }
        let t = Self { wire: w, data, end };
        let mut part = 0u32;
        let mut map = 0u32;
        let mut initialized = 0u64;
        for n in 0..w.count {
            let b = t.bank(n)?;
            let mut position = 0u64;
            if b.bytes == 0
                || b.bytes & 4095 != 0
                || b.first != part
                || b.count == 0
                || b.count > w.parts - part
                || b.alias != map
                || b.aliases == 0
                || b.aliases > w.maps - map
                || b.tier > 1
                || b.reserved != 0
            {
                return Err(Error::Invalid);
            }
            for j in part..part + b.count {
                let s = t.span(j)?;
                if s.reserved != 0
                    || s.bytes == 0
                    || s.offset < position
                    || s.offset > b.bytes
                    || s.bytes > b.bytes - s.offset
                    || s.kind > 2
                {
                    return Err(Error::Invalid);
                }
                match s.kind {
                    0 => {
                        if s.source != 0 {
                            return Err(Error::Invalid);
                        }
                    }
                    _ => {
                        let limit = if s.kind == 1 {
                            payload_bytes
                        } else {
                            w.pack_bytes
                        };
                        if s.source > limit || s.bytes > limit - s.source {
                            return Err(Error::Invalid);
                        }
                    }
                }
                initialized = initialized.checked_add(s.bytes).ok_or(Error::Invalid)?;
                position = s.offset + s.bytes;
            }
            for j in map..map + b.aliases {
                let a = t.alias(j)?;
                if a.bank != n
                    || a.reserved != 0
                    || a.va & 4095 != 0
                    || a.va >= (1u64 << 47)
                    || b.bytes > (1u64 << 47) - a.va
                {
                    return Err(Error::Invalid);
                }
                for k in 0..j {
                    let other = t.alias(k)?;
                    let other_bank = t.bank(other.bank)?;
                    if a.va != 0
                        && other.va != 0
                        && a.va < other.va + other_bank.bytes
                        && other.va < a.va + b.bytes
                    {
                        return Err(Error::Invalid);
                    }
                }
            }
            part += b.count;
            map += b.aliases;
        }
        if part != w.parts || map != w.maps || initialized != w.initialized_bytes {
            return Err(Error::Invalid);
        }
        Ok(t)
    }
    pub fn end(&self) -> u64 {
        self.end
    }
    pub fn maps(&self) -> u32 {
        self.wire.maps
    }
    pub fn pack_bytes(&self) -> u64 {
        self.wire.pack_bytes
    }
    pub fn bank(&self, index: u32) -> Result<Bank> {
        if index >= self.wire.count {
            return Err(Error::Invalid);
        }
        record(
            self.data,
            self.wire.banks as usize + index as usize * size_of::<Bank>(),
        )
    }
    pub fn span(&self, index: u32) -> Result<Span> {
        if index >= self.wire.parts {
            return Err(Error::Invalid);
        }
        record(
            self.data,
            self.wire.spans as usize + index as usize * size_of::<Span>(),
        )
    }
    pub fn alias(&self, index: u32) -> Result<Alias> {
        if index >= self.wire.maps {
            return Err(Error::Invalid);
        }
        record(
            self.data,
            self.wire.aliases as usize + index as usize * size_of::<Alias>(),
        )
    }
    pub fn disjoint(&self, other: &Self) -> Result<()> {
        for i in 0..self.maps() {
            let a = self.alias(i)?;
            let b = self.bank(a.bank)?;
            for j in 0..other.maps() {
                let x = other.alias(j)?;
                let y = other.bank(x.bank)?;
                if a.va != 0 && x.va != 0 && a.va < x.va + y.bytes && x.va < a.va + b.bytes {
                    return Err(Error::Invalid);
                }
            }
        }
        Ok(())
    }
    /// An unplaced alias names a view; its address comes from the MMU owner.
    pub fn unplaced(&self) -> bool {
        (0..self.maps()).any(|i| self.alias(i).is_ok_and(|a| a.va == 0))
    }
    pub fn banks(&self) -> u32 {
        self.wire.count
    }
    pub fn spans(&self) -> u32 {
        self.wire.parts
    }
    pub fn initialized_bytes(&self) -> u64 {
        self.wire.initialized_bytes
    }
    pub fn initialization(&self, index: u32) -> Result<InitSpan> {
        let s = self.span(index)?;
        let source = match s.kind {
            0 => Initialization::Zero,
            1 => Initialization::Payload(s.source),
            2 => Initialization::Source(s.source),
            _ => return Err(Error::Invalid),
        };
        Ok(InitSpan {
            offset: s.offset,
            bytes: s.bytes,
            source,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn immutable_wire_records_keep_their_source_format() {
        assert_eq!(size_of::<Wire>(), 48);
        assert_eq!(size_of::<Bank>(), 32);
        assert_eq!(size_of::<Span>(), 32);
    }
}
