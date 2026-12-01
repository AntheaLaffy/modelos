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
}
impl<'a> Tensors<'a> {
    pub fn parse(data: &'a [u8], at: u32, raw_bytes: u64, payload_bytes: u64) -> Result<Self> {
        let w: Wire = record(data, at as usize)?;
        let banks = u64::from(at) + size_of::<Wire>() as u64;
        let spans = banks + u64::from(w.count) * size_of::<Bank>() as u64;
        let aliases = spans + u64::from(w.parts) * size_of::<Span>() as u64;
        let end = aliases + u64::from(w.maps) * size_of::<Alias>() as u64;
        if end > data.len() as u64 || payload_bytes > raw_bytes {
            return Err(Error::Invalid);
        }
        let t = Self {
            wire: Wire {
                banks: banks as u32,
                spans: spans as u32,
                aliases: aliases as u32,
                ..w
            },
            data,
        };
        // Per record: a span lies inside its bank and its source inside the
        // payload or the packed source; an alias VA is a canonical page.
        for n in 0..w.count {
            let b = t.bank(n)?;
            for j in b.first..b.first.saturating_add(b.count) {
                let s = t.span(j)?;
                let limit = match s.kind {
                    0 => u64::MAX,
                    1 => payload_bytes,
                    2 => w.pack_bytes,
                    _ => return Err(Error::Invalid),
                };
                if s.offset > b.bytes
                    || s.bytes > b.bytes - s.offset
                    || s.kind != 0 && (s.source > limit || s.bytes > limit - s.source)
                {
                    return Err(Error::Invalid);
                }
            }
            for j in b.alias..b.alias.saturating_add(b.aliases) {
                let a = t.alias(j)?;
                if a.va & 4095 != 0 || a.va >= (1u64 << 47) || b.bytes > (1u64 << 47) - a.va {
                    return Err(Error::Invalid);
                }
            }
        }
        Ok(t)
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
    /// An unplaced alias names a view; its address comes from the MMU owner.
    pub fn banks(&self) -> u32 {
        self.wire.count
    }
    pub fn spans(&self) -> u32 {
        self.wire.parts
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
