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
    use alloc::vec::Vec;
    #[test]
    fn immutable_wire_records_keep_their_source_format() {
        assert_eq!(size_of::<Wire>(), 48);
        assert_eq!(size_of::<Bank>(), 32);
        assert_eq!(size_of::<Span>(), 32);
    }
    fn le(v: &mut Vec<u8>, bytes: &[u8]) {
        v.extend_from_slice(bytes);
    }
    /// One bank of `bank_bytes` holding one span and one alias.
    fn directory(span: (u64, u64, u64, u32), va: u64, bank_bytes: u64, pack: u64) -> Vec<u8> {
        let mut v = Vec::new();
        le(&mut v, &0u64.to_le_bytes());
        le(&mut v, &pack.to_le_bytes());
        le(&mut v, &0u64.to_le_bytes());
        for n in [1u32, 1, 1, 1, 1, 0] {
            le(&mut v, &n.to_le_bytes());
        }
        le(&mut v, &bank_bytes.to_le_bytes());
        for n in [0u32, 1, 0, 1, 0, 0] {
            le(&mut v, &n.to_le_bytes());
        }
        le(&mut v, &span.0.to_le_bytes());
        le(&mut v, &span.1.to_le_bytes());
        le(&mut v, &span.2.to_le_bytes());
        le(&mut v, &span.3.to_le_bytes());
        le(&mut v, &0u32.to_le_bytes());
        le(&mut v, &0u32.to_le_bytes());
        le(&mut v, &0u32.to_le_bytes());
        le(&mut v, &va.to_le_bytes());
        v
    }
    #[test]
    fn parse_reads_zero_payload_and_source_spans() {
        for (kind, want) in [
            (0, Initialization::Zero),
            (1, Initialization::Payload(64)),
            (2, Initialization::Source(64)),
        ] {
            let d = directory((16, 32, 64, kind), 0x1000, 4096, 128);
            let t = Tensors::parse(&d, 0, 1024, 256).unwrap();
            assert_eq!((t.banks(), t.spans(), t.maps()), (1, 1, 1));
            assert_eq!(t.pack_bytes(), 128);
            assert_eq!(t.bank(0).unwrap().bytes, 4096);
            let i = t.initialization(0).unwrap();
            assert_eq!((i.offset, i.bytes), (16, 32));
            let want = if kind == 0 {
                Initialization::Zero
            } else {
                want
            };
            assert_eq!(i.source, want);
            assert!(t.bank(1).is_err() && t.span(1).is_err() && t.alias(1).is_err());
        }
    }
    #[test]
    fn parse_refuses_records_outside_the_file_or_their_bank() {
        let ok = directory((0, 4096, 0, 0), 0x1000, 4096, 128);
        assert!(Tensors::parse(&ok, 0, 1024, 256).is_ok());
        // Truncated file: the alias record falls past the end.
        assert!(Tensors::parse(&ok[..ok.len() - 1], 0, 1024, 256).is_err());
        assert!(Tensors::parse(&ok, ok.len() as u32, 1024, 256).is_err());
        // The payload cannot exceed the raw bytes.
        assert!(Tensors::parse(&ok, 0, 100, 256).is_err());
        // Span past the end of its bank, by offset and by length.
        for span in [(4097, 0, 0, 0), (4000, 97, 0, 0)] {
            let d = directory(span, 0x1000, 4096, 128);
            assert!(Tensors::parse(&d, 0, 1024, 256).is_err());
        }
        // Unknown source kind.
        assert!(Tensors::parse(&directory((0, 8, 0, 3), 0x1000, 4096, 128), 0, 1024, 256).is_err());
    }
    #[test]
    fn parse_keeps_sources_inside_the_payload_or_the_packed_source() {
        // Payload span: the source range must end inside the payload.
        assert!(
            Tensors::parse(&directory((0, 8, 248, 1), 0x1000, 4096, 128), 0, 1024, 256).is_ok()
        );
        assert!(
            Tensors::parse(&directory((0, 8, 249, 1), 0x1000, 4096, 128), 0, 1024, 256).is_err()
        );
        // Source span: bounded by the packed bytes.
        assert!(
            Tensors::parse(&directory((0, 8, 120, 2), 0x1000, 4096, 128), 0, 1024, 256).is_ok()
        );
        assert!(
            Tensors::parse(&directory((0, 8, 121, 2), 0x1000, 4096, 128), 0, 1024, 256).is_err()
        );
        assert!(Tensors::parse(
            &directory((0, 8, u64::MAX, 1), 0x1000, 4096, 128),
            0,
            1024,
            256
        )
        .is_err());
    }
    #[test]
    fn parse_requires_alias_addresses_to_be_canonical_pages_that_fit_the_bank() {
        let top = 1u64 << 47;
        assert!(Tensors::parse(
            &directory((0, 8, 0, 0), top - 4096, 4096, 128),
            0,
            1024,
            256
        )
        .is_ok());
        for va in [0x1001, top, top - 4096] {
            let bytes = if va == top - 4096 { 8192 } else { 4096 };
            let d = directory((0, 8, 0, 0), va, bytes, 128);
            assert!(Tensors::parse(&d, 0, 1024, 256).is_err(), "va {va:#x}");
        }
    }
}
