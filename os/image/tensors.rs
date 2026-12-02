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
    /// The publisher retains RAM for tables and Request state restoration.
    pub keep_staging: u32,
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
    pub fn parse(data: &'a [u8], at: u32) -> Result<Self> {
        let w: Wire = record(data, at as usize)?;
        let banks = u64::from(at) + size_of::<Wire>() as u64;
        let spans = banks + u64::from(w.count) * size_of::<Bank>() as u64;
        let aliases = spans + u64::from(w.parts) * size_of::<Span>() as u64;
        let end = aliases + u64::from(w.maps) * size_of::<Alias>() as u64;
        if end > data.len() as u64 {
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
        Ok(t)
    }
    pub fn maps(&self) -> u32 {
        self.wire.maps
    }
    pub fn pack_bytes(&self) -> u64 {
        self.wire.pack_bytes
    }
    pub fn bank(&self, index: u32) -> Result<Bank> {
        record(
            self.data,
            self.wire.banks as usize + index as usize * size_of::<Bank>(),
        )
    }
    pub fn span(&self, index: u32) -> Result<Span> {
        record(
            self.data,
            self.wire.spans as usize + index as usize * size_of::<Span>(),
        )
    }
    pub fn alias(&self, index: u32) -> Result<Alias> {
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
    /// The Image file range of a bank the generator wrote as one Payload
    /// span covering the whole bank, which is how a native model's weights
    /// and rotary tables travel in a graph Image.
    pub fn extent(&self, bank: u32) -> Result<super::FileRange> {
        let b = self.bank(bank)?;
        let s = self.span(b.first)?;
        if b.count != 1 || s.kind != 1 || s.offset != 0 || s.bytes != b.bytes {
            return Err(Error::Invalid);
        }
        Ok(super::FileRange { offset: s.source, bytes: s.bytes })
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
            let t = Tensors::parse(&d, 0).unwrap();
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
        }
    }
    #[test]
    fn parse_refuses_records_outside_the_file() {
        let ok = directory((0, 4096, 0, 0), 0x1000, 4096, 128);
        assert!(Tensors::parse(&ok, 0).is_ok());
        // Truncated file: the alias record falls past the end.
        assert!(Tensors::parse(&ok[..ok.len() - 1], 0).is_err());
        assert!(Tensors::parse(&ok, ok.len() as u32).is_err());
    }
    #[test]
    fn an_unknown_span_kind_and_out_of_range_records_are_refused() {
        let d = directory((0, 4096, 0, 3), 0x1000, 4096, 128);
        let t = Tensors::parse(&d, 0).unwrap();
        assert!(t.initialization(0).is_err());
        assert!(t.span(0).is_ok());
        assert!(t.bank(100).is_err());
        assert!(t.span(100).is_err());
        assert!(t.alias(100).is_err());
    }
}
