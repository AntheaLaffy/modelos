// SPDX-License-Identifier: MIT
//! Immutable Tensor/control initialization sources in a model directory.
//! These are exact extents and original aliases, not captured live contents.
use super::directory::Alias;
use super::record;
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
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Source {
    pub banks: *const Bank,
    pub spans: *const Span,
    pub aliases: *const Alias,
    pub raw_bytes: u64,
    pub pack_bytes: u64,
    pub initialized_bytes: u64,
    pub count: u32,
    pub parts: u32,
    pub maps: u32,
}
pub struct Tensors<'a> {
    wire: Wire,
    data: &'a [u8],
    end: u64,
}
impl<'a> Tensors<'a> {
    pub fn parse(data: &'a [u8], at: u32, raw_bytes: u64, payload_bytes: u64) -> Result<Self, i32> {
        let w: Wire = record(data, at as usize)?;
        let banks = u64::from(at) + size_of::<Wire>() as u64;
        let spans = banks + u64::from(w.count) * size_of::<Bank>() as u64;
        let aliases = spans + u64::from(w.parts) * size_of::<Span>() as u64;
        let end = aliases + u64::from(w.maps) * size_of::<Alias>() as u64;
        if at & 7 != 0
            || w.raw_bytes != raw_bytes
            || payload_bytes > raw_bytes
            || w.count == 0
            || w.parts == 0
            || w.maps == 0
            || u64::from(w.banks) != banks
            || u64::from(w.spans) != spans
            || u64::from(w.aliases) != aliases
            || end > data.len() as u64
        {
            return Err(-22);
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
                return Err(-22);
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
                    return Err(-22);
                }
                match s.kind {
                    0 => {
                        if s.source != 0 {
                            return Err(-22);
                        }
                    }
                    _ => {
                        let limit = if s.kind == 1 {
                            payload_bytes
                        } else {
                            w.pack_bytes
                        };
                        if s.source > limit || s.bytes > limit - s.source {
                            return Err(-22);
                        }
                    }
                }
                initialized = initialized.checked_add(s.bytes).ok_or(-22)?;
                position = s.offset + s.bytes;
            }
            for j in map..map + b.aliases {
                let a = t.alias(j)?;
                if a.bank != n
                    || a.reserved != 0
                    || a.va == 0
                    || a.va & 4095 != 0
                    || a.va >= (1u64 << 47)
                    || b.bytes > (1u64 << 47) - a.va
                {
                    return Err(-22);
                }
                for k in 0..j {
                    let other = t.alias(k)?;
                    let other_bank = t.bank(other.bank)?;
                    if a.va < other.va + other_bank.bytes && other.va < a.va + b.bytes {
                        return Err(-22);
                    }
                }
            }
            part += b.count;
            map += b.aliases;
        }
        if part != w.parts || map != w.maps || initialized != w.initialized_bytes {
            return Err(-22);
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
    pub fn bank(&self, index: u32) -> Result<Bank, i32> {
        if index >= self.wire.count {
            return Err(-22);
        }
        record(
            self.data,
            self.wire.banks as usize + index as usize * size_of::<Bank>(),
        )
    }
    fn span(&self, index: u32) -> Result<Span, i32> {
        if index >= self.wire.parts {
            return Err(-22);
        }
        record(
            self.data,
            self.wire.spans as usize + index as usize * size_of::<Span>(),
        )
    }
    pub fn alias(&self, index: u32) -> Result<Alias, i32> {
        if index >= self.wire.maps {
            return Err(-22);
        }
        record(
            self.data,
            self.wire.aliases as usize + index as usize * size_of::<Alias>(),
        )
    }
    pub fn disjoint(&self, other: &Self) -> Result<(), i32> {
        for i in 0..self.maps() {
            let a = self.alias(i)?;
            let b = self.bank(a.bank)?;
            for j in 0..other.maps() {
                let x = other.alias(j)?;
                let y = other.bank(x.bank)?;
                if a.va < x.va + y.bytes && x.va < a.va + b.bytes {
                    return Err(-22);
                }
            }
        }
        Ok(())
    }
    pub fn source(&self) -> Result<Source, i32> {
        if self.data.as_ptr() as usize & 7 != 0 {
            return Err(-22);
        }
        Ok(Source {
            banks: self.data[self.wire.banks as usize..].as_ptr().cast(),
            spans: self.data[self.wire.spans as usize..].as_ptr().cast(),
            aliases: self.data[self.wire.aliases as usize..].as_ptr().cast(),
            raw_bytes: self.wire.raw_bytes,
            pack_bytes: self.wire.pack_bytes,
            initialized_bytes: self.wire.initialized_bytes,
            count: self.wire.count,
            parts: self.wire.parts,
            maps: self.wire.maps,
        })
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Binding {
    pub source: Source,
    pub bytes: u64,
    pub banks_offset: u64,
    pub maps_offset: u64,
}
pub fn workspace(
    source: Source,
    prefix: u64,
    bank_stride: u32,
    map_stride: u32,
) -> Result<Binding, i32> {
    if bank_stride == 0 || bank_stride & 7 != 0 || map_stride == 0 || map_stride & 7 != 0 {
        return Err(-22);
    }
    let banks_offset = prefix.checked_add(7).ok_or(-22)? & !7;
    let bank_bytes = u64::from(source.count)
        .checked_mul(u64::from(bank_stride))
        .ok_or(-22)?;
    let maps_offset = banks_offset.checked_add(bank_bytes).ok_or(-22)?;
    let map_bytes = u64::from(source.maps)
        .checked_mul(u64::from(map_stride))
        .ok_or(-22)?;
    let bytes = maps_offset
        .checked_add(map_bytes)
        .and_then(|n| n.checked_add(4095))
        .ok_or(-22)?
        & !4095;
    if bytes > isize::MAX as u64 {
        return Err(-22);
    }
    Ok(Binding {
        source,
        bytes,
        banks_offset,
        maps_offset,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    use core::ptr;
    #[test]
    fn source_and_wire_abi_sizes_are_explicit() {
        assert_eq!(size_of::<Wire>(), 48);
        assert_eq!(size_of::<Bank>(), 32);
        assert_eq!(size_of::<Span>(), 32);
        assert_eq!(size_of::<Source>(), 64);
        assert_eq!(size_of::<Binding>(), 88);
        let source = Source {
            banks: ptr::null(),
            spans: ptr::null(),
            aliases: ptr::null(),
            raw_bytes: 0,
            pack_bytes: 0,
            initialized_bytes: 0,
            count: 1,
            parts: 1,
            maps: 1,
        };
        assert!(workspace(source, u64::MAX, 24, 16).is_err());
    }
}
