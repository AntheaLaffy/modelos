// SPDX-License-Identifier: MIT
//! Borrowed MOSCAT02 source catalogue: logical bytes are NOT disk offsets.
//! No filesystem, allocation, Move/queue loop or independent object cache.
use super::record;
use super::{Error, Result};
pub use crate::resources::SourceExtent;
#[derive(Clone, Copy)]
#[repr(C)]
struct Header {
    magic: [u8; 8],
    version: u32,
    header: u32,
    bytes: u64,
    capacity: u64,
    logical: u64,
    extents: u32,
    objects: u32,
    extent_at: u64,
    object_at: u64,
    reserved: [u8; 64],
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct SourceObject {
    pub key: [u8; 16],
    pub logical: u64,
    pub bytes: u64,
    pub shape: [u64; 4],
    pub dtype: u32,
    pub kind: u32,
    pub source: u32,
    reserved: u32,
}
#[derive(Clone, Copy)]
pub struct Sources<'a> {
    data: &'a [u8],
    header: Header,
}
impl<'a> Sources<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        let h: Header = record(data, 0)?;
        let object_at = 128u64
            .checked_add(u64::from(h.extents) * 24)
            .ok_or(Error::Invalid)?;
        let end = object_at
            .checked_add(u64::from(h.objects) * 80)
            .ok_or(Error::Invalid)?;
        if &h.magic != b"MOSCAT02"
            || h.version != 2
            || h.header != 128
            || h.bytes != data.len() as u64
            || end != h.bytes
        {
            return Err(Error::Invalid);
        }
        let view = Self { data, header: h };
        Ok(view)
    }
    pub fn capacity(&self) -> u64 {
        self.header.capacity
    }
    pub fn logical_bytes(&self) -> u64 {
        self.header.logical
    }
    pub fn extent_count(&self) -> u32 {
        self.header.extents
    }
    pub fn object_count(&self) -> u32 {
        self.header.objects
    }
    pub fn extent(&self, index: u32) -> Result<SourceExtent> {
        record(
            self.data,
            usize::try_from(self.header.extent_at + u64::from(index) * 24)
                .map_err(|_| Error::Invalid)?,
        )
    }
    pub fn object(&self, index: u32) -> Result<SourceObject> {
        record(
            self.data,
            usize::try_from(self.header.object_at + u64::from(index) * 80)
                .map_err(|_| Error::Invalid)?,
        )
    }
    pub fn find(&self, key: &[u8; 16]) -> Result<Option<SourceObject>> {
        let (mut lo, mut hi) = (0, self.object_count());
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let o = self.object(mid)?;
            match o.key.cmp(key) {
                core::cmp::Ordering::Less => lo = mid + 1,
                core::cmp::Ordering::Greater => hi = mid,
                core::cmp::Ordering::Equal => return Ok(Some(o)),
            }
        }
        Ok(None)
    }
    /// The owner charges this exact dynamic table in its existing workspace;
    /// Disk::ExtentQueue borrows it through its actual read/Move drainage.
    /// Validation precedes writing, and no transport/polling occurs here.
    pub fn copy_extents(&self, out: &mut [SourceExtent]) -> Result<()> {
        for (i, e) in out.iter_mut().enumerate() {
            *e = self.extent(i as u32)?;
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    const EXTENT: usize = 24;
    const OBJECT: usize = 80;
    fn put(raw: &mut [u8], at: usize, bytes: &[u8]) {
        raw[at..at + bytes.len()].copy_from_slice(bytes);
    }
    /// One extent covering 4096 logical bytes at physical 512, and the given
    /// (key byte, logical, bytes, kind, shape0) objects, in key order.
    fn catalogue(objects: &[(u8, u64, u64, u32, u64)]) -> std::vec::Vec<u8> {
        let object_at = 128 + EXTENT;
        let total = object_at + objects.len() * OBJECT;
        let mut raw = std::vec![0u8; total];
        put(&mut raw, 0, b"MOSCAT02");
        put(&mut raw, 8, &2u32.to_le_bytes());
        put(&mut raw, 12, &128u32.to_le_bytes());
        put(&mut raw, 16, &(total as u64).to_le_bytes());
        put(&mut raw, 24, &8192u64.to_le_bytes());
        put(&mut raw, 32, &4096u64.to_le_bytes());
        put(&mut raw, 40, &1u32.to_le_bytes());
        put(&mut raw, 44, &(objects.len() as u32).to_le_bytes());
        put(&mut raw, 48, &128u64.to_le_bytes());
        put(&mut raw, 56, &(object_at as u64).to_le_bytes());
        put(&mut raw, 128 + 8, &512u64.to_le_bytes());
        put(&mut raw, 128 + 16, &4096u64.to_le_bytes());
        for (i, &(key, logical, bytes, kind, shape0)) in objects.iter().enumerate() {
            let at = object_at + i * OBJECT;
            raw[at] = key;
            put(&mut raw, at + 16, &logical.to_le_bytes());
            put(&mut raw, at + 24, &bytes.to_le_bytes());
            put(&mut raw, at + 32, &shape0.to_le_bytes());
            let dtype = if kind == 2 { u32::MAX } else { 0 };
            put(&mut raw, at + 64, &dtype.to_le_bytes());
            put(&mut raw, at + 68, &kind.to_le_bytes());
            put(&mut raw, at + 72, &1u32.to_le_bytes());
        }
        raw
    }
    fn good() -> std::vec::Vec<u8> {
        catalogue(&[(1, 0, 1024, 1, 256), (2, 1024, 512, 2, 512)])
    }
    #[test]
    fn a_catalogue_is_found_by_key_and_copies_its_extents() {
        let raw = good();
        let sources = Sources::parse(&raw).unwrap();
        assert_eq!(sources.capacity(), 8192);
        assert_eq!(sources.logical_bytes(), 4096);
        assert_eq!((sources.extent_count(), sources.object_count()), (1, 2));
        let mut key = [0u8; 16];
        key[0] = 2;
        let found = sources.find(&key).unwrap().unwrap();
        assert_eq!((found.logical, found.bytes, found.kind), (1024, 512, 2));
        key[0] = 3;
        assert!(sources.find(&key).unwrap().is_none());
        let mut out = [SourceExtent {
            logical: 9,
            physical: 9,
            bytes: 9,
        }];
        sources.copy_extents(&mut out).unwrap();
        assert_eq!(
            (out[0].logical, out[0].physical, out[0].bytes),
            (0, 512, 4096)
        );
    }
    #[test]
    fn a_catalogue_with_a_bad_header_is_rejected() {
        assert!(Sources::parse(&good()[..100]).is_err());
        let mut truncated = good();
        truncated.pop();
        assert!(Sources::parse(&truncated).is_err());
        for (at, value) in [(0usize, b'X'), (8, 3), (12, 64)] {
            let mut raw = good();
            raw[at] = value;
            assert!(Sources::parse(&raw).is_err(), "byte {at}");
        }
    }
    #[test]
    fn a_catalogue_whose_counts_disagree_with_its_size_or_reads_past_it_is_rejected() {
        let mut raw = good();
        put(&mut raw, 44, &3u32.to_le_bytes());
        assert!(Sources::parse(&raw).is_err());
        let mut raw = good();
        put(&mut raw, 40, &u32::MAX.to_le_bytes());
        assert!(Sources::parse(&raw).is_err());
        let raw = good();
        let sources = Sources::parse(&raw).unwrap();
        assert!(sources.object(2).is_err());
        assert!(sources.extent(100).is_err());
        let mut out = [SourceExtent {
            logical: 0,
            physical: 0,
            bytes: 0,
        }; 40];
        assert!(sources.copy_extents(&mut out).is_err());
    }
}
