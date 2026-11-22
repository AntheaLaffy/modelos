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
impl SourceObject {
    /// The selected model supplies its Image's format block, not a compiled
    /// model type table. Raw objects have no tensor interpretation here.
    pub fn validate_tensor(&self, elements: u32, bytes: u32) -> Result<()> {
        if self.kind != 1 || elements == 0 || bytes == 0 || self.shape[0] % u64::from(elements) != 0
        {
            return Err(Error::Invalid);
        }
        let mut count = 1u64;
        let mut padding = false;
        for n in self.shape {
            if n == 0 {
                padding = true;
            } else {
                if padding {
                    return Err(Error::Invalid);
                }
                count = count.checked_mul(n).ok_or(Error::Invalid)?;
            }
        }
        if (count / u64::from(elements)).checked_mul(u64::from(bytes)) != Some(self.bytes) {
            return Err(Error::Invalid);
        }
        Ok(())
    }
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
            || h.capacity == 0
            || h.logical == 0
            || h.extents == 0
            || h.objects == 0
            || h.extent_at != 128
            || h.object_at != object_at
            || end != h.bytes
            || h.reserved != [0; 64]
        {
            return Err(Error::Invalid);
        }
        let view = Self { data, header: h };
        let mut end = 0u64;
        for i in 0..h.extents {
            let e = view.extent(i)?;
            if e.logical != end
                || e.bytes == 0
                || end > h.logical
                || e.bytes > h.logical - end
                || e.physical > h.capacity
                || e.bytes > h.capacity - e.physical
            {
                return Err(Error::Invalid);
            }
            end += e.bytes;
        }
        if end != h.logical {
            return Err(Error::Invalid);
        }
        let mut previous = [0u8; 16];
        for i in 0..h.objects {
            let o = view.object(i)?;
            if o.key == [0; 16]
                || o.key <= previous
                || o.source == 0
                || o.reserved != 0
                || o.bytes == 0
                || o.logical > h.logical
                || o.bytes > h.logical - o.logical
            {
                return Err(Error::Invalid);
            }
            match o.kind {
                1 => {
                    let mut count = 1u64;
                    let mut padding = false;
                    for n in o.shape {
                        if n == 0 {
                            padding = true;
                        } else {
                            if padding {
                                return Err(Error::Invalid);
                            }
                            count = count.checked_mul(n).ok_or(Error::Invalid)?;
                        }
                    }
                    if o.shape[0] == 0 {
                        return Err(Error::Invalid);
                    }
                }
                2 => {
                    if o.dtype != u32::MAX || o.shape != [o.bytes, 0, 0, 0] {
                        return Err(Error::Invalid);
                    }
                }
                _ => return Err(Error::Invalid),
            }
            previous = o.key;
        }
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
        if index >= self.header.extents {
            return Err(Error::Invalid);
        }
        record(
            self.data,
            usize::try_from(self.header.extent_at + u64::from(index) * 24)
                .map_err(|_| Error::Invalid)?,
        )
    }
    pub fn object(&self, index: u32) -> Result<SourceObject> {
        if index >= self.header.objects {
            return Err(Error::Invalid);
        }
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
        if out.len() != self.extent_count() as usize {
            return Err(Error::Invalid);
        }
        for (i, e) in out.iter_mut().enumerate() {
            *e = self.extent(i as u32)?;
        }
        Ok(())
    }
}
