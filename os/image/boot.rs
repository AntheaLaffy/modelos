// SPDX-License-Identifier: MIT
//! Borrowed dynamic system-disk descriptors. Model metadata is read from each
//! selected Image at activation; this catalogue contains no model geometry.
use super::{Error, Result};
use crate::resources::Range;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segment {
    pub kind: u32,
    pub device: u32,
    pub physical: u64,
    pub bytes: u64,
    pub sector: u64,
    pub crc: u32,
    pub source_device: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Arena {
    pub range: Range,
    pub kind: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelSource {
    Native {
        image: Segment,
    },
    Graph {
        programs: Segment,
        initializer: Segment,
        source_device: u32,
    },
}
pub struct BootCatalogue<'a> {
    bytes: &'a [u8],
    segments: u32,
    arenas: u32,
    arena_start: usize,
    disk_bytes: u64,
}
fn u32at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
fn u64at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}
fn crc(bytes: &[u8]) -> u32 {
    let mut c = super::checksum::Crc32::new();
    c.update(&bytes[..12]);
    c.update(&[0; 4]);
    c.update(&bytes[16..]);
    c.value()
}

impl<'a> BootCatalogue<'a> {
    /// The platform first reads the32-byte prefix, then the exact declared
    /// header bytes under one retained disk/read lease. Payload CRC and actual
    /// external-device capacities are checked by the activation Step later.
    pub fn parse(bytes: &'a [u8], disk_bytes: u64) -> Result<Self> {
        if Self::header_bytes(bytes, disk_bytes)? != bytes.len() {
            return Err(Error::Invalid);
        }
        let segments = u32at(bytes, 16);
        let arenas = u32at(bytes, 20);
        let extent = u32at(bytes, 24) as usize;
        let arena_start = 32u64 + segments as u64 * 40;
        let end = arena_start
            .checked_add(arenas as u64 * 24)
            .ok_or(Error::Invalid)?;
        if extent != bytes.len()
            || extent & 511 != 0
            || extent as u64 > disk_bytes
            || end > extent as u64
            || bytes[end as usize..].iter().any(|&b| b != 0)
            || crc(bytes) != u32at(bytes, 12)
        {
            return Err(Error::Invalid);
        }
        let view = Self {
            bytes,
            segments,
            arenas,
            arena_start: arena_start as usize,
            disk_bytes,
        };
        for i in 0..segments {
            let s = view.segment(i)?;
            if s.bytes == 0 && s.kind != 7
                || s.sector
                    .checked_mul(512)
                    .and_then(|v| v.checked_add(s.bytes))
                    .is_none()
            {
                return Err(Error::Invalid);
            }
            if s.device == 0 {
                if s.source_device != 0
                    || s.sector < extent as u64 / 512
                    || s.sector * 512 + s.bytes > disk_bytes
                    || s.physical.checked_add(s.bytes).is_none()
                {
                    return Err(Error::Invalid);
                }
            } else if s.physical != 0 {
                return Err(Error::Invalid);
            }
            match s.kind {
                6 => {
                    if s.device == 0 || s.sector != 0 || s.bytes & 511 != 0 || s.source_device != 0
                    {
                        return Err(Error::Invalid);
                    }
                }
                7 => {
                    if s.device == 0 || s.sector == 0 || s.source_device != 0 {
                        return Err(Error::Invalid);
                    }
                }
                8 => {
                    if s.device == 0
                        || s.sector == 0
                        || s.source_device == 0
                        || s.source_device == s.device
                    {
                        return Err(Error::Invalid);
                    }
                }
                _ => {
                    if s.source_device != 0 {
                        return Err(Error::Invalid);
                    }
                }
            }
            if matches!(s.kind, 6 | 8) {
                for j in 0..i {
                    let old = view.segment(j)?;
                    if matches!(old.kind, 6 | 8) && old.device == s.device {
                        return Err(Error::Invalid);
                    }
                }
            }
        }
        // Each Graph has one Program-part descriptor on its same metadata
        // disk; a registered-only Image's part has zero bytes. Several models
        // may share a separately retained source.
        for i in 0..segments {
            let s = view.segment(i)?;
            if matches!(s.kind, 7 | 8) {
                let other = if s.kind == 7 { 8 } else { 7 };
                let mut matches = 0;
                for j in 0..segments {
                    let p = view.segment(j)?;
                    if p.kind == other && p.device == s.device {
                        if s.bytes != 0
                            && p.bytes != 0
                            && s.sector * 512 < p.sector * 512 + p.bytes
                            && p.sector * 512 < s.sector * 512 + s.bytes
                        {
                            return Err(Error::Invalid);
                        }
                        matches += 1;
                    }
                }
                if matches != 1 {
                    return Err(Error::Invalid);
                }
            }
        }
        for i in 0..arenas {
            let a = view.arena(i)?;
            if a.range.bytes == 0 || a.range.address.checked_add(a.range.bytes).is_none() {
                return Err(Error::Invalid);
            }
            for j in 0..i {
                if a.range.overlaps(view.arena(j)?.range) {
                    return Err(Error::Invalid);
                }
            }
        }
        Ok(view)
    }
    /// Actual selected system namespace capacity used during full admission.
    pub fn capacity(&self) -> u64 {
        self.disk_bytes
    }
    pub fn segment_count(&self) -> u32 {
        self.segments
    }
    pub fn arena_count(&self) -> u32 {
        self.arenas
    }
    pub fn segment(&self, index: u32) -> Result<Segment> {
        if index >= self.segments {
            return Err(Error::Invalid);
        }
        let at = 32 + index as usize * 40;
        let b = self.bytes;
        Ok(Segment {
            kind: u32at(b, at),
            device: u32at(b, at + 4),
            physical: u64at(b, at + 8),
            bytes: u64at(b, at + 16),
            sector: u64at(b, at + 24),
            crc: u32at(b, at + 32),
            source_device: u32at(b, at + 36),
        })
    }
    pub fn arena(&self, index: u32) -> Result<Arena> {
        if index >= self.arenas {
            return Err(Error::Invalid);
        }
        let at = self.arena_start + index as usize * 24;
        if u32at(self.bytes, at + 20) != 0 {
            return Err(Error::Invalid);
        }
        Ok(Arena {
            range: Range {
                address: u64at(self.bytes, at),
                bytes: u64at(self.bytes, at + 8),
            },
            kind: u32at(self.bytes, at + 16),
        })
    }
    pub fn model_count(&self) -> u32 {
        (0..self.segments)
            .filter(|&i| matches!(self.segment(i).unwrap().kind, 6 | 8))
            .count() as u32
    }
    pub fn model(&self, index: u32) -> Result<ModelSource> {
        let i = (0..self.segments)
            .filter(|&i| matches!(self.segment(i).unwrap().kind, 6 | 8))
            .nth(index as usize)
            .ok_or(Error::Invalid)?;
        let s = self.segment(i)?;
        if s.kind == 6 {
            return Ok(ModelSource::Native { image: s });
        }
        let p = (0..self.segments)
            .map(|j| self.segment(j).unwrap())
            .find(|p| p.kind == 7 && p.device == s.device)
            .ok_or(Error::Invalid)?;
        Ok(ModelSource::Graph {
            programs: p,
            initializer: s,
            source_device: s.source_device,
        })
    }
}

/// Which original system-disk descriptor owns a retained RAM extent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RamSource {
    /// An explicit producer arena, initialized by bootstrap operations later.
    Arena(u32),
    /// An internal system-disk payload, whose disk read/CRC must complete.
    Segment(u32),
}
/// Physical RAM to reserve in the SAME Memory table before any payload write.
/// No model geometry or allocator decision is inferred from a descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RamDescriptor {
    /// Full retained extent, including final disk-sector padding for payloads.
    pub range: Range,
    /// Original Object classification, zero through four as the Memory ABI.
    pub kind: u32,
    /// Original catalogue identity, not a second shadow segment index.
    pub source: RamSource,
}
impl<'a> BootCatalogue<'a> {
    /// Read only the original 32-byte prefix to size caller-charged storage.
    /// CRC/whole descriptor validation follows after the exact header is read.
    pub fn header_bytes(prefix: &[u8], disk_bytes: u64) -> Result<usize> {
        if prefix.len() < 32
            || &prefix[..8] != b"MOSGPU01"
            || u32at(prefix, 8) != 5
            || u32at(prefix, 28) != 40
        {
            return Err(Error::Invalid);
        }
        let segments = u32at(prefix, 16) as u64;
        let arenas = u32at(prefix, 20) as u64;
        let extent = u32at(prefix, 24) as u64;
        let end = 32u64
            .checked_add(segments * 40)
            .and_then(|v| v.checked_add(arenas * 24))
            .ok_or(Error::Invalid)?;
        if extent < end || extent & 511 != 0 || extent > disk_bytes || extent > isize::MAX as u64 {
            return Err(Error::Invalid);
        }
        Ok(extent as usize)
    }
    /// Actual RAM owners: explicit arenas and internal disk payloads only.
    /// External model disks never become inferred physical RAM reservations.
    pub fn ram_count(&self) -> Result<usize> {
        let segments = (0..self.segments)
            .filter(|&i| self.segment(i).unwrap().device == 0)
            .count();
        (self.arenas as usize)
            .checked_add(segments)
            .ok_or(Error::Invalid)
    }
    /// One original extent. Sector padding is retained for DMA, while Segment
    /// bytes still name only logical payload/CRC input bytes.
    pub fn ram(&self, index: usize) -> Result<RamDescriptor> {
        if index < self.arenas as usize {
            let a = self.arena(index as u32)?;
            return Ok(RamDescriptor {
                range: a.range,
                kind: a.kind,
                source: RamSource::Arena(index as u32),
            });
        }
        let segment = (0..self.segments)
            .filter(|&i| self.segment(i).unwrap().device == 0)
            .nth(index - self.arenas as usize)
            .ok_or(Error::Invalid)?;
        let s = self.segment(segment)?;
        let bytes = s.bytes.checked_add(511).ok_or(Error::Invalid)? & !511;
        if s.physical & 511 != 0 || s.physical.checked_add(bytes).is_none() {
            return Err(Error::Invalid);
        }
        Ok(RamDescriptor {
            range: Range {
                address: s.physical,
                bytes,
            },
            kind: 4,
            source: RamSource::Segment(segment),
        })
    }
    /// The selected default Image's original tokenizer payload. Its logical
    /// bytes are readable only after the System initialization has sealed.
    pub fn tokenizer(&self) -> Result<Segment> {
        self.internal(1)
    }
    /// Unique original internal bootstrap Program; no fixed PA or source name.
    pub fn bootstrap(&self) -> Result<Segment> {
        self.internal(4)
    }
    fn internal(&self, kind: u32) -> Result<Segment> {
        let mut rows = (0..self.segments)
            .map(|i| self.segment(i).unwrap())
            .filter(|s| s.kind == kind && s.device == 0);
        let segment = rows.next().ok_or(Error::Invalid)?;
        if rows.next().is_some() {
            return Err(Error::Invalid);
        }
        Ok(segment)
    }
}
