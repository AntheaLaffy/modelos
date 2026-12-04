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
impl ModelSource {
    pub fn initializer(self) -> Segment {
        match self { Self::Native { image } => image, Self::Graph { initializer, .. } => initializer }
    }
}
pub struct BootCatalogue<'a> {
    bytes: &'a [u8],
    segments: u32,
    arenas: u32,
    arena_start: usize,
    disk_bytes: u64,
}
pub(super) fn u32at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
pub(super) fn u64at(b: &[u8], at: usize) -> u64 {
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
        if crc(bytes) != u32at(bytes, 12) {
            return Err(Error::Invalid);
        }
        let segments = u32at(bytes, 16);
        let arenas = u32at(bytes, 20);
        let arena_start = 32 + segments as usize * 40;
        let view = Self {
            bytes,
            segments,
            arenas,
            arena_start,
            disk_bytes,
        };
        // Each internal record lies inside the disk.
        for i in 0..segments {
            let s = view.segment(i)?;
            if s.bytes == 0 && s.kind != 7 { return Err(Error::Invalid); }
            if s.device == 0
                && s.sector
                    .checked_mul(512)
                    .and_then(|v| v.checked_add(s.bytes))
                    .is_none_or(|end| end > disk_bytes)
            {
                return Err(Error::Invalid);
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
        let end = 32 + segments * 40 + arenas * 24;
        if extent < end || extent & 511 != 0 || extent > disk_bytes || extent > isize::MAX as u64 {
            return Err(Error::Invalid);
        }
        Ok(extent as usize)
    }
    /// Actual RAM owners: explicit arenas and internal disk payloads only.
    /// External model disks never become inferred physical RAM reservations.
    pub fn ram_count(&self) -> usize {
        self.arenas as usize + (0..self.segments)
            .filter(|&i| self.segment(i).unwrap().device == 0).count()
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
#[cfg(test)]
mod tests {
    use super::*;
    const DISK: u64 = 1 << 20;
    fn put(raw: &mut [u8], at: usize, bytes: &[u8]) {
        raw[at..at + bytes.len()].copy_from_slice(bytes);
    }
    fn seal(raw: &mut [u8]) {
        let sum = crc(raw);
        put(raw, 12, &sum.to_le_bytes());
    }
    /// A one-sector catalogue: one native model segment on external device
    /// `device`, and the given arenas as (address, bytes).
    fn catalogue(device: u32, arenas: &[(u64, u64)]) -> std::vec::Vec<u8> {
        let mut raw = std::vec![0u8; 512];
        put(&mut raw, 0, b"MOSGPU01");
        put(&mut raw, 8, &5u32.to_le_bytes());
        put(&mut raw, 16, &1u32.to_le_bytes());
        put(&mut raw, 20, &(arenas.len() as u32).to_le_bytes());
        put(&mut raw, 24, &512u32.to_le_bytes());
        put(&mut raw, 28, &40u32.to_le_bytes());
        put(&mut raw, 32, &6u32.to_le_bytes());
        put(&mut raw, 36, &device.to_le_bytes());
        put(&mut raw, 48, &4096u64.to_le_bytes());
        for (i, &(address, bytes)) in arenas.iter().enumerate() {
            let at = 72 + i * 24;
            put(&mut raw, at, &address.to_le_bytes());
            put(&mut raw, at + 8, &bytes.to_le_bytes());
        }
        seal(&mut raw);
        raw
    }
    #[test]
    fn a_catalogue_exposes_its_native_model_and_arenas() {
        let raw = catalogue(1, &[(0x1000, 0x1000), (0x2000, 0x800)]);
        assert_eq!(BootCatalogue::header_bytes(&raw[..32], DISK).unwrap(), 512);
        let boot = BootCatalogue::parse(&raw, DISK).unwrap();
        assert_eq!(boot.capacity(), DISK);
        assert_eq!((boot.segment_count(), boot.arena_count()), (1, 2));
        assert_eq!(boot.model_count(), 1);
        let ModelSource::Native { image } = boot.model(0).unwrap() else {
            panic!("segment kind 6 is a native Image");
        };
        assert_eq!((image.device, image.bytes), (1, 4096));
        assert!(boot.model(1).is_err());
        assert_eq!(
            boot.arena(1).unwrap().range,
            Range {
                address: 0x2000,
                bytes: 0x800
            }
        );
        assert!(boot.arena(2).is_err());
        assert!(boot.segment(1).is_err());
        // The only RAM owners are the arenas; the model lives on its own disk.
        assert_eq!(boot.ram_count(), 2);
    }
    #[test]
    fn a_catalogue_that_misstates_itself_is_rejected() {
        let raw = catalogue(1, &[(0x1000, 0x1000)]);
        assert!(BootCatalogue::parse(&raw[..256], DISK).is_err());
        assert!(BootCatalogue::parse(&raw, 256).is_err());
        assert!(BootCatalogue::header_bytes(&raw[..31], DISK).is_err());
        for (at, value) in [(0usize, b'X'), (8, 4), (24, 100), (28, 41), (200, 1)] {
            let mut bad = raw.clone();
            bad[at] = value;
            if at != 200 {
                seal(&mut bad);
            }
            assert!(BootCatalogue::parse(&bad, DISK).is_err(), "byte {at}");
        }
        // A flipped byte fails the checksum when the stored one is not redone.
        let mut bad = raw.clone();
        bad[48] ^= 1;
        assert!(BootCatalogue::parse(&bad, DISK).is_err());
    }
    /// A catalogue of the given segments as (kind, device, physical, bytes,
    /// sector, source_device), padded to the one-sector header.
    fn segments(rows: &[(u32, u32, u64, u64, u64, u32)]) -> std::vec::Vec<u8> {
        let mut raw = std::vec![0u8; 512];
        put(&mut raw, 0, b"MOSGPU01");
        put(&mut raw, 8, &5u32.to_le_bytes());
        put(&mut raw, 16, &(rows.len() as u32).to_le_bytes());
        put(&mut raw, 24, &512u32.to_le_bytes());
        put(&mut raw, 28, &40u32.to_le_bytes());
        for (i, &(kind, device, physical, bytes, sector, source)) in rows.iter().enumerate() {
            let at = 32 + i * 40;
            put(&mut raw, at, &kind.to_le_bytes());
            put(&mut raw, at + 4, &device.to_le_bytes());
            put(&mut raw, at + 8, &physical.to_le_bytes());
            put(&mut raw, at + 16, &bytes.to_le_bytes());
            put(&mut raw, at + 24, &sector.to_le_bytes());
            put(&mut raw, at + 36, &source.to_le_bytes());
        }
        seal(&mut raw);
        raw
    }
    #[test]
    fn internal_payloads_are_ram_extents_rounded_up_to_whole_sectors() {
        // Tokenizer (kind 1) and bootstrap (kind 4) on the system disk, and
        // one external native model that never becomes a RAM owner.
        let raw = segments(&[
            (1, 0, 0x10000, 700, 8, 0),
            (4, 0, 0x20000, 1024, 16, 0),
            (6, 1, 0, 4096, 0, 0),
        ]);
        let boot = BootCatalogue::parse(&raw, DISK).unwrap();
        assert_eq!(boot.ram_count(), 2);
        let first = boot.ram(0).unwrap();
        assert_eq!(first.range, Range { address: 0x10000, bytes: 1024 });
        assert_eq!((first.kind, first.source), (4, RamSource::Segment(0)));
        let second = boot.ram(1).unwrap();
        assert_eq!(second.range, Range { address: 0x20000, bytes: 1024 });
        assert_eq!(second.source, RamSource::Segment(1));
        assert!(boot.ram(2).is_err());
        assert_eq!(boot.tokenizer().unwrap().bytes, 700);
        assert_eq!(boot.bootstrap().unwrap().sector, 16);
    }
    #[test]
    fn arenas_come_before_payloads_in_the_ram_index() {
        let mut raw = segments(&[(4, 0, 0x20000, 512, 1, 0)]);
        put(&mut raw, 20, &1u32.to_le_bytes());
        put(&mut raw, 72, &0x8000u64.to_le_bytes());
        put(&mut raw, 80, &0x1000u64.to_le_bytes());
        put(&mut raw, 88, &2u32.to_le_bytes());
        seal(&mut raw);
        let boot = BootCatalogue::parse(&raw, DISK).unwrap();
        assert_eq!(boot.ram_count(), 2);
        let arena = boot.ram(0).unwrap();
        assert_eq!((arena.kind, arena.source), (2, RamSource::Arena(0)));
        assert_eq!(boot.ram(1).unwrap().source, RamSource::Segment(0));
    }
    #[test]
    fn an_internal_segment_must_lie_inside_the_disk_but_an_external_one_need_not() {
        let at_end = segments(&[(4, 0, 0x1000, 512, DISK / 512 - 1, 0)]);
        assert!(BootCatalogue::parse(&at_end, DISK).is_ok());
        let past_end = segments(&[(4, 0, 0x1000, 513, DISK / 512 - 1, 0)]);
        assert!(BootCatalogue::parse(&past_end, DISK).is_err());
        let overflow = segments(&[(4, 0, 0x1000, 512, u64::MAX / 256, 0)]);
        assert!(BootCatalogue::parse(&overflow, DISK).is_err());
        let external = segments(&[(6, 1, 0, 1 << 40, u64::MAX / 256, 0)]);
        assert!(BootCatalogue::parse(&external, DISK).is_ok());
    }
    #[test]
    fn a_misplaced_payload_is_rejected_when_its_ram_extent_is_read() {
        let unaligned = segments(&[(4, 0, 0x20001, 512, 1, 0)]);
        assert!(BootCatalogue::parse(&unaligned, DISK).unwrap().ram(0).is_err());
        let wraps = segments(&[(4, 0, u64::MAX - 255, 512, 1, 0)]);
        // The physical address is also unaligned here, so the extent is refused.
        assert!(BootCatalogue::parse(&wraps, DISK).unwrap().ram(0).is_err());
        let overflowing_size = segments(&[(4, 0, 0x1000, u64::MAX - 1, 0, 0)]);
        assert!(BootCatalogue::parse(&overflowing_size, DISK).is_err());
    }
    #[test]
    fn the_tokenizer_and_bootstrap_must_each_be_unique_internal_segments() {
        let none = segments(&[(6, 1, 0, 4096, 0, 0)]);
        let boot = BootCatalogue::parse(&none, DISK).unwrap();
        assert!(boot.tokenizer().is_err() && boot.bootstrap().is_err());
        let twice = segments(&[(4, 0, 0x1000, 512, 1, 0), (4, 0, 0x2000, 512, 2, 0)]);
        assert!(BootCatalogue::parse(&twice, DISK).unwrap().bootstrap().is_err());
        // The same kind on an external device is not an internal payload.
        let external = segments(&[(4, 1, 0, 512, 0, 0), (4, 0, 0x2000, 512, 2, 0)]);
        assert_eq!(BootCatalogue::parse(&external, DISK).unwrap().bootstrap().unwrap().physical, 0x2000);
    }
    #[test]
    fn a_graph_model_pairs_its_initializer_with_the_programs_on_the_same_device() {
        let raw = segments(&[
            (7, 2, 0, 1024, 0, 0),
            (8, 2, 0, 2048, 0, 9),
            (7, 3, 0, 512, 0, 0),
            (8, 4, 0, 256, 0, 5),
        ]);
        let boot = BootCatalogue::parse(&raw, DISK).unwrap();
        assert_eq!(boot.model_count(), 2);
        let ModelSource::Graph { programs, initializer, source_device } = boot.model(0).unwrap() else {
            panic!("segment kind 8 is a graph initializer");
        };
        assert_eq!((programs.bytes, initializer.bytes, source_device), (1024, 2048, 9));
        // Device 4 has an initializer but no programs segment.
        assert!(boot.model(1).is_err());
    }
}
