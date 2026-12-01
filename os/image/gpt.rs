// SPDX-License-Identifier: MIT
//! Original firmware disk partition admission. Checks the primary GPT and
//! complete entry array before exposing the one ModelOS Image extent. No
//! filesystem, disk loop, source copy, alternate driver or allocation lives here.
use super::{
    boot::{u32at, u64at},
    checksum::{crc, Crc32},
    Error, Result,
};
use crate::resources::{Range, SourceExtent};
const INVALID: Error = Error::Invalid;
/// The partition type written by the existing firmware disk packager.
const IMAGE: [u8; 16] = [
    0xb5, 0xd9, 0xf9, 0xc8, 0x23, 0x13, 0x19, 0x4b, 0xa3, 0xa8, 0x4d, 0x4f, 0x53, 0x49, 0x4d, 0x47,
];
/// Validated primary header geometry. It does not validate unloaded array bytes.
#[derive(Clone, Copy)]
pub struct Header {
    lba: u64,
    first: u64,
    last: u64,
    array: u64,
    count: u32,
    stride: u32,
    crc: u32,
    bytes: usize,
}
impl Header {
    /// Parse LBA1 against the ACTUAL namespace capacity and logical block size.
    /// GPT's own CRC field is zeroed only while computing its header checksum.
    pub fn parse(block: &[u8], capacity: u64, block_bytes: u32) -> Result<Self> {
        let lba = block_bytes as u64;
        if !lba.is_power_of_two()
            || lba < 512
            || block.len() as u64 != lba
            || capacity % lba != 0
            || capacity / lba < 6
            || block.len() < 92
            || &block[..8] != b"EFI PART"
            || u32at(block, 8) != 0x10000
        {
            return Err(INVALID);
        }
        let size = u32at(block, 12) as usize;
        if !(92..=block.len()).contains(&size)
            || u32at(block, 20) != 0
            || u64at(block, 24) != 1
            || u64at(block, 32) != capacity / lba - 1
            || block[56..72].iter().all(|b| *b == 0)
        {
            return Err(INVALID);
        }
        let mut checksum = Crc32::new();
        checksum.update(&block[..16]);
        checksum.update(&[0; 4]);
        checksum.update(&block[20..size]);
        if checksum.value() != u32at(block, 16) {
            return Err(INVALID);
        }
        let (first, last, array, count, stride) = (
            u64at(block, 40),
            u64at(block, 48),
            u64at(block, 72),
            u32at(block, 80),
            u32at(block, 84),
        );
        let bytes = (count as u64).checked_mul(stride as u64).ok_or(INVALID)?;
        let table_end = array
            .checked_mul(lba)
            .and_then(|a| a.checked_add(bytes))
            .and_then(|a| a.checked_add(lba - 1))
            .ok_or(INVALID)?
            / lba;
        let backup_start = (capacity / lba - 1)
            .checked_sub(bytes.div_ceil(lba))
            .ok_or(INVALID)?;
        if first <= 1
            || first > last
            || last >= backup_start
            || array < 2
            || table_end > first
            || count == 0
            || stride < 128
            || !stride.is_multiple_of(128)
            || bytes > isize::MAX as u64
        {
            return Err(INVALID);
        }
        Ok(Self {
            lba,
            first,
            last,
            array,
            count,
            stride,
            crc: u32at(block, 88),
            bytes: bytes as usize,
        })
    }
    /// Logical entry bytes for checksum; not padded transport bytes.
    pub fn entry_bytes(self) -> usize {
        self.bytes
    }
    /// Sector-aligned actual read range; the caller charges the whole padding.
    pub fn entry_read(self) -> Range {
        Range {
            address: self.array * self.lba,
            bytes: (self.bytes as u64).div_ceil(self.lba) * self.lba,
        }
    }
    fn entry<'a>(&self, entries: &'a [u8], i: usize) -> Option<&'a [u8]> {
        let start = i * self.stride as usize;
        let entry = &entries[start..start + self.stride as usize];
        (!entry[..16].iter().all(|b| *b == 0)).then_some(entry)
    }
    fn range(&self, e: &[u8]) -> Result<(u64, u64)> {
        let (a, b) = (u64at(e, 32), u64at(e, 40));
        if a < self.first || a > b || b > self.last || e[16..32].iter().all(|b| *b == 0) {
            return Err(INVALID);
        }
        Ok((a, b))
    }
    /// Check the complete original array and every live partition range, then
    /// select the unique Image type. Corrupt/overlapping/duplicate entries never
    /// become a raw-namespace fallback or partial successful Image read.
    pub fn image(self, entries: &[u8]) -> Result<Partition> {
        if entries.len() != self.bytes || crc(entries) != self.crc {
            return Err(INVALID);
        }
        let mut selected = None;
        for i in 0..self.count as usize {
            let Some(e) = self.entry(entries, i) else {
                continue;
            };
            let (a, b) = self.range(e)?;
            for j in 0..i {
                if let Some(old) = self.entry(entries, j) {
                    let (c, d) = self.range(old)?;
                    if a <= d && c <= b || old[16..32] == e[16..32] {
                        return Err(INVALID);
                    }
                }
            }
            if e[..16] == IMAGE {
                if selected.is_some() {
                    return Err(INVALID);
                }
                selected = Some(Partition {
                    range: Range {
                        address: a * self.lba,
                        bytes: (b - a + 1) * self.lba,
                    },
                });
            }
        }
        selected.ok_or(Error::NoDevice)
    }
}
/// One immutable logical Image view onto the original read-only device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Partition {
    range: Range,
}
impl Partition {
    /// Original parent-device physical extent; not an allocated RAM address.
    pub fn range(self) -> Range {
        self.range
    }
    /// One original SourceExtent for the existing ExtentQueue/Move mechanism.
    pub fn extent(self) -> SourceExtent {
        SourceExtent {
            logical: 0,
            physical: self.range.address,
            bytes: self.range.bytes,
        }
    }
    /// Translate a complete bounded metadata read, before issuing any I/O.
    pub fn translate(self, offset: u64, bytes: u64) -> Result<u64> {
        if bytes == 0
            || offset
                .checked_add(bytes)
                .is_none_or(|n| n > self.range.bytes)
        {
            return Err(INVALID);
        }
        self.range.address.checked_add(offset).ok_or(INVALID)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    const LBA: usize = 512;
    const BLOCKS: u64 = 64;
    const CAPACITY: u64 = BLOCKS * LBA as u64;
    fn entry(kind: [u8; 16], unique: u8, first: u64, last: u64) -> [u8; 128] {
        let mut e = [0u8; 128];
        e[..16].copy_from_slice(&kind);
        e[16] = unique;
        e[32..40].copy_from_slice(&first.to_le_bytes());
        e[40..48].copy_from_slice(&last.to_le_bytes());
        e
    }
    /// A 4-entry array at LBA 2 and the primary header that describes it.
    fn disk(entries: [[u8; 128]; 4]) -> ([u8; LBA], std::vec::Vec<u8>) {
        let array: std::vec::Vec<u8> = entries.iter().flatten().copied().collect();
        let mut block = [0u8; LBA];
        block[..8].copy_from_slice(b"EFI PART");
        block[8..12].copy_from_slice(&0x10000u32.to_le_bytes());
        block[12..16].copy_from_slice(&92u32.to_le_bytes());
        block[24..32].copy_from_slice(&1u64.to_le_bytes());
        block[32..40].copy_from_slice(&(BLOCKS - 1).to_le_bytes());
        block[40..48].copy_from_slice(&8u64.to_le_bytes());
        block[48..56].copy_from_slice(&50u64.to_le_bytes());
        block[56] = 1;
        block[72..80].copy_from_slice(&2u64.to_le_bytes());
        block[80..84].copy_from_slice(&4u32.to_le_bytes());
        block[84..88].copy_from_slice(&128u32.to_le_bytes());
        block[88..92].copy_from_slice(&crc(&array).to_le_bytes());
        let sum = crc(&{
            let mut copy = block;
            copy[16..20].fill(0);
            copy[..92].to_vec()
        });
        block[16..20].copy_from_slice(&sum.to_le_bytes());
        (block, array)
    }
    fn plain(unique: u8, first: u64, last: u64) -> [u8; 128] {
        entry([7; 16], unique, first, last)
    }
    fn none() -> [u8; 128] {
        [0; 128]
    }
    #[test]
    fn the_image_partition_is_selected_and_translates_bounded_reads() {
        let (block, array) = disk([plain(1, 8, 9), entry(IMAGE, 2, 10, 19), none(), none()]);
        let header = Header::parse(&block, CAPACITY, LBA as u32).unwrap();
        assert_eq!(header.entry_bytes(), 512);
        let read = header.entry_read();
        assert_eq!((read.address, read.bytes), (2 * LBA as u64, 512));
        let partition = header.image(&array).unwrap();
        assert_eq!(partition.range().address, 10 * LBA as u64);
        assert_eq!(partition.range().bytes, 10 * LBA as u64);
        let extent = partition.extent();
        assert_eq!((extent.logical, extent.physical), (0, 10 * LBA as u64));
        assert_eq!(partition.translate(512, 512).unwrap(), 11 * LBA as u64);
        assert!(partition.translate(0, 0).is_err());
        assert!(partition.translate(10 * LBA as u64, 1).is_err());
        assert!(partition.translate(u64::MAX, 2).is_err());
    }
    #[test]
    fn a_header_that_misdescribes_the_disk_is_rejected() {
        let (block, _) = disk([none(); 4]);
        assert!(Header::parse(&block, CAPACITY, LBA as u32).is_ok());
        assert!(Header::parse(&block, CAPACITY, 100).is_err());
        assert!(Header::parse(&block, CAPACITY + 512, LBA as u32).is_err());
        assert!(Header::parse(&block[..400], CAPACITY, LBA as u32).is_err());
        for at in [0usize, 9, 24, 32, 41, 80, 85] {
            let mut bad = block;
            bad[at] ^= 0x40;
            assert!(
                Header::parse(&bad, CAPACITY, LBA as u32).is_err(),
                "byte {at}"
            );
        }
    }
    #[test]
    fn a_bad_entry_array_never_yields_a_partition() {
        let header = |entries| {
            let (block, array) = disk(entries);
            (Header::parse(&block, CAPACITY, LBA as u32).unwrap(), array)
        };
        // No Image partition: the namespace is not a ModelOS disk.
        let (h, a) = header([plain(1, 8, 9), none(), none(), none()]);
        assert!(matches!(h.image(&a), Err(Error::NoDevice)));
        // Two Image partitions, overlapping ranges and a range off the usable area.
        let (h, a) = header([
            entry(IMAGE, 1, 8, 9),
            entry(IMAGE, 2, 10, 11),
            none(),
            none(),
        ]);
        assert!(h.image(&a).is_err());
        let (h, a) = header([entry(IMAGE, 1, 8, 12), plain(2, 12, 14), none(), none()]);
        assert!(h.image(&a).is_err());
        let (h, a) = header([entry(IMAGE, 1, 8, 51), none(), none(), none()]);
        assert!(h.image(&a).is_err());
        // A flipped entry byte fails the array checksum; a short read fails too.
        let (h, mut a) = header([entry(IMAGE, 1, 8, 9), none(), none(), none()]);
        assert!(h.image(&a[..511]).is_err());
        a[300] = 1;
        assert!(h.image(&a).is_err());
    }
    #[test]
    fn a_live_entry_with_a_bad_range_or_a_repeated_unique_id_is_rejected() {
        let header = |entries| {
            let (block, array) = disk(entries);
            (Header::parse(&block, CAPACITY, LBA as u32).unwrap(), array)
        };
        // The same unique id on two disjoint partitions.
        let (h, a) = header([plain(1, 8, 9), plain(1, 10, 11), none(), none()]);
        assert!(h.image(&a).is_err());
        // Starts before the first usable block, ends before it starts, and a zero unique id.
        let (h, a) = header([plain(1, 7, 9), none(), none(), none()]);
        assert!(h.image(&a).is_err());
        let (h, a) = header([plain(1, 12, 11), none(), none(), none()]);
        assert!(h.image(&a).is_err());
        let (h, a) = header([plain(0, 8, 9), none(), none(), none()]);
        assert!(h.image(&a).is_err());
        // Disjoint partitions with distinct ids are fine, and an empty slot is skipped.
        let (h, a) = header([plain(1, 8, 9), none(), plain(2, 10, 11), entry(IMAGE, 3, 12, 13)]);
        assert_eq!(h.image(&a).unwrap().range().address, 12 * LBA as u64);
    }
    #[test]
    fn header_geometry_that_overlaps_the_tables_or_misses_the_usable_area_is_rejected() {
        let (block, _) = disk([none(); 4]);
        let patched = |at: usize, bytes: &[u8]| {
            let mut b = block;
            b[at..at + bytes.len()].copy_from_slice(bytes);
            b[16..20].fill(0);
            let sum = crc(&b[..92]);
            b[16..20].copy_from_slice(&sum.to_le_bytes());
            Header::parse(&b, CAPACITY, LBA as u32)
        };
        // The array spans LBA 2..=3 and the backup table starts at LBA 62.
        assert!(patched(40, &3u64.to_le_bytes()).is_ok());
        assert!(patched(40, &2u64.to_le_bytes()).is_err());
        assert!(patched(40, &1u64.to_le_bytes()).is_err());
        assert!(patched(48, &61u64.to_le_bytes()).is_ok());
        assert!(patched(48, &62u64.to_le_bytes()).is_err());
        assert!(patched(48, &7u64.to_le_bytes()).is_err());
        assert!(patched(72, &1u64.to_le_bytes()).is_err());
        assert!(patched(80, &0u32.to_le_bytes()).is_err());
        assert!(patched(84, &64u32.to_le_bytes()).is_err());
        assert!(patched(84, &192u32.to_le_bytes()).is_err());
        assert!(patched(84, &256u32.to_le_bytes()).is_ok());
        assert!(patched(12, &91u32.to_le_bytes()).is_err());
    }
}
