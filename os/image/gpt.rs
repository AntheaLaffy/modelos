// SPDX-License-Identifier: MIT
//! Original firmware disk partition admission. Checks the primary GPT and
//! complete entry array before exposing the one ModelOS Image extent. No
//! filesystem, disk loop, source copy, alternate driver or allocation lives here.
use super::{Error, Result};
use super::checksum::{crc, Crc32};
use crate::resources::{Range, SourceExtent};
const INVALID: Error = Error::Invalid;
/// The partition type written by the existing firmware disk packager.
const IMAGE: [u8; 16] = [
    0xb5, 0xd9, 0xf9, 0xc8, 0x23, 0x13, 0x19, 0x4b, 0xa3, 0xa8, 0x4d, 0x4f, 0x53, 0x49, 0x4d, 0x47,
];
fn u32at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
fn u64at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}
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
