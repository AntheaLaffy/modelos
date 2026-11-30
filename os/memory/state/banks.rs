// SPDX-License-Identifier: MIT
//! Checked borrowed bank projection. Pure metadata, not mapping ownership.
//! The Image retains its original row bytes; no raw descriptor or C adapter.
use super::Region;
/// Bank row/extent errors are metadata failures, never device fences.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BankError {
    /// The row geometry, selection or address extent is invalid.
    Invalid,
    /// No declared canonical range covers the complete requested span.
    Missing,
}

#[derive(Clone, Copy)]
pub struct Bank<'a> {
    rows: &'a [u8],
    slots: u32,
    selected: u32,
    ranges: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BankRange {
    pub canonical: u64,
    pub selected: u64,
    pub bytes: u64,
}
fn extent(address: u64, bytes: u64) -> Result<(), BankError> {
    if address == 0 || bytes == 0 || address.checked_add(bytes).is_none_or(|e| e > 1 << 57) {
        Err(BankError::Invalid)
    } else {
        Ok(())
    }
}
impl<'a> Bank<'a> {
    pub const fn identity() -> Self {
        Self {
            rows: &[],
            slots: 1,
            selected: 0,
            ranges: 0,
        }
    }
    pub fn new(rows: &'a [u8], slots: u32, selected: u32) -> Result<Self, BankError> {
        let stride = (slots as usize)
            .checked_add(1)
            .and_then(|n| n.checked_mul(8))
            .ok_or(BankError::Invalid)?;
        if slots == 0
            || selected >= slots
            || rows.len() % stride != 0
            || rows.is_empty() && (slots != 1 || selected != 0)
        {
            return Err(BankError::Invalid);
        }
        let ranges = u32::try_from(rows.len() / stride).map_err(|_| BankError::Invalid)?;
        let b = Self {
            rows,
            slots,
            selected,
            ranges,
        };
        for r in 0..ranges {
            let n = b.word(r, 0);
            for s in 0..slots {
                let address = b.word(r, s + 1);
                extent(address, n)?;
                for pr in 0..=r {
                    let pn = b.word(pr, 0);
                    for ps in 0..slots {
                        if pr == r && ps >= s {
                            break;
                        }
                        let p = b.word(pr, ps + 1);
                        if address < p + pn && p < address + n {
                            return Err(BankError::Invalid);
                        }
                    }
                }
            }
        }
        Ok(b)
    }
    fn word(&self, row: u32, column: u32) -> u64 {
        let at = (row as usize * (self.slots as usize + 1) + column as usize) * 8;
        u64::from_le_bytes(self.rows[at..at + 8].try_into().unwrap())
    }
    pub fn ranges(&self) -> u32 {
        self.ranges
    }
    pub fn slots(&self) -> u32 {
        self.slots
    }
    pub fn selected(&self) -> u32 {
        self.selected
    }
    pub fn select(&self, slot: u32) -> Result<Self, BankError> {
        if slot >= self.slots {
            return Err(BankError::Invalid);
        }
        Ok(Self {
            selected: slot,
            ..*self
        })
    }
    pub fn range(&self, index: u32) -> Result<BankRange, BankError> {
        if index >= self.ranges {
            return Err(BankError::Invalid);
        }
        Ok(BankRange {
            canonical: self.word(index, 1),
            selected: self.word(index, self.selected + 1),
            bytes: self.word(index, 0),
        })
    }
    pub fn locate(&self, address: u64, bytes: u64) -> Result<(u32, u64), BankError> {
        extent(address, bytes)?;
        for i in 0..self.ranges {
            let canonical = self.word(i, 1);
            let region_bytes = self.word(i, 0);
            if let Some(offset) = address.checked_sub(canonical) {
                if offset < region_bytes && bytes <= region_bytes - offset {
                    return Ok((i, offset));
                }
            }
        }
        Err(BankError::Missing)
    }
    pub fn address(&self, address: u64, bytes: u64) -> Result<u64, BankError> {
        extent(address, bytes)?;
        if self.ranges == 0 {
            return Ok(address);
        }
        let (i, offset) = self.locate(address, bytes)?;
        Ok(self.word(i, self.selected + 1) + offset)
    }
    /// Validate BOTH main and mirror in the entire batch before changing any
    /// Region. An identity view also validates extents. No guessed fallback.
    pub fn project(&self, regions: &mut [Region]) -> Result<(), BankError> {
        for r in regions.iter() {
            self.address(r.address, r.bytes)?;
            if r.mirror != 0 {
                self.address(r.mirror, r.bytes)?;
            }
        }
        for r in regions {
            r.address = self.address(r.address, r.bytes)?;
            if r.mirror != 0 {
                r.mirror = self.address(r.mirror, r.bytes)?;
            }
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    fn rows() -> std::vec::Vec<u8> {
        [
            0x10000u64, 0x10000, 0x50000, 0xb0000, 0x20000, 0x20000, 0x80000, 0x100000,
        ]
        .into_iter()
        .flat_map(u64::to_le_bytes)
        .collect()
    }
    #[test]
    fn complete_main_mirror_projection_preserves_region_semantics() {
        let rows = rows();
        let original = [
            Region {
                address: 0x11234,
                bytes: 16,
                offset: 0,
                mirror: 0x22100,
                role: 3,
                layer: 7,
            },
            Region {
                address: 0x2fffc,
                bytes: 4,
                offset: 16,
                mirror: 0,
                role: 6,
                layer: 8,
            },
        ];
        for (selected, addresses) in [
            (0, (0x11234, 0x22100, 0x2fffc)),
            (1, (0x51234, 0x82100, 0x8fffc)),
            (2, (0xb1234, 0x102100, 0x10fffc)),
        ] {
            let b = Bank::new(&rows, 3, selected).unwrap();
            let mut out = original;
            b.project(&mut out).unwrap();
            assert_eq!((out[0].address, out[0].mirror, out[1].address), addresses);
            assert_eq!((out[0].offset, out[0].role, out[0].layer), (0, 3, 7));
        }
        let mut out = original;
        Bank::identity().project(&mut out).unwrap();
        assert_eq!(out, original);
    }
    #[test]
    fn malformed_rows_and_late_missing_span_change_nothing() {
        let rows = rows();
        assert!(Bank::new(&rows, 3, 3).is_err());
        assert!(Bank::new(&rows[..63], 3, 0).is_err());
        let mut bad = rows.clone();
        bad[56..64].copy_from_slice(&0x50000u64.to_le_bytes());
        assert!(Bank::new(&bad, 3, 2).is_err());
        bad[56..64].copy_from_slice(&(u64::MAX - 3).to_le_bytes());
        assert!(Bank::new(&bad, 3, 2).is_err());
        let b = Bank::new(&rows, 3, 0).unwrap();
        let mut regions = [
            Region {
                address: 0x10004,
                bytes: 4,
                ..Region::default()
            },
            Region {
                address: 0x3fffc,
                bytes: 8,
                ..Region::default()
            },
        ];
        let old = regions;
        assert_eq!(b.project(&mut regions), Err(BankError::Missing));
        assert_eq!(regions, old);
        assert!(b.address(0x1fffc, 8).is_err()); // slot0 does not bypass span checks
        assert!(Bank::identity().address(0, 4).is_err());
        // Borrowed wire data need not be naturally aligned.
        let mut unaligned = std::vec![0];
        unaligned.extend_from_slice(&rows);
        assert!(Bank::new(&unaligned[1..], 3, 2).is_ok());
    }
}
