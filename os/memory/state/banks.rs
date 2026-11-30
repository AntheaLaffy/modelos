// SPDX-License-Identifier: MIT
//! Checked borrowed bank projection. Pure metadata, not mapping ownership.
//! The Image retains its original row bytes; no raw descriptor or C adapter.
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
        if self.ranges == 0 {
            extent(address, bytes)?;
            return Ok(address);
        }
        let (i, offset) = self.locate(address, bytes)?;
        Ok(self.word(i, self.selected + 1) + offset)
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
    fn malformed_rows_and_uncovered_ranges_are_rejected() {
        let rows = rows();
        assert!(Bank::new(&rows, 3, 3).is_err());
        assert!(Bank::new(&rows[..63], 3, 0).is_err());
        let mut bad = rows.clone();
        bad[56..64].copy_from_slice(&0x50000u64.to_le_bytes());
        assert!(Bank::new(&bad, 3, 2).is_err());
        bad[56..64].copy_from_slice(&(u64::MAX - 3).to_le_bytes());
        assert!(Bank::new(&bad, 3, 2).is_err());
        let b = Bank::new(&rows, 3, 0).unwrap();
        assert_eq!(b.address(0x3fffc, 8), Err(BankError::Missing));
        assert!(b.address(0x1fffc, 8).is_err()); // slot0 does not bypass span checks
        assert!(Bank::identity().address(0, 4).is_err());
        // Borrowed wire data need not be naturally aligned.
        let mut unaligned = std::vec![0];
        unaligned.extend_from_slice(&rows);
        assert!(Bank::new(&unaligned[1..], 3, 2).is_ok());
    }
}
