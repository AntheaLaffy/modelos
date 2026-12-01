// SPDX-License-Identifier: MIT
//! One incremental IEEE CRC32 for Image metadata and original payload bytes.
//! The caller owns the byte range and any prerequisite actual data fence.
/// Running CRC state. Cloning it grants no data initialization/fence proof.
#[derive(Clone, Copy)]
pub struct Crc32(u32);
impl Crc32 {
    /// Empty IEEE CRC32, before any original bytes have been consumed.
    pub const fn new() -> Self {
        Self(!0)
    }
    /// Append exactly these bytes; no implicit padding or address scanning.
    pub fn update(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= b as u32;
            for _ in 0..8 {
                self.0 = (self.0 >> 1) ^ (0xedb88320u32 & (self.0 & 1).wrapping_neg());
            }
        }
    }
    /// Final value, without changing this state or implying a device fence.
    pub fn value(&self) -> u32 {
        !self.0
    }
}
pub(super) fn crc(bytes: &[u8]) -> u32 {
    let mut c = Crc32::new();
    c.update(bytes);
    c.value()
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn crc_matches_the_ieee_check_values() {
        assert_eq!(crc(b""), 0);
        assert_eq!(crc(b"123456789"), 0xcbf4_3926);
    }
    #[test]
    fn incremental_updates_equal_one_pass_and_value_does_not_consume_state() {
        let mut c = Crc32::new();
        c.update(b"1234");
        let mid = c.value();
        assert_eq!(mid, crc(b"1234"));
        assert_eq!(c.value(), mid);
        c.update(b"56789");
        assert_eq!(c.value(), crc(b"123456789"));
    }
}
