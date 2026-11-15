// SPDX-License-Identifier: MIT
//! One checksum-checked ACPI table walk for processor topology and the RTC.
//! Table discovery never establishes DMA, GPU ownership or model readiness.
use super::{entry::zero_page::DIRECT, envelope};
use core::ptr;
const LIMIT: u64 = 64 << 40;
const MAX_TABLE: usize = 1 << 20;
/// An immutable firmware table in the retained boot direct map.
pub struct Table {
    physical: u64,
    bytes: &'static [u8],
}
impl Table {
    /// Actual physical location, not an allocator handle or a writable alias.
    pub fn physical(&self) -> u64 {
        self.physical
    }
    /// Whole validated SDT including its original 36-byte header.
    pub fn bytes(&self) -> &[u8] {
        self.bytes
    }
}
fn checksum(b: &[u8]) -> bool {
    b.iter().fold(0u8, |a, b| a.wrapping_add(*b)) == 0
}
fn sdt(b: &[u8]) -> bool {
    b.len() >= 36
        && b.len() <= MAX_TABLE
        && u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize == b.len()
        && checksum(b)
}
unsafe fn physical(address: u64, bytes: usize) -> Option<&'static [u8]> {
    if address == 0 || address.checked_add(bytes as u64)? > LIMIT || bytes > isize::MAX as usize {
        return None;
    }
    Some(core::slice::from_raw_parts(
        (DIRECT + address) as *const u8,
        bytes,
    ))
}
unsafe fn table(address: u64) -> Option<Table> {
    let head = physical(address, 36)?;
    let n = u32::from_le_bytes(head[4..8].try_into().unwrap()) as usize;
    if !(36..=MAX_TABLE).contains(&n) {
        return None;
    }
    let bytes = physical(address, n)?;
    sdt(bytes).then_some(Table {
        physical: address,
        bytes,
    })
}
fn root_pointer(b: &[u8]) -> Option<(u64, usize)> {
    if b.len() < 20 || &b[..8] != b"RSD PTR " || !checksum(&b[..20]) {
        return None;
    }
    if b[15] >= 2 {
        if b.len() < 36 {
            return None;
        }
        let n = u32::from_le_bytes(b[20..24].try_into().unwrap()) as usize;
        if !(36..=4096).contains(&n) || n != b.len() || !checksum(b) {
            return None;
        }
        let x = u64::from_le_bytes(b[24..32].try_into().unwrap());
        if x != 0 {
            return Some((x, 8));
        }
    }
    let r = u32::from_le_bytes(b[16..20].try_into().unwrap()) as u64;
    (r != 0).then_some((r, 4))
}
unsafe fn rsdp(address: u64) -> Option<(u64, usize)> {
    let b = physical(address, 20)?;
    if &b[..8] != b"RSD PTR " || !checksum(b) {
        return None;
    }
    if b[15] < 2 {
        return root_pointer(b);
    }
    let h = physical(address, 36)?;
    let n = u32::from_le_bytes(h[20..24].try_into().unwrap()) as usize;
    if !(36..=4096).contains(&n) {
        return None;
    }
    root_pointer(physical(address, n)?)
}
unsafe fn root() -> Option<(u64, usize)> {
    let page = envelope::boot_params();
    if !page.is_null() {
        let address = ptr::read_unaligned(page.add(0x70).cast::<u64>());
        if let Some(r) = rsdp(address) {
            return Some(r);
        }
    }
    // The boot's original BIOS scan, plus the actual EBDA segment pointer.
    let ebda = ptr::read_unaligned((DIRECT + 0x40e) as *const u16) as u64 * 16;
    if (0x400..0xa0000).contains(&ebda) {
        for a in (ebda..ebda + 1024).step_by(16) {
            if let Some(r) = rsdp(a) {
                return Some(r);
            }
        }
    }
    for a in (0xe0000..0x100000).step_by(16) {
        if let Some(r) = rsdp(a) {
            return Some(r);
        }
    }
    None
}
/// Find a unique checksum-checked actual firmware table. Unsupported/corrupt
/// root geometry or ambiguous matching tables refuses discovery.
/// # Safety
/// BSP after boot direct-map setup. Firmware table ranges are actually
/// readable and remain immutable/live; no writer reclaims them during boot.
pub unsafe fn find(signature: [u8; 4]) -> Option<Table> {
    let (address, stride) = root()?;
    let root = table(address)?;
    if &root.bytes[..4] != (if stride == 8 { b"XSDT" } else { b"RSDT" })
        || (root.bytes.len() - 36) % stride != 0
    {
        return None;
    }
    let mut found = None;
    for entry in root.bytes[36..].chunks_exact(stride) {
        let address = if stride == 8 {
            u64::from_le_bytes(entry.try_into().unwrap())
        } else {
            u32::from_le_bytes(entry.try_into().unwrap()) as u64
        };
        if address == 0 {
            continue;
        }
        let header = physical(address, 36)?;
        if header[..4] == signature {
            let t = table(address)?;
            if found.is_some() {
                return None;
            }
            found = Some(t);
        }
    }
    found
}
#[cfg(test)]
mod tests {
    use super::*;
    fn fix(b: &mut [u8], at: usize) {
        b[at] = 0;
        b[at] = 0u8.wrapping_sub(b.iter().fold(0u8, |a, b| a.wrapping_add(*b)));
    }
    #[test]
    fn extended_rsdp_requires_both_checksums_and_can_use_declared_rsdt() {
        let mut b = [0u8; 36];
        b[..8].copy_from_slice(b"RSD PTR ");
        b[15] = 2;
        b[16..20].copy_from_slice(&0x123400u32.to_le_bytes());
        b[20..24].copy_from_slice(&36u32.to_le_bytes());
        b[24..32].copy_from_slice(&0x234500u64.to_le_bytes());
        fix(&mut b[..20], 8);
        fix(&mut b, 32);
        assert_eq!(root_pointer(&b), Some((0x234500, 8)));
        b[24] ^= 1;
        assert_eq!(root_pointer(&b), None);
        b[24..32].fill(0);
        fix(&mut b, 32);
        assert_eq!(root_pointer(&b), Some((0x123400, 4)));
        b[15] ^= 1;
        assert_eq!(root_pointer(&b), None);
    }
    #[test]
    fn complete_table_length_and_checksum_are_required() {
        let mut b = [0u8; 44];
        b[..4].copy_from_slice(b"APIC");
        b[4..8].copy_from_slice(&44u32.to_le_bytes());
        fix(&mut b, 9);
        assert!(sdt(&b));
        b[43] ^= 1;
        assert!(!sdt(&b));
        assert!(!sdt(&b[..36]));
    }
}
