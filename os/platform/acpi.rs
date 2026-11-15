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
/// Where the loader's EFI handoff sits in `boot_params`, and the two words of
/// the system table inside it.
const EFI_INFO: usize = 0x1c0;
const SYSTAB_LO: usize = EFI_INFO + 4;
const SYSTAB_HI: usize = EFI_INFO + 24;
/// `EFI_SYSTEM_TABLE`'s number of tables, and the **pointer** to its
/// configuration array. The array is not in the system table: field 112 holds
/// its address, which is the word an earlier reader mistook for the array
/// itself — the array began at 112 and every entry was shifted garbage.
const SYSTAB_ENTRIES: usize = 104;
const SYSTAB_CONFIG: usize = 112;
/// One `EFI_CONFIGURATION_TABLE`: a GUID then the table's address.
const SYSTAB_HEAD: usize = SYSTAB_CONFIG + 8;
const CONFIG_ENTRY: usize = 24;
/// An honest bound: a loader has never published more tables than this.
const MAX_CONFIG: u64 = 4096;
/// The ACPI 2.0 and 1.0 table GUIDs, as they appear in memory.
const ACPI20_GUID: [u8; 16] = [
    0x71, 0xe8, 0x68, 0x88, 0xf1, 0xe4, 0xd3, 0x11, 0xbc, 0x22, 0x00, 0x80, 0xc7, 0x3c, 0x88,
    0x81,
];
const ACPI10_GUID: [u8; 16] = [
    0x30, 0x2d, 0x9d, 0xeb, 0x88, 0x2d, 0xd3, 0x11, 0x9a, 0x16, 0x00, 0x90, 0x27, 0x3f, 0xc1,
    0x4c,
];
/// The RSDP the configuration table names, preferring the ACPI 2.0 entry.
fn config_rsdp(array: &[u8]) -> Option<u64> {
    let mut fallback = None;
    for entry in array.chunks_exact(CONFIG_ENTRY) {
        let guid: [u8; 16] = entry[..16].try_into().unwrap();
        let at = u64::from_le_bytes(entry[16..24].try_into().unwrap());
        if at == 0 {
            continue;
        }
        if guid == ACPI20_GUID {
            return Some(at);
        }
        if guid == ACPI10_GUID && fallback.is_none() {
            fallback = Some(at);
        }
    }
    fallback
}
/// The loader's EFI system table, when it published one.
unsafe fn efi_system_table() -> Option<u64> {
    let page = envelope::boot_params();
    if page.is_null() {
        return None;
    }
    let low = ptr::read_unaligned(page.add(SYSTAB_LO).cast::<u32>()) as u64;
    let high = ptr::read_unaligned(page.add(SYSTAB_HI).cast::<u32>()) as u64;
    let table = low | (high << 32);
    (table != 0 && table & 7 == 0).then_some(table)
}
/// The RSDP from the configuration table. A UEFI handoff leaves
/// `boot_params.acpi_rsdp_addr` zero and puts the root table here instead,
/// which is why the BIOS scan below finds nothing on such a guest.
unsafe fn efi_rsdp() -> Option<u64> {
    let table = efi_system_table()?;
    let head = physical(table, SYSTAB_HEAD)?;
    let entries = u64::from_le_bytes(head[SYSTAB_ENTRIES..SYSTAB_ENTRIES + 8].try_into().unwrap());
    if entries == 0 || entries > MAX_CONFIG {
        return None;
    }
    let array = u64::from_le_bytes(head[SYSTAB_CONFIG..SYSTAB_HEAD].try_into().unwrap());
    if array == 0 {
        return None;
    }
    let bytes = usize::try_from(entries).ok()?.checked_mul(CONFIG_ENTRY)?;
    config_rsdp(physical(array, bytes)?)
}
/// What the loader actually handed over, for the boot log. Each field is a
/// fact the walk below reads; together they say which route can work.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Loader {
    /// `boot_params.acpi_rsdp_addr`.
    pub rsdp: u64,
    /// `efi_info.efi_loader_signature`, `'EL64'` on a 64-bit EFI boot.
    pub signature: u32,
    /// The system table address, low and high halves joined.
    pub system_table: u64,
    /// `NumberOfTableEntries` from that table, or zero when unreadable.
    pub entries: u64,
    /// The ACPI root the configuration table names, if any.
    pub config: u64,
}
/// Read the loader's handoff without choosing anything.
///
/// # Safety
/// Same as `root`: after the direct map exists and firmware memory is readable.
pub unsafe fn loader() -> Loader {
    let mut facts = Loader::default();
    let page = envelope::boot_params();
    if page.is_null() {
        return facts;
    }
    facts.rsdp = ptr::read_unaligned(page.add(0x70).cast::<u64>());
    facts.signature = ptr::read_unaligned(page.add(EFI_INFO).cast::<u32>());
    facts.system_table = efi_system_table().unwrap_or(0);
    if facts.system_table != 0 {
        if let Some(head) = physical(facts.system_table, SYSTAB_HEAD) {
            facts.entries =
                u64::from_le_bytes(head[SYSTAB_ENTRIES..SYSTAB_ENTRIES + 8].try_into().unwrap());
        }
    }
    facts.config = efi_rsdp().unwrap_or(0);
    facts
}
unsafe fn root() -> Option<(u64, usize)> {
    let page = envelope::boot_params();
    if !page.is_null() {
        let address = ptr::read_unaligned(page.add(0x70).cast::<u64>());
        if let Some(r) = rsdp(address) {
            return Some(r);
        }
        if let Some(address) = efi_rsdp() {
            if let Some(r) = rsdp(address) {
                return Some(r);
            }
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

    #[test]
    fn the_uefi_root_prefers_acpi_2_and_falls_back_to_1() {
        // Two entries: the 1.0 GUID first at 0x1000, the 2.0 one at 0x2000.
        let mut array = [0u8; 48];
        array[..16].copy_from_slice(&super::ACPI10_GUID);
        array[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        array[24..40].copy_from_slice(&super::ACPI20_GUID);
        array[40..48].copy_from_slice(&0x2000u64.to_le_bytes());
        assert_eq!(super::config_rsdp(&array), Some(0x2000));
        // With no 2.0 entry the 1.0 one is still a root, not a refusal.
        let only_1 = &array[..24];
        assert_eq!(super::config_rsdp(only_1), Some(0x1000));
    }

    #[test]
    fn an_unrelated_guid_is_not_a_root_and_a_null_entry_is_skipped() {
        let mut array = [0u8; 48];
        array[..16].copy_from_slice(&[0xaa; 16]);
        array[16..24].copy_from_slice(&0x3000u64.to_le_bytes());
        assert_eq!(super::config_rsdp(&array), None);
        // The ACPI GUID with no address names no table.
        array[24..40].copy_from_slice(&super::ACPI20_GUID);
        array[40..48].copy_from_slice(&0u64.to_le_bytes());
        assert_eq!(super::config_rsdp(&array), None);
    }

}
