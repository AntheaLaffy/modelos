// SPDX-License-Identifier: MIT
//! Selected virtio-blk ordinal through the caller's PCI configuration reads.
//! The privileged owner supplies exclusive CF8 access. Discovery allocates
//! nothing, owns no device and stops once later functions cannot affect the
//! selected ordinal. A missing ordinal still requires a complete walk.
/// Virtio's PCI vendor, which every virtio function reports.
pub const VENDOR: u16 = 0x1af4;
/// The modern virtio-blk device id.
pub const DEVICE: u16 = 0x1042;
/// The transitional device id, which is what QEMU's default machine type
/// reports (`qmp` `info pci`: `1af4:1001`, "SCSI controller"). A transitional
/// function still exposes the modern capability windows, which is the whole
/// of what this driver uses, so both ids are the same device here.
pub const DEVICE_TRANSITIONAL: u16 = 0x1001;
/// The block device's PCI class: mass storage, SCSI/other.
pub const CLASS: u16 = 0x0100;

pub(crate) fn find(index: usize, mut read: impl FnMut(u32, u8) -> u32) -> Option<u32> {
    let mut ordinal = 0usize;
    for bus in 0..256u32 {
        for slot in 0..32u32 {
            let base = (bus << 8) | (slot << 3);
            let first = read(base, 0);
            if first as u16 == 0xffff {
                continue;
            }
            let functions = if read(base, 12) & 0x0080_0000 != 0 {
                8
            } else {
                1
            };
            for function in 0..functions {
                let bdf = base | function;
                let found = if function == 0 { first } else { read(bdf, 0) };
                let id = (found >> 16) as u16;
                if found as u16 != VENDOR
                    || !matches!(id, DEVICE | DEVICE_TRANSITIONAL)
                    || (read(bdf, 8) >> 16) as u16 != CLASS
                {
                    continue;
                }
                if ordinal == index {
                    return Some(bdf);
                }
                ordinal += 1;
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    #[test]
    fn selected_disk_stops_the_walk_at_its_bdf_including_multifunctions() {
        for (index, expected) in [(0, 8), (1, 26)] {
            let mut calls = std::vec::Vec::new();
            let found = find(index, |bdf, offset| {
                // A read after the chosen device is precisely the old hot-path
                // bug, even if a later device would also be a valid model disk.
                assert!(bdf <= expected);
                calls.push((bdf, offset));
                match (bdf, offset) {
                    (8, 0) => (u32::from(DEVICE) << 16) | u32::from(VENDOR),
                    (8, 8) => u32::from(CLASS) << 16,
                    (8, 12) => 0,
                    (24, 0) => 0x1234_8086,
                    (24, 12) => 0x0080_0000,
                    (26, 0) => (u32::from(DEVICE_TRANSITIONAL) << 16) | u32::from(VENDOR),
                    (26, 8) => u32::from(CLASS) << 16,
                    _ => u32::MAX,
                }
            });
            assert_eq!(found, Some(expected));
            assert_eq!(calls.last(), Some(&(expected, 8)));
        }
    }

    #[test]
    fn disk_ordinals_have_no_fixed_eight_function_table_and_absence_is_complete() {
        let selected = find(9, |_, offset| match offset {
            0 => (u32::from(DEVICE) << 16) | u32::from(VENDOR),
            8 => u32::from(CLASS) << 16,
            12 => 0,
            _ => unreachable!(),
        });
        assert_eq!(selected, Some(9 << 3));
        let mut last = None;
        let absent = find(0, |bdf, offset| {
            last = Some((bdf, offset));
            u32::MAX
        });
        assert_eq!(absent, None);
        assert_eq!(last, Some((0xfff8, 0)));
        assert_eq!(
            find(0, |_, offset| match offset {
                0 => (u32::from(DEVICE) << 16) | u32::from(VENDOR),
                8 => 0x0108_0000, // NVMe class, not virtio-blk's block function.
                12 => 0,
                _ => unreachable!(),
            }),
            None
        );
    }
}
