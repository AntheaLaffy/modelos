// SPDX-License-Identifier: MIT
//! PCI configuration space, as the one place the platform reads it.
//!
//! Both devices the boot owns - the NVMe controller and the NIC - find their
//! function and their BARs here, because the mechanism is the same and a
//! second copy would be a second set of the same bugs. The type-1 ports are
//! what the firmware leaves enabled; there is no PCI core, no resource tree
//! and no driver model.
//!
//! Nothing here allocates or caches: each call is one or more configuration
//! cycles, and the callers hold the results they need.

// PCI configuration space, through the type-1 mechanism the firmware leaves
// enabled. The C driver used the same two ports and no other device framework.

pub unsafe fn config_read(bdf: u32, offset: u8) -> u32 {
    let address = 0x8000_0000u32 | (bdf << 8) | (offset as u32 & !3);
    core::arch::asm!("out dx, eax", in("dx") 0xcf8u16, in("eax") address, options(nostack));
    let mut value: u32;
    core::arch::asm!("in eax, dx", in("dx") 0xcfcu16, out("eax") value, options(nostack));
    value
}

pub unsafe fn config_write(bdf: u32, offset: u8, value: u32) {
    let address = 0x8000_0000u32 | (bdf << 8) | (offset as u32 & !3);
    core::arch::asm!("out dx, eax", in("dx") 0xcf8u16, in("eax") address, options(nostack));
    core::arch::asm!("out dx, eax", in("dx") 0xcfcu16, in("eax") value, options(nostack));
}

pub unsafe fn config_byte(bdf: u32, offset: u8) -> u8 {
    (config_read(bdf, offset) >> ((offset & 3) * 8)) as u8
}

/// The device's command register, with the bits a caller names set or cleared.
/// Bits 0 and 1 are I/O and memory decode, 2 is bus master.
pub unsafe fn command(bdf: u32, set: u16, clear: u16) {
    let current = config_read(bdf, 4) as u16;
    config_write(bdf, 4, ((current & !clear) | set) as u32);
}

/// The first `vendor:device` on any numbered bus, as a BDF, or `None`.
///
/// The bridge walk matters: firmware is free to put the NIC behind one, and a
/// search of bus 0 alone then finds nothing. Each configuration cycle is a VM
/// exit, so an absent function is skipped by its vendor word.
pub unsafe fn find(vendor: u16, device_id: u16) -> Option<u32> {
    let mut pending = [0u8; 256];
    let mut queued = [false; 256];
    let mut head = 0;
    let mut tail = 1;
    pending[0] = 0;
    queued[0] = true;
    while head < tail {
        let bus = pending[head] as u32;
        head += 1;
        for slot in 0..32u32 {
            let base = (bus << 8) | (slot << 3);
            let first = config_read(base, 0);
            if first as u16 == 0xffff {
                continue;
            }
            let functions = if config_read(base, 12) & 0x0080_0000 != 0 { 8 } else { 1 };
            for function in 0..functions {
                let bdf = base | function;
                let found = if function == 0 { first } else { config_read(bdf, 0) };
                if found as u16 == 0xffff {
                    continue;
                }
                if found as u16 == vendor && (found >> 16) as u16 == device_id {
                    return Some(bdf);
                }
                let header = (config_read(bdf, 12) >> 16) & 0x7f;
                let secondary = ((config_read(bdf, 0x18) >> 8) & 0xff) as usize;
                if (header == 1 || header == 2) && secondary != 0 && !queued[secondary] {
                    queued[secondary] = true;
                    pending[tail] = secondary as u8;
                    tail += 1;
                }
            }
        }
    }
    None
}

/// The BARs, as the device's own addresses and lengths. A 64-bit BAR takes two
/// configuration words, and the high half says it is 64-bit in its type field.
pub unsafe fn bar(bdf: u32, index: u8) -> Option<(u64, u64)> {
    let offset = 16 + index * 4;
    let low = config_read(bdf, offset);
    if low == 0 || low & 1 == 1 {
        // Absent, or I/O space: this driver maps memory only.
        return None;
    }
    let wide = (low >> 1) & 3 == 2;
    let high = if wide { config_read(bdf, offset + 4) } else { 0 };
    config_write(bdf, offset, !0);
    if wide {
        config_write(bdf, offset + 4, !0);
    }
    let mut mask = config_read(bdf, offset) as u64;
    if wide {
        mask |= (config_read(bdf, offset + 4) as u64) << 32;
    }
    config_write(bdf, offset, low);
    if wide {
        config_write(bdf, offset + 4, high);
    }
    // Bit 0 is the space indicator and bits 1 and 2 are the type, so neither
    // is part of the address mask.
    mask &= !0xf;
    if !wide {
        mask |= 0xffff_ffff_0000_0000;
    }
    let base = (((high as u64) << 32) | low as u64) & !0xf;
    Some((base, (!mask).wrapping_add(1)))
}

