// SPDX-License-Identifier: MIT
//! PCI configuration space, as the one place the platform reads it.
//!
//! NVMe, NIC and GPU bring-up find their
//! function and their BARs here, because the mechanism is the same and a
//! second copy would be a second set of the same bugs. The type-1 ports are
//! what the firmware leaves enabled; there is no PCI core, no resource tree
//! and no driver model.
//!
//! Nothing here allocates or caches: each call is one or more configuration
//! cycles, and the callers hold the results they need.

/// Shared polled split-ring transport; each device owns its queue capacity.
pub mod virtio;

use crate::resources::{Error, Result};
/// One admitted exact-width type-1 write. No device access occurs at admission.
/// Offset 256 and above require ECAM, which this platform does not implement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Write {
    address: u32,
    port: u16,
    width: u8,
    value: u32,
}
impl Write {
    /// Check BDF, alignment, width and value before selecting any config port.
    pub fn new(bdf: u32, offset: u16, width: u8, value: u32) -> Result<Self> {
        if bdf > 0xffff
            || !matches!(width, 1 | 2 | 4)
            || offset & (width as u16 - 1) != 0
            || (offset as u32 + width as u32) > 256
            || (width < 4 && value >= (1u32 << (width as u32 * 8)))
        {
            return Err(Error::Invalid);
        }
        Ok(Self {
            address: 0x80000000 | (bdf << 8) | (offset as u32 & !3),
            port: 0xcfc + (offset & 3),
            width,
            value,
        })
    }
    /// Issue the SAME admitted cycle, without widening or RMW of W1C status.
    /// # Safety
    /// Privileged owner core only; exclusive actual function/config-mechanism
    /// ownership excludes concurrent CF8 users across all cores/interrupts.
    pub unsafe fn issue(self) {
        core::arch::asm!("out dx, eax",in("dx")0xcf8u16,in("eax")self.address,options(nostack));
        match self.width {
            1 => {
                core::arch::asm!("out dx, al",in("dx")self.port,in("al")self.value as u8,options(nostack))
            }
            2 => {
                core::arch::asm!("out dx, ax",in("dx")self.port,in("ax")self.value as u16,options(nostack))
            }
            4 => {
                core::arch::asm!("out dx, eax",in("dx")self.port,in("eax")self.value,options(nostack))
            }
            _ => unreachable!(),
        }
    }
}

pub unsafe fn config_read(bdf: u32, offset: u8) -> u32 {
    let address = 0x8000_0000u32 | (bdf << 8) | (offset as u32 & !3);
    core::arch::asm!("out dx, eax", in("dx") 0xcf8u16, in("eax") address, options(nostack));
    let mut value: u32;
    core::arch::asm!("in eax, dx", in("dx") 0xcfcu16, out("eax") value, options(nostack));
    value
}

pub unsafe fn config_write(bdf: u32, offset: u8, value: u32) {
    Write::new(bdf, offset as u16, 4, value)
        .expect("aligned actual PCI function")
        .issue();
}

pub unsafe fn config_byte(bdf: u32, offset: u8) -> u8 {
    (config_read(bdf, offset) >> ((offset & 3) * 8)) as u8
}

/// The device's command register, with the bits a caller names set or cleared.
/// Bits 0 and 1 are I/O and memory decode, 2 is bus master.
pub unsafe fn command(bdf: u32, set: u16, clear: u16) {
    let current = config_read(bdf, 4) as u16;
    // Only the 16-bit command word; never acknowledge adjacent W1C status.
    Write::new(bdf, 4, 2, ((current & !clear) | set) as u32)
        .expect("actual PCI function")
        .issue();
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
            let functions = if config_read(base, 12) & 0x0080_0000 != 0 {
                8
            } else {
                1
            };
            for function in 0..functions {
                let bdf = base | function;
                let found = if function == 0 {
                    first
                } else {
                    config_read(bdf, 0)
                };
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
    let high = if wide {
        config_read(bdf, offset + 4)
    } else {
        0
    };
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_width_cycles_never_widen_command_or_byte_writes() {
        let command = Write::new(24, 4, 2, 6).unwrap();
        assert_eq!(
            (command.address, command.port, command.width, command.value),
            (0x80001804, 0xcfc, 2, 6)
        );
        let byte = Write::new(0xffff, 0xff, 1, 0x80).unwrap();
        assert_eq!(
            (byte.address, byte.port, byte.width),
            (0x80fffffc, 0xcff, 1)
        );
        let word = Write::new(24, 6, 2, 0x1234).unwrap();
        assert_eq!(
            (word.address, word.port, word.width),
            (0x80001804, 0xcfe, 2)
        );
    }
    #[test]
    fn unsupported_ecam_misalignment_width_and_truncation_are_rejected() {
        for (bdf, offset, width, value) in [
            (0x10000, 0, 4, 0),
            (24, 256, 4, 0),
            (24, 255, 2, 0),
            (24, 2, 4, 0),
            (24, 0, 8, 0),
            (24, 1, 1, 256),
            (24, 2, 2, 65536),
        ] {
            assert_eq!(Write::new(bdf, offset, width, value), Err(Error::Invalid));
        }
    }
}
