// SPDX-License-Identifier: MIT
//! The polled virtio-net device, as the `mos_nic_*` calls the Rust net stack
//! makes.
//!
//! This is the layer under `os/dev/nic`: that crate owns smoltcp and the
//! sockets, and asks this one for frames. Everything here is polled: rings are
//! split virtqueues in model objects, the doorbell is a write to the notify
//! BAR, and completion is a used-ring index. No interrupt handler, no netdev,
//! no skb, and no second copy of the packet.
//!
//! MSI-X is left disabled on purpose. The design has one wake path and it is
//! the owner's poll; enabling MSI-X here would add a vector whose only job is
//! to announce what the next poll finds anyway.
//!
//! DMA memory is an object from the one pool (`objects::ram_alloc`), and the
//! device's own address is that object's physical address, which is what the
//! direct map makes reachable at `DIRECT + address`.

use crate::platform::objects;

/// Ring entries per queue. The device may offer more; the C driver capped at
/// this, and every extra entry is a 2 KiB buffer held forever.
const QUEUE_MAX: usize = 256;
/// One buffer: the virtio header plus one Ethernet frame and its slack.
const BUFFER_BYTES: usize = 2048;
/// Bytes of Ethernet frame the stack may hand over, excluding the header.
const FRAME_BYTES: usize = 1536;
/// The non-offloaded virtio-net header: flags, gso_type, hdr_len, gso_size,
/// csum_start, csum_offset, num_buffers.
const HDR_BYTES: usize = 12;
/// Ring memory: descriptors, then the available ring, then the used ring at
/// the 4 KiB-aligned end of the available one. Three pages cover all of it for
/// 256 entries.
const RING_BYTES: usize = 12288;
/// The direct map's base, the same one `head.S` builds.
const DIRECT: u64 = 0xffff_8880_0000_0000;

const PAGE: u64 = 4096;
/// One 2 MiB leaf: present, writable, large.
const PMD_PS: u64 = 0x83;

/// The device's status bits.
const ACKNOWLEDGE: u8 = 1;
const DRIVER: u8 = 2;
const DRIVER_OK: u8 = 4;
const FEATURES_OK: u8 = 8;
/// No MSI-X vector wanted.
const NO_VECTOR: u16 = 0xffff;
/// Feature 5: the device supplies the MAC.
const NET_F_MAC: u32 = 1 << 5;
/// Feature 32, in the second feature word: the modern (version 1) layout.
const VERSION_1: u32 = 1;
/// Virtio device ids: the modern net device, then the legacy-transitional one.
const NET_MODERN: u32 = 0x1041;
const NET_TRANSITIONAL: u32 = 0x1000;
const VIRTIO_VENDOR: u32 = 0x1af4;

/// One split virtqueue. `desc`, `avail` and `used` are kernel virtual
/// addresses into the object; `buffers` and `ring` are the device's.
struct Queue {
    num: u16,
    desc: *mut u8,
    avail: *mut u8,
    used: *mut u8,
    buffers: *mut u8,
    buffers_bus: u64,
    ring_bus: u64,
    // Published and consumed available-ring indices, as free-running u16s.
    avail_at: u16,
    published: u16,
    seen: u16,
    free_count: u16,
    free: [u16; QUEUE_MAX],
    pending: [bool; QUEUE_MAX],
    reserved: i32,
    notify: *mut u16,
}

impl Queue {
    const fn empty() -> Self {
        Self {
            num: 0,
            desc: core::ptr::null_mut(),
            avail: core::ptr::null_mut(),
            used: core::ptr::null_mut(),
            buffers: core::ptr::null_mut(),
            buffers_bus: 0,
            ring_bus: 0,
            avail_at: 0,
            published: 0,
            seen: 0,
            free_count: 0,
            free: [0; QUEUE_MAX],
            pending: [false; QUEUE_MAX],
            reserved: -1,
            notify: core::ptr::null_mut(),
        }
    }
}

/// The device's register windows, after the capabilities are mapped.
struct Device {
    common: *mut u8,
    notify: *mut u16,
    notify_bytes: u32,
    notify_multiplier: u32,
    config: *mut u8,
    bdf: u32,
    ready: bool,
    queues: [Queue; 2],
}

impl Device {
    const fn empty() -> Self {
        Self {
            common: core::ptr::null_mut(),
            notify: core::ptr::null_mut(),
            notify_bytes: 0,
            notify_multiplier: 0,
            config: core::ptr::null_mut(),
            bdf: 0,
            ready: false,
            queues: [Queue::empty(), Queue::empty()],
        }
    }
}

static mut DEVICE: Device = Device::empty();

/// The device's own view. Only the owner core reaches these, which is the
/// whole of the synchronization: every call is made from the one owner loop.
unsafe fn device() -> &'static mut Device {
    &mut *core::ptr::addr_of_mut!(DEVICE)
}

// ---------------------------------------------------------------------------
// PCI configuration space, through the type-1 mechanism the firmware leaves
// enabled. The C driver used the same two ports and no other device framework.
// ---------------------------------------------------------------------------

unsafe fn config_read(bdf: u32, offset: u8) -> u32 {
    let address = 0x8000_0000u32 | (bdf << 8) | (offset as u32 & !3);
    core::arch::asm!("out dx, eax", in("dx") 0xcf8u16, in("eax") address, options(nostack));
    let mut value: u32;
    core::arch::asm!("in eax, dx", in("dx") 0xcfcu16, out("eax") value, options(nostack));
    value
}

unsafe fn config_write(bdf: u32, offset: u8, value: u32) {
    let address = 0x8000_0000u32 | (bdf << 8) | (offset as u32 & !3);
    core::arch::asm!("out dx, eax", in("dx") 0xcf8u16, in("eax") address, options(nostack));
    core::arch::asm!("out dx, eax", in("dx") 0xcfcu16, in("eax") value, options(nostack));
}

unsafe fn config_byte(bdf: u32, offset: u8) -> u8 {
    (config_read(bdf, offset) >> ((offset & 3) * 8)) as u8
}

/// The device's command register, with the bits a caller names set or cleared.
/// Bits 0 and 1 are I/O and memory decode, 2 is bus master.
unsafe fn command(bdf: u32, set: u16, clear: u16) {
    let current = config_read(bdf, 4) as u16;
    config_write(bdf, 4, ((current & !clear) | set) as u32);
}

/// The first `vendor:device` on any numbered bus, as a BDF, or `None`.
///
/// The bridge walk matters: firmware is free to put the NIC behind one, and a
/// search of bus 0 alone then finds nothing. Each configuration cycle is a VM
/// exit, so an absent function is skipped by its vendor word.
unsafe fn find(vendor: u16, device_id: u16) -> Option<u32> {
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
unsafe fn bar(bdf: u32, index: u8) -> Option<(u64, u64)> {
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

/// The virtual-address mapping of one physical MMIO interval.
///
/// The direct map is 1 GiB pages, and a register window may need a cache
/// attribute the rest of its gigabyte must not have. Splitting the gigabyte
/// into 2 MiB leaves keeps that decision local, which is the same fixed table
/// pool the C used: no allocator, and a conflicting existing leaf is reported
/// rather than silently changed.
static mut PMD_POOL: [[u64; 512]; 32] = [[0; 512]; 32];
static mut PMD_USED: usize = 0;

extern "C" {
    static mut role_puds: [u64; 65536];
    static role_pml4: [u64; 512];
    static role_phys_delta: u64;
}

/// A kernel virtual address's physical one. The kernel image is linked at a
/// fixed high base and loaded wherever EFI chose; everything else in the
/// direct map is at a known offset.
unsafe fn physical(at: *const u8) -> u64 {
    let address = at as u64;
    if address >= 0xffff_ffff_8000_0000 {
        address - 0xffff_ffff_8000_0000 + role_phys_delta
    } else {
        address - DIRECT
    }
}

/// Make `[start, start+bytes)` readable as MMIO, uncached, and return its
/// kernel virtual address.
///
/// `uncached` selects strong uncached (the register window) rather than
/// write-combining; both are PAT indices, so the leaf's PAT bit carries the
/// choice and the rest of the gigabyte is untouched.
unsafe fn mmio_map(start: u64, bytes: u64, uncached: bool) -> *mut u8 {
    if bytes == 0 || start >= 64u64 << 40 || bytes > (64u64 << 40) - start {
        return core::ptr::null_mut();
    }
    let last = start + bytes - 1;
    // Index 3 in the PAT is strong uncached, index 4 is write-combining; the
    // 2 MiB leaf encodes the index in PWT, PCD and the leaf's PAT bit.
    let attributes: u64 = if uncached { 0x18 } else { 0x1000 };
    let mut needed = 0usize;
    for gigabyte in (start >> 30)..=(last >> 30) {
        let entry = role_puds[gigabyte as usize];
        if entry & 0x80 != 0 {
            needed += 1;
            continue;
        }
        let table = (DIRECT + (entry & !0xfff)) as *const u64;
        let first = if gigabyte == start >> 30 { ((start >> 21) & 511) as usize } else { 0 };
        let end = if gigabyte == last >> 30 { ((last >> 21) & 511) as usize } else { 511 };
        for index in first..=end {
            let old = table.add(index).read() & (0x18 | 0x1000);
            // One 2 MiB leaf has one cache mode; a window that disagrees with
            // a neighbour is the caller's error, not a silent remap.
            if old != 0 && old != attributes {
                return core::ptr::null_mut();
            }
        }
    }
    if needed > 32 - PMD_USED {
        return core::ptr::null_mut();
    }
    for gigabyte in (start >> 30)..=(last >> 30) {
        if role_puds[gigabyte as usize] & 0x80 != 0 {
            if PMD_USED == 32 {
                return core::ptr::null_mut();
            }
            let table = core::ptr::addr_of_mut!(PMD_POOL[PMD_USED]).cast::<u64>();
            PMD_USED += 1;
            let base = gigabyte << 30;
            for index in 0..512u64 {
                table.add(index as usize).write(base + (index << 21) | PMD_PS);
            }
            core::arch::asm!("mfence", options(nostack));
            role_puds[gigabyte as usize] =
                physical(table.cast()) | 3;
        }
        let entry = role_puds[gigabyte as usize];
        let table = (DIRECT + (entry & !0xfff)) as *mut u64;
        let first = if gigabyte == start >> 30 { ((start >> 21) & 511) as usize } else { 0 };
        let end = if gigabyte == last >> 30 { ((last >> 21) & 511) as usize } else { 511 };
        for index in first..=end {
            let leaf = table.add(index).read();
            table
                .add(index)
                .write((leaf & !(0x18 | 0x1000)) | attributes);
        }
    }
    // The walk caches what it has already translated, so the table change is
    // only visible after the reload.
    core::arch::asm!("mov {}, cr3", in(reg) physical(role_pml4.as_ptr().cast()),
        options(nostack, preserves_flags));
    (DIRECT + start) as *mut u8
}

// ---------------------------------------------------------------------------
// Device registers. The common configuration is a packed structure the device
// defines; each accessor names one field so no layout is guessed twice.
// ---------------------------------------------------------------------------

unsafe fn common_read16(common: *mut u8, offset: usize) -> u16 {
    core::ptr::read_volatile(common.add(offset).cast::<u16>())
}
unsafe fn common_write16(common: *mut u8, offset: usize, value: u16) {
    core::ptr::write_volatile(common.add(offset).cast::<u16>(), value)
}
unsafe fn common_read32(common: *mut u8, offset: usize) -> u32 {
    core::ptr::read_volatile(common.add(offset).cast::<u32>())
}
unsafe fn common_write32(common: *mut u8, offset: usize, value: u32) {
    core::ptr::write_volatile(common.add(offset).cast::<u32>(), value)
}
unsafe fn common_write8(common: *mut u8, offset: usize, value: u8) {
    core::ptr::write_volatile(common.add(offset), value)
}
unsafe fn common_read8(common: *mut u8, offset: usize) -> u8 {
    core::ptr::read_volatile(common.add(offset))
}

/// The common configuration's field offsets, in the device's own order.
mod common {
    pub const DEVICE_FEATURE_SELECT: usize = 0;
    pub const DEVICE_FEATURE: usize = 4;
    pub const GUEST_FEATURE_SELECT: usize = 8;
    pub const GUEST_FEATURE: usize = 12;
    pub const MSIX_CONFIG: usize = 16;
    pub const NUM_QUEUES: usize = 18;
    pub const DEVICE_STATUS: usize = 20;
    pub const QUEUE_SELECT: usize = 22;
    pub const QUEUE_SIZE: usize = 24;
    pub const QUEUE_MSIX_VECTOR: usize = 26;
    pub const QUEUE_ENABLE: usize = 28;
    pub const QUEUE_NOTIFY_OFF: usize = 30;
    pub const QUEUE_DESC: usize = 32;
    pub const QUEUE_AVAIL: usize = 40;
    pub const QUEUE_USED: usize = 48;
}

/// One MMIO window a capability names.
#[derive(Clone, Copy)]
struct Window {
    bar: u8,
    offset: u32,
    bytes: u32,
}

/// Walk the vendor capabilities and map the three this driver needs.
///
/// The common configuration and the notify window are required; the device
/// configuration is required too, because it is where the MAC is.
unsafe fn map_capabilities(bdf: u32, device: &mut Device) -> Result<(), i32> {
    let mut window = [Window { bar: 0, offset: 0, bytes: 0 }; 3];
    let mut present = [false; 3];
    let mut capability = (config_read(bdf, 0x34) >> 0) as u8 & !3;
    let mut guard = 0;
    while capability >= 0x40 && capability != 0xff && guard < 48 {
        guard += 1;
        let id = config_byte(bdf, capability);
        let next = config_byte(bdf, capability + 1) & !3;
        if id == 9 {
            let length = config_byte(bdf, capability + 2);
            let kind = config_byte(bdf, capability + 3);
            let index = match kind {
                // 1 common, 2 notify, 4 device configuration.
                1 => Some(0),
                2 => Some(1),
                4 => Some(2),
                _ => None,
            };
            if let Some(index) = index {
                if length < 16 {
                    return Err(-22);
                }
                window[index] = Window {
                    bar: config_byte(bdf, capability + 4),
                    offset: config_read(bdf, capability + 8),
                    bytes: config_read(bdf, capability + 12),
                };
                present[index] = true;
                if kind == 2 {
                    if length < 20 {
                        return Err(-22);
                    }
                    device.notify_multiplier = config_read(bdf, capability + 16);
                }
            }
        }
        capability = next;
    }
    if !present[0] || !present[1] || !present[2] {
        return Err(-19);
    }
    let mut mapped = [core::ptr::null_mut::<u8>(); 3];
    for (index, wanted) in window.iter().enumerate() {
        if wanted.bytes == 0 || wanted.bar >= 6 {
            return Err(-22);
        }
        let Some((base, length)) = bar(bdf, wanted.bar) else { return Err(-22) };
        if wanted.offset as u64 > length
            || wanted.bytes as u64 > length - wanted.offset as u64
        {
            return Err(-22);
        }
        mapped[index] = mmio_map(base + wanted.offset as u64, wanted.bytes as u64, true);
        if mapped[index].is_null() {
            return Err(-12);
        }
    }
    if window[0].bytes < 56 || window[2].bytes < 6 {
        return Err(-22);
    }
    device.common = mapped[0];
    device.notify = mapped[1].cast::<u16>();
    device.notify_bytes = window[1].bytes;
    device.config = mapped[2];
    Ok(())
}

/// The `mos_role_dma_alloc` the driver asks for: an object, and its physical
/// address as the device sees it. The direct map gives the CPU the same bytes.
unsafe fn dma_alloc(bytes: u64, alignment: u64) -> Option<(u64, *mut u8)> {
    let id = objects::ram_alloc(0, bytes, alignment).ok()?;
    let address = objects::ram_address(id, bytes);
    if address.is_null() {
        return None;
    }
    Some((physical(address), address))
}

/// Ring pointers for a fresh split virtqueue of `num` entries in the object
/// whose device address is `ring_bus` and whose CPU address is `ring`.
unsafe fn init_queue(queue: &mut Queue, num: u16, ring_bus: u64, ring: *mut u8) {
    queue.num = num;
    queue.desc = ring;
    queue.avail = ring.add(num as usize * 16);
    // The used ring starts at the first 4 KiB boundary past the available
    // ring's own entries and its used-event word, which is where the device
    // side of the split-ring layout puts it.
    let avail_end = queue.avail as usize + 4 + num as usize * 2 + 2;
    queue.used = ((avail_end + 4095) & !4095) as *mut u8;
    queue.ring_bus = ring_bus;
    queue.avail_at = 0;
    queue.published = 0;
    queue.seen = 0;
    queue.free_count = 0;
    queue.reserved = -1;
}

unsafe fn desc_write(queue: &Queue, index: usize, address: u64, length: u32, flags: u16) {
    let at = queue.desc.add(index * 16);
    core::ptr::write_unaligned(at.cast::<u64>(), address);
    core::ptr::write_unaligned(at.add(8).cast::<u32>(), length);
    core::ptr::write_unaligned(at.add(12).cast::<u16>(), flags);
}

unsafe fn avail_push(queue: &mut Queue, index: u16) {
    let slot = (queue.avail_at as usize) % queue.num as usize;
    core::ptr::write_unaligned(queue.avail.add(4 + slot * 2).cast::<u16>(), index);
    queue.avail_at = queue.avail_at.wrapping_add(1);
    core::arch::asm!("mfence", options(nostack));
    core::ptr::write_unaligned(queue.avail.add(2).cast::<u16>(), queue.avail_at);
}

unsafe fn used_index(queue: &Queue) -> u16 {
    core::ptr::read_volatile(queue.used.add(2).cast::<u16>())
}

/// `mos_nic_init`: take the device, negotiate, and bring both queues up.
///
/// The MAC it returns is the device's, which is why `NET_F_MAC` is required:
/// a driver that invented an address would answer to traffic nobody sent it.
#[no_mangle]
pub unsafe extern "C" fn mos_nic_init(mac: *mut u8) -> i32 {
    let device = device();
    if device.ready || !device.common.is_null() {
        return -16;
    }
    let Some(bdf) = find(VIRTIO_VENDOR as u16, NET_MODERN as u16)
        .or_else(|| find(VIRTIO_VENDOR as u16, NET_TRANSITIONAL as u16))
    else {
        return -19;
    };
    device.bdf = bdf;
    // Decode memory and accept DMA, before any BAR is read as an address.
    command(bdf, 0x0003, 0);
    let mut status = map_capabilities(bdf, device);
    if status.is_err() {
        return status.unwrap_err();
    }

    let common = device.common;
    common_write8(common, common::DEVICE_STATUS, 0);
    // The device reports 0 once it has finished its own reset; a device that
    // never does is not one this driver may program.
    let mut retry = 0;
    while common_read8(common, common::DEVICE_STATUS) != 0 {
        if retry == 1000 {
            return -110;
        }
        retry += 1;
        for _ in 0..1000 {
            core::arch::asm!("pause", options(nomem, nostack));
        }
    }
    common_write8(common, common::DEVICE_STATUS, ACKNOWLEDGE | DRIVER);

    common_write32(common, common::DEVICE_FEATURE_SELECT, 0);
    let low = common_read32(common, common::DEVICE_FEATURE);
    common_write32(common, common::DEVICE_FEATURE_SELECT, 1);
    let high = common_read32(common, common::DEVICE_FEATURE);
    if low & NET_F_MAC == 0 || high & VERSION_1 == 0 {
        return -95;
    }
    common_write32(common, common::GUEST_FEATURE_SELECT, 0);
    common_write32(common, common::GUEST_FEATURE, NET_F_MAC);
    common_write32(common, common::GUEST_FEATURE_SELECT, 1);
    common_write32(common, common::GUEST_FEATURE, VERSION_1);
    common_write8(
        common,
        common::DEVICE_STATUS,
        ACKNOWLEDGE | DRIVER | FEATURES_OK,
    );
    if common_read8(common, common::DEVICE_STATUS) & FEATURES_OK == 0 {
        return -95;
    }
    common_write16(common, common::MSIX_CONFIG, NO_VECTOR);
    if common_read16(common, common::NUM_QUEUES) < 2 {
        return -19;
    }
    if !mac.is_null() {
        for index in 0..6 {
            *mac.add(index) = core::ptr::read_volatile(device.config.add(index));
        }
    }
    for index in 0..2u16 {
        status = init_one(device, index);
        if status.is_err() {
            return status.unwrap_err();
        }
    }
    common_write8(
        common,
        common::DEVICE_STATUS,
        ACKNOWLEDGE | DRIVER | FEATURES_OK | DRIVER_OK,
    );
    device.ready = true;
    // The receive queue is armed before the device is told it may send, so the
    // first frame arrives into a buffer that is already published.
    publish(device, 0);
    kick(device, 0);
    0
}

/// One queue: pick its size, hand it ring and buffer objects, and enable it.
unsafe fn init_one(device: &mut Device, index: u16) -> Result<(), i32> {
    let common = device.common;
    common_write16(common, common::QUEUE_SELECT, index);
    let mut num = common_read16(common, common::QUEUE_SIZE);
    if num == 0 {
        return Err(-19);
    }
    if num as usize > QUEUE_MAX {
        num = QUEUE_MAX as u16;
    }
    if !num.is_power_of_two() {
        return Err(-22);
    }
    common_write16(common, common::QUEUE_SIZE, num);
    common_write16(common, common::QUEUE_MSIX_VECTOR, NO_VECTOR);
    let (ring_bus, ring) = dma_alloc(RING_BYTES as u64, PAGE).ok_or(-12)?;
    for at in 0..RING_BYTES {
        ring.add(at).write_volatile(0);
    }
    let buffers = (num as usize * BUFFER_BYTES) as u64;
    let (buffers_bus, buffers) = dma_alloc(buffers, PAGE).ok_or(-12)?;
    for at in 0..buffers as usize {
        buffers.add(at).write_volatile(0);
    }
    let queue = &mut device.queues[index as usize];
    init_queue(queue, num, ring_bus, ring);
    queue.buffers = buffers;
    queue.buffers_bus = buffers_bus;
    for entry in 0..num as usize {
        // Every descriptor points at its own buffer for the whole boot; only
        // the length and direction change between receive and transmit.
        desc_write(
            queue,
            entry,
            buffers_bus + (entry * BUFFER_BYTES) as u64,
            BUFFER_BYTES as u32,
            2, // VIRTIO_DESC_F_WRITE: the device writes the frame.
        );
        if index == 0 {
            // Receive: every buffer is the device's from the start.
            queue.pending[entry] = true;
            let at = queue.avail_at as usize % num as usize;
            core::ptr::write_unaligned(queue.avail.add(4 + at * 2).cast::<u16>(), entry as u16);
            queue.avail_at = queue.avail_at.wrapping_add(1);
        } else {
            queue.free[entry] = entry as u16;
            queue.free_count += 1;
        }
    }
    // Notification suppression: the driver polls, so the device need not tell
    // it that a buffer came back.
    core::ptr::write_unaligned(queue.avail.cast::<u16>(), 1);
    core::arch::asm!("mfence", options(nostack));
    core::ptr::write_unaligned(queue.avail.add(2).cast::<u16>(), queue.avail_at);
    queue.published = queue.avail_at;

    let notify_off = common_read16(common, common::QUEUE_NOTIFY_OFF);
    let offset = notify_off as u64 * device.notify_multiplier as u64;
    if offset + 2 > device.notify_bytes as u64 {
        return Err(-22);
    }
    queue.notify = device.notify.cast::<u8>().add(offset as usize).cast::<u16>();

    common_write32(common, common::QUEUE_DESC, ring_bus as u32);
    common_write32(common, common::QUEUE_DESC + 4, (ring_bus >> 32) as u32);
    let avail_bus = ring_bus + (queue.avail as usize - ring as usize) as u64;
    common_write32(common, common::QUEUE_AVAIL, avail_bus as u32);
    common_write32(common, common::QUEUE_AVAIL + 4, (avail_bus >> 32) as u32);
    let used_bus = ring_bus + (queue.used as usize - ring as usize) as u64;
    common_write32(common, common::QUEUE_USED, used_bus as u32);
    common_write32(common, common::QUEUE_USED + 4, (used_bus >> 32) as u32);
    core::arch::asm!("mfence", options(nostack));
    common_write16(common, common::QUEUE_ENABLE, 1);
    Ok(())
}

/// Publish every descriptor queued since the last publication.
unsafe fn publish(device: &mut Device, index: usize) {
    let queue = &mut device.queues[index];
    if queue.published == queue.avail_at || queue.num == 0 {
        return;
    }
    queue.avail_at = queue.avail_at.max(queue.published);
    queue.published = queue.avail_at;
}

/// Ring the device's doorbell for one queue.
unsafe fn kick(device: &mut Device, index: usize) {
    let queue = &device.queues[index];
    if queue.notify.is_null() {
        return;
    }
    core::arch::asm!("mfence", options(nostack));
    core::ptr::write_volatile(queue.notify, index as u16);
}

/// `mos_nic_flush`: publish the batch the owner queued, then ring once.
#[no_mangle]
pub unsafe extern "C" fn mos_nic_flush() {
    let device = device();
    if !device.ready {
        return;
    }
    for index in 0..2 {
        let queue = &mut device.queues[index];
        if queue.published == queue.avail_at {
            continue;
        }
        core::arch::asm!("mfence", options(nostack));
        core::ptr::write_unaligned(queue.avail.add(2).cast::<u16>(), queue.avail_at);
        queue.published = queue.avail_at;
        kick(device, index);
    }
}

/// `mos_nic_poll`: return the transmit buffers the device finished with.
#[no_mangle]
pub unsafe extern "C" fn mos_nic_poll() {
    let device = device();
    if !device.ready {
        return;
    }
    let queue = &mut device.queues[1];
    let mut budget = QUEUE_MAX;
    while budget > 0 && queue.seen != used_index(queue) {
        budget -= 1;
        let slot = queue.seen as usize % queue.num as usize;
        let at = queue.used.add(4 + slot * 8);
        let id = core::ptr::read_unaligned(at.cast::<u32>()) as u16;
        queue.seen = queue.seen.wrapping_add(1);
        if id as usize >= queue.num as usize || !queue.pending[id as usize] {
            // A completion for a descriptor this driver never published means
            // the ring is no longer shared; stop rather than recycle it.
            crate::platform::envelope::mos_net_panic();
        }
        queue.pending[id as usize] = false;
        queue.free[queue.free_count as usize] = id;
        queue.free_count += 1;
    }
}

/// `mos_nic_tx_ready`: is there a transmit buffer to write into?
#[no_mangle]
pub unsafe extern "C" fn mos_nic_tx_ready() -> i32 {
    if !device().ready {
        return 0;
    }
    if device().queues[1].free_count == 0 {
        mos_nic_poll();
    }
    let queue = &device().queues[1];
    (queue.free_count > 0 && queue.reserved < 0) as i32
}

/// `mos_nic_tx_acquire`: one buffer's frame area, past the virtio header.
///
/// The header stays zero because nothing is offloaded, and it is zeroed once
/// at bring-up rather than per frame.
#[no_mangle]
pub unsafe extern "C" fn mos_nic_tx_acquire(bytes: usize) -> *mut u8 {
    let device = device();
    if bytes < 14 || bytes > FRAME_BYTES || !device.ready {
        return core::ptr::null_mut();
    }
    let queue = &mut device.queues[1];
    if queue.free_count == 0 {
        mos_nic_poll();
    }
    if queue.free_count == 0 || queue.reserved >= 0 {
        return core::ptr::null_mut();
    }
    queue.free_count -= 1;
    let id = queue.free[queue.free_count as usize];
    queue.reserved = id as i32;
    queue.buffers.add(id as usize * BUFFER_BYTES + HDR_BYTES)
}

/// `mos_nic_tx_commit`: make the frame the device's, after `acquire`.
#[no_mangle]
pub unsafe extern "C" fn mos_nic_tx_commit(bytes: usize) -> i32 {
    let device = device();
    let queue = &mut device.queues[1];
    let id = queue.reserved;
    if id < 0 || bytes < 14 || bytes > FRAME_BYTES {
        return -22;
    }
    queue.reserved = -1;
    // The descriptor's length carries the header, which is part of the frame
    // as far as the device is concerned.
    desc_write(
        queue,
        id as usize,
        queue.buffers_bus + (id as usize * BUFFER_BYTES) as u64,
        (HDR_BYTES + bytes) as u32,
        0, // No WRITE flag: the device reads this buffer.
    );
    queue.pending[id as usize] = true;
    avail_push(queue, id as u16);
    0
}

/// `mos_nic_receive`: copy one received frame out, or report none.
///
/// The buffer goes straight back to the device after the copy, because the
/// caller owns the bytes it was given and the ring owns the buffer.
#[no_mangle]
pub unsafe extern "C" fn mos_nic_receive(out: *mut u8, capacity: usize) -> i32 {
    let device = device();
    if !device.ready {
        return -19;
    }
    let queue = &mut device.queues[0];
    let mut budget = QUEUE_MAX;
    while budget > 0 && queue.seen != used_index(queue) {
        budget -= 1;
        let slot = queue.seen as usize % queue.num as usize;
        let at = queue.used.add(4 + slot * 8);
        let id = core::ptr::read_unaligned(at.cast::<u32>()) as u16;
        let length = core::ptr::read_unaligned(at.add(4).cast::<u32>()) as usize;
        queue.seen = queue.seen.wrapping_add(1);
        if id as usize >= queue.num as usize || !queue.pending[id as usize] {
            crate::platform::envelope::mos_net_panic();
        }
        queue.pending[id as usize] = false;
        let buffer = queue.buffers.add(id as usize * BUFFER_BYTES);
        let mut copied = 0i32;
        // A frame is accept-listed only when it is a whole Ethernet frame of a
        // non-GSO, checksum-neutral packet: anything else would need work the
        // stack did not negotiate.
        if length >= HDR_BYTES + 14
            && length <= BUFFER_BYTES
            && length - HDR_BYTES <= capacity
            && buffer.read_volatile() == 0
            && buffer.add(1).read_volatile() == 0
        {
            copied = (length - HDR_BYTES) as i32;
            core::ptr::copy_nonoverlapping(buffer.add(HDR_BYTES), out, copied as usize);
        }
        // Hand the same buffer back, which is what re-arms the queue.
        desc_write(queue, id as usize, queue.buffers_bus + (id as usize * BUFFER_BYTES) as u64,
            BUFFER_BYTES as u32, 2);
        queue.pending[id as usize] = true;
        avail_push(queue, id);
        if copied > 0 {
            return copied;
        }
    }
    0
}

