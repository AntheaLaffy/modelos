// SPDX-License-Identifier: MIT
//! The polled virtio-net device the net stack drives.
//!
//! This is the layer under `platform::net::stack`: that module owns smoltcp
//! and the sockets, and asks this one for frames. Everything here is polled: rings are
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

use crate::platform::{envelope::physical, objects, pci};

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
    held_ring:Option<objects::RamBuffer>,
    held_buffers:Option<objects::RamBuffer>,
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
            held_ring:None,
            held_buffers:None,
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

/// The device's own field offsets into the common configuration, as the
/// virtio spec lays it out: every accessor above names one of these rather
/// than repeating a number.
mod common {
    /// Which feature word the device's features are read from.
    pub const DEVICE_FEATURE_SELECT: usize = 0;
    /// The device's offered features, for the selected word.
    pub const DEVICE_FEATURE: usize = 4;
    /// Which feature word the driver's features are written to.
    pub const GUEST_FEATURE_SELECT: usize = 8;
    /// The features the driver accepts, for the selected word.
    pub const GUEST_FEATURE: usize = 12;
    /// The MSI-X vector for configuration changes; unused, since MSI-X is off.
    pub const MSIX_CONFIG: usize = 16;
    /// How many virtqueues the device has.
    pub const NUM_QUEUES: usize = 18;
    /// The device status byte.
    pub const DEVICE_STATUS: usize = 20;
    /// Which queue the following queue fields address.
    pub const QUEUE_SELECT: usize = 22;
    /// Entries in the selected queue.
    pub const QUEUE_SIZE: usize = 24;
    /// The MSI-X vector for the selected queue; unused.
    pub const QUEUE_MSIX_VECTOR: usize = 26;
    /// Whether the selected queue is live.
    pub const QUEUE_ENABLE: usize = 28;
    /// The queue's notification offset within the notify window.
    pub const QUEUE_NOTIFY_OFF: usize = 30;
    /// The selected queue's descriptor table.
    pub const QUEUE_DESC: usize = 32;
    /// The selected queue's available ring.
    pub const QUEUE_AVAIL: usize = 40;
    /// The selected queue's used ring.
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
    let mut capability = (pci::config_read(bdf, 0x34) >> 0) as u8 & !3;
    let mut guard = 0;
    while capability >= 0x40 && capability != 0xff && guard < 48 {
        guard += 1;
        let id = pci::config_byte(bdf, capability);
        let next = pci::config_byte(bdf, capability + 1) & !3;
        if id == 9 {
            let length = pci::config_byte(bdf, capability + 2);
            let kind = pci::config_byte(bdf, capability + 3);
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
                    bar: pci::config_byte(bdf, capability + 4),
                    offset: pci::config_read(bdf, capability + 8),
                    bytes: pci::config_read(bdf, capability + 12),
                };
                present[index] = true;
                if kind == 2 {
                    if length < 20 {
                        return Err(-22);
                    }
                    device.notify_multiplier = pci::config_read(bdf, capability + 16);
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
        let Some((base, length)) = pci::bar(bdf, wanted.bar) else { return Err(-22) };
        if wanted.offset as u64 > length
            || wanted.bytes as u64 > length - wanted.offset as u64
        {
            return Err(-22);
        }
        mapped[index] = crate::platform::mmio::map_resource(base+wanted.offset as u64,wanted.bytes as u64,crate::platform::mmio::Cache::Uncached)
            .map(|mapping|mapping.pointer()).map_err(|_|-12)?;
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

/// Take the device, negotiate, and bring both queues up.
///
/// The MAC it returns is the device's, which is why `NET_F_MAC` is required:
/// a driver that invented an address would answer to traffic nobody sent it.
pub unsafe fn init(mac: &mut [u8]) -> i32 {
    let device = device();
    if device.ready || !device.common.is_null() {
        return -16;
    }
    let Some(bdf) = pci::find(VIRTIO_VENDOR as u16, NET_MODERN as u16)
        .or_else(|| pci::find(VIRTIO_VENDOR as u16, NET_TRANSITIONAL as u16))
    else {
        return -19;
    };
    device.bdf = bdf;
    // Decode memory and accept DMA, before any BAR is read as an address.
    pci::command(bdf, 0x0003, 0);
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
    for (index, byte) in mac.iter_mut().take(6).enumerate() {
        *byte = core::ptr::read_volatile(device.config.add(index));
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
    if queue.held_ring.is_some()||queue.held_buffers.is_some(){return Err(-16);}
    let held=objects::RamBuffer::allocate(4,RING_BYTES as u64,PAGE).map_err(|_|-12)?;
    let(ring_bus,ring)=(held.physical().address,held.pointer());queue.held_ring=Some(held);
    for at in 0..RING_BYTES {
        ring.add(at).write_volatile(0);
    }
    let buffers = (num as usize * BUFFER_BYTES) as u64;
    let held=objects::RamBuffer::allocate(4,buffers,PAGE).map_err(|_|-12)?;
    let(buffers_bus,buffers)=(held.physical().address,held.pointer());queue.held_buffers=Some(held);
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

/// Publish the batch the owner queued, then ring once.
pub unsafe fn flush() {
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

/// Return the transmit buffers the device finished with.
pub unsafe fn poll() {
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

/// Is there a transmit buffer to write into?
pub unsafe fn tx_ready() -> i32 {
    if !device().ready {
        return 0;
    }
    if device().queues[1].free_count == 0 {
        poll();
    }
    let queue = &device().queues[1];
    (queue.free_count > 0 && queue.reserved < 0) as i32
}

/// One buffer's frame area, past the virtio header.
///
/// The header stays zero because nothing is offloaded, and it is zeroed once
/// at bring-up rather than per frame.
pub unsafe fn tx_acquire(bytes: usize) -> *mut u8 {
    let device = device();
    if bytes < 14 || bytes > FRAME_BYTES || !device.ready {
        return core::ptr::null_mut();
    }
    let queue = &mut device.queues[1];
    if queue.free_count == 0 {
        poll();
    }
    if queue.free_count == 0 || queue.reserved >= 0 {
        return core::ptr::null_mut();
    }
    queue.free_count -= 1;
    let id = queue.free[queue.free_count as usize];
    queue.reserved = id as i32;
    queue.buffers.add(id as usize * BUFFER_BYTES + HDR_BYTES)
}

/// Make the frame the device's, after `acquire`.
pub unsafe fn tx_commit(bytes: usize) -> i32 {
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

/// Copy one received frame out, or report none.
///
/// The buffer goes straight back to the device after the copy, because the
/// caller owns the bytes it was given and the ring owns the buffer.
pub unsafe fn receive(out: &mut [u8]) -> i32 {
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
            && length - HDR_BYTES <= out.len()
            && buffer.read_volatile() == 0
            && buffer.add(1).read_volatile() == 0
        {
            copied = (length - HDR_BYTES) as i32;
            core::ptr::copy_nonoverlapping(buffer.add(HDR_BYTES), out.as_mut_ptr(), copied as usize);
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

