// SPDX-License-Identifier: MIT
//! The polled virtio-net device the net stack drives.
//!
//! This is the layer under `crate::net::stack`: that module owns smoltcp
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

use crate::pci::virtio;
use crate::{pci, platform::objects, Error};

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
const PAGE: u64 = 4096;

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

/// The device-class state a queue carries on top of the shared transport:
/// the buffers, who owns each one, and the transmit free list.
struct Nic {
    queue: virtio::Queue,
    held_ring: Option<objects::RamBuffer>,
    held_buffers: Option<objects::RamBuffer>,
    buffers: *mut u8,
    buffers_bus: u64,
    /// Owned by the device right now, indexed by descriptor.
    pending: [bool; QUEUE_MAX],
    free_count: u16,
    free: [u16; QUEUE_MAX],
    reserved: i32,
}

impl Nic {
    const fn empty() -> Self {
        Self {
            queue: virtio::Queue::empty(),
            held_ring: None,
            held_buffers: None,
            buffers: core::ptr::null_mut(),
            buffers_bus: 0,
            pending: [false; QUEUE_MAX],
            free_count: 0,
            free: [0; QUEUE_MAX],
            reserved: -1,
        }
    }
}

/// The device: the shared transport's windows, plus the two queues' rings.
struct Device {
    transport: virtio::Device,
    queues: [Nic; 2],
}

impl Device {
    const fn empty() -> Self {
        Self {
            transport: virtio::Device::empty(),
            queues: [Nic::empty(), Nic::empty()],
        }
    }
}

static mut DEVICE: Device = Device::empty();

/// The device's own view. Only the owner core reaches these, which is the
/// whole of the synchronization: every call is made from the one owner loop.
unsafe fn device() -> &'static mut Device {
    &mut *core::ptr::addr_of_mut!(DEVICE)
}

/// Take the device, negotiate, and bring both queues up.
///
/// The MAC it returns is the device's, which is why `NET_F_MAC` is required:
/// a driver that invented an address would answer to traffic nobody sent it.
///
/// The failures are the crate's own classes (`os::Error`), not errno: no C
/// caller sees this. `net::bring_up` is where the errno the boot log prints
/// is formed.
pub unsafe fn init(mac: &mut [u8]) -> Result<(), Error> {
    let device = device();
    if device.transport.ready || !device.transport.common.is_null() {
        return Err(Error::State);
    }
    let Some(bdf) = pci::find(VIRTIO_VENDOR as u16, NET_MODERN as u16)
        .or_else(|| pci::find(VIRTIO_VENDOR as u16, NET_TRANSITIONAL as u16))
    else {
        return Err(Error::Invalid);
    };
    device.transport.bdf = bdf;
    // Decode memory and accept DMA, before any BAR is read as an address.
    pci::command(bdf, 0x0003, 0);
    virtio::map_capabilities(bdf, &mut device.transport).map_err(|_| Error::Engine)?;
    let transport = &mut device.transport;
    let common = transport.common;
    // Reset, and require the device to report that it finished.
    virtio::registers::write8(common, virtio::common::DEVICE_STATUS, 0);
    let mut retry = 0;
    while virtio::registers::read8(common, virtio::common::DEVICE_STATUS) != 0 {
        if retry == 1000 {
            // It never reported the reset finished: uncertain, not a refusal.
            return Err(Error::Quarantined);
        }
        retry += 1;
        for _ in 0..1000 {
            core::arch::asm!("pause", options(nomem, nostack));
        }
    }
    virtio::registers::write8(
        common,
        virtio::common::DEVICE_STATUS,
        virtio::status::ACKNOWLEDGE | virtio::status::DRIVER,
    );
    // The two features this driver requires, and nothing else.
    virtio::registers::write32(common, virtio::common::DEVICE_FEATURE_SELECT, 0);
    let low = virtio::registers::read32(common, virtio::common::DEVICE_FEATURE);
    virtio::registers::write32(common, virtio::common::DEVICE_FEATURE_SELECT, 1);
    let high = virtio::registers::read32(common, virtio::common::DEVICE_FEATURE);
    if low & NET_F_MAC == 0 || high & VERSION_1 == 0 {
        return Err(Error::Invalid);
    }
    virtio::registers::write32(common, virtio::common::GUEST_FEATURE_SELECT, 0);
    virtio::registers::write32(common, virtio::common::GUEST_FEATURE, NET_F_MAC);
    virtio::registers::write32(common, virtio::common::GUEST_FEATURE_SELECT, 1);
    virtio::registers::write32(common, virtio::common::GUEST_FEATURE, VERSION_1);
    virtio::registers::write16(common, virtio::common::MSIX_CONFIG, NO_VECTOR);
    virtio::features_ok(transport).map_err(|_| Error::Engine)?;
    if virtio::queue_count(transport) < 2 {
        return Err(Error::Invalid);
    }
    // The device's own address, which is the only one it answers to.
    for (index, byte) in mac.iter_mut().take(6).enumerate() {
        *byte = core::ptr::read_volatile(transport.config.add(index));
    }
    for index in 0..2u16 {
        init_one(device, index)?;
    }
    virtio::driver_ok(&mut device.transport);
    // The receive queue is armed before the device is told it may send, so the
    // first frame arrives into a buffer that is already published.
    kick(device, 0);
    Ok(())
}

/// One queue: hand it ring and buffer objects, bind it, and arm its buffers.
unsafe fn init_one(device: &mut Device, index: u16) -> Result<(), Error> {
    let nic = &mut device.queues[index as usize];
    if nic.held_ring.is_some() || nic.held_buffers.is_some() {
        return Err(Error::State);
    }
    let held =
        objects::RamBuffer::allocate(4, RING_BYTES as u64, PAGE).map_err(|_| Error::Capacity)?;
    let ring = held.pointer();
    for at in 0..RING_BYTES {
        ring.add(at).write_volatile(0);
    }
    nic.held_ring = Some(held);
    // Bind first: the device's accepted size decides how many buffers exist.
    let num = virtio::bind_queue(
        &device.transport,
        index,
        QUEUE_MAX as u16,
        nic.held_ring.as_ref().unwrap(),
        &mut nic.queue,
    )
    .map_err(|_| Error::Engine)?;
    // The receive ring is only as large as the device accepted.
    let buffer_bytes = num as usize * BUFFER_BYTES;
    let held =
        objects::RamBuffer::allocate(4, buffer_bytes as u64, PAGE).map_err(|_| Error::Capacity)?;
    let buffers = held.pointer();
    for at in 0..buffer_bytes {
        buffers.add(at).write_volatile(0);
    }
    nic.buffers = buffers;
    nic.buffers_bus = held.physical().address;
    nic.held_buffers = Some(held);
    for entry in 0..num as usize {
        if index == 0 {
            // Receive: the device owns every buffer from the start. Each is
            // published as its own one-descriptor chain.
            nic.pending[entry] = true;
            let address = nic.buffers_bus + (entry * BUFFER_BYTES) as u64;
            nic.queue
                .submit(
                    entry as u16,
                    &[(address, BUFFER_BYTES as u32, virtio::DESC_WRITE)],
                )
                .map_err(|_| Error::Engine)?;
        } else {
            nic.free[entry] = entry as u16;
            nic.free_count += 1;
        }
    }
    Ok(())
}

/// Ring the device's doorbell for one queue.
unsafe fn kick(device: &mut Device, index: usize) {
    let nic = &device.queues[index];
    virtio::notify(&device.transport, nic.queue.notify_off, index as u16);
}

/// Publish what the owner queued. The shared transport publishes and rings
/// the doorbell on each submit, so there is no batch left to hand over; the
/// name stays because the stack calls it once per pass and a device that did
/// defer would need it.
pub unsafe fn flush() {}

/// Return the transmit buffers the device finished with.
pub unsafe fn poll() {
    let device = device();
    if !device.transport.ready {
        return;
    }
    let nic = &mut device.queues[1];
    let mut budget = QUEUE_MAX;
    while budget > 0 && nic.queue.fresh() != 0 {
        budget -= 1;
        let (id, _) = nic.queue.consume();
        let id = id as usize;
        if id >= nic.queue.num as usize || !nic.pending[id] {
            // A completion for a descriptor this driver never published means
            // the ring is no longer shared; stop rather than recycle it.
            crate::platform::envelope::mos_net_panic();
        }
        nic.pending[id] = false;
        nic.free[nic.free_count as usize] = id as u16;
        nic.free_count += 1;
    }
}

/// Is there a transmit buffer to write into?
pub unsafe fn tx_ready() -> i32 {
    if !device().transport.ready {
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
    if bytes < 14 || bytes > FRAME_BYTES || !device.transport.ready {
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
    // as far as the device is concerned. No WRITE flag: the device reads it.
    let address = queue.buffers_bus + (id as usize * BUFFER_BYTES) as u64;
    if queue
        .queue
        .submit(id as u16, &[(address, (HDR_BYTES + bytes) as u32, 0)])
        .is_err()
    {
        return -5;
    }
    queue.pending[id as usize] = true;
    0
}

/// Copy one received frame out, or report none.
///
/// The buffer goes straight back to the device after the copy, because the
/// caller owns the bytes it was given and the ring owns the buffer.
pub unsafe fn receive(out: &mut [u8]) -> i32 {
    let device = device();
    if !device.transport.ready {
        return -19;
    }
    let queue = &mut device.queues[0];
    let mut budget = QUEUE_MAX;
    while budget > 0 && queue.queue.fresh() != 0 {
        budget -= 1;
        let (id, length) = queue.queue.consume();
        let (id, length) = (id as usize, length as usize);
        if id >= queue.queue.num as usize || !queue.pending[id] {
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
            core::ptr::copy_nonoverlapping(
                buffer.add(HDR_BYTES),
                out.as_mut_ptr(),
                copied as usize,
            );
        }
        // Hand the same buffer back, which is what re-arms the queue.
        let address = queue.buffers_bus + (id * BUFFER_BYTES) as u64;
        if queue
            .queue
            .submit(
                id as u16,
                &[(address, BUFFER_BYTES as u32, virtio::DESC_WRITE)],
            )
            .is_err()
        {
            crate::platform::envelope::mos_net_panic();
        }
        queue.pending[id] = true;
        if copied > 0 {
            return copied;
        }
    }
    0
}
