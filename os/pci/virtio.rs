// SPDX-License-Identifier: MIT
//! One polled virtio split-ring transport, shared by every virtio device.
//!
//! The NIC and the model disks are both virtio: the same capability walk, the
//! same common-configuration fields, the same descriptor/available/used
//! rings, the same notify window. This module is that mechanism, and nothing
//! about a device: no header layout, no queue count, no feature bits. A device
//! owns a `Device` and fills in what its own class requires.
//!
//! The transport is polled. MSI-X is off on this platform, so the device
//! signals only through the used ring and the owner makes progress by
//! reaching deadlines, never by waiting on an interrupt.

use crate::platform::objects;
#[cfg(feature = "kernel")]
use crate::pci;

/// One MMIO window a capability names: which BAR, at what offset, how many
/// bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Window {
    pub bar: u8,
    pub offset: u32,
    pub bytes: u32,
}

/// The device's own field offsets into the common configuration, as the
/// virtio spec lays it out: each accessor names one of these rather than
/// repeating a number.
pub mod common {
    /// Which feature word the device's features are read from.
    pub const DEVICE_FEATURE_SELECT: usize = 0;
    /// The device's offered features, for the selected word.
    pub const DEVICE_FEATURE: usize = 4;
    /// Which feature word the driver's features are written to.
    pub const GUEST_FEATURE_SELECT: usize = 8;
    /// The features the driver accepts, for the selected word.
    pub const GUEST_FEATURE: usize = 12;
    /// The MSI-X vector for configuration changes; unused, MSI-X is off.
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

/// The device status byte's bits, in the order the spec requires them.
pub mod status {
    /// The driver has seen the device.
    pub const ACKNOWLEDGE: u8 = 1;
    /// The driver knows how to drive it.
    pub const DRIVER: u8 = 2;
    /// The driver is ready for the device to run.
    pub const DRIVER_OK: u8 = 4;
    /// The driver has finished configuration.
    pub const FEATURES_OK: u8 = 8;
}

/// The descriptor flags the driver sets: the device writes this buffer.
pub const DESC_WRITE: u16 = 2;

/// One split virtqueue. `desc`, `avail` and `used` are CPU addresses into
/// the ring object; `ring_bus` is the device's view of the same bytes.
pub struct Queue {
    pub num: u16,
    desc: *mut u8,
    avail: *mut u8,
    used: *mut u8,
    ring_bus: u64,
    /// Published and consumed available-ring indices, as free-running u16s.
    avail_at: u16,
    seen: u16,
    pub notify: *mut u16,
    pub notify_off: u16,
    /// The word the device's notify window writes for this queue.
    pub queue_index: u16,
    /// The notify multiplier the device's capability declared.
    pub notify_multiplier: u32,
}

impl Queue {
    /// A queue with no descriptors and no window: the state before `setup`.
    pub const fn empty() -> Self {
        Self {
            num: 0,
            desc: core::ptr::null_mut(),
            avail: core::ptr::null_mut(),
            used: core::ptr::null_mut(),
            ring_bus: 0,
            avail_at: 0,
            seen: 0,
            notify: core::ptr::null_mut(),
            notify_off: 0,
            queue_index: 0,
            notify_multiplier: 1,
        }
    }
    /// Whether the queue is live: a device that did not accept it answers no
    /// descriptor, so a caller must check before posting.
    pub fn live(&self) -> bool {
        self.num != 0 && !self.desc.is_null()
    }
    /// The split-ring layout for `num` entries in the object whose device
    /// address is `ring_bus` and whose CPU address is `ring`.
    ///
    /// # Safety
    /// `ring` is the start of a writable object at least
    /// `ring_bytes(num)` long, and `ring_bus` is the same bytes as the device
    /// sees them. The device is reset/unbound and has no live users of these
    /// bytes; binding initializes this ring before device publication.
    pub unsafe fn bind(&mut self, num: u16, ring: *mut u8, ring_bus: u64) {
        // Object allocation grants ownership, not zero-filled RAM. Both
        // device-visible indices/flags and unused descriptors must be fresh
        // before QUEUE_ENABLE/DRIVER_OK; stale avail idx advertises garbage.
        // Clear only this ring, never another queue in the same Object.
        core::ptr::write_bytes(ring, 0, Queue::ring_bytes(num));
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::Release);
        self.num = num;
        self.desc = ring;
        self.avail = ring.add(num as usize * 16);
        // The used ring starts at the first 4 KiB boundary past the available
        // ring's entries and its used-event word, measured from the ring
        // object itself so the layout does not depend on the allocation's
        // base being page aligned. The device's own alignment requirement is
        // met by the object's 4 KiB alignment.
        self.used = ring.add(Queue::used_offset(num));
        self.ring_bus = ring_bus;
        self.avail_at = 0;
        self.seen = 0;
    }
    /// Where the used ring starts, as an offset into the ring object.
    pub const fn used_offset(num: u16) -> usize {
        let desc = num as usize * 16;
        let avail = 6 + num as usize * 2;
        (desc + avail).div_ceil(4096) * 4096
    }
    /// The bytes one queue's rings occupy, including the page the used ring
    /// starts on.
    pub const fn ring_bytes(num: u16) -> usize {
        Queue::used_offset(num) + 6 + num as usize * 8
    }
    /// Publish one descriptor pair and wake the device.
    ///
    /// # Safety
    /// `index` is a descriptor the caller owns, and the buffers it names are
    /// live until the device returns it in the used ring.
    pub unsafe fn submit(&mut self, index: u16, chain: &[(u64, u32, u16)]) -> Result<(), i32> {
        if !self.live() || index >= self.num {
            return Err(-22);
        }
        if chain.is_empty() || chain.len() > self.num as usize {
            return Err(-22);
        }
        for (at, (address, length, flags)) in chain.iter().enumerate() {
            let slot = index as usize + if chain.len() == 1 { 0 } else { at };
            if slot >= self.num as usize {
                return Err(-22);
            }
            let desc = self.desc.add(slot * 16);
            core::ptr::write_unaligned(desc.cast::<u64>(), *address);
            core::ptr::write_unaligned(desc.add(8).cast::<u32>(), *length);
            let flags = if at + 1 < chain.len() {
                // The next descriptor continues the chain.
                *flags | 1
            } else {
                *flags
            };
            core::ptr::write_unaligned(desc.add(12).cast::<u16>(), flags);
            // The device follows the chain by the next field, so a middle
            // descriptor names the one after it.
            let next = if at + 1 < chain.len() {
                (slot + 1) as u16
            } else {
                0
            };
            core::ptr::write_unaligned(desc.add(14).cast::<u16>(), next);
        }
        let slot = (self.avail_at as usize) % self.num as usize;
        core::ptr::write_unaligned(self.avail.add(4 + slot * 2).cast::<u16>(), index);
        self.avail_at = self.avail_at.wrapping_add(1);
        core::arch::asm!("mfence", options(nostack));
        core::ptr::write_unaligned(self.avail.add(2).cast::<u16>(), self.avail_at);
        // The queue's own notify word, at the offset the device declared
        // for it; `notify` is the window's base.
        if !self.notify.is_null() {
            let multiplier = self.notify_multiplier.max(1) as usize;
            let at = (self.notify_off as usize * multiplier) / 2;
            core::ptr::write_volatile(self.notify.add(at), self.queue_index);
        }
        Ok(())
    }
    /// Publish the available index the device reads. `submit` publishes on
    /// every call, so this is for a caller that writes the avail ring itself.
    ///
    /// # Safety
    /// The queue is live and the descriptors it names are already written.
    pub unsafe fn publish(&mut self) {
        core::arch::asm!("mfence", options(nostack));
        core::ptr::write_unaligned(self.avail.add(2).cast::<u16>(), self.avail_at);
    }
    /// The available-ring cursor this queue has published to.
    pub fn avail_index(&self) -> u16 {
        self.avail_at
    }
    /// The used ring's first byte, for a caller that plays the device. The
    /// owner reads completions through `used` and `completion`.
    pub fn used_ring(&self) -> *mut u8 {
        self.used
    }
    /// The device's used-ring index, which is how many descriptors it has
    /// returned since the queue was bound.
    ///
    /// # Safety
    /// The queue is live and the device owns only the used ring it writes.
    pub unsafe fn used(&self) -> u16 {
        core::ptr::read_volatile(self.used.add(2).cast::<u16>())
    }
    /// The descriptor index and written length of the used entry at `at`,
    /// where `at` is the completion's own index: the first completion the
    /// queue consumes is 0, which lives in the entry at `0 % num`.
    ///
    /// # Safety
    /// The device has published completion `at`.
    pub unsafe fn completion(&self, at: u16) -> (u32, u32) {
        let entry = self.used.add(4 + (at as usize % self.num as usize) * 8);
        (
            core::ptr::read_volatile(entry.cast::<u32>()),
            core::ptr::read_volatile(entry.add(4).cast::<u32>()),
        )
    }
    /// How many completions the device has published that the owner has not
    /// consumed yet.
    ///
    /// # Safety
    /// The queue is live; the device writes only the used index.
    pub unsafe fn fresh(&self) -> u16 {
        self.used().wrapping_sub(self.seen)
    }
    /// The next completion, and advance this queue's own cursor past it. The
    /// owner is one core, so one cursor per queue is the whole of the
    /// bookkeeping; a second copy is a second opinion about what the device
    /// has returned.
    ///
    /// # Safety
    /// `fresh()` is nonzero.
    pub unsafe fn consume(&mut self) -> (u32, u32) {
        let completion = self.completion(self.seen);
        self.seen = self.seen.wrapping_add(1);
        completion
    }
    /// The used index the device has published, for a caller that drives the
    /// device itself in a test.
    pub fn used_at(&self) -> u16 {
        self.used_index()
    }
    fn used_index(&self) -> u16 {
        // Safety: the queue is live; the device writes only this halfword.
        unsafe { core::ptr::read_volatile(self.used.add(2).cast::<u16>()) }
    }
}

/// One virtio device's register windows, after its capabilities are mapped.
pub struct Device {
    /// The common-configuration window: feature bits, status, queue setup.
    pub common: *mut u8,
    /// The notification window, which takes a queue index per write.
    pub notify: *mut u16,
    /// Bytes of the notification window this device maps.
    pub notify_bytes: u32,
    /// The stride between queue notifications in that window.
    pub notify_multiplier: u32,
    /// The device-specific configuration window.
    pub config: *mut u8,
    /// Bytes of that window the device maps.
    pub config_bytes: u32,
    /// The device's bus/device/function address, as PCI reported it.
    pub bdf: u32,
    /// True once the status handshake completed and features were negotiated.
    pub ready: bool,
}

impl Device {
    /// A driver never mapped: no BARs, not ready. It is the state a caller
    /// starts from, so a device that failed to come up is still inspectable.
    pub const fn empty() -> Self {
        Self {
            common: core::ptr::null_mut(),
            notify: core::ptr::null_mut(),
            notify_bytes: 0,
            notify_multiplier: 0,
            config: core::ptr::null_mut(),
            config_bytes: 0,
            bdf: 0,
            ready: false,
        }
    }
    /// Whether the windows are mapped: a device that is not live answers no
    /// register read.
    pub fn live(&self) -> bool {
        !self.common.is_null() && !self.notify.is_null()
    }
}

/// Walk a function's vendor capabilities and map the three every virtio
/// device has: common configuration, notify, and device configuration.
///
/// # Safety
/// The function's BARs are the firmware's and stay mapped for the device's
/// life; this is called once, on the owner core, before the device runs.
#[cfg(feature = "kernel")]
pub unsafe fn map_capabilities(bdf: u32, device: &mut Device) -> Result<(), i32> {
    let mut window = [Window::default(); 3];
    let mut present = [false; 3];
    let mut capability = pci::config_read(bdf, 0x34) as u8 & !3;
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
        let Some((base, length)) = pci::bar(bdf, wanted.bar) else {
            return Err(-22);
        };
        if wanted.offset as u64 > length || wanted.bytes as u64 > length - wanted.offset as u64 {
            return Err(-22);
        }
        mapped[index] = crate::platform::mmio::map_resource(
            base + wanted.offset as u64,
            wanted.bytes as u64,
            crate::platform::mmio::Cache::Uncached,
        )
        .map(|mapping| mapping.pointer())
        .map_err(|_| -12)?;
        if mapped[index].is_null() {
            return Err(-12);
        }
    }
    if window[0].bytes < 56 {
        return Err(-22);
    }
    device.common = mapped[0];
    device.notify = mapped[1].cast::<u16>();
    device.notify_bytes = window[1].bytes;
    device.config = mapped[2];
    device.config_bytes = window[2].bytes;
    device.bdf = bdf;
    Ok(())
}

/// The common configuration, one accessor per field width.
pub mod registers {
    /// # Safety
    /// `common` is a mapped common-configuration window.
    pub unsafe fn read16(common: *mut u8, offset: usize) -> u16 {
        core::ptr::read_volatile(common.add(offset).cast::<u16>())
    }
    /// # Safety
    /// `common` is a mapped common-configuration window.
    pub unsafe fn write16(common: *mut u8, offset: usize, value: u16) {
        core::ptr::write_volatile(common.add(offset).cast::<u16>(), value)
    }
    /// # Safety
    /// `common` is a mapped common-configuration window.
    pub unsafe fn read32(common: *mut u8, offset: usize) -> u32 {
        core::ptr::read_volatile(common.add(offset).cast::<u32>())
    }
    /// # Safety
    /// `common` is a mapped common-configuration window.
    pub unsafe fn write32(common: *mut u8, offset: usize, value: u32) {
        core::ptr::write_volatile(common.add(offset).cast::<u32>(), value)
    }
    /// # Safety
    /// `common` is a mapped common-configuration window.
    pub unsafe fn write8(common: *mut u8, offset: usize, value: u8) {
        core::ptr::write_volatile(common.add(offset), value)
    }
    /// # Safety
    /// `common` is a mapped common-configuration window.
    pub unsafe fn read8(common: *mut u8, offset: usize) -> u8 {
        core::ptr::read_volatile(common.add(offset))
    }
}

/// Reset the device to zero, then acknowledge it, as the spec's init order
/// requires: a driver that skipped the reset would inherit firmware state.
///
/// # Safety
/// `device` is live and nothing else is driving it.
pub unsafe fn reset(device: &mut Device) {
    registers::write8(device.common, common::DEVICE_STATUS, 0);
    let mut guard = 0;
    while registers::read8(device.common, common::DEVICE_STATUS) != 0 && guard < 10_000 {
        guard += 1;
        core::hint::spin_loop();
    }
    registers::write8(device.common, common::DEVICE_STATUS, status::ACKNOWLEDGE);
    registers::write8(
        device.common,
        common::DEVICE_STATUS,
        status::ACKNOWLEDGE | status::DRIVER,
    );
}

/// The features the device offers in one word.
///
/// # Safety
/// `device` is live and has been reset.
pub unsafe fn device_features(device: &Device, word: u32) -> u32 {
    registers::write32(device.common, common::DEVICE_FEATURE_SELECT, word);
    registers::read32(device.common, common::DEVICE_FEATURE)
}

/// The features the driver accepts in one word.
///
/// The driver may only accept features the device offered: a device clears
/// `FEATURES_OK` when it is asked for one it does not have.
///
/// # Safety
/// `device` is live and has been reset.
pub unsafe fn set_driver_features(device: &Device, word: u32, bits: u32) {
    registers::write32(device.common, common::GUEST_FEATURE_SELECT, word);
    registers::write32(device.common, common::GUEST_FEATURE, bits);
}

/// How many virtqueues the device has.
///
/// # Safety
/// `device` is live and has been reset.
pub unsafe fn queue_count(device: &Device) -> u16 {
    registers::read16(device.common, common::NUM_QUEUES)
}

/// Bind one queue: select it, take its size, and publish the ring object's
/// device addresses for the split-ring layout `Queue::bind` computes.
///
/// Returns the entries the device accepted, and refuses a queue too small to
/// hold one descriptor per owned buffer.
///
/// # Safety
/// The caller's `maximum_entries` matches its retained per-entry buffers.
/// `ring`'s object stays live for the device's life, and `queue` is only
/// used through this binding.
pub unsafe fn bind_queue(
    device: &Device,
    index: u16,
    maximum_entries: u16,
    ring: &objects::RamBuffer,
    queue: &mut Queue,
) -> Result<u16, i32> {
    bind_queue_at(device, index, maximum_entries, ring, 0, queue)
}

/// Bind one split ring in a disjoint region of the caller's charged Object.
/// # Safety
/// As for `bind_queue`; every live ring has a distinct, aligned extent and
/// the whole Object stays pinned through device drainage or reset.
pub unsafe fn bind_queue_at(
    device: &Device, index: u16, maximum_entries: u16,
    ring: &objects::RamBuffer, offset: u64, queue: &mut Queue,
) -> Result<u16, i32> {
    registers::write16(device.common, common::QUEUE_SELECT, index);
    let offered = registers::read16(device.common, common::QUEUE_SIZE);
    if offered == 0 {
        return Err(-19);
    }
    let num = offered.min(maximum_entries);
    if num < 2 || offset & 4095 != 0 || offset.checked_add(Queue::ring_bytes(num) as u64)
        .is_none_or(|end| end > ring.physical().bytes) {
        return Err(-22);
    }
    let base = ring.physical().address.checked_add(offset).ok_or(-22)?;
    let pointer = ring.pointer().add(usize::try_from(offset).map_err(|_| -22)?);
    queue.bind(num, pointer, base);
    queue.queue_index = index;
    queue.notify_multiplier = device.notify_multiplier;
    queue.notify = device.notify;
    let offset = registers::read16(device.common, common::QUEUE_NOTIFY_OFF);
    queue.notify_off = offset;
    // The ring object is one allocation, so each ring's device address is
    // its CPU offset from the object's start plus the object's base.
    let at = |ring_at: *mut u8| base + (ring_at as usize - pointer as usize) as u64;
    let desc = at(queue.desc);
    let avail = at(queue.avail);
    let used = at(queue.used);
    registers::write16(device.common, common::QUEUE_SIZE, num);
    registers::write32(device.common, common::QUEUE_DESC, desc as u32);
    registers::write32(device.common, common::QUEUE_DESC + 4, (desc >> 32) as u32);
    registers::write32(device.common, common::QUEUE_AVAIL, avail as u32);
    registers::write32(device.common, common::QUEUE_AVAIL + 4, (avail >> 32) as u32);
    registers::write32(device.common, common::QUEUE_USED, used as u32);
    registers::write32(device.common, common::QUEUE_USED + 4, (used >> 32) as u32);
    registers::write16(device.common, common::QUEUE_ENABLE, 1);
    Ok(num)
}

/// Set `FEATURES_OK` and confirm the device kept it: a device that clears it
/// does not understand the feature set and must not be driven.
///
/// # Safety
/// `device` is live, after the driver's features are written.
pub unsafe fn features_ok(device: &Device) -> Result<(), i32> {
    let mut bits = registers::read8(device.common, common::DEVICE_STATUS);
    bits |= status::FEATURES_OK;
    registers::write8(device.common, common::DEVICE_STATUS, bits);
    if registers::read8(device.common, common::DEVICE_STATUS) & status::FEATURES_OK == 0 {
        return Err(-22);
    }
    Ok(())
}

/// Announce that the driver is ready for the device to run.
///
/// # Safety
/// Every queue the driver will use is bound and its own buffers are live.
pub unsafe fn driver_ok(device: &mut Device) {
    let mut bits = registers::read8(device.common, common::DEVICE_STATUS);
    bits |= status::DRIVER_OK;
    registers::write8(device.common, common::DEVICE_STATUS, bits);
    device.ready = true;
}

/// Read the device's configuration space, bounded by the window it declared.
///
/// # Safety
/// `device` is live, and `offset + out.len()` is inside the window.
pub unsafe fn read_config(device: &Device, offset: u32, out: &mut [u8]) -> Result<(), i32> {
    if device.config.is_null()
        || offset as u64 + out.len() as u64 > device.config_bytes as u64
    {
        return Err(-22);
    }
    core::ptr::copy_nonoverlapping(device.config.add(offset as usize), out.as_mut_ptr(), out.len());
    Ok(())
}

/// Write the queue's notify word: the one action that makes the device look.
///
/// # Safety
/// `notify` is the device's notify window and `offset` is the queue's own.
pub unsafe fn notify(device: &Device, offset: u16, queue: u16) {
    if device.notify.is_null() {
        return;
    }
    let multiplier = device.notify_multiplier.max(1) as usize;
    let at = (offset as usize * multiplier) / 2;
    core::ptr::write_volatile(device.notify.add(at), queue);
}

#[cfg(test)]
mod tests;