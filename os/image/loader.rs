// SPDX-License-Identifier: MIT
//! Polled Image activation over the existing allocator, disk and Tensor ports.
//! Unknown ownership retains the complete Image; no failure frees live backing.
use super::{
    directory::Directory,
    tensors::{self, Source},
};
use core::{
    ffi::{c_char, c_void},
    mem::size_of,
    ptr, slice,
};
use crate::memory::ObjectId;
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Resident {
    object: ObjectId,
    allocated: u32,
    tier: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Mapping {
    lease: u64,
    ticket: u64,
}
#[repr(C)]
pub struct Extent {
    logical: u64,
    physical: u64,
    bytes: u64,
}

type Find = unsafe extern "C" fn(*mut u32) -> i32;
type Location = unsafe extern "C" fn(u32, *mut u64, *mut u64) -> i32;
type SourcePoll = unsafe extern "C" fn(u32) -> i32;
type Acquire = unsafe extern "C" fn(u32, *mut ObjectId, *mut u64) -> i32;
type Allocate = unsafe extern "C" fn(u32, u64, u64, *mut ObjectId) -> i32;
type Address = unsafe extern "C" fn(ObjectId, u64) -> *mut c_void;
type Free = unsafe extern "C" fn(ObjectId) -> i32;
type ObjectLocation = unsafe extern "C" fn(ObjectId, *mut u64, *mut u64, *mut u32) -> i32;
type Name = unsafe extern "C" fn(u32) -> *const c_char;
type SourceView = unsafe extern "C" fn(*const c_void, u64, *mut u64, *mut u64, *mut *const Extent, *mut u32) -> i32;
type Open = unsafe extern "C" fn(*const c_char, *mut *mut c_void) -> i32;
type DiskBytes = unsafe extern "C" fn(*mut c_void) -> u64;
type Close = unsafe extern "C" fn(*mut c_void);
type Bind = unsafe extern "C" fn(*mut c_void, u32, *const Extent, u32) -> i32;
type DataStart = unsafe extern "C" fn(
    *mut c_void,
    *const Source,
    *const c_void,
    u64,
    u32,
    *mut Resident,
    u32,
    *mut Mapping,
    u32,
) -> i32;
type DataPoll = unsafe extern "C" fn(*mut c_void) -> i32;
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Ports {
    source_find: Option<Find>,
    source_location: Option<Location>,
    restore_post: Option<SourcePoll>,
    restore_poll: Option<SourcePoll>,
    acquire: Option<Acquire>,
    put: Option<SourcePoll>,
    release: Option<SourcePoll>,
    allocate: Option<Allocate>,
    address: Option<Address>,
    free: Option<Free>,
    object_location: Option<ObjectLocation>,
    source_name: Option<Name>,
    source_view: Option<SourceView>,
    disk_open: Option<Open>,
    disk_bytes: Option<DiskBytes>,
    disk_close: Option<Close>,
    bind_view: Option<Bind>,
    unbind_view: Option<SourcePoll>,
    data_start: Option<DataStart>,
    data_poll: Option<DataPoll>,
    data_retire: Option<DataPoll>,
    data_bytes: u64,
    bank_stride: u32,
    map_stride: u32,
    source_index: u32,
    scratch_slot: u32,
}
struct Image {
    owner: ObjectId,
    raw_object: ObjectId,
    tables: ObjectId,
    ports: Ports,
    source: Source,
    disk: *mut c_void,
    raw: *const c_void,
    raw_bytes: u64,
    data: *mut c_void,
    banks: *mut Resident,
    maps: *mut Mapping,
    slot: u32,
    phase: u32,
    error: i32,
    borrowed: bool,
    bound: bool,
    tables_held: bool,
    data_started: bool,
    data_retired: bool,
    source_released: bool,
    source_used: bool,
}
fn zero(rc: i32) -> Result<(), i32> {
    if rc == 0 {
        Ok(())
    } else {
        Err(if rc < 0 { rc } else { -5 })
    }
}
fn fence(rc: i32) -> Result<bool, i32> {
    match rc {
        0 => Ok(false),
        1 => Ok(true),
        n => Err(if n < 0 { n } else { -5 }),
    }
}
impl Image {
    unsafe fn poll(&mut self) -> Result<i32, i32> {
        let p = self.ports;
        match self.phase {
            1 => {
                let mut physical = 0;
                let mut bytes = 0;
                if p.source_location.ok_or(-95)?(self.slot, &mut physical, &mut bytes) == 0 {
                    zero(p.acquire.ok_or(-95)?(
                        self.slot,
                        &mut self.raw_object,
                        &mut self.raw_bytes,
                    ))?;
                    self.borrowed = true;
                    self.source_used = true;
                    self.raw = p.address.ok_or(-95)?(self.raw_object, self.raw_bytes);
                    if self.raw.is_null() || self.raw_bytes > isize::MAX as u64 {
                        return Err(-22);
                    }
                    self.phase = 3;
                    return Ok(0);
                }
                let rc = p.restore_post.ok_or(-95)?(self.slot);
                if rc == -16 || rc == -11 {
                    return Ok(0);
                }
                self.source_used = true;
                zero(rc)?;
                self.phase = 2;
                Ok(0)
            }
            2 => {
                if !fence(p.restore_poll.ok_or(-95)?(self.slot))? {
                    return Ok(0);
                }
                self.phase = 1;
                Ok(0)
            }
            3 => {
                // Programs have consumed the earlier raw-only view. Allocate
                // exact-count metadata before opening the Expert source.
                if !self.tables_held {
                    let image = Directory::parse(slice::from_raw_parts(
                        self.raw.cast(),
                        self.raw_bytes as usize,
                    ))?;
                    let binding = tensors::workspace(
                        image.tensors.source()?,
                        p.data_bytes,
                        p.bank_stride,
                        p.map_stride,
                    )?;
                    zero(p.allocate.ok_or(-95)?(
                        4,
                        binding.bytes,
                        64,
                        &mut self.tables,
                    ))?;
                    self.tables_held = true;
                    self.source = binding.source;
                    self.data = p.address.ok_or(-95)?(self.tables, binding.bytes);
                    if self.data.is_null() {
                        return Err(-22);
                    }
                    ptr::write_bytes(self.data.cast::<u8>(), 0, binding.bytes as usize);
                    self.banks = self
                        .data
                        .cast::<u8>()
                        .add(binding.banks_offset as usize)
                        .cast();
                    self.maps = self
                        .data
                        .cast::<u8>()
                        .add(binding.maps_offset as usize)
                        .cast();
                }
                if self.disk.is_null() {
                    let name = p.source_name.ok_or(-95)?(self.slot);
                    if name.is_null() {
                        return Err(-19);
                    }
                    zero(p.disk_open.ok_or(-95)?(name, &mut self.disk))?;
                }
                let mut capacity = 0;
                let mut logical = 0;
                let mut extents = ptr::null();
                let mut count = 0;
                zero(p.source_view.ok_or(-95)?(
                    self.raw,
                    self.raw_bytes,
                    &mut capacity,
                    &mut logical,
                    &mut extents,
                    &mut count,
                ))?;
                if p.disk_bytes.ok_or(-95)?(self.disk) != capacity
                    || logical != self.source.pack_bytes
                {
                    return Err(-22);
                }
                let rc = p.bind_view.ok_or(-95)?(self.disk, p.source_index, extents, count);
                if rc == -16 || rc == -11 {
                    return Ok(0);
                }
                zero(rc)?;
                self.bound = true;
                self.phase = 4;
                Ok(0)
            }
            4 => {
                zero(p.data_start.ok_or(-95)?(
                    self.data,
                    &self.source,
                    self.raw,
                    self.raw_bytes,
                    p.scratch_slot,
                    self.banks,
                    self.source.count,
                    self.maps,
                    self.source.maps,
                ))?;
                self.data_started = true;
                self.phase = 5;
                Ok(0)
            }
            5 => {
                if !fence(p.data_poll.ok_or(-95)?(self.data))? {
                    return Ok(0);
                }
                self.phase = 6;
                Ok(1)
            }
            6 => Ok(1),
            _ => Err(-16),
        }
    }
    unsafe fn memory(&self) -> Result<[u64; 2], i32> {
        if self.phase != 6 || self.error != 0 {
            return Err(-22);
        }
        let mut out = [0u64; 2];
        let location = self.ports.object_location.ok_or(-95)?;
        let mut add = |id: ObjectId| -> Result<(), i32> {
            let mut physical = 0;
            let mut bytes = 0;
            let mut tier = 0;
            zero(location(id, &mut physical, &mut bytes, &mut tier))?;
            if tier > 1 {
                return Err(-22);
            }
            out[tier as usize] = out[tier as usize].checked_add(bytes).ok_or(-22)?;
            Ok(())
        };
        add(self.owner)?;
        add(self.raw_object)?;
        if self.tables_held {
            add(self.tables)?;
        }
        for i in 0..self.source.count {
            let bank = *self.banks.add(i as usize);
            if bank.allocated == 0 {
                return Err(-16);
            }
            add(bank.object)?;
        }
        Ok(out)
    }
    unsafe fn retire(&mut self) -> Result<i32, i32> {
        if self.phase == 2 {
            return Err(-16);
        }
        let p = self.ports;
        self.phase = 7;
        if self.data_started && !self.data_retired {
            if !fence(p.data_retire.ok_or(-95)?(self.data))? {
                return Ok(0);
            }
            self.data_retired = true;
        }
        if self.tables_held {
            zero(p.free.ok_or(-95)?(self.tables))?;
            self.tables_held = false;
            self.data = ptr::null_mut();
        }
        if self.bound {
            let rc = p.unbind_view.ok_or(-95)?(p.source_index);
            if rc == -16 {
                return Ok(0);
            }
            zero(rc)?;
            self.bound = false;
        }
        if !self.disk.is_null() {
            p.disk_close.ok_or(-95)?(self.disk);
            self.disk = ptr::null_mut();
        }
        if self.borrowed {
            zero(p.put.ok_or(-95)?(self.slot))?;
            self.borrowed = false;
        }
        if self.source_used && !self.source_released {
            zero(p.release.ok_or(-95)?(self.slot))?;
            self.source_released = true;
        }
        Ok(1)
    }
}
/// # Safety
/// Ports are the serialized owner's valid allocator/transport/component ABI.
/// Allocator success supplies stable RAM writable through address(); callbacks
/// retain accepted work. out is disjoint and initially null.
#[no_mangle]
pub unsafe extern "C" fn mos_image_activation_post(
    ports: *const Ports,
    out: *mut *mut c_void,
) -> i32 {
    if ports.is_null() || out.is_null() || !(*out).is_null() {
        return -22;
    }
    let p = *ports;
    if p.data_bytes == 0
        || p.data_bytes > isize::MAX as u64
        || p.bank_stride != size_of::<Resident>() as u32
        || p.map_stride != size_of::<Mapping>() as u32
    {
        return -22;
    }
    let Some(find) = p.source_find else {
        return -95;
    };
    let mut slot = 0;
    let rc = find(&mut slot);
    if rc != 0 {
        return rc;
    }
    let (Some(allocate), Some(address), Some(free)) = (p.allocate, p.address, p.free) else {
        return -95;
    };
    let mut owner = ObjectId { namespace: 0, slot: 0, generation: 0 };
    let rc = allocate(4, size_of::<Image>() as u64, 64, &mut owner);
    if rc != 0 {
        return rc;
    }
    let image = address(owner, size_of::<Image>() as u64).cast::<Image>();
    if image.is_null() || image as usize % core::mem::align_of::<Image>() != 0 {
        let drop = free(owner);
        return if drop != 0 { drop } else { -22 };
    }
    ptr::write_bytes(image.cast::<u8>(), 0, size_of::<Image>());
    (*image).owner = owner;
    (*image).ports = p;
    (*image).slot = slot;
    (*image).phase = 1;
    out.write(image.cast());
    0
}
/// # Safety
/// image is the live post result, exclusively held by the owner through retire.
#[no_mangle]
pub unsafe extern "C" fn mos_image_activation_poll(image: *mut c_void) -> i32 {
    let Some(image) = image.cast::<Image>().as_mut() else {
        return -22;
    };
    if image.error != 0 {
        return image.error;
    }
    match image.poll() {
        Ok(rc) => rc,
        Err(error) => {
            image.error = error;
            error
        }
    }
}
/// # Safety
/// Outputs name disjoint writable ABI slots. The view borrows Image backing;
/// before Tensor initialization only raw is published, with data=null.
#[no_mangle]
pub unsafe extern "C" fn mos_image_activation_view(
    image: *mut c_void,
    data: *mut *mut c_void,
    raw: *mut *const c_void,
    bytes: *mut u64,
) -> i32 {
    if image.is_null() || data.is_null() || raw.is_null() || bytes.is_null() {
        return -22;
    }
    let image = &*image.cast::<Image>();
    if (image.phase != 3 && image.phase != 6) || image.error != 0 {
        return -16;
    }
    data.write(if image.phase == 6 {
        image.data
    } else {
        ptr::null_mut()
    });
    raw.write(image.raw);
    bytes.write(image.raw_bytes);
    0
}
/// # Safety
/// out has two writable u64 words, disjoint from the live Image.
#[no_mangle]
pub unsafe extern "C" fn mos_image_activation_memory(image: *mut c_void, out: *mut u64) -> i32 {
    if image.is_null() || out.is_null() {
        return -22;
    }
    match (&*image.cast::<Image>()).memory() {
        Ok(bytes) => {
            ptr::copy_nonoverlapping(bytes.as_ptr(), out, 2);
            0
        }
        Err(e) => e,
    }
}
/// # Safety
/// No caller may use image after return1. Pending/error retains the complete
/// owner and every resource whose fence/release has not completed.
#[no_mangle]
pub unsafe extern "C" fn mos_image_activation_retire(image: *mut c_void) -> i32 {
    if image.is_null() {
        return -22;
    }
    let state = image.cast::<Image>();
    let result = (&mut *state).retire();
    match result {
        Ok(1) => {
            let owner = (*state).owner;
            let Some(free) = (*state).ports.free else {
                return -95;
            };
            let rc = free(owner);
            if rc == 0 {
                1
            } else {
                rc
            }
        }
        Ok(rc) => rc,
        Err(error) => error,
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn component_and_port_abi_sizes_are_explicit() {
        assert_eq!(size_of::<ObjectId>(), 16);
        assert_eq!(size_of::<Resident>(), 24);
        assert_eq!(size_of::<Mapping>(), 16);
        assert_eq!(size_of::<Extent>(), 24);
        assert_eq!(size_of::<Ports>(), 192);
    }
}
