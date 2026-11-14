// SPDX-License-Identifier: MIT
//! Bounded materialization of an admitted disk's original Program bytes.
//! The selected transport and staging object remain borrowed through failure.
use super::{ModelHeader, Read, INVALID};
use core::{ffi::c_void, mem::size_of, ptr, slice};

#[repr(C)]
pub struct PayloadReader {
    cursor: u64,
}

#[no_mangle]
pub unsafe extern "C" fn mos_image_payload_poll(
    state: *mut PayloadReader,
    reader: *mut c_void,
    expected: *const ModelHeader,
    ram: *mut u8,
    capacity: u64,
    read: Option<Read>,
) -> i32 {
    if state.is_null() || reader.is_null() || expected.is_null() || ram.is_null() || read.is_none()
    {
        return INVALID;
    }
    let header = ptr::read_unaligned(expected);
    let programs = match header.programs_bytes.checked_add(511) {
        Some(n) if header.programs_bytes != 0 => n & !511,
        _ => return INVALID,
    };
    let total = match programs.checked_add(4096) {
        Some(n) => n,
        None => return INVALID,
    };
    if header.programs_offset < 4096
        || header.programs_offset > header.bytes
        || programs > header.bytes - header.programs_offset
        || capacity < total
        || (*state).cursor > total
        || total > isize::MAX as u64
    {
        return INVALID;
    }
    let read = read.unwrap();
    if (*state).cursor == 0 {
        let rc = read(reader, 0, ram.cast(), 4096);
        if rc != 0 {
            return if rc < 0 { rc } else { -5 };
        }
        if slice::from_raw_parts(ram, size_of::<ModelHeader>())
            != slice::from_raw_parts(ptr::addr_of!(header).cast::<u8>(), size_of::<ModelHeader>())
        {
            return INVALID;
        }
        (*state).cursor = 4096;
        return 0;
    }
    let cursor = (*state).cursor;
    if cursor < 4096 || cursor & 511 != 0 {
        return INVALID;
    }
    if cursor == total {
        return 1;
    }
    let bytes = (total - cursor).min(1 << 20) as u32;
    let offset = header.programs_offset + (cursor - 4096);
    let rc = read(reader, offset, ram.add(cursor as usize).cast(), bytes);
    if rc != 0 {
        return if rc < 0 { rc } else { -5 };
    }
    (*state).cursor += bytes as u64;
    i32::from((*state).cursor == total)
}
