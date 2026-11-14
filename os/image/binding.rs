// SPDX-License-Identifier: MIT
//! Borrowed Tensor/Program views over one admitted immutable native directory.
use super::{view, Descriptor, Header, Program, Tensor, INVALID};
use core::{
    ffi::{c_char, c_void},
    mem::{align_of, size_of},
    ptr,
};

#[repr(C)]
pub struct NativeTables {
    tensors: *const Tensor,
    programs: *const Program,
    name: *const c_char,
}
fn layout(bytes: u64, tensors: u32, programs: u32) -> Option<(u64, u64, u64)> {
    if bytes < size_of::<Header>() as u64 {
        return None;
    }
    let first = bytes.checked_add(511)? & !511;
    let second = first.checked_add(u64::from(tensors).checked_mul(size_of::<Tensor>() as u64)?)?;
    let end = second.checked_add(u64::from(programs).checked_mul(size_of::<Program>() as u64)?)?;
    if end > isize::MAX as u64 {
        return None;
    }
    Some((first, second, end))
}
#[no_mangle]
pub extern "C" fn mos_image_native_storage(bytes: u64, tensors: u32, programs: u32) -> u64 {
    layout(bytes, tensors, programs).map_or(0, |(_, _, end)| end)
}
/// The admitted source is immutable; only its charged, disjoint tail is written.
/// Output is published once every view is valid. No model semantic lives here.
#[no_mangle]
pub unsafe extern "C" fn mos_image_native_bind(
    descriptor: *const Descriptor,
    ram: *mut c_void,
    capacity: u64,
    out: *mut NativeTables,
) -> i32 {
    if ram.is_null() || out.is_null() || (ram as usize) % align_of::<Program>() != 0 {
        return INVALID;
    }
    let directory = match view(descriptor) {
        Ok(d) => d,
        Err(e) => return e,
    };
    let h = directory.header;
    let (first, second, end) = match layout(h.bytes, h.tensor_count, h.program_count) {
        Some(extent) => extent,
        None => return INVALID,
    };
    if ram.cast::<u8>().cast_const() != directory.data.as_ptr() || capacity < end {
        return INVALID;
    }
    let name = match directory.string(h.name) {
        Ok(s) => s.as_ptr().cast(),
        Err(e) => return e,
    };
    let tensors = ram.cast::<u8>().add(first as usize).cast::<Tensor>();
    let programs = ram.cast::<u8>().add(second as usize).cast::<Program>();
    for i in 0..h.tensor_count {
        match directory.tensor(i) {
            Ok(t) => tensors.add(i as usize).write(t),
            Err(e) => return e,
        }
    }
    for i in 0..h.program_count {
        match directory.program(i) {
            Ok(p) => programs.add(i as usize).write(p),
            Err(e) => return e,
        }
    }
    out.write(NativeTables {
        tensors,
        programs,
        name,
    });
    0
}
