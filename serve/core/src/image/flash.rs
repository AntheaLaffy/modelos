// SPDX-License-Identifier: MIT
//! Flash identity carried by its initialized model input, never by the kernel.
//! The final page is immutable and is borrowed through Instance retirement.
use core::{
    ffi::{c_char, c_void},
    ptr, slice,
};

pub const PAGE: usize = 4096;
const HEADER: usize = 64;
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Description {
    pub name: *const c_char,
    pub context: u64,
    pub vocab: u32,
}
fn u32at(bytes: &[u8], at: usize) -> Result<u32, i32> {
    Ok(u32::from_le_bytes(
        bytes
            .get(at..at + 4)
            .ok_or(-22)?
            .try_into()
            .map_err(|_| -22)?,
    ))
}
fn u64at(bytes: &[u8], at: usize) -> Result<u64, i32> {
    Ok(u64::from_le_bytes(
        bytes
            .get(at..at + 8)
            .ok_or(-22)?
            .try_into()
            .map_err(|_| -22)?,
    ))
}
/// Validated metadata borrows the footer, independently of transport or GPU
/// visibility. Publication of an Instance still requires all of its fences.
pub struct Flash<'a> {
    name: &'a [u8],
    context: u64,
    vocab: u32,
}
impl<'a> Flash<'a> {
    pub fn parse(input: &'a [u8]) -> Result<Self, i32> {
        let start = input.len().checked_sub(PAGE).ok_or(-22)?;
        let page = &input[start..];
        if &page[..8] != b"MOSFLS01"
            || u32at(page, 8)? != 1
            || u32at(page, 12)? != HEADER as u32
            || u64at(page, 16)? != start as u64
            || u64at(page, 24)? != 2
            || u32at(page, 44)? != HEADER as u32
            || page[48..HEADER].iter().any(|&b| b != 0)
        {
            return Err(-22);
        }
        let context = u64at(page, 32)?;
        let vocab = u32at(page, 40)?;
        if !(2..=u32::MAX as u64).contains(&context) || vocab == 0 || start == 0 {
            return Err(-22);
        }
        let strings = &page[HEADER..];
        let end = strings.iter().position(|&b| b == 0).ok_or(-22)?;
        if end == 0 || strings[end..].iter().any(|&b| b != 0) {
            return Err(-22);
        }
        Ok(Self {
            name: &strings[..end],
            context,
            vocab,
        })
    }
    fn description(&self) -> Description {
        Description {
            name: self.name.as_ptr().cast(),
            context: self.context,
            vocab: self.vocab,
        }
    }
}
/// # Safety
/// input names bytes readable bytes and remains immutable through every
/// borrower; out is a disjoint writable ABI record. Failure preserves out.
#[no_mangle]
pub unsafe extern "C" fn mos_flash_image_describe(
    input: *const c_void,
    bytes: u64,
    context_capacity: u64,
    vocab: u32,
    out: *mut Description,
) -> i32 {
    if input.is_null() || out.is_null() || bytes > isize::MAX as u64 {
        return -22;
    }
    match Flash::parse(slice::from_raw_parts(input.cast(), bytes as usize)) {
        Ok(image) => {
            if image.context > context_capacity || image.vocab != vocab {
                return -95;
            }
            ptr::write(out, image.description());
            0
        }
        Err(e) => e,
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn input() -> [u8; PAGE + 8] {
        let mut input = [0; PAGE + 8];
        let p = &mut input[8..];
        p[..8].copy_from_slice(b"MOSFLS01");
        for (at, v) in [(8, 1u32), (12, 64), (40, 151936), (44, 64)] {
            p[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
        for (at, v) in [(16, 8u64), (24, 2), (32, 8192)] {
            p[at..at + 8].copy_from_slice(&v.to_le_bytes());
        }
        p[64..70].copy_from_slice(b"Flash!");
        input
    }
    #[test]
    fn identity_is_borrowed_from_the_admitted_input() {
        let raw = input();
        let flash = Flash::parse(&raw).unwrap();
        assert_eq!(flash.name, b"Flash!");
        assert_eq!(flash.context, 8192);
        assert_eq!(flash.name.as_ptr(), raw[8 + 64..].as_ptr());
    }
    #[test]
    fn truncated_or_foreign_footer_does_not_replace_output() {
        let mut raw = input();
        let mut out = Description {
            name: ptr::null(),
            context: 99,
            vocab: 17,
        };
        raw[8 + 24] = 3;
        assert_eq!(
            unsafe {
                mos_flash_image_describe(
                    raw.as_ptr().cast(),
                    raw.len() as u64,
                    8192,
                    151936,
                    &mut out,
                )
            },
            -22
        );
        assert_eq!((out.context, out.vocab), (99, 17));
        assert!(Flash::parse(&raw[..PAGE]).is_err());
    }
}
