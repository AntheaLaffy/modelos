//! The freestanding std component's libc entropy entry. Both ahash and std
//! use getrandom's existing RDRAND backend, including its CPUID admission,
//! hardware self-test and retry/failure behavior. No random algorithm or seed
//! is supplied by ModelOS. The normal host library keeps OS entropy.
#[cfg(not(all(target_arch="x86_64",getrandom_backend="rdrand")))]
compile_error!("freestanding text requires the upstream x86-64 RDRAND getrandom backend");

extern "C" { fn __errno_location()->*mut i32; }
fn failure(errno:i32)->isize {
    unsafe {*__errno_location()=errno;}
    -1
}

/// The libc call std's weak getrandom reference resolves in the role.
/// # Safety
/// `destination` is writable for `bytes`, or may be null when bytes is zero.
#[no_mangle]
pub unsafe extern "C" fn getrandom(destination:*mut u8,bytes:usize,flags:u32)->isize {
    // Preserve the libc contract; flags select OS pool behavior, while the
    // hardware backend either fills the entire slice or reports its failure.
    if flags & !7 != 0 || flags & 6 == 6 {return failure(22);}
    if bytes>isize::MAX as usize {return failure(22);}
    if bytes==0 {return 0;}
    if destination.is_null() {return failure(14);}
    let output=core::slice::from_raw_parts_mut(destination,bytes);
    match getrandom::fill(output) {
        Ok(())=>bytes as isize,
        Err(_)=>failure(5),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn actual_upstream_fill_has_exact_bounds_and_libc_errors() {
        let mut bytes=[0xa7u8;67];
        assert_eq!(unsafe{getrandom(bytes.as_mut_ptr().add(1),65,0)},65);
        assert_eq!(bytes[0],0xa7);assert_eq!(bytes[66],0xa7);
        assert_eq!(unsafe{getrandom(core::ptr::null_mut(),0,0)},0);
        assert_eq!(unsafe{getrandom(core::ptr::null_mut(),1,0)},-1);
        assert_eq!(unsafe{*__errno_location()},14);
        assert_eq!(unsafe{getrandom(bytes.as_mut_ptr(),1,8)},-1);
        assert_eq!(unsafe{*__errno_location()},22);
        assert_eq!(unsafe{getrandom(bytes.as_mut_ptr(),1,6)},-1);
        assert_eq!(unsafe{*__errno_location()},22);
    }
}
