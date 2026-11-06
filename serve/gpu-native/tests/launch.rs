// SPDX-License-Identifier: MIT
use modelos_gpu_native::{
    launch::{pushbuffer, qmd, ConstantBank, Launch},
    Error,
};
fn field(q: &[u32; 96], lo: usize, n: usize) -> u64 {
    (0..n)
        .map(|i| (((q[(lo + i) / 32] >> ((lo + i) % 32)) & 1) as u64) << i)
        .sum()
}
#[test]
fn new_geometry_and_full_width_addresses() {
    let mut l = Launch {
        program: 0x12345678000,
        code_bytes: 640,
        registers: 24,
        shared_bytes: 0,
        local_bytes: 0,
        grid: [37, 3, 2],
        block: [64, 2, 1],
        constants: [ConstantBank::default(); 8],
        release_address: 0x1abcde000,
        release_value: 73,
    };
    l.constants[0] = ConstantBank {
        address: 0x543210000,
        bytes: 916,
    };
    let q = qmd(&l).unwrap();
    assert_eq!(field(&q, 468, 4), 5);
    assert_eq!(field(&q, 448, 8), 0xa4);
    assert_eq!(field(&q, 1248, 32), 37);
    assert_eq!(field(&q, 1280, 16), 3);
    assert_eq!(field(&q, 1312, 16), 2);
    assert_eq!(field(&q, 1024, 53) << 4, l.program);
    assert_eq!(field(&q, 1344, 51) << 6, l.constants[0].address);
    assert_eq!(field(&q, 1395, 13) << 4, 928);
    assert_eq!(field(&q, 480, 57), l.release_address);
    assert_eq!(field(&q, 336, 16), 0);
    assert_eq!(field(&q, 544, 32), 73);
    // NVIDIA clcec0qmd.h: CWD L1_SYSMEMBAR=1, L1_MEMBAR=3.
    // Native inputs can be owner RAM, so the serial path requires SYS scope.
    assert_eq!(field(&q, 624, 2), 1);
    assert_eq!(field(&q, 291, 1), 1); // release FE_SYSMEMBAR
    assert_eq!(pushbuffer(0xabcdef00).unwrap()[5], 0xabcdef);
    l.constants[0].address += 1;
    assert!(qmd(&l).is_err());
    l.constants[0].address -= 1;
    l.local_bytes = 16;
    assert!(matches!(qmd(&l), Err(Error::Unsupported)));
    assert!(pushbuffer(1 << 40).is_err());
    assert!(pushbuffer(7).is_err());
}

#[test]
fn fresh_window_setup_precedes_the_identical_root_launch() {
    use modelos_gpu_native::{
        ffi::{mos_native_pushbuffer_with_windows, DriverWindows},
        launch::pushbuffer_with_windows,
    };
    let local = 0x4000000000;
    let shared = local + (1 << 32);
    let root = pushbuffer(0x4200003000).unwrap();
    let push = pushbuffer_with_windows(0x4200003000, local, shared).unwrap();
    assert_eq!(&push[..2], &root[..2]);
    assert_eq!(&push[8..], &root[2..]);
    for (offset, address, slice) in [(0x7b0, local, &push[2..5]), (0x2a0, shared, &push[5..8])] {
        assert_eq!(slice[0] >> 29, 1);
        assert_eq!((slice[0] >> 16) & 0x1fff, 2);
        assert_eq!((slice[0] >> 13) & 7, 1);
        assert_eq!((slice[0] & 0x1fff) * 4, offset);
        assert_eq!((u64::from(slice[1]) << 32) | u64::from(slice[2]), address);
    }
    for (local, shared) in [
        (0, shared),
        (local, local),
        (local + 4096, shared),
        (local, 1 << 49),
    ] {
        let windows = DriverWindows { local, shared };
        let mut out = [0xa5a5a5a5; 14];
        unsafe {
            assert_ne!(
                mos_native_pushbuffer_with_windows(0x4200003000, &windows, out.as_mut_ptr()),
                0
            )
        };
        assert_eq!(out, [0xa5a5a5a5; 14]);
    }
}

#[test]
fn host_acquire_is_an_equal_wait_on_the_real_32bit_signal() {
    use modelos_gpu_native::{ffi::mos_native_acquire_pushbuffer, launch::acquire_pushbuffer};
    let address = 0x42abcdef00;
    let p = acquire_pushbuffer(address, 73).unwrap();
    assert_eq!(p[0] >> 29, 1);
    assert_eq!((p[0] >> 16) & 0x1fff, 5);
    assert_eq!((p[0] >> 13) & 7, 0);
    assert_eq!((p[0] & 0x1fff) * 4, 0x5c);
    assert_eq!(u64::from(p[1]) | (u64::from(p[2]) << 32), address);
    assert_eq!((p[3], p[4]), (73, 0));
    assert_eq!(p[5] & 7, 0); // acquire equal, not release or greater-equal
    assert_eq!((p[5] >> 12) & 1, 1); // TSG switch while waiting
    assert_eq!((p[5] >> 24) & 1, 0); // 32-bit payload
    for (address, value) in [(0, 1), (3, 1), (1 << 40, 1), (0x4200000000, 0)] {
        let mut p = [0xa5; 6];
        unsafe {
            assert_ne!(
                mos_native_acquire_pushbuffer(address, value, p.as_mut_ptr()),
                0
            )
        };
        assert_eq!(p, [0xa5; 6]);
    }
}
