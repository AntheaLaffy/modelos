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
    assert_eq!((p[5] >> 12) & 1, 0); // same-channel dependency keeps its TSG running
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

#[test]
fn external_host_acquire_preserves_high_flag_addresses_and_skipped_values() {
    use modelos_gpu_native::{ffi::mos_native_acquire_external_pushbuffer,
                             launch::acquire_external_pushbuffer};
    // Actual captured Flash mapped flag is above the old 40-bit address limit.
    let address = 0x7ef18bc6de00;
    let p = acquire_external_pushbuffer(address, 17).unwrap();
    assert_eq!((p[0] >> 29, (p[0] >> 16) & 0x1fff, (p[0] >> 13) & 7), (1, 5, 0));
    assert_eq!((p[0] & 0x1fff) * 4, 0x5c);
    assert_eq!(u64::from(p[1]) | (u64::from(p[2]) << 32), address);
    assert_eq!((p[3], p[4], p[5]), (17, 0, 0x1003));
    // Independent bounded-counter predicate: the external CPU may publish
    // several phases before this GPU wait is scheduled. Equal would deadlock.
    for target in [1u32, 17, 48, 0x7fff_ffff] {
        let words = acquire_external_pushbuffer(address, target).unwrap();
        assert_eq!(words[5] & 7, 3);
        for observed in [0u32, 1, 16, 17, 48, 0x7fff_ffff] {
            let circular_geq = (observed.wrapping_sub(words[3]) as i32) >= 0;
            assert_eq!(circular_geq, observed >= target);
        }
    }
    assert!(acquire_external_pushbuffer((1u64 << 57) - 4, 1).is_ok());
    for (address, value) in [(0, 1), (3, 1), (1 << 57, 1),
                             (address, 0), (address, 1 << 31), (address, u32::MAX)] {
        let mut output = [0xa5; 6];
        unsafe {
            assert_ne!(mos_native_acquire_external_pushbuffer(address, value, output.as_mut_ptr()), 0);
        }
        assert_eq!(output, [0xa5; 6]);
    }
    unsafe {
        assert_ne!(mos_native_acquire_external_pushbuffer(address, 1, core::ptr::null_mut()), 0);
    }
}

#[test]
fn local_storage_requires_real_capacity_before_any_qmd_publication() {
    use modelos_gpu_native::{
        ffi::*,
        launch::{local_pushbuffer, qmd_with_local, LocalStorage},
    };
    let local = LocalStorage {
        address: 0x4700000000,
        bytes: 64 << 20,
        bytes_per_thread: 32,
        tpc_slots: 512,
    };
    assert_eq!(local.layout().unwrap(), (128 << 10, 64 << 20));
    let p = local_pushbuffer(&local).unwrap();
    // NVIDIA CEC0 methods; no inherited or guessed producer-local buffer.
    assert_eq!(
        p,
        [
            0x20022000 | (0x790 / 4),
            0x47,
            0,
            0x20032000 | (0x2e4 / 4),
            0,
            128 << 10,
            0x1ff
        ]
    );
    let mut l = Launch {
        program: 0x4200000000,
        code_bytes: 640,
        registers: 255,
        shared_bytes: 66560,
        local_bytes: 32,
        grid: [5, 16, 2],
        block: [256, 1, 1],
        constants: [ConstantBank::default(); 8],
        release_address: 0x4600000000,
        release_value: 73,
    };
    l.constants[0] = ConstantBank {
        address: 0x4500000000,
        bytes: 2048,
    };
    assert!(qmd(&l).is_err());
    let q = qmd_with_local(&l, &local).unwrap();
    assert_eq!(field(&q, 1184, 16), 2);
    assert_eq!(field(&q, 1200, 16), 0);
    let mut bad = local;
    bad.bytes -= 1;
    assert!(qmd_with_local(&l, &bad).is_err());
    let mut bad = local;
    bad.address += 4096;
    assert!(local_pushbuffer(&bad).is_err());
    let mut bad = local;
    bad.tpc_slots = 513;
    assert!(local_pushbuffer(&bad).is_err());
    let mut bad = local;
    bad.bytes_per_thread = 16;
    assert!(qmd_with_local(&l, &bad).is_err());
    let mut q = [0xa5; 96];
    let mut bank = [0xa5; 2048];
    unsafe {
        assert_ne!(
            mos_native_qmd_with_local(&l, &bad, q.as_mut_ptr(), bank.as_mut_ptr(), bank.len()),
            0
        );
    }
    assert_eq!(q, [0xa5; 96]);
    assert_eq!(bank, [0xa5; 2048]);
    unsafe {
        assert_eq!(
            mos_native_qmd_with_local(&l, &local, q.as_mut_ptr(), bank.as_mut_ptr(), bank.len()),
            0
        );
    }
    assert_eq!(
        u32::from_le_bytes(bank[0x37c..0x380].try_into().unwrap()),
        32
    );
    assert_eq!(field(&q, 1184, 16), 2);
    l.local_bytes = 33;
    assert!(qmd_with_local(&l, &local).is_err());
}

#[test]
fn dependent_compute_chain_keeps_only_the_tail_completion_and_rejects_bad_links() {
    use modelos_gpu_native::{ffi::mos_native_chain_qmd, launch::chain};
    let mut launch = Launch {
        program: 0x4200000000,
        code_bytes: 640,
        registers: 24,
        shared_bytes: 1024,
        local_bytes: 0,
        grid: [37, 1, 1],
        block: [64, 1, 1],
        constants: [ConstantBank::default(); 8],
        release_address: 0x4300000000,
        release_value: 17,
    };
    launch.constants[0] = ConstantBank {
        address: 0x4400000000,
        bytes: 1024,
    };
    let original = qmd(&launch).unwrap();
    let mut producer = original;
    chain(&mut producer, 0x4500000800).unwrap();
    assert_eq!(field(&producer, 336, 1), 1);
    assert_eq!(field(&producer, 337, 3), 3); // invalidate, copy, schedule on completion
    assert_eq!(field(&producer, 340, 1), 1); // prefetched descriptor, same completion dependency
    assert_eq!(field(&producer, 384, 32) << 8, 0x4500000800);
    assert_eq!(field(&producer, 288, 1), 0); // no intermediate CPU-looking release
    let mut expected = original;
    expected[9] &= !1;
    expected[10] |= (7 << 16) | (1 << 20);
    expected[12] = (0x4500000800u64 >> 8) as u32;
    assert_eq!(producer, expected); // geometry, bindings, CWD SYS ordering retained
    launch.release_value = 18;
    let tail = qmd(&launch).unwrap();
    assert_eq!(field(&tail, 288, 1), 1);
    assert_eq!(field(&tail, 291, 1), 1);
    assert_eq!(field(&tail, 544, 32), 18);
    for address in [0, 7, 1 << 40] {
        let mut invalid = original;
        assert!(chain(&mut invalid, address).is_err());
        assert_eq!(invalid, original);
    }
    for mut invalid in [
        producer,
        {
            let mut x = original;
            x[14] = 0;
            x
        },
        {
            let mut x = original;
            x[9] &= !1;
            x
        },
    ] {
        let before = invalid;
        let mut child = tail;
        assert_ne!(
            unsafe {
                mos_native_chain_qmd(invalid.as_mut_ptr(), 0x4500001800, child.as_mut_ptr(), 1)
            },
            0
        );
        assert_eq!(invalid, before);
    }
    assert_ne!(
        unsafe {
            mos_native_chain_qmd(
                core::ptr::null_mut(),
                0x4500000800,
                core::ptr::null_mut(),
                1,
            )
        },
        0
    );
}

#[test]
fn chained_gpu_dependencies_keep_device_barriers_and_ram_dependencies_keep_system_barriers() {
    use modelos_gpu_native::ffi::mos_native_chain_qmd;
    let mut launch = Launch {
        program: 0x4200000000,
        code_bytes: 640,
        registers: 24,
        shared_bytes: 1024,
        local_bytes: 0,
        grid: [37, 1, 1],
        block: [64, 1, 1],
        constants: [ConstantBank::default(); 8],
        release_address: 0x4300000000,
        release_value: 17,
    };
    launch.constants[0] = ConstantBank {
        address: 0x4400000000,
        bytes: 1024,
    };
    let original = qmd(&launch).unwrap();
    for system in [0, 1] {
        let mut parent = original;
        let mut child = original;
        assert_eq!(
            unsafe {
                mos_native_chain_qmd(
                    parent.as_mut_ptr(),
                    0x4500000800,
                    child.as_mut_ptr(),
                    system,
                )
            },
            0
        );
        let mut expected = original;
        expected[14] &= !((1 << 28) | (1 << 29));
        if system == 0 {
            expected[19] |= 2 << 16;
        }
        assert_eq!(child, expected); // all bindings, geometry and final SYS release unchanged
        assert_eq!(field(&child, 624, 2), if system == 0 { 3 } else { 1 });
        assert_eq!(field(&child, 291, 1), 1);
        assert_eq!(field(&original, 476, 1), 1); // root invalidates uploaded code
        assert_eq!(field(&child, 476, 1), 0); // immutable dependent code is cached
        assert_eq!(field(&child, 475, 1), 1); // shader data still invalidated
        assert_eq!(field(&original, 477, 1), 1); // root refreshes uploaded constants
        assert_eq!(field(&child, 477, 1), 0); // immutable bank data retained
    }
    for (scope, bad_child) in [
        (2, original),
        (0, {
            let mut x = original;
            x[14] = 0;
            x
        }),
    ] {
        let mut parent = original;
        let mut child = bad_child;
        assert_ne!(
            unsafe {
                mos_native_chain_qmd(parent.as_mut_ptr(), 0x4500000800, child.as_mut_ptr(), scope)
            },
            0
        );
        assert_eq!(parent, original);
        assert_eq!(child, bad_child);
    }
    let mut alias = original;
    assert_ne!(
        unsafe { mos_native_chain_qmd(alias.as_mut_ptr(), 0x4500000800, alias.as_mut_ptr(), 0) },
        0
    );
    assert_eq!(alias, original);
}

#[test]
fn large_shared_kernels_keep_capacity_for_multiple_ctas() {
    let mut l=Launch {program:0x4200000000,code_bytes:640,registers:84,
        shared_bytes:1024,local_bytes:0,grid:[64,8,2],block:[128,1,1],
        constants:[ConstantBank::default();8],release_address:0x4300000000,release_value:1};
    l.constants[0]=ConstantBank{address:0x4400000000,bytes:1024};
    for (shared,config) in [(1024,9),(8192,9),(8193,26),(22528,26),(50176,26),(102400,26)] {
        l.shared_bytes=shared;let q=qmd(&l).unwrap();
        assert_eq!(field(&q,1152,11)*128,u64::from((shared+127)&!127));
        assert_eq!(field(&q,1163,6),config);assert_eq!(field(&q,1175,6),config);
        assert_eq!(field(&q,1169,6),26);
        assert_eq!(field(&q,1248,32),64);assert_eq!(field(&q,1280,16),8);assert_eq!(field(&q,1312,16),2);
        assert_eq!(field(&q,291,1),1); // actual final SYS release unchanged
    }
    l.shared_bytes=102401;assert!(matches!(qmd(&l),Err(Error::Unsupported)));
}
