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
