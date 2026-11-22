// SPDX-License-Identifier: MIT
use modelos_core::memory::state::transfer::MappedRange;
use modelos_models::qwen3_5::pointwise::{Divide, Float8, Logits};
#[path = "support/gpu_program.rs"]
mod support;
#[path = "support/capture_views.rs"]
mod views;
fn word(p: &mut &[u8]) -> u32 {
    let v = u32::from_le_bytes(p[..4].try_into().unwrap());
    *p = &p[4..];
    v
}
fn wide(p: &mut &[u8]) -> u64 {
    let v = u64::from_le_bytes(p[..8].try_into().unwrap());
    *p = &p[8..];
    v
}
fn at(p: &[u8], n: usize) -> u32 {
    u32::from_le_bytes(p[n..n + 4].try_into().unwrap())
}
#[test]
#[ignore = "set MODELOS_POINTWISE_BINDINGS to original source bank; run with --include-ignored"]
fn all_original_kv_and_logit_calls_match_live_fields_and_launches() {
    let data = std::fs::read(
        std::env::var_os("MODELOS_POINTWISE_BINDINGS").expect("original pointwise bank"),
    )
    .unwrap();
    assert_eq!(&data[..8], b"MOSPNT01");
    let mut p = &data[8..];
    let count = word(&mut p);
    assert!(count > 0);
    let mut bytes = 0;
    for _ in 0..count {
        let kind = word(&mut p);
        let n = word(&mut p);
        let w: Vec<_> = (0..n).map(|_| word(&mut p)).collect();
        let n = word(&mut p);
        let objects: Vec<_> = (0..n).map(|_| (wide(&mut p), wide(&mut p))).collect();
        let mut owner = support::Owner::new();
        let maps = views::captured_maps(&mut owner, &objects);
        let v = views::capture_views(&maps, &objects);
        let (args, grid, block, shared) = match kind {
            1 => {
                let c = Divide {
                    columns: w[1],
                    input_stride: w[2],
                    output_stride: w[3],
                }
                .build(w[0], v[0], v[1], v[2])
                .unwrap();
                (c.parameters().to_vec(), c.grid, c.block, c.shared)
            }
            2 => {
                let c = Float8 {
                    threads: w[1],
                    items_per_thread: w[2],
                }
                .build(w[0], v[0], v[1])
                .unwrap();
                (c.parameters().to_vec(), c.grid, c.block, c.shared)
            }
            3 => {
                let c = Logits {
                    columns: w[1],
                    tile: w[4],
                    threads: w[5],
                    shared: w[6],
                }
                .build(w[0], w[2], w[3], v[0], v[1])
                .unwrap();
                (c.parameters().to_vec(), c.grid, c.block, c.shared)
            }
            _ => panic!("pointwise kind"),
        };
        let expected_grid = core::array::from_fn(|_| word(&mut p));
        let expected_block = core::array::from_fn(|_| word(&mut p));
        let expected_shared = word(&mut p);
        let n = word(&mut p) as usize;
        assert_eq!(
            (grid, block, shared),
            (expected_grid, expected_block, expected_shared)
        );
        assert_eq!(args, &p[..n]);
        p = &p[n..];
        bytes += n;
    }
    assert!(p.is_empty());
    println!("original pointwise calls={count} parameter_bytes={bytes} differences=0");
}
#[test]
fn two_dimensional_division_addresses_strided_v_and_dense_bf16_rounding_output() {
    let objects = [
        (0x400000000, (15 * 14336 + 1024) * 2),
        (0x500000000, 4),
        (0x600000000, 16 * 1024 * 2),
    ];
    let mut owner = support::Owner::new();
    let maps = views::captured_maps(&mut owner, &objects);
    let v = views::capture_views(&maps, &objects);
    let divide = Divide {
        columns: 1024,
        input_stride: 14336,
        output_stride: 1024,
    };
    let c = divide.build(16, v[0], v[1], v[2]).unwrap();
    let p = c.parameters();
    assert_eq!(at(p, 8), 2);
    assert_eq!(c.grid, [32, 1, 1]);
    for i in [0u32, 1023, 1024, 8195, 16383] {
        let mut n = i;
        let mut offsets = [0u32; 3];
        for dim in 0..2 {
            let d = at(p, 12 + dim * 12);
            let magic = at(p, 16 + dim * 12);
            let shift = at(p, 20 + dim * 12);
            let q = (((n as u64 * magic as u64) >> 32) + n as u64) >> shift;
            let r = n - q as u32 * d;
            n = q as u32;
            for j in 0..3 {
                offsets[j] += r * at(p, 312 + dim * 12 + j * 4);
            }
        }
        assert_eq!(offsets, [i * 2, ((i / 1024) * 14336 + i % 1024) * 2, 0]);
    }
    for role in 0..3 {
        let mut short = [v[0], v[1], v[2]];
        short[role] = MappedRange::new(short[role].mapping(), 0, short[role].bytes() - 1).unwrap();
        assert!(divide.build(16, short[0], short[1], short[2]).is_err());
    }
}
#[test]
fn sixteen_logit_rows_flatten_or_keep_independent_output_stride() {
    let objects = [
        (0x400000000, 16 * 248320 * 2),
        (0x500000000, (15 * 248336 + 248320) * 4),
    ];
    let mut owner = support::Owner::new();
    let maps = views::captured_maps(&mut owner, &objects);
    let v = views::capture_views(&maps, &objects);
    let cast = Logits {
        columns: 248320,
        tile: 1024,
        threads: 128,
        shared: 2048,
    };
    let c = cast.build(16, 248320, 248336, v[0], v[1]).unwrap();
    assert_eq!(c.grid, [243, 16, 1]);
    assert_eq!(at(c.parameters(), 24), 248336);
    let dense = cast.build(16, 248320, 248320, v[0], v[1]).unwrap();
    assert_eq!(dense.grid, [3880, 1, 1]);
    assert_eq!(at(dense.parameters(), 8), 16 * 248320);
    let short = MappedRange::new(v[1].mapping(), 0, v[1].bytes() - 1).unwrap();
    assert!(cast.build(16, 248320, 248336, v[0], short).is_err());
}
