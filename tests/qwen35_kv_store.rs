// SPDX-License-Identifier: MIT
use modelos_core::gpu::Error;
use modelos_core::memory::state::transfer::MappedRange;
use modelos_models::qwen3_5::kv_store::{Buffers, Index, Store, Strides};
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
fn buffers<'a>(v: &[MappedRange<'a>]) -> Buffers<'a> {
    Buffers {
        key: v[0],
        value: v[1],
        key_cache: v[2],
        value_cache: v[3],
        indices: v[4],
    }
}
#[test]
#[ignore = "set MODELOS_KV_STORE_BINDINGS to original serving bank; run with --include-ignored"]
fn every_original_store_matches_arguments_and_launch() {
    let data = std::fs::read(
        std::env::var_os("MODELOS_KV_STORE_BINDINGS").expect("original KV-store bank"),
    )
    .unwrap();
    assert_eq!(&data[..8], b"MOSKV001");
    let mut p = &data[8..];
    let count = word(&mut p);
    assert!(count > 0);
    for _ in 0..count {
        let key_bytes = word(&mut p);
        let value_bytes = word(&mut p);
        let threads = word(&mut p);
        let block_warps = word(&mut p);
        let index = match word(&mut p) {
            4 => Index::I32,
            8 => Index::I64,
            _ => panic!("index"),
        };
        let rows = word(&mut p);
        assert_eq!(word(&mut p), 0);
        let slots = wide(&mut p);
        let skip = wide(&mut p) as i64;
        let s = Strides {
            key: wide(&mut p),
            value: wide(&mut p),
            key_cache: wide(&mut p),
            value_cache: wide(&mut p),
            indices: wide(&mut p),
        };
        let objects: Vec<_> = (0..5).map(|_| (wide(&mut p), wide(&mut p))).collect();
        let grid = core::array::from_fn(|_| word(&mut p));
        let block = core::array::from_fn(|_| word(&mut p));
        let shared = word(&mut p);
        let mut owner = support::Owner::new();
        let maps = views::captured_maps(&mut owner, &objects);
        let v = views::capture_views(&maps, &objects);
        let c = Store {
            key_bytes,
            value_bytes,
            threads,
            block_warps,
            index,
        }
        .build(rows, slots, skip, s, buffers(&v))
        .unwrap();
        assert_eq!(c.parameters(), &p[..104]);
        p = &p[104..];
        assert_eq!((c.grid, c.block, c.shared), (grid, block, shared));
    }
    assert!(p.is_empty());
    println!(
        "original KV stores={count} parameter_bytes={} differences=0",
        count * 104
    );
}
#[test]
fn sixteen_rows_keep_independent_byte_strides_and_index_element_stride() {
    let store = Store {
        key_bytes: 1024,
        value_bytes: 512,
        threads: 64,
        block_warps: 4,
        index: Index::I64,
    };
    let objects = [
        (0x400000000, 15 * 2048 + 1024),
        (0x500000000, 15 * 768 + 512),
        (0x600000000, 20 * 1536 + 1024),
        (0x700000000, 20 * 1024 + 512),
        (0x800000000, 15 * 16 + 8),
    ];
    let mut owner = support::Owner::new();
    let maps = views::captured_maps(&mut owner, &objects);
    let v = views::capture_views(&maps, &objects);
    let strides = || Strides {
        key: 2048,
        value: 768,
        key_cache: 1536,
        value_cache: 1024,
        indices: 2,
    };
    let c = store.build(16, 21, 0, strides(), buffers(&v)).unwrap();
    assert_eq!(c.grid, [8, 1, 1]);
    assert_eq!(c.block, [32, 4, 1]);
    assert_eq!(
        &c.parameters()[40..80],
        &[2048u64, 768, 1536, 1024, 2].map(u64::to_le_bytes).concat()
    );
    assert_eq!(
        &c.parameters()[80..],
        &[
            16u32.to_le_bytes().to_vec(),
            vec![0; 4],
            21i64.to_le_bytes().to_vec(),
            vec![0; 8]
        ]
        .concat()
    );
    for role in 0..5 {
        let mut short = views::capture_views(&maps, &objects);
        short[role] = MappedRange::new(short[role].mapping(), 0, short[role].bytes() - 1).unwrap();
        assert!(matches!(
            store.build(16, 21, 0, strides(), buffers(&short)),
            Err(Error::Bounds)
        ));
    }
    assert!(store
        .build(16, u64::MAX, 0, strides(), buffers(&v))
        .is_err());
    let mut s = strides();
    s.indices = u64::MAX;
    assert!(store.build(16, 21, 0, s, buffers(&v)).is_err());
}
