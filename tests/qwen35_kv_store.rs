// SPDX-License-Identifier: MIT
#[allow(dead_code)]
#[path = "../tools/arch/recipe.rs"]
mod recipe;
fn matrix() -> modelos_core::gpu::program::Recipe<'static> {
    static BYTES: std::sync::LazyLock<Vec<u8>> = std::sync::LazyLock::new(recipe::matrix);
    modelos_core::gpu::program::Recipe::parse(&BYTES).unwrap()
}
/// The KV store over strides key, value, key cache, value cache, indices;
/// rows, slots, the reserved slot, threads and warps.
fn store(args: [i64; 10], addresses: &[u64]) -> modelos_core::gpu::program::Launch {
    let r = matrix();
    r.launch_frame::<{modelos_core::gpu::program::MAX_PARAMETERS}>(r.entry(b"kv_store_fp8").unwrap(), &args, addresses).unwrap()
}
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
        let _key_and_value_bytes = (word(&mut p), word(&mut p));
        let threads = word(&mut p);
        let block_warps = word(&mut p);
        assert!(matches!(word(&mut p), 4 | 8), "index width");
        let rows = word(&mut p);
        assert_eq!(word(&mut p), 0);
        let slots = wide(&mut p);
        let skip = wide(&mut p) as i64;
        let strides: [u64; 5] = core::array::from_fn(|_| wide(&mut p));
        let objects: Vec<_> = (0..5).map(|_| (wide(&mut p), wide(&mut p))).collect();
        let grid = core::array::from_fn(|_| word(&mut p));
        let block = core::array::from_fn(|_| word(&mut p));
        let shared = word(&mut p);
        let [a, b, c, d, e] = strides.map(|s| s as i64);
        let args = [a, b, c, d, e, rows.into(), slots as i64, skip, threads.into(), block_warps.into()];
        let addresses: Vec<_> = objects.iter().map(|o| o.0).collect();
        let l = store(args, &addresses);
        assert_eq!(&l.parameters[..104], &p[..104]);
        p = &p[104..];
        assert_eq!((l.grid, l.block, l.shared), (grid, block, shared));
    }
    assert!(p.is_empty());
    println!(
        "original KV stores={count} parameter_bytes={} differences=0",
        count * 104
    );
}
#[test]
fn sixteen_rows_keep_independent_byte_strides_and_index_element_stride() {
    let addresses = [0x400000000, 0x500000000, 0x600000000, 0x700000000, 0x800000000];
    let c = store([2048, 768, 1536, 1024, 2, 16, 21, 0, 64, 4], &addresses);
    assert_eq!(c.grid, [8, 1, 1]);
    assert_eq!(c.block, [32, 4, 1]);
    assert_eq!(
        &c.parameters[40..80],
        &[2048u64, 768, 1536, 1024, 2].map(u64::to_le_bytes).concat()
    );
    assert_eq!(
        &c.parameters[80..104],
        &[
            16u32.to_le_bytes().to_vec(),
            vec![0; 4],
            21i64.to_le_bytes().to_vec(),
            vec![0; 8]
        ]
        .concat()
    );
}
