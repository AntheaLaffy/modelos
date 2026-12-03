// SPDX-License-Identifier: MIT
#[allow(dead_code)]
#[path = "../tools/arch/recipe.rs"]
mod recipe;
fn matrix() -> modelos_core::gpu::program::Recipe<'static> {
    static BYTES: std::sync::LazyLock<Vec<u8>> = std::sync::LazyLock::new(recipe::matrix);
    modelos_core::gpu::program::Recipe::parse(&BYTES).unwrap()
}
fn launch(entry: &[u8], args: &[u32], addresses: &[u64]) -> modelos_core::gpu::program::Launch {
    let r = matrix();
    let args: Vec<_> = args.iter().map(|&a| i64::from(a)).collect();
    r.launch_frame::<{modelos_core::gpu::program::MAX_PARAMETERS}>(r.entry(entry).unwrap(), &args, addresses).unwrap()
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
        let v: Vec<_> = objects.iter().map(|o| o.0).collect();
        let c = match kind {
            // Divide: rows columns input_stride output_stride; output, input, scale.
            1 => launch(b"kv_divide", &w[..4], &[v[2], v[0], v[1]]),
            // FP8 conversion: elements threads items; output, input.
            2 => launch(b"float8", &w[..3], &[v[1], v[0]]),
            // Logit cast: rows columns strides tile threads shared; input, output.
            3 => launch(b"logits_cast", &w[..7], &v[..2]),
            _ => panic!("pointwise kind"),
        };
        let (args, grid, block, shared) = (c.parameters[..c.bytes].to_vec(), c.grid, c.block, c.shared);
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
    let c = launch(b"kv_divide", &[16, 1024, 14336, 1024], &[0x600000000, 0x400000000, 0x500000000]);
    let p = &c.parameters[..c.bytes];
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

}
#[test]
fn sixteen_logit_rows_flatten_or_keep_independent_output_stride() {
    let addresses = [0x400000000, 0x500000000];
    let c = launch(b"logits_cast", &[16, 248320, 248320, 248336, 1024, 128, 2048], &addresses);
    assert_eq!(c.grid, [243, 16, 1]);
    assert_eq!(at(&c.parameters, 24), 248336);
    let dense = launch(b"logits_cast", &[16, 248320, 248320, 248320, 1024, 128, 2048], &addresses);
    assert_eq!(dense.grid, [3880, 1, 1]);
    assert_eq!(at(&dense.parameters, 8), 16 * 248320);

}
