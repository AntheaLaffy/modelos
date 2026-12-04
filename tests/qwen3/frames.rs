// SPDX-License-Identifier: MIT
//! The recipe's helper, attention and metadata frames keep the source kernels'
//! argument layouts and work geometry for any row count.
use modelos_core::gpu::program::Launch;
fn launch(entry: &str, args: &[i64], addresses: &[u64]) -> Launch {
    let recipe = super::forward::recipes();
    recipe.launch_frame::<{modelos_core::gpu::program::MAX_PARAMETERS}>(recipe.entry(entry.as_bytes()).unwrap(), args, addresses).unwrap()
}
fn word(l: &Launch, at: usize) -> u32 {
    u32::from_le_bytes(l.parameters[at..at + 4].try_into().unwrap())
}
fn wide(l: &Launch, at: usize) -> u64 {
    u64::from_le_bytes(l.parameters[at..at + 8].try_into().unwrap())
}
#[test]
fn helpers_follow_the_upstream_argument_layouts_for_any_rows() {
    let eps = i64::from(1e-6f32.to_bits());
    let at = [0x4000000, 0x5000000, 0x6000000, 0x7000000, 0x8000000];
    for rows in [1i64, 5, 65, 513] {
        // sglang::RMSNormParams{input,weight,output,input_stride,output_stride,num_tokens,eps}
        let l = launch("rms_norm_upstream", &[rows, 1024, eps], &at[..3]);
        assert_eq!((l.bytes, l.grid, l.block, l.shared), (48, [rows as u32, 1, 1], [128, 1, 1], 0));
        assert_eq!((wide(&l, 24), wide(&l, 32), word(&l, 40), word(&l, 44)), (1024, 1024, rows as u32, eps as u32));
        // fused_add_rmsnorm_reg_kernel(input, residual, weight, vec_hidden_size, eps)
        let l = launch("add_rms_norm_upstream", &[rows, 1024, eps], &at[..3]);
        assert_eq!((l.bytes, l.block, word(&l, 24), word(&l, 28)), (32, [64, 1, 1], 64, eps as u32));
        // The CuTe norms take the row count three times and size their shared storage by hidden.
        let l = launch("add_rms_norm", &[rows, 1024, eps], &at[..3]);
        assert_eq!((l.bytes, l.shared, wide(&l, 8), wide(&l, 24), wide(&l, 40)), (52, 1024 * 16 + 16, rows as u64, rows as u64, rows as u64));
        let l = launch("qk_norm", &[rows, 16, 8, 128, eps], &at[..3]);
        assert_eq!((l.grid, wide(&l, 16), word(&l, 32), word(&l, 64)), ([(24 * rows * 128 / 1024) as u32, 1, 1], 4096, 16, rows as u32));
        let l = launch("kv_store", &[rows, 16, 8, 128, 2049], &at);
        assert_eq!((l.block, wide(&l, 88), word(&l, 80), wide(&l, 32)), ([32, 4, 1], 2049, rows as u32, at[4]));
        let l = launch("silu", &[rows, 3072], &at[..2]);
        assert_eq!((l.grid[0] as i64, word(&l, 16), word(&l, 20)), ((rows * 192 + 255) / 256, 3072, rows as u32));
    }
}
#[test]
fn attention_and_metadata_keep_the_split_geometry() {
    let at = [0x4000000u64, 0x5000000, 0x6000000, 0x7000000, 0x8000000, 0x9000000, 0xa000000, 0xb000000, 0xc000000];
    let scale = i64::from((1.0f32 / 128f32.sqrt()).to_bits());
    let l = launch("decode_partial", &[5, 16, 8, 128, 2, scale], &at);
    assert_eq!((l.grid, l.shared, word(&l, 24), word(&l, 72), word(&l, 112), word(&l, 116)), ([5, 8, 2], 21504, scale as u32, 4096, 16 * 8 * 128, 8 * 128));
    assert_eq!((wide(&l, 144), wide(&l, 56)), (at[8], at[6]));
    let l = launch("decode_merge", &[5, 16, 128], &at[..5]);
    assert_eq!((l.grid, l.bytes, word(&l, 24), word(&l, 60)), ([5, 16, 1], 88, 1f32.to_bits(), 16 * 128));
    let l = launch("extend", &[60, 5, 12, 4096, 16, 8, 128, scale], &at);
    assert_eq!((l.grid, l.shared, l.bytes, word(&l, 84), word(&l, 160)), ([5, 16, 1], 65536, 192, 2, 5));
    let l = launch("metadata", &[5, 16, 8, 2, 170, 16], &at[..3]);
    assert_eq!((l.grid, l.shared, word(&l, 16), word(&l, 28), word(&l, 32), wide(&l, 40)), ([1, 1, 1], 16, 5, 2, 170, at[2]));
}
#[test]
fn embedding_cast_and_argmax_keep_the_tensor_geometry() {
    let at = [0x4000000u64, 0x5000000, 0x6000000, 0x7000000];
    let l = launch("embedding", &[5, 1024, 151936, 8, 1024], &at[..3]);
    assert_eq!((l.bytes, l.grid, l.block, word(&l, 440), wide(&l, 664), wide(&l, 216)), (672, [8, 1, 1], [128, 1, 1], 5, 151936, at[1]));
    let l = launch("cast", &[3, 151936], &at[..2]);
    assert_eq!((l.grid[0] as i64, wide(&l, 16), wide(&l, 8)), ((3 * 151936 + 511) / 512, at[0], at[1]));
    // One row on 170 SMs splits the vocabulary; many rows do not.
    let l = launch("argmax", &[1, 151936, 170, 1536], &at);
    assert_eq!((l.grid, l.block, l.workspace_bytes, l.semaphore_bytes), ([1, 19, 1], [512, 1, 1], 16 * 19, 4));
    let l = launch("argmax", &[512, 151936, 170, 1536], &at);
    assert_eq!((l.grid, l.block, l.workspace_bytes, l.semaphore_bytes), ([512, 1, 1], [32, 16, 1], 0, 0));
}
