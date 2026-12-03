// SPDX-License-Identifier: MIT
//! The recipe evaluator on the record an Image carries: what it refuses at
//! parse, how a launch and a selection fail, and the shapes the dense and the
//! hybrid models launch.
use modelos_core::gpu::{program::Recipe, Error};
fn record() -> Vec<u8> {
    super::recipe::matrix()
}
#[test]
fn a_record_parses_only_with_its_magic_and_whole_words() {
    let bytes = record();
    assert!(Recipe::parse(&bytes).is_ok());
    assert!(Recipe::parse(&bytes[..bytes.len() - 1]).is_err());
    assert!(Recipe::parse(&bytes[..16]).is_err());
    let mut bad = bytes.clone();
    bad[0] ^= 1;
    assert!(Recipe::parse(&bad).is_err());
}
#[test]
fn an_entry_is_found_by_its_name_and_a_missing_one_is_missing() {
    let bytes = record();
    let recipe = Recipe::parse(&bytes).unwrap();
    for name in ["gemv", "splitk", "rms_norm", "paged_attention", "gdn_recurrence", "argmax"] {
        let entry = recipe.entry(name.as_bytes()).unwrap();
        assert_eq!(recipe.entry_name(entry).unwrap(), name.as_bytes());
    }
    assert_eq!(recipe.entry(b"no_such_kernel").err(), Some(Error::Missing));
    assert!(recipe.entry_name(u32::MAX).is_err());
}
#[test]
fn a_launch_needs_its_argument_count_and_refuses_a_value_its_field_cannot_hold() {
    let bytes = record();
    let recipe = Recipe::parse(&bytes).unwrap();
    let silu = recipe.entry(b"silu").unwrap();
    assert!(recipe.launch_frame::<{modelos_core::gpu::program::MAX_PARAMETERS}>(silu, &[4, 3072], &[0x1000, 0x2000]).is_ok());
    assert_eq!(recipe.launch_frame::<{modelos_core::gpu::program::MAX_PARAMETERS}>(silu, &[4], &[0x1000, 0x2000]).err(), Some(Error::Invalid));
    assert_eq!(recipe.launch_frame::<{modelos_core::gpu::program::MAX_PARAMETERS}>(silu, &[4, 3072], &[0x1000]).err(), Some(Error::Invalid));
    assert!(recipe.launch_frame::<{modelos_core::gpu::program::MAX_PARAMETERS}>(u32::MAX, &[4, 3072], &[0x1000, 0x2000]).is_err());
    // A row count past the 32-bit field of the parameter frame is refused, not truncated.
    assert!(recipe.launch_frame::<{modelos_core::gpu::program::MAX_PARAMETERS}>(silu, &[1 << 40, 3072], &[0x1000, 0x2000]).is_err());
}
#[test]
fn a_selection_is_deterministic_and_inside_the_split_budget() {
    let bytes = record();
    let recipe = Recipe::parse(&bytes).unwrap();
    for (m, n, k, budget, cores) in [(16, 1024, 1024, 1, 170), (64, 4096, 4096, 4, 170), (256, 12288, 4096, 8, 170), (512, 17408, 5120, 8, 84)] {
        let first = recipe.select(b"gemm_bf16", &[m, n, k, budget], cores).unwrap();
        assert_eq!(first, recipe.select(b"gemm_bf16", &[m, n, k, budget], cores).unwrap());
        assert!((1..=budget as u32).contains(&first.1), "{m}x{n}x{k}: {first:?}");
        let name = recipe.entry_name(first.0).unwrap();
        assert!(name.starts_with(b"gemm") || name.starts_with(b"prefill"), "{}", String::from_utf8_lossy(name));
    }
    assert_eq!(recipe.select(b"no_such_selector", &[1, 1, 1, 1], 170).err(), Some(Error::Missing));
    assert_eq!(recipe.select(b"gemm_bf16", &[1, 1], 170).err(), Some(Error::Invalid));
    // A shape the library would not run has no candidate.
    assert!(recipe.select(b"gemm_bf16", &[16, 1000, 1000, 1], 170).is_err());
}
#[test]
fn the_dense_and_the_hybrid_decode_launch_from_the_same_record() {
    let bytes = record();
    let recipe = Recipe::parse(&bytes).unwrap();
    let at: Vec<u64> = (1..=18).map(|i| i * 0x100000).collect();
    let rms = recipe.launch_frame::<{modelos_core::gpu::program::MAX_PARAMETERS}>(recipe.entry(b"rms_norm").unwrap(), &[8, 1024, i64::from(1e-6f32.to_bits())], &at[..3]).unwrap();
    assert_eq!(rms.grid[1..], [1, 1]);
    let scale = i64::from(0.088f32.to_bits());
    let recurrence = recipe.launch_frame::<{modelos_core::gpu::program::MAX_PARAMETERS}>(recipe.entry(b"gdn_recurrence").unwrap(), &[4,48,1,32,1,1,128,scale], &at[..9]).unwrap();
    assert_eq!(recurrence.bytes, 96);
    assert_eq!(u64::from_le_bytes(recurrence.parameters[..8].try_into().unwrap()), at[0]);
    assert_eq!(u32::from_le_bytes(recurrence.parameters[72..76].try_into().unwrap()), scale as u32);
    let convolution = recipe.launch_frame::<{modelos_core::gpu::program::MAX_PARAMETERS}>(recipe.entry(b"gdn_convolution").unwrap(), &[1,40,1,256,1,1,0], &at[..9]).unwrap();
    assert_eq!(convolution.bytes, 88);
    // One launch, one frame: the same entry evaluated twice writes the same bytes.
    let again = recipe.launch_frame::<{modelos_core::gpu::program::MAX_PARAMETERS}>(recipe.entry(b"gdn_convolution").unwrap(), &[1,40,1,256,1,1,0], &at[..9]).unwrap();
    assert_eq!(again.parameters[..again.bytes], convolution.parameters[..convolution.bytes]);
}
