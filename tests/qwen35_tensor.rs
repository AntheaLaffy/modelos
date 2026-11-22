// SPDX-License-Identifier: MIT
use modelos_core::memory::state::transfer::MappedRange;
use modelos_models::qwen3_5::tensor::{embedding, silu};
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
#[test]
#[ignore = "set MODELOS_TENSOR_BINDINGS to original source bank; run with --include-ignored"]
fn original_embedding_and_silu_match_all_live_fields_and_launches() {
    let data =
        std::fs::read(std::env::var_os("MODELOS_TENSOR_BINDINGS").expect("original tensor bank"))
            .unwrap();
    assert_eq!(&data[..8], b"MOSTNS01");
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
        let (args, grid, block, shared) = if kind == 1 {
            let c = silu(w[0], w[1], v[0], v[1]).unwrap();
            (c.parameters().to_vec(), c.grid, c.block, c.shared)
        } else {
            let c = embedding(w[0], w[1], w[2], w[3], v[0], v[1], v[2]).unwrap();
            (c.parameters().to_vec(), c.grid, c.block, c.shared)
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
    println!("original embedding/SiLU calls={count} parameter_bytes={bytes} differences=0");
}
#[test]
fn sixteen_rows_charge_both_gate_halves_and_all_embedding_outputs() {
    let objects = [
        (0x400000000, 16 * 17408 * 4),
        (0x500000000, 16 * 17408 * 2),
        (0x600000000, 16 * 8),
        (0x700000000, 248320u64 * 5120 * 2),
        (0x800000000, 16 * 5120 * 2),
    ];
    let mut owner = support::Owner::new();
    let maps = views::captured_maps(&mut owner, &objects);
    let v = views::capture_views(&maps, &objects);
    assert_eq!(silu(16, 17408, v[0], v[1]).unwrap().grid, [68, 1, 1]);
    let e = embedding(16, 5120, 248320, 40, v[2], v[3], v[4]).unwrap();
    assert_eq!(e.grid, [40, 1, 1]);
    assert_eq!(&e.parameters()[440..444], &16u32.to_le_bytes());
    for role in 0..5 {
        let mut short = views::capture_views(&maps, &objects);
        short[role] = MappedRange::new(short[role].mapping(), 0, short[role].bytes() - 1).unwrap();
        if role < 2 {
            assert!(silu(16, 17408, short[0], short[1]).is_err());
        } else {
            assert!(embedding(16, 5120, 248320, 40, short[2], short[3], short[4]).is_err());
        }
    }
}

#[test]
#[ignore = "set MODELOS_MTP_INPUT_BINDINGS to original production source"]
fn original_mtp_input_shares_embedding_and_reconstructs_the_strided_concat() {
    use modelos_models::qwen3_5::tensor::{MtpInput, MtpInputBuffers};
    let data = std::fs::read(
        std::env::var_os("MODELOS_MTP_INPUT_BINDINGS").expect("original MTP input bank"),
    )
    .unwrap();
    assert_eq!(&data[..8], b"MOSMTI01");
    let mut p = &data[8..];
    let count = word(&mut p);
    assert!(count > 0);
    let mut bytes = 0;
    for _ in 0..count {
        let w: Vec<_> = (0..5).map(|_| word(&mut p)).collect();
        let objects: Vec<_> = (0..6).map(|_| (wide(&mut p), wide(&mut p))).collect();
        let mut owner = support::Owner::new();
        let maps = views::captured_maps(&mut owner, &objects);
        let v = views::capture_views(&maps, &objects);
        let spec = MtpInput {
            hidden: w[1],
            vocabulary: w[2],
            threads: w[3],
            shared: w[4],
        };
        let buffers = |concat| MtpInputBuffers {
            ids: v[0],
            embedding: v[1],
            embedding_norm: v[2],
            hidden: v[3],
            hidden_norm: v[4],
            concat,
        };
        let call = spec.build(w[0], buffers(v[5])).unwrap();
        let grid = core::array::from_fn(|_| word(&mut p));
        let block = core::array::from_fn(|_| word(&mut p));
        let shared = word(&mut p);
        let n = word(&mut p) as usize;
        assert_eq!((call.grid, call.block, call.shared), (grid, block, shared));
        assert_eq!(call.parameters(), &p[..n]);
        p = &p[n..];
        bytes += n;
        let short = MappedRange::new(
            v[5].mapping(),
            v[5].address() - v[5].mapping().virtual_address(),
            v[5].bytes() - 1,
        )
        .unwrap();
        assert!(spec.build(w[0], buffers(short)).is_err());
    }
    assert!(p.is_empty());
    println!("original MTP input calls={count} parameter_bytes={bytes} differences=0");
}
