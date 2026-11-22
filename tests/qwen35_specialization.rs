// SPDX-License-Identifier: MIT
//! Facts decoded from actual source entries, without any GPU execution.
use modelos_core::image::NativeHeader;
use modelos_models::qwen3_5::{image::Schema, norm::Kind, specialization::Table, Op};
fn input() -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let p = std::path::PathBuf::from(
        std::env::var_os("MODELOS_HYBRID_PREVIEW").expect("original Image preview"),
    );
    (
        std::fs::read(p.join("header.bin")).unwrap(),
        std::fs::read(p.join("directory.bin")).unwrap(),
        std::fs::read(p.join("schema.bin")).unwrap(),
        std::fs::read(
            std::env::var_os("MODELOS_QWEN35_SPECIALIZATIONS")
                .expect("original specialization bank"),
        )
        .unwrap(),
    )
}
#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW and MODELOS_QWEN35_SPECIALIZATIONS"]
fn original_program_facts_construct_the_existing_leaf_specializations() {
    let (p, d, s, b) = input();
    let bytes = u64::from_le_bytes(p[16..24].try_into().unwrap());
    let h = NativeHeader::parse(&p, bytes).unwrap();
    let directory = h.bind(&d).unwrap();
    let schema = Schema::parse(&s, directory).unwrap();
    let t = Table::parse(&b, directory).unwrap();
    assert_eq!(
        t.count() as usize,
        directory
            .programs()
            .filter(|p| !p.as_ref().unwrap().function_only)
            .count()
    );
    assert!(t.count() >= 32);
    for (prompt, mask, tile, block, shared) in [
        (false, "MaskModeE0ELj16", 16, [32, 1, 4], 66048),
        (true, "MaskModeE1ELj64", 64, [32, 4, 1], 98304),
    ] {
        let (spec, query_tile) = t.attention(prompt).unwrap();
        let entry = std::str::from_utf8(directory.program(spec.program).unwrap().entry).unwrap();
        assert!(entry.contains(mask));
        assert_eq!(query_tile, tile);
        assert_eq!(
            (spec.launch_witness().1, spec.launch_witness().2),
            (block, shared)
        );
    }
    for (rows, op, splits, factory) in [
        (16, Op::GateMatrix, 16, 0),
        (128, Op::GateMatrix, 8, 1),
        (2048, Op::GateTensor, 5, 0),
    ] {
        let gate = t.gate_matrix(rows, 96, 5120).unwrap();
        let c = gate.constants();
        assert_eq!((gate.op, c[2], c[5]), (op, splits, factory));
        assert!(rows == 16 || c[4] == rows);
    }
    assert!(t.gate_matrix(64, 96, 5120).is_err());
    assert!(t.gate_matrix(128, 192, 5120).is_err());
    let (programs, g) = t.gdn(&schema).unwrap();
    assert_eq!(programs, [12, 13, 14]);
    let actual = [
        g.key_heads,
        g.value_heads,
        g.key_dim,
        g.value_dim,
        g.conv_width,
        g.state_slots,
        g.conv_tile,
        g.recurrent_value_tile,
        g.conv_threads,
        g.recurrent_threads,
        g.norm_threads,
        g.recurrent_shared,
        g.scale_bits,
        g.epsilon_bits,
    ];
    assert_eq!(
        actual,
        [16, 48, 128, 128, 4, 19, 256, 32, 256, 32, 32, 128, 1035273459, 897988541]
    );
    for (n, k, tile) in [(16384, 5120, 32), (5120, 6144, 8), (14336, 5120, 32)] {
        let (_, v) = t.fp8_vector(n, k).unwrap();
        assert_eq!(
            (v.inner, v.columns, v.output_tile, v.threads),
            (k, n, tile, 256)
        );
    }
    assert!(t.fp8_vector(5120, 5120).is_err());
    let (program, q) = t.fp8_quant(6144, 6144).unwrap();
    assert_eq!(program, 0);
    assert_eq!(
        (q.block_columns, q.threads, q.minimum_bits, q.maximum_bits),
        (8192, 256, (-448f32).to_bits(), 448f32.to_bits())
    );
    for (kind, shared) in [(Kind::Rms, 20496), (Kind::Residual, 40976)] {
        let (_, n) = t.norm(kind).unwrap();
        assert_eq!(
            (
                n.columns,
                n.rows_per_cta,
                n.threads,
                n.shared,
                n.epsilon_bits
            ),
            (5120, 2, 128, shared, 1e-6f32.to_bits())
        );
    }
    let (_, qk) = t.qk_rope().unwrap();
    assert_eq!(
        (
            qk.query_heads,
            qk.kv_heads,
            qk.head_dim,
            qk.rotary_dim,
            qk.threads,
            qk.shared
        ),
        (24, 4, 256, 64, 128, 16)
    );
    let (_, sigmoid) = t.sigmoid_gate().unwrap();
    assert_eq!(
        (sigmoid.hidden, sigmoid.head_dim, sigmoid.tile),
        (6144, 6144, 1024)
    );
    // Policy and sampling remain explicit identities, neither silently dropped.
    assert_eq!(t.unique(Op::ReferenceCacheTrack).unwrap().program, 23);
    assert_eq!(t.unique(Op::ArgMax).unwrap().program, 31);
    println!("original_program_records={} bank_bytes={} source_gdn_fields=14 differences=0; leaf factories only, no GPU",t.count(),b.len());
}
#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW and MODELOS_QWEN35_SPECIALIZATIONS"]
fn original_bank_rejects_duplicate_callable_unknown_and_truncated_records() {
    let (p, d, _, b) = input();
    let bytes = u64::from_le_bytes(p[16..24].try_into().unwrap());
    let h = NativeHeader::parse(&p, bytes).unwrap();
    let directory = h.bind(&d).unwrap();
    let mut bad = b.clone();
    let first = bad[20..24].to_vec();
    bad[92..96].copy_from_slice(&first);
    assert!(Table::parse(&bad, directory).is_err());
    let mut bad = b.clone();
    bad[20..24].copy_from_slice(&32u32.to_le_bytes());
    assert!(Table::parse(&bad, directory).is_err());
    let mut bad = b.clone();
    bad[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(Table::parse(&bad, directory).is_err());
    // Losing the causal factory cannot silently select the decode Program.
    let table = Table::parse(&b, directory).unwrap();
    let i = (0..table.count())
        .find(|&i| table.get(i).unwrap().op == Op::PrefillAttention)
        .unwrap();
    let mut bad = b.clone();
    bad[16 + i as usize * 72..20 + i as usize * 72]
        .copy_from_slice(&(Op::PagedAttention as u32).to_le_bytes());
    let misdeclared = Table::parse(&bad, directory).unwrap();
    assert!(misdeclared.attention(true).is_err());
    assert!(misdeclared.attention(false).is_err());
    assert!(Table::parse(&b[..b.len() - 1], directory).is_err());
}
