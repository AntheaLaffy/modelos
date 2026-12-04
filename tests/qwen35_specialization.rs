// SPDX-License-Identifier: MIT
//! Facts decoded from actual source entries, without any GPU execution.

#[path = "../tools/arch/specialization.rs"]
mod specialization;
#[path = "../tools/native_input.rs"]
pub mod source_input;
use self::{source_input::InputHeader, specialization::Table};
use modelos_models::qwen3_5::{image::Schema, Op};
#[path = "support/hybrid_input.rs"]
mod hybrid_input;
fn input() -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let (page, directory, schema) = hybrid_input::input();
    (
        page, directory, schema,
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
    let h = InputHeader::parse(&p, bytes).unwrap();
    let directory = h.bind(&d).unwrap();
    Schema::parse(&s, directory).unwrap();
    let t = Table::parse(&b).unwrap();
    assert_eq!(
        t.count() as usize,
        directory
            .programs()
            .filter(|p| !p.function_only)
            .count()
    );
    assert!(t.count() >= 32);
    for (prompt, mask, tile, block, shared) in [
        (false, "MaskModeE0ELj16", 16, [32, 1, 4], 66048),
        (true, "MaskModeE1ELj64", 64, [32, 4, 1], 98304),
    ] {
        let (spec, query_tile) = t.attention(prompt).unwrap();
        let entry = std::str::from_utf8(directory.program(spec.program).entry).unwrap();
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
        let gate = t.select(op, |c| c[..2] == [96, 5120] && c[4] == if rows == 16 { 0 } else { rows }).unwrap();
        let c = gate.constants();
        assert_eq!((gate.op, c[2], c[5]), (op, splits, factory));
        assert!(rows == 16 || c[4] == rows);
    }
    for (n, k, tile) in [(16384, 5120, 32), (5120, 6144, 8), (14336, 5120, 32)] {
        let v = t.select(Op::Fp8Gemv, |c| c[..2] == [n, k]).unwrap();
        assert_eq!((v.constants()[2], v.launch_witness().1[0]), (tile, 256));
    }
    let q = t.unique(Op::Fp8Quant).unwrap();
    assert_eq!(q.program,0);
    assert_eq!(&q.constants()[..3], &[8192,(-448f32).to_bits(),448f32.to_bits()]);
    let qk = t.unique(Op::QkRopeGate).unwrap();
    assert_eq!(&qk.constants()[..4], &[24, 4, 256, 64]);
    assert_eq!((qk.launch_witness().1[0], qk.launch_witness().2), (128, 16));
    assert_eq!(&t.unique(Op::SigmoidGate).unwrap().constants()[..3], &[6144,6144,1024]);
    // Policy and sampling remain explicit identities, neither silently dropped.
    assert_eq!(t.unique(Op::ReferenceCacheTrack).unwrap().program, 23);
    assert_eq!(t.unique(Op::ArgMax).unwrap().program, 31);
    println!("original_program_records={} bank_bytes={}; original entry records, no GPU",t.count(),b.len());
}
#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW and MODELOS_QWEN35_SPECIALIZATIONS"]
fn original_bank_rejects_truncated_records_and_a_misdeclared_factory() {
    let (_, _, _, b) = input();
    let mut bad = b.clone();
    bad[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(Table::parse(&bad).is_err());
    // Losing the causal factory cannot silently select the decode Program.
    let table = Table::parse(&b).unwrap();
    let i = (0..table.count())
        .find(|&i| table.get(i).unwrap().op == Op::PrefillAttention)
        .unwrap();
    let mut bad = b.clone();
    bad[16 + i as usize * 72..20 + i as usize * 72]
        .copy_from_slice(&(Op::PagedAttention as u32).to_le_bytes());
    let misdeclared = Table::parse(&bad).unwrap();
    assert!(misdeclared.attention(true).is_err());
    assert!(misdeclared.attention(false).is_err());
    assert!(Table::parse(&b[..b.len() - 1]).is_err());
}

#[cfg(test)]
mod tests {
    use super::{Op, Table, specialization::Source};
    use modelos_core::gpu::Error;

    fn table(records: &[Vec<u8>]) -> Vec<u8> {
        let mut data = b"MOSSPC01".to_vec();
        data.extend(1u32.to_le_bytes());
        data.extend((records.len() as u32).to_le_bytes());
        data.extend(records.iter().flatten());
        data
    }

    /// One record with the original launch words and nine constants.
    fn simple(op: Op, program: u32, c: [u32; 9]) -> Vec<u8> {
        [op as u32, program, 1, 2, 3, 4, 5, 6, 7].into_iter().chain(c)
            .flat_map(u32::to_le_bytes).collect()
    }

    #[test]
    fn table_parse_checks_magic_version_and_exact_length() {
        let data = table(&[simple(Op::RmsNorm, 1, [0; 9])]);
        assert_eq!(Table::parse(&data).unwrap().count(), 1);
        assert!(matches!(Table::parse(&data[..data.len() - 1]), Err(Error::Bounds)));
        let mut long = data.clone();
        long.push(0);
        assert!(matches!(Table::parse(&long), Err(Error::Bounds)));
        let mut magic = data.clone();
        magic[7] = b'2';
        assert!(matches!(Table::parse(&magic), Err(Error::Invalid)));
        let mut version = data;
        version[8] = 2;
        assert!(matches!(Table::parse(&version), Err(Error::Invalid)));
        assert!(Table::parse(&[]).is_err());
        let mut source = vec![0; 88];
        source[..8].copy_from_slice(b"MOSHYB01");
        source[8..12].copy_from_slice(&3u32.to_le_bytes());
        source[12..16].copy_from_slice(&88u32.to_le_bytes());
        source[16..24].copy_from_slice(&88u64.to_le_bytes());
        source[80..84].copy_from_slice(&u32::MAX.to_le_bytes());
        source[84..88].copy_from_slice(&88u32.to_le_bytes());
        assert!(matches!(Source::parse(&source), Err(Error::Bounds)));
    }

    #[test]
    fn spec_exposes_launch_witness_and_constants() {
        let data = table(&[simple(Op::SigmoidGate, 9, [10, 11, 12, 13, 14, 15, 16, 17, 18])]);
        let spec = Table::parse(&data).unwrap().get(0).unwrap();
        assert_eq!((spec.op, spec.program), (Op::SigmoidGate, 9));
        assert_eq!(spec.launch_witness(), ([1, 2, 3], [4, 5, 6], 7));
        assert_eq!(spec.constants(), &[10, 11, 12, 13, 14, 15, 16, 17, 18]);
    }

    #[test]
    fn get_rejects_unknown_ops_and_out_of_range_indices() {
        let mut bad = simple(Op::RmsNorm, 1, [0; 9]);
        bad[..4].copy_from_slice(&47u32.to_le_bytes());
        let data = table(&[bad]);
        let t = Table::parse(&data).unwrap();
        assert!(matches!(t.get(0), Err(Error::Unsupported)));
        assert!(t.get(1).is_err());
    }

    #[test]
    fn select_returns_first_accepted_op_and_unique_the_first_of_its_op() {
        let data = table(&[
            simple(Op::SigmoidGate, 0, [0; 9]),
            simple(Op::Fp8Gemv, 1, [8, 16, 0, 0, 0, 0, 0, 0, 0]),
            simple(Op::Fp8Gemv, 2, [32, 64, 0, 0, 0, 0, 0, 0, 0]),
        ]);
        let t = Table::parse(&data).unwrap();
        assert_eq!(t.unique(Op::Fp8Gemv).unwrap().program, 1);
        assert_eq!(t.select(Op::Fp8Gemv, |c| c[0] == 32).unwrap().program, 2);
        assert!(matches!(t.select(Op::Fp8Gemv, |c| c[0] == 99), Err(Error::Unsupported)));
        assert!(matches!(t.unique(Op::RmsNorm), Err(Error::Unsupported)));
    }

    #[test]
    fn attention_picks_the_decode_or_prefill_op_with_its_query_tile() {
        let data = table(&[simple(Op::PagedAttention, 3, [0; 9]), simple(Op::PrefillAttention, 4, [0; 9])]);
        let t = Table::parse(&data).unwrap();
        let (decode, tile) = t.attention(false).unwrap();
        assert_eq!((decode.program, tile), (3, 16));
        let (prefill, tile) = t.attention(true).unwrap();
        assert_eq!((prefill.program, tile), (4, 64));
    }

}
