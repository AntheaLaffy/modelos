// SPDX-License-Identifier: MIT
use modelos_models::qwen3::native;
use native::gemm::{WmmaGemm, WmmaVariant};
fn shape() -> WmmaGemm {
    WmmaGemm {
        rows: 5,
        columns: 1024,
        inner: 3072,
        splits: 16,
        input: 0x4000000,
        weight: 0x5000000,
        source: 0x6000000,
        output: 0x7000000,
    }
}
fn u32at(p: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(p[at..at + 4].try_into().unwrap())
}
fn i64at(p: &[u8], at: usize) -> i64 {
    i64::from_le_bytes(p[at..at + 8].try_into().unwrap())
}
fn reduction_argument(launch: &native::gemm::SplitKLaunch, index: usize) -> Option<&[u8]> {
    match index {
        0 => Some(&launch.parameters[..60]),
        1..=20 => Some(&launch.parameters[56 + 8 * index..64 + 8 * index]),
        _ => None,
    }
}
#[test]
fn new_batch_and_split_workspace_follow_the_source_abi() {
    let mut g = shape();
    let l = g.build_variant(WmmaVariant::Tile16K128TwoStage).unwrap();
    let p = &l.parameters;
    assert_eq!(l.grid, [8, 8, 16]);
    assert_eq!(l.workspace_bytes, 5 * 1024 * 16 * 2);
    assert_eq!([u32at(p, 0), u32at(p, 4), u32at(p, 8)], [5, 1024, 3072]);
    assert_eq!(u32at(p, 36), 192);
    assert_eq!(i64at(p, 72), 256 - 28 * 3072);
    assert_eq!(i64at(p, 136), -14 * 1024);
    assert_eq!(i64at(p, 160), 0);
    assert_eq!(u32at(p, 256), 0x7fc0_0000); // neutral FMAX, not a ReLU threshold
    assert_eq!(u32at(p, 260), 0); // C++ alignment padding
    assert_eq!(&p[264..280], &[0; 16]);
    assert_eq!(&p[312..], &[0; 48]);
    g.rows = 65;
    g.splits = 1;
    let l = g.build_variant(WmmaVariant::Tile16K128TwoStage).unwrap();
    assert_eq!(l.grid, [40, 8, 1]);
    assert_eq!(l.workspace_bytes, 0);
    assert_eq!(u32at(&l.parameters, 28), 0);
    assert_eq!(u32at(&l.parameters, 36), 3072);
}
#[test]
fn invalid_shapes_and_unaligned_bindings_are_rejected() {
    for v in [0, u32::MAX] {
        let mut g = shape();
        g.rows = v;
        assert!(g.build_variant(WmmaVariant::Tile16K128TwoStage).is_err());
    }
    let mut g = shape();
    g.inner = 3071;
    assert!(g.build_variant(WmmaVariant::Tile16K128TwoStage).is_err());
    let mut g = shape();
    g.splits = 0;
    assert!(g.build_variant(WmmaVariant::Tile16K128TwoStage).is_err());
    let mut g = shape();
    g.output += 2;
    assert!(g.build_variant(WmmaVariant::Tile16K128TwoStage).is_err());
}
#[test]
fn production_wmma_calls_match_independent_cuda_records() {
    let path = "/workspaces/kernels/20261103T040556Z-compose-batch/schedule.json";
    if !std::path::Path::new(path).exists() {
        eprintln!("SKIP external WMMA CUDA corpus absent; portable geometry checks still run");
        return;
    }
    let script = r#"import json,struct,sys
for n in json.load(open(sys.argv[1]))['nodes']:
 if 'cutlass_80_wmma' not in n['entry']:continue
 p=bytearray.fromhex(n['parameters'][0]['hex']);p[260:264]=bytes(4) # alignment padding
 print(' '.join(map(str,[*struct.unpack_from('<III',p),struct.unpack_from('<I',p,32)[0],*struct.unpack_from('<4Q',p,280),*n['grid'],*n['block']])),p.hex())
"#;
    let output = std::process::Command::new("python3")
        .args(["-c", script, path])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let mut count = 0;
    for line in std::str::from_utf8(&output.stdout).unwrap().lines() {
        let fields: Vec<_> = line.split_whitespace().collect();
        let v: Vec<u64> = fields[..14].iter().map(|v| v.parse().unwrap()).collect();
        let g = WmmaGemm {
            rows: v[0] as u32,
            columns: v[1] as u32,
            inner: v[2] as u32,
            splits: v[3] as u32,
            input: v[4],
            weight: v[5],
            source: v[6],
            output: v[7],
        };
        let launch = g.build_variant(WmmaVariant::Tile16K128TwoStage).unwrap();
        let raw = fields[14].as_bytes();
        let expected: Vec<u8> = raw
            .chunks_exact(2)
            .map(|b| u8::from_str_radix(std::str::from_utf8(b).unwrap(), 16).unwrap())
            .collect();
        assert_eq!(launch.grid, [v[8] as u32, v[9] as u32, v[10] as u32]);
        assert_eq!(launch.block, [v[11] as u32, v[12] as u32, v[13] as u32]);
        assert_eq!(launch.parameters.as_slice(), expected.as_slice());
        count += 1;
    }
    assert_eq!(count, 113);
}

#[test]
fn reduction_uses_actual_partitions_and_bounds_partial_indexing() {
    let mut g = shape();
    g.rows = 65;
    let r = g.reduction().unwrap();
    assert_eq!(r.grid, [32, 5, 1]);
    assert_eq!(u32at(&r.parameters, 12), 65);
    assert_eq!(u32at(&r.parameters, 36), 65 * 1024);
    assert_eq!(u32at(&r.parameters, 40), 16);
    assert_eq!(reduction_argument(&r, 0).unwrap().len(), 60);
    assert_eq!(reduction_argument(&r, 1).unwrap(), g.output.to_le_bytes());
    assert_eq!(reduction_argument(&r, 4).unwrap(), g.source.to_le_bytes());
    assert_eq!(reduction_argument(&r, 5).unwrap(), [0; 8]);
    assert_eq!(reduction_argument(&r, 6).unwrap(), [0; 8]);
    assert!(reduction_argument(&r, 21).is_none());
    g.inner = 1024;
    g.splits = 17;
    let r = g.reduction().unwrap();
    assert_eq!(u32at(&r.parameters, 40), 16); // requested17, actual16
    g.rows = 1_000_000;
    assert!(g.reduction().is_err());
    g = shape();
    g.splits = 1;
    assert!(g.reduction().is_err());
}
#[test]
fn production_reductions_match_live_companion_geometry_without_cuda_stack_pointers() {
    let path = "/workspaces/kernels/20261103T040556Z-compose-batch/schedule.json";
    if !std::path::Path::new(path).exists() {
        eprintln!("SKIP external splitK CUDA corpus absent; portable geometry checks still run");
        return;
    }
    let script = r#"import json,struct,sys
last=None
for n in json.load(open(sys.argv[1]))['nodes']:
 if 'cutlass_80_wmma' in n['entry']:last=bytes.fromhex(n['parameters'][0]['hex'])
 if 'splitKreduce' not in n['entry']:continue
 p=bytearray(224)
 for a in n['parameters']:p[a['offset']:a['offset']+a['size']]=bytes.fromhex(a['hex'])
 assert struct.unpack_from('<I',p,44)[0]==0
 p[96:112]=bytes(16) # p44=0: conditional device-scalar dereference is disabled
 print(' '.join(map(str,[*struct.unpack_from('<III',last),struct.unpack_from('<I',last,32)[0],*struct.unpack_from('<4Q',last,280),*n['grid'],*n['block']])),p.hex())
"#;
    let output = std::process::Command::new("python3")
        .args(["-c", script, path])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let mut count = 0;
    for line in std::str::from_utf8(&output.stdout).unwrap().lines() {
        let f: Vec<_> = line.split_whitespace().collect();
        let v: Vec<u64> = f[..14].iter().map(|s| s.parse().unwrap()).collect();
        let g = WmmaGemm {
            rows: v[0] as u32,
            columns: v[1] as u32,
            inner: v[2] as u32,
            splits: v[3] as u32,
            input: v[4],
            weight: v[5],
            source: v[6],
            output: v[7],
        };
        let l = g.reduction().unwrap();
        assert_eq!(l.grid, [v[8] as u32, v[9] as u32, v[10] as u32]);
        assert_eq!([v[11], v[12], v[13]], [32, 16, 1]);
        let expected: Vec<u8> = f[14]
            .as_bytes()
            .chunks_exact(2)
            .map(|s| u8::from_str_radix(std::str::from_utf8(s).unwrap(), 16).unwrap())
            .collect();
        assert_eq!(l.parameters.as_slice(), expected.as_slice());
        count += 1;
    }
    assert_eq!(count, 28);
}
