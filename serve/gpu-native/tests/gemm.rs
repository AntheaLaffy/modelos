// SPDX-License-Identifier: MIT
use modelos_gpu_native::gemm::WmmaGemm;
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
#[test]
fn new_batch_and_split_workspace_follow_the_source_abi() {
    let mut g = shape();
    let l = g.build().unwrap();
    let p = &l.parameters;
    assert_eq!(l.grid, [8, 8, 16]);
    assert_eq!(l.workspace_bytes, 5 * 1024 * 16 * 2);
    assert_eq!([u32at(p, 0), u32at(p, 4), u32at(p, 8)], [5, 1024, 3072]);
    assert_eq!(u32at(p, 36), 192);
    assert_eq!(i64at(p, 72), 256 - 28 * 3072);
    assert_eq!(i64at(p, 136), -14 * 1024);
    assert_eq!(i64at(p, 160), 0);
    assert_eq!(u32at(p, 256), 0x7fc0_0000); // neutral FMAX, not a ReLU threshold
    assert_eq!(u32at(p, 260), 0x7f80);
    assert_eq!(&p[264..280], &[0; 16]);
    assert_eq!(&p[312..], &[0; 48]);
    g.rows = 65;
    g.splits = 1;
    let l = g.build().unwrap();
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
        assert!(g.build().is_err());
    }
    let mut g = shape();
    g.inner = 3071;
    assert!(g.build().is_err());
    let mut g = shape();
    g.splits = 0;
    assert!(g.build().is_err());
    let mut g = shape();
    g.output += 2;
    assert!(g.build().is_err());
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
 p=bytes.fromhex(n['parameters'][0]['hex'])
 print(' '.join(map(str,[*struct.unpack_from('<III',p),struct.unpack_from('<I',p,32)[0],*struct.unpack_from('<4Q',p,280),*n['grid']])),p.hex())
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
        let v: Vec<u64> = fields[..11].iter().map(|v| v.parse().unwrap()).collect();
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
        let launch = g.build().unwrap();
        let raw = fields[11].as_bytes();
        let expected: Vec<u8> = raw
            .chunks_exact(2)
            .map(|b| u8::from_str_radix(std::str::from_utf8(b).unwrap(), 16).unwrap())
            .collect();
        assert_eq!(launch.grid, [v[8] as u32, v[9] as u32, v[10] as u32]);
        assert_eq!(launch.parameters.as_slice(), expected.as_slice());
        count += 1;
    }
    assert_eq!(count, 113);
}
