// SPDX-License-Identifier: MIT
use modelos_core::models::qwen3::native as native;
use native::gemv::Gemv;
fn config() -> Gemv {
    Gemv {
        columns: 4096,
        inner: 1024,
        lanes: 16,
        reserved: 0,
        input: 0x4200000000,
        weight: 0x4300000000,
        output: 0x4400000000,
    }
}
#[test]
fn vector_geometry_and_unused_modes_follow_the_source_descriptor() {
    for (columns, lanes, grid, block, shared) in [
        (4096, 16, 1024, [16, 4, 1], 272),
        (151936, 8, 18992, [8, 8, 1], 288),
    ] {
        let mut c = config();
        c.columns = columns;
        c.lanes = lanes;
        let l = c.build().unwrap();
        assert_eq!(l.grid, [grid, 1, 1]);
        assert_eq!(l.block, block);
        assert_eq!(l.dynamic_shared, shared);
        for at in [8, 24, 40, 56] {
            assert_eq!(&l.parameters[at..at + 8], &[0; 8]);
        }
        assert_eq!(&l.parameters[124..140], &[0; 16]);
    }
    for (n, k, lanes) in [
        (0, 1024, 16),
        (4096, 0, 16),
        (4096, 1023, 16),
        (4096, 1024, 32),
        (u32::MAX, 1024, 8),
    ] {
        let mut c = config();
        c.columns = n;
        c.inner = k;
        c.lanes = lanes;
        assert!(c.build().is_err());
    }
    let mut c = config();
    c.input += 2;
    assert!(c.build().is_err());
    let mut c = config();
    c.output = 1 << 57;
    assert!(c.build().is_err());
}
#[test]
fn original_driver_calls_match_every_vector_argument_and_launch_dimension() {
    let Ok(root) = std::env::var("MODELOS_NATIVE_MATMUL_INVENTORY") else {
        return;
    };
    let script = r#"import json,struct,sys,pathlib
for file in pathlib.Path(sys.argv[1]).glob('cupti-*.jsonl'):
 for line in file.read_text().splitlines():
  n=json.loads(line)
  if n['event']!='launch' or 'gemvx' not in n['name'] or n['phase'].split(':')[0] not in ['qkv','output','gate_up','down','head']:continue
  p=bytes.fromhex(n['parameters'][0]['hex'])
  print(*struct.unpack_from('<III',p,64),struct.unpack_from('<I',p,144)[0],struct.unpack_from('<Q',p,16)[0],struct.unpack_from('<Q',p,0)[0],struct.unpack_from('<Q',p,32)[0],*n['grid'],*n['block'],n['dynamic_shared'],p.hex())
"#;
    let out = std::process::Command::new("python3")
        .args(["-c", script, &root])
        .output()
        .unwrap();
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    let mut count = 0;
    for line in text.lines() {
        let x: Vec<_> = line.split_whitespace().collect();
        let v: Vec<u64> = x[..14].iter().map(|v| v.parse().unwrap()).collect();
        assert_eq!(v[0], v[2]);
        let c = Gemv {
            inner: v[0] as u32,
            columns: v[1] as u32,
            lanes: v[3] as u32,
            reserved: 0,
            input: v[4],
            weight: v[5],
            output: v[6],
        };
        let l = c.build().unwrap();
        let expected: Vec<_> = x[14]
            .as_bytes()
            .chunks_exact(2)
            .map(|s| u8::from_str_radix(std::str::from_utf8(s).unwrap(), 16).unwrap())
            .collect();
        assert_eq!(l.parameters.as_slice(), expected);
        assert_eq!(l.grid, [v[7] as u32, v[8] as u32, v[9] as u32]);
        assert_eq!(l.block, [v[10] as u32, v[11] as u32, v[12] as u32]);
        assert_eq!(l.dynamic_shared, v[13] as u32);
        count += 1;
    }
    assert_eq!(count, 5);
}

#[test]
fn production_vllm_128_thread_entry_matches_the_captured_full_descriptor() {
    // Original vLLM 0.32 Qwen3-8B call, not a generated expected descriptor:
    // core-qwen8b-codex-paged_kernels-capture-r3/kernel-capture/cupti-325.jsonl,
    // correlation 895361; unchanged cuBLAS gemvx Li7 entry.
    let captured = concat!(
        "0000006ae47f000000000000000000000020a0e9df7f00000000000000000000",
        "0040a0e9df7f000000000000000000000040a0e9df7f00000000000000000000",
        "0010000000180000001000000100000001000000010000000100000000000000",
        "0000000000000000000000000000000000000000000000000000803f00000000",
        "000000000000000000000000400000002000000000000000",
    );
    let witness: Vec<u8> = captured.as_bytes().chunks_exact(2)
        .map(|s| u8::from_str_radix(std::str::from_utf8(s).unwrap(),16).unwrap()).collect();
    let mut c = Gemv {columns:6144, inner:4096, lanes:32, reserved:0,
        input:0x7fdfe9a02000,weight:0x7fe46a000000,output:0x7fdfe9a04000};
    let launch = c.build_128().unwrap();
    assert_eq!(launch.parameters.as_slice(),witness);
    assert_eq!(launch.grid,[1536,1,1]);
    assert_eq!(launch.block,[32,4,1]);
    assert_eq!(launch.dynamic_shared,528);
    // The scalar at 140 is not the CTA thread count.
    assert_eq!(&launch.parameters[140..144],&64u32.to_le_bytes());
    assert!(c.build().is_err());
    for lanes in [0,8,16,64] {c.lanes=lanes;assert!(c.build_128().is_err());}
    c.lanes=32;c.reserved=1;assert!(c.build_128().is_err());
    c.reserved=0;c.inner+=1;assert!(c.build_128().is_err());
    c.inner-=1;c.input+=1;assert!(c.build_128().is_err());
}
