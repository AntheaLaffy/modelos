// SPDX-License-Identifier: MIT
use modelos_models::qwen3::native;
use native::{extend::ExtendAttention, Error};
fn config() -> ExtendAttention {
    ExtendAttention {
        query_heads: 16,
        kv_heads: 8,
        head_dim: 128,
        rows: 325,
        requests: 5,
        max_extend: 65,
        new_kv_stride: 4096,
        q: 0x4200000000,
        new_k: 0x4200001000,
        new_v: 0x4200001800,
        output: 0x4300000000,
        k: 0x4400000000,
        v: 0x4500000000,
        qo: 0x4600000000,
        indptr: 0x4600001000,
        indices: 0x4600002000,
    }
}
#[test]
fn uncaptured_extents_and_invalid_metadata_bindings() {
    let c = config();
    assert_eq!(c.build().unwrap().grid, [5, 16, 2]);
    for (rows, requests, max_extend, stride) in [
        (0, 1, 1, 4096),
        (5, 6, 1, 4096),
        (65, 5, 66, 4096),
        (65, 5, 0, 4096),
        (65, 5, 13, 1023),
        (u32::MAX, 1, 1, 4096),
    ] {
        let mut c = config();
        c.rows = rows;
        c.requests = requests;
        c.max_extend = max_extend;
        c.new_kv_stride = stride;
        assert!(matches!(c.build(), Err(Error::Invalid)));
    }
    let mut c = config();
    c.qo += 4;
    assert!(c.build().is_err());
    let mut c = config();
    c.indptr += 2;
    assert!(c.build().is_err());
    let mut c = config();
    c.indices = 1 << 57;
    assert!(c.build().is_err());
}
#[test]
fn request_grid_follows_the_actual_query_metadata() {
    for requests in [65, 128, 257] {
        let mut c = config();
        c.rows = requests;
        c.requests = requests;
        c.max_extend = 1;
        let launch = c.build().unwrap();
        assert_eq!(launch.grid, [requests, 16, 1]);
        assert_eq!(&launch.parameters[160..164], &requests.to_le_bytes());
    }
}
#[test]
fn all_original_extend_calls_match_every_compiler_argument_byte() {
    let path = "/workspaces/kernels/20261103T040556Z-compose-batch/schedule.json";
    if !std::path::Path::new(path).exists() {
        eprintln!("SKIP external original extend corpus absent; portable ABI tests still run");
        return;
    }
    let script = r#"import json,struct,sys
for n in json.load(open(sys.argv[1]))['frames']['prefill_512_p0']:
 if n['entry']!='_fwd_kernel':continue
 p=bytearray(192)
 for a in n['parameters']:p[a['offset']:a['offset']+a['size']]=bytes.fromhex(a['hex'])
 print(*struct.unpack_from('<9Q',p),p.hex())
"#;
    let out = std::process::Command::new("python3")
        .args(["-c", script, path])
        .output()
        .unwrap();
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    let mut count = 0;
    for line in text.lines() {
        let x: Vec<_> = line.split_whitespace().collect();
        let v: Vec<u64> = x[..9].iter().map(|n| n.parse().unwrap()).collect();
        let c = ExtendAttention {
            query_heads: 16,
            kv_heads: 8,
            head_dim: 128,
            rows: 512,
            requests: 4,
            max_extend: 128,
            new_kv_stride: 1024,
            q: v[0],
            new_k: v[1],
            new_v: v[2],
            output: v[3],
            k: v[4],
            v: v[5],
            qo: v[6],
            indptr: v[7],
            indices: v[8],
        };
        let launch = c.build().unwrap();
        let expected: Vec<u8> = (0..x[9].len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&x[9][i..i + 2], 16).unwrap())
            .collect();
        assert_eq!(launch.parameters.as_slice(), expected);
        assert_eq!(launch.grid, [4, 16, 2]);
        count += 1;
    }
    assert_eq!(count, 28);
}
