// SPDX-License-Identifier: MIT
use modelos_models::qwen3::native;
use native::{attention::*, Error};
fn config(rows: u32) -> DecodeAttention {
    DecodeAttention {
        query_heads: 16,
        kv_heads: 8,
        head_dim: 128,
        rows,
        reserved: 0,
        qkv: 0x4000000,
        k: 0x5000000,
        v: 0x6000000,
        indptr: 0x7000000,
        indices: 0x8000000,
        mid: 0x9000000,
        lse: 0xa000000,
        splits: 0xb000000,
        uneven: 0xc000000,
        output: 0xd000000,
    }
}
const METADATA_RANGES: [[u32; 2]; 10] = [
    [0, 8],
    [8, 8],
    [16, 4],
    [20, 4],
    [24, 4],
    [28, 4],
    [32, 4],
    [40, 8],
    [48, 8],
    [56, 8],
];
fn word(p: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(p[at..at + 4].try_into().unwrap())
}
fn argument(launch: &AttentionLaunch, index: usize) -> Result<&[u8], Error> {
    if index >= launch.count as usize {
        return Err(Error::Arguments);
    }
    let [at, bytes] = launch.ranges[index];
    launch
        .data
        .get(at as usize..(at + bytes) as usize)
        .ok_or(Error::Bounds)
}
#[test]
fn live_batch_changes_both_stages_without_changing_compiled_tensor_strides() {
    for rows in [1, 5, 65] {
        let c = config(rows);
        let a = c.build_with_maximum(1, MAX_KV_SPLITS).unwrap();
        let b = c.build_with_maximum(2, MAX_KV_SPLITS).unwrap();
        assert_eq!(a.grid, [rows, 8, 8]);
        assert_eq!(b.grid, [rows, 16, 1]);
        assert_eq!(a.count, 29);
        assert_eq!(b.count, 13);
        assert_eq!(a.dynamic_shared, 21504);
        assert_eq!(b.dynamic_shared, 0);
        assert_eq!(word(&a.data, 112), 16384);
        assert_eq!(word(&b.data, 48), 16384);
        assert_eq!(argument(&a, 26).unwrap(), c.uneven.to_le_bytes());
        assert_eq!(argument(&b, 11).unwrap(), [0; 8]);
        assert_eq!(argument(&b, 12).unwrap(), [0; 8]);
        assert_eq!(argument(&a, 29), Err(Error::Arguments));
    }
    let mut c = config(5);
    c.qkv = 0;
    assert!(c.build_with_maximum(1, MAX_KV_SPLITS).is_err());
    assert!(c.build_with_maximum(2, MAX_KV_SPLITS).is_ok());
    c = config(0);
    assert!(c.build_with_maximum(1, MAX_KV_SPLITS).is_err());
    c = config(5);
    c.indices += 4;
    assert!(c.build_with_maximum(1, MAX_KV_SPLITS).is_err());
    assert!(c.build_with_maximum(0, MAX_KV_SPLITS).is_err());
}
#[test]
fn all_production_decode_stages_match_independent_argument_records() {
    let path = "/workspaces/kernels/20261103T040556Z-compose-batch/schedule.json";
    if !std::path::Path::new(path).exists() {
        eprintln!("SKIP external decode corpus absent; portable shape checks still run");
        return;
    }
    let script = r#"import json,struct,sys
s=json.load(open(sys.argv[1]));a=None
for n in s['nodes']:
 if n['entry'] not in ('_fwd_grouped_kernel_stage1','_fwd_kernel_stage2'):continue
 p=bytearray(168)
 for x in n['parameters']:p[x['offset']:x['offset']+x['size']]=bytes.fromhex(x['hex'])
 q=lambda at:struct.unpack_from('<Q',p,at)[0]
 if n['entry']=='_fwd_grouped_kernel_stage1':
  stage=1;a=[q(i) for i in (0,8,16,32,40,48,56,64,144)]+[0]
 else:
  stage=2;a=a[:];a[9]=q(16)
 print(stage,n['grid'][0],*a,*n['grid'],len(n['parameters']),*[y for x in n['parameters'] for y in (x['offset'],x['size'])],p.hex())
"#;
    let o = std::process::Command::new("python3")
        .args(["-c", script, path])
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let mut counts = [0; 2];
    for line in std::str::from_utf8(&o.stdout).unwrap().lines() {
        let f: Vec<_> = line.split_whitespace().collect();
        let v: Vec<u64> = f[..16].iter().map(|s| s.parse().unwrap()).collect();
        let c = DecodeAttention {
            query_heads: 16,
            kv_heads: 8,
            head_dim: 128,
            rows: v[1] as u32,
            reserved: 0,
            qkv: v[2],
            k: v[3],
            v: v[4],
            indptr: v[5],
            indices: v[6],
            mid: v[7],
            lse: v[8],
            splits: v[9],
            uneven: v[10],
            output: v[11],
        };
        let l = c.build_with_maximum(v[0] as u32, MAX_KV_SPLITS).unwrap();
        assert_eq!(l.grid, [v[12] as u32, v[13] as u32, v[14] as u32]);
        assert_eq!(l.count, v[15] as u32);
        let expected: Vec<u8> = f
            .last()
            .unwrap()
            .as_bytes()
            .chunks_exact(2)
            .map(|s| u8::from_str_radix(std::str::from_utf8(s).unwrap(), 16).unwrap())
            .collect();
        assert_eq!(l.data.as_slice(), expected.as_slice());
        for i in 0..l.count as usize {
            assert_eq!(
                l.ranges[i],
                [
                    f[16 + 2 * i].parse::<u32>().unwrap(),
                    f[17 + 2 * i].parse::<u32>().unwrap()
                ]
            );
        }
        counts[v[0] as usize - 1] += 1;
    }
    assert_eq!(counts, [28, 28]);
}

#[test]
fn metadata_requires_a_sufficient_program_capacity_and_packs_live_batch() {
    let mut c = Metadata {
        query_heads: 16,
        kv_heads: 8,
        rows: 5,
        max_sequences: 64,
        device_cores: 170,
        reserved: 0,
        splits: 0x4000000,
        lengths: 0x5000000,
        uneven: 0x6000000,
    };
    let p = c.parameters_with_maximum(MAX_KV_SPLITS).unwrap();
    assert_eq!(word(&p, 16), 5);
    assert_eq!(word(&p, 32), 170);
    c.max_sequences = 4;
    assert!(c.parameters_with_maximum(MAX_KV_SPLITS).is_err());
    c.max_sequences = 65;
    assert!(c.parameters_with_maximum(MAX_KV_SPLITS).is_err());
    c.max_sequences = 64;
    c.rows = 64;
    assert!(c.parameters_with_maximum(MAX_KV_SPLITS).is_ok());
    c.rows = 65;
    assert!(c.parameters_with_maximum(MAX_KV_SPLITS).is_err());
}
#[test]
fn offline_max64_engine_cubin_loads_and_accepts_the_fresh_b5_parameters() {
    use native::Cubin;
    let path = std::env::var("MODELOS_NATIVE_METADATA")
        .unwrap_or_else(|_| "/workspaces/m6/metadata-max64-r2/metadata.cubin".into());
    if !std::path::Path::new(&path).exists() {
        eprintln!("SKIP offline metadata cubin absent; portable capacity checks still run");
        return;
    }
    let b = std::fs::read(path).unwrap();
    let c = Cubin::parse(&b).unwrap();
    let k = c.kernel("get_num_kv_splits_triton").unwrap();
    let mut ranges: Vec<_> = k
        .parameters()
        .map(|p| {
            let p = p.unwrap();
            (p.ordinal, [p.offset as u32, p.bytes as u32])
        })
        .collect();
    ranges.sort_by_key(|p| p.0);
    assert_eq!(
        ranges.iter().map(|p| p.1).collect::<Vec<_>>(),
        METADATA_RANGES
    );
    let p = Metadata {
        query_heads: 16,
        kv_heads: 8,
        rows: 5,
        max_sequences: 64,
        device_cores: 170,
        reserved: 0,
        splits: 0x4000000,
        lengths: 0x5000000,
        uneven: 0x6000000,
    }
    .parameters_with_maximum(MAX_KV_SPLITS)
    .unwrap();
    let args: Vec<_> = METADATA_RANGES
        .iter()
        .map(|&[at, n]| &p[at as usize..(at + n) as usize])
        .collect();
    let mut image = vec![0; c.image_bytes().unwrap()];
    c.load_with(&mut image, 0x4000000000, |_| None).unwrap();
    let mut cb = vec![0; 4096];
    k.arguments(&mut cb, &args).unwrap();
    assert_eq!(
        &cb[k.parameter_base as usize..k.parameter_base as usize + 64],
        &p
    );
}

#[test]
fn metadata_abi_matches_the_production_call_at_a_larger_compiled_capacity() {
    let path = "/workspaces/kernels/20261103T040556Z-compose-batch/schedule.json";
    if !std::path::Path::new(path).exists() {
        eprintln!("SKIP external metadata CUDA record absent");
        return;
    }
    let script = r#"import json,sys
for n in json.load(open(sys.argv[1]))['nodes']:
 if n['entry']!='get_num_kv_splits_triton':continue
 p=bytearray(64)
 for a in n['parameters']:p[a['offset']:a['offset']+a['size']]=bytes.fromhex(a['hex'])
 print(p.hex())
"#;
    let o = std::process::Command::new("python3")
        .args(["-c", script, path])
        .output()
        .unwrap();
    assert!(o.status.success());
    let raw = std::str::from_utf8(&o.stdout).unwrap().trim().as_bytes();
    assert_eq!(raw.len(), 128);
    let expected: Vec<u8> = raw
        .chunks_exact(2)
        .map(|b| u8::from_str_radix(std::str::from_utf8(b).unwrap(), 16).unwrap())
        .collect();
    let q = |at| u64::from_le_bytes(expected[at..at + 8].try_into().unwrap());
    let p = Metadata {
        query_heads: 16,
        kv_heads: 8,
        rows: word(&expected, 16),
        max_sequences: 64,
        device_cores: word(&expected, 32),
        reserved: 0,
        splits: q(0),
        lengths: q(8),
        uneven: q(40),
    }
    .parameters_with_maximum(MAX_KV_SPLITS)
    .unwrap();
    assert_eq!(p.as_slice(), expected.as_slice());
}

#[test]
fn explicit_model_partition_cap_stays_within_the_admitted_kernel_capacity() {
    use native::{attention::Metadata, Error};
    let m = Metadata {
        query_heads: 16,
        kv_heads: 8,
        rows: 64,
        max_sequences: 8192,
        device_cores: 170,
        reserved: 0,
        splits: 0x4200000000,
        lengths: 0x4300000000,
        uneven: 0x4400000000,
    };
    let mut original = m.parameters_with_maximum(MAX_KV_SPLITS).unwrap();
    let control = m.parameters_with_maximum(2).unwrap();
    original[28..32].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(control, original);
    assert_eq!(m.parameters_with_maximum(0), Err(Error::Invalid));
    assert_eq!(m.parameters_with_maximum(9), Err(Error::Invalid));
}

#[test]
fn active_split_ceiling_changes_only_stage1_grid_not_tensor_layout() {
    for rows in [1, 3, 64] {
        let c = config(rows);
        for stage in [1, 2] {
            let capacity = c.build_with_maximum(stage, MAX_KV_SPLITS).unwrap();
            for maximum in [1, 2, 3, 8] {
                let active = c.build_with_maximum(stage, maximum).unwrap();
                assert_eq!(
                    active.grid,
                    if stage == 1 {
                        [rows, 8, maximum]
                    } else {
                        [rows, 16, 1]
                    }
                );
                assert_eq!(active.data, capacity.data);
                assert_eq!(active.ranges, capacity.ranges);
                assert_eq!(active.count, capacity.count);
                assert_eq!(active.block, capacity.block);
                assert_eq!(active.dynamic_shared, capacity.dynamic_shared);
            }
            for maximum in [0, 9] {
                assert!(c.build_with_maximum(stage, maximum).is_err());
            }
        }
    }
}
