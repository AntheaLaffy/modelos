// SPDX-License-Identifier: MIT
use modelos_gpu_native::{attention::*, Error};
fn config(rows: u32) -> DecodeAttention {
    DecodeAttention {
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
fn word(p: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(p[at..at + 4].try_into().unwrap())
}
#[test]
fn live_batch_changes_both_stages_without_changing_compiled_tensor_strides() {
    for rows in [1, 5, 65] {
        let c = config(rows);
        let a = c.build(1).unwrap();
        let b = c.build(2).unwrap();
        assert_eq!(a.grid, [rows, 8, 8]);
        assert_eq!(b.grid, [rows, 16, 1]);
        assert_eq!(a.count, 29);
        assert_eq!(b.count, 13);
        assert_eq!(a.dynamic_shared, 21504);
        assert_eq!(b.dynamic_shared, 0);
        assert_eq!(word(&a.data, 112), 16384);
        assert_eq!(word(&b.data, 48), 16384);
        assert_eq!(a.argument(26).unwrap(), c.uneven.to_le_bytes());
        assert_eq!(b.argument(11).unwrap(), [0; 8]);
        assert_eq!(b.argument(12).unwrap(), [0; 8]);
        assert_eq!(a.argument(29), Err(Error::Arguments));
    }
    let mut c = config(5);
    c.qkv = 0;
    assert!(c.build(1).is_err());
    assert!(c.build(2).is_ok());
    c = config(0);
    assert!(c.build(1).is_err());
    c = config(5);
    c.indices += 4;
    assert!(c.build(1).is_err());
    assert!(c.build(0).is_err());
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
        let l = c.build(v[0] as u32).unwrap();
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
                    f[16 + 2 * i].parse().unwrap(),
                    f[17 + 2 * i].parse().unwrap()
                ]
            );
        }
        counts[v[0] as usize - 1] += 1;
    }
    assert_eq!(counts, [28, 28]);
}
