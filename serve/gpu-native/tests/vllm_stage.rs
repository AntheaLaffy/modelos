// SPDX-License-Identifier: MIT
use modelos_gpu_native::{
    vllm::FlashKvCache,
    vllm_attention::{Attention, Buffers, Shape},
    vllm_stage::Stage,
    Error,
};
fn raw(hex: &str) -> Vec<u8> {
    hex.as_bytes()
        .chunks_exact(2)
        .map(|b| u8::from_str_radix(std::str::from_utf8(b).unwrap(), 16).unwrap())
        .collect()
}
fn word(p: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(p[at..at + 4].try_into().unwrap())
}
fn wide(p: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(p[at..at + 8].try_into().unwrap())
}
fn fresh(rows: u32) -> Stage {
    let shape = if rows == 2048 {
        Shape::Prefill { tokens: rows }
    } else {
        Shape::Decode { sequences: rows }
    };
    Stage {
        cache_write: FlashKvCache {
            rows,
            kv_heads: 8,
            head_dim: 128,
            block_size: 16,
            key: 0xd00000000,
            value: 0xe00000000,
            cache: 0x200000000,
            slots: 0xf00000000,
            key_stride: 1024,
            value_stride: 6144,
            k_scale: 0x1000000000,
            v_scale: 0x1100000000,
        },
        attention: Attention {
            shape,
            device_sms: 170,
            buffers: Buffers {
                query: 0x100000000,
                cache: 0x200000000,
                cache_blocks: 512,
                output: 0x300000000,
                lse: 0x400000000,
                partial_output: if rows == 2048 { 0 } else { 0x500000000 },
                partial_lse: if rows == 2048 { 0 } else { 0x600000000 },
                query_cu_lengths: if rows == 2048 { 0x700000000 } else { 0 },
                key_cu_lengths: 0x800000000,
                used_key_lengths: 0x900000000,
                block_table: 0xa00000000,
            },
        },
        canonical_query: if rows == 16 { 0xb00000000 } else { 0x100000000 },
        canonical_output: if rows == 16 { 0xc00000000 } else { 0x300000000 },
    }
}
#[test]
fn original_substage_order_and_prevalidation() {
    for (rows, count) in [(1, 3), (16, 5), (2048, 2)] {
        let a = fresh(rows);
        let mut names = Vec::new();
        a.build(|c| {
            names.push(c.entry);
            Ok(())
        })
        .unwrap();
        assert_eq!(names.len(), count);
        assert!(names[0].contains("reshape_and_cache"));
        if rows == 16 {
            assert!(names[1].contains("direct_copy"));
            assert!(names[2].contains("flash_fwd_splitkv_kernel"));
            assert!(names[3].contains("combine"));
            assert!(names[4].contains("direct_copy"));
        } else {
            assert!(names[1].contains("flash_fwd_splitkv_kernel"));
        }
        let mut bad = fresh(rows);
        bad.cache_write.cache += 65536;
        let mut emitted = 0;
        assert!(bad
            .build(|_| {
                emitted += 1;
                Ok(())
            })
            .is_err());
        assert_eq!(emitted, 0);
        let mut bad = fresh(rows);
        bad.canonical_query += 16;
        let mut emitted = 0;
        // B16 canonical query remains a valid independent source after remapping.
        if rows != 16 {
            assert!(bad
                .build(|_| {
                    emitted += 1;
                    Ok(())
                })
                .is_err());
            assert_eq!(emitted, 0);
        }
        let mut emitted = 0;
        assert!(a
            .build(|_| {
                emitted += 1;
                if emitted == 2 {
                    Err(Error::Invalid)
                } else {
                    Ok(())
                }
            })
            .is_err());
        assert_eq!(emitted, 2);
    }
    let mut bad = fresh(16);
    bad.canonical_output = bad.attention.buffers.output + 16;
    let mut emitted = 0;
    assert!(bad
        .build(|_| {
            emitted += 1;
            Ok(())
        })
        .is_err());
    assert_eq!(emitted, 0);
}
#[test]
fn original_three_shape_substage_sequences_match_360_saved_calls() {
    let root = "/workspaces/modelos/jobs/core-qwen8b-codex-vllm-capture-r7";
    if !std::path::Path::new(root)
        .join("prefill-provenance-r1.json")
        .is_file()
    {
        eprintln!("SKIP saved r7 original witnesses absent");
        return;
    }
    let code = r#"import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]);checked={}
for file in ['provenance-r2.json','prefill-provenance-r1.json']:
 for e in json.loads((root/file).read_text())['executions']:
  ks=e['kernels']
  for i,k in enumerate(ks):
   if 'reshape_and_cache_flash_kernel' not in k['name']:continue
   rows=k['grid'][0];n={1:3,16:5,2048:2}[rows];stage=ks[i:i+n];assert len(stage)==n
   print('STAGE',rows,n)
   for k in stage:
    p=k['provenance']['launch']['parameters'];end=max(a['offset']+a['size'] for a in p)
    # KV's last defined scalar ends116; its original aggregate ABI is120.
    # Captured argument ranges do not include that four-byte tail padding.
    b=bytearray(120 if 'reshape_and_cache_flash_kernel' in k['name'] else end)
    for a in p:b[a['offset']:a['offset']+a['size']]=bytes.fromhex(a['hex'])
    c=k['loaded_module_candidates'][0]
    if c['file'] not in checked:checked[c['file']]=hashlib.sha256(Path(c['file']).read_bytes()).hexdigest()
    assert checked[c['file']]==c['sha256']
    print(k['name'],c['sha256'],*k['grid'],*k['block'],k['dynamic_shared'],b.hex())
"#;
    let out = std::process::Command::new("python3")
        .args(["-c", code, root])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = std::str::from_utf8(&out.stdout).unwrap();
    let mut lines = text.lines();
    let mut stages = 0;
    let mut calls = 0;
    while let Some(header) = lines.next() {
        let h: Vec<_> = header.split_whitespace().collect();
        assert_eq!(h[0], "STAGE");
        let rows: u32 = h[1].parse().unwrap();
        let n: usize = h[2].parse().unwrap();
        let expected: Vec<_> = (0..n)
            .map(|_| {
                let x: Vec<_> = lines.next().unwrap().split_whitespace().collect();
                let v: Vec<u32> = x[2..9].iter().map(|s| s.parse().unwrap()).collect();
                (x[0], x[1], v, raw(x[9]))
            })
            .collect();
        let kv = &expected[0].3;
        let ap = &expected[if rows == 16 { 2 } else { 1 }].3;
        let mut a = fresh(rows);
        a.cache_write = FlashKvCache {
            rows,
            kv_heads: word(kv, 80),
            head_dim: word(kv, 84),
            block_size: word(kv, 88),
            key: wide(kv, 0),
            value: wide(kv, 8),
            cache: wide(kv, 16),
            slots: wide(kv, 32),
            key_stride: wide(kv, 64),
            value_stride: wide(kv, 72),
            k_scale: wide(kv, 96),
            v_scale: wide(kv, 104),
        };
        a.attention.buffers = Buffers {
            query: wide(ap, 0),
            cache: wide(ap, 8),
            cache_blocks: 512,
            output: wide(ap, 112),
            lse: wide(ap, 160),
            partial_output: wide(ap, 120),
            partial_lse: wide(ap, 168),
            query_cu_lengths: wide(ap, 224),
            key_cu_lengths: wide(ap, 232),
            used_key_lengths: wide(ap, 248),
            block_table: wide(ap, 352),
        };
        a.canonical_query = if rows == 16 {
            wide(&expected[1].3, 520)
        } else {
            wide(ap, 0)
        };
        a.canonical_output = if rows == 16 {
            wide(&expected[4].3, 512)
        } else {
            wide(ap, 112)
        };
        let mut i = 0;
        a.build(|c| {
            let (name, sha, v, original) = &expected[i];
            assert_eq!((c.entry, c.module_sha256), (*name, *sha));
            assert_eq!(c.grid, v[..3]);
            assert_eq!(c.block, v[3..6]);
            assert_eq!(c.dynamic_shared, v[6]);
            let mut p = original.clone();
            if name.contains("flash_fwd_splitkv_") {
                for (b, e) in [(108, 112), (377, 380), (466, 472)] {
                    p[b..e].fill(0);
                }
            }
            if name.contains("direct_copy") {
                for (b, e) in [(60, 312), (344, 512), (528, 544)] {
                    p[b..e].fill(0);
                }
            }
            assert_eq!(c.parameters, p, "substage rows{} call{} {}", rows, i, name);
            i += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(i, n);
        stages += 1;
        calls += n;
    }
    assert_eq!((stages, calls), (108, 360));
    eprintln!("Matched108 original KV/attention substages:360 calls in original order");
}
