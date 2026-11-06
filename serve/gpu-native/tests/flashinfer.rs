// SPDX-License-Identifier: MIT
//! Original attention ABI and compiler-image checks. These are host fixtures,
//! never evidence of an OS kernel launch or full-model numerical acceptance.
use modelos_gpu_native::{flashinfer::*, flashinfer_plan::*, Cubin, Error};
use std::{fs, path::Path, process::Command};
fn u32at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
fn u64at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}
fn hex(s: &str) -> Vec<u8> {
    s.as_bytes()
        .chunks_exact(2)
        .map(|v| u8::from_str_radix(std::str::from_utf8(v).unwrap(), 16).unwrap())
        .collect()
}
fn bindings() -> Bindings {
    Bindings {
        q: 0x100000,
        k: 0x200000,
        v: 0x300000,
        qo: 0x400000,
        indptr: 0x500000,
        indices: 0x600000,
        last: 0x700000,
        output: 0x800000,
        lse: 0,
        integer: 0x900000,
        floating: 0x1000000,
        q_stride: 4096,
        kv_stride: 1024,
    }
}
#[test]
fn factory_rejects_wrong_plan_type_misalignment_and_unsupported_layouts() {
    let r = Resources {
        multiprocessors: 170,
        decode_blocks_per_sm: 9,
    };
    let d = decode_plan(&[129], r).unwrap();
    let p = prefill_plan(&[65], &[128], r).unwrap();
    let b = bindings();
    assert!(matches!(b.ragged(&d), Err(Error::Invalid)));
    assert!(matches!(b.decode(&p), Err(Error::Invalid)));
    assert!(b.decode(&d).is_ok());
    assert!(b.ragged(&p).is_ok());
    assert!(b.paged(&p).is_ok());
    for bad in [
        Bindings { integer: 0, ..b },
        Bindings { q: b.q + 1, ..b },
        Bindings {
            last: b.last + 2,
            ..b
        },
        Bindings { floating: 0, ..b },
        Bindings { q_stride: 128, ..b },
    ] {
        assert!(bad.decode(&d).is_err());
    }
    assert!(Bindings {
        kv_stride: 4096,
        ..b
    }
    .paged(&p)
    .is_err());
    assert!(Bindings {
        kv_stride: 4096,
        ..b
    }
    .ragged(&p)
    .is_ok());
    assert!(b.reduction(&p, 170, 10).is_err());
    assert!(b.reduction(&d, 0, 10).is_err());
    let m = merge(387, 0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0).unwrap();
    assert_eq!(m.grid, [387, 1, 1]);
    assert_eq!(u32at(m.arguments(), 52), 128);
}

#[test]
fn fresh_factories_match_all_observed_original_arguments_and_geometry() {
    let Ok(root) = std::env::var("MODELOS_NATIVE_ATTENTION_INVENTORY") else {
        eprintln!("SKIP original attention inventory absent");
        return;
    };
    let script = r#"
import json,pathlib,sys
r=json.loads((pathlib.Path(sys.argv[1])/'inventory.json').read_text());w=r['workload'];assert r['pass_'] and w['pass_']
rows={x['label']:x for x in w['records']}
for l in r['launches']:
 row=rows[l['phase']];kind,b,q,kv=row['case'];name=l['name']
 typ='decode' if 'BatchDecode' in name else 'ragged' if 'Ragged' in name else 'paged' if 'Paged' in name else 'reduce' if 'Persistent' in name else 'merge'
 # Learn test bindings from actual typed parameters; no blob is ever given
 # to the production factory. Pointer relocation is tested independently.
 a=bytearray(max(x['offset']+x['size'] for x in l['parameters']))
 for p in l['parameters']:a[p['offset']:p['offset']+p['size']]=bytes.fromhex(p['hex'])
 plan=row['plans'].get('decode' if kind=='decode' else 'ragged' if typ=='ragged' else 'paged',{})
 print(typ,b,q,kv,w['device_cores'],plan.get('int_buffer',0),plan.get('float_buffer',0),*l['grid'],*l['block'],l['dynamic_shared'],a.hex())
"#;
    let output = Command::new("python3")
        .arg("-c")
        .arg(script)
        .arg(&root)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let mut count = 0;
    for line in std::str::from_utf8(&output.stdout).unwrap().lines() {
        let mut words = line.split_whitespace();
        let kind = words.next().unwrap();
        let mut next = || words.next().unwrap().parse::<u64>().unwrap();
        let batch = next() as usize;
        let rows = next() as u32;
        let kv = next() as u32;
        let sm = next() as u32;
        let integer = next();
        let floating = next();
        let grid = [next() as u32, next() as u32, next() as u32];
        let block = [next() as u32, next() as u32, next() as u32];
        let shared = next() as u32;
        let mut expected = hex(words.next().unwrap());
        let r = Resources {
            multiprocessors: sm,
            decode_blocks_per_sm: 9,
        };
        let built = if kind == "merge" {
            merge(
                batch as u32 * rows,
                u64at(&expected, 0),
                u64at(&expected, 8),
                u64at(&expected, 16),
                u64at(&expected, 24),
                u64at(&expected, 32),
                u64at(&expected, 40),
            )
            .unwrap()
        } else if kind == "reduce" {
            let n = u32at(&expected, 40);
            // Decode and prefill reductions use the corresponding fresh live plan.
            let decode = n == batch as u32;
            let plan = if decode {
                decode_plan(&vec![kv; batch], r).unwrap()
            } else {
                prefill_plan(
                    &vec![rows; batch],
                    &vec![if kv == 0 { rows } else { kv }; batch],
                    r,
                )
                .unwrap()
            };
            let a = plan.info();
            let integer = u64at(&expected, 16) - a[if decode { 5 } else { 7 }];
            let b = Bindings {
                integer,
                floating: u64at(&expected, 0),
                output: u64at(&expected, 24),
                lse: u64at(&expected, 32),
                ..bindings()
            };
            // p44..48 aligns the dynamic sequence-length pointer; upstream host stack
            // padding is not a semantic parameter.
            expected[44..48].fill(0);
            b.reduction(&plan, sm, 10).unwrap()
        } else {
            let decode = kind == "decode";
            let paged = kind == "paged" || decode;
            let plan = if decode {
                decode_plan(&vec![kv; batch], r).unwrap()
            } else {
                prefill_plan(
                    &vec![rows; batch],
                    &vec![if kind == "ragged" { rows } else { kv }; batch],
                    r,
                )
                .unwrap()
            };
            let out_at = if decode {
                112
            } else if paged {
                120
            } else {
                40
            };
            let out = u64at(&expected, out_at);
            let lse = u64at(&expected, out_at + 8);
            let b = Bindings {
                q: u64at(&expected, 0),
                k: u64at(&expected, if paged { 64 } else { 8 }),
                v: u64at(&expected, if paged { 72 } else { 16 }),
                qo: if decode {
                    0
                } else {
                    u64at(&expected, if paged { 112 } else { 24 })
                },
                indptr: u64at(&expected, if paged { 88 } else { 32 }),
                indices: if paged { u64at(&expected, 80) } else { 0 },
                last: if paged { u64at(&expected, 96) } else { 0 },
                output: if plan.split_kv() { 0x100000 } else { out },
                lse: if plan.split_kv() { 0 } else { lse },
                integer,
                floating,
                q_stride: u32at(
                    &expected,
                    if decode {
                        176
                    } else if paged {
                        268
                    } else {
                        192
                    },
                ),
                kv_stride: if paged { 1024 } else { u32at(&expected, 200) },
            };
            // Optional alibi slopes are supplied upstream even with ALIBI=false;
            // DefaultAttention<false,false,false,false> never dereferences this field.
            let alibi = if decode {
                128
            } else if paged {
                176
            } else {
                96
            };
            expected[alibi..alibi + 8].fill(0);
            if !decode {
                let (div, pad, tail1, tail2) = if paged {
                    (136, 0, 360, 380)
                } else {
                    (56, 244, 304, 324)
                };
                expected[div + 20..div + 24].fill(0);
                if pad != 0 {
                    expected[pad..pad + 4].fill(0);
                }
                expected[tail1 + 4..tail1 + 8].fill(0);
                expected[tail2 + 1..tail2 + 4].fill(0);
            } else {
                expected[189..192].fill(0);
                expected[233..240].fill(0);
            }
            if decode {
                b.decode(&plan).unwrap()
            } else if paged {
                b.paged(&plan).unwrap()
            } else {
                b.ragged(&plan).unwrap()
            }
        };
        assert_eq!(built.grid, grid, "{kind} b{batch} q{rows} kv{kv}");
        assert_eq!(built.block, block);
        assert_eq!(built.dynamic_shared, shared);
        let actual = built.arguments();
        assert_eq!(actual.len(), expected.len());
        for i in 0..expected.len() {
            assert_eq!(
                actual[i], expected[i],
                "{kind} b{batch} q{rows} kv{kv} byte{i}"
            );
        }
        count += 1;
    }
    assert!(
        [29, 32].contains(&count),
        "unexpected producer launch coverage"
    );
}

#[test]
fn original_attention_entries_are_admitted_by_the_same_cubin_loader() {
    let Ok(root) = std::env::var("MODELOS_NATIVE_ATTENTION_INVENTORY") else {
        return;
    };
    let script = r#"
import hashlib,json,pathlib,sys
p=pathlib.Path(sys.argv[1]);r=json.loads((p/'inventory.json').read_text());names={l['name'] for l in r['launches']}
for file in p.glob('module-*.cubin'):
 assert hashlib.sha256(file.read_bytes()).hexdigest()==r['files'][file.name]
 for name in sorted(names):print(file.name,name)
"#;
    let output = Command::new("python3")
        .arg("-c")
        .arg(script)
        .arg(&root)
        .output()
        .unwrap();
    assert!(output.status.success());
    let mut admitted = std::collections::BTreeSet::new();
    for line in std::str::from_utf8(&output.stdout).unwrap().lines() {
        let (file, name) = line.split_once(' ').unwrap();
        let blob = fs::read(Path::new(&root).join(file)).unwrap();
        let cubin = Cubin::parse(&blob).unwrap();
        if let Ok(kernel) = cubin.kernel(name) {
            assert_eq!(kernel.local_bytes, 0);
            let mut image = vec![0; cubin.image_bytes().unwrap()];
            cubin
                .load_with(&mut image, 0x4200000000, |symbol| {
                    assert_eq!(symbol, "__assertfail");
                    Some(0x4300000000)
                })
                .unwrap();
            admitted.insert(name.to_string());
        }
    }
    assert!(
        [8, 9].contains(&admitted.len()),
        "unexpected producer kernel coverage"
    );
}
