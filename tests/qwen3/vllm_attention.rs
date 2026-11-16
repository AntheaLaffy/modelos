// SPDX-License-Identifier: MIT
use modelos_core::models::qwen3::native as native;
use native::{paged_attention::*, Cubin, Error};
fn word(p: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(p[at..at + 4].try_into().unwrap())
}
fn wide(p: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(p[at..at + 8].try_into().unwrap())
}
fn decode(hex: &str) -> Vec<u8> {
    hex.as_bytes()
        .chunks_exact(2)
        .map(|b| u8::from_str_radix(std::str::from_utf8(b).unwrap(), 16).unwrap())
        .collect()
}
fn fresh(shape: Shape) -> Attention {
    let plan = shape.plan(170).unwrap();
    Attention {
        shape,
        device_sms: 170,
        buffers: Buffers {
            query: 0x100000000,
            cache: 0x200000000,
            cache_blocks: 512,
            output: 0x300000000,
            lse: 0x400000000,
            partial_output: if plan.splits > 1 { 0x500000000 } else { 0 },
            partial_lse: if plan.splits > 1 { 0x600000000 } else { 0 },
            query_cu_lengths: if matches!(shape, Shape::Prefill { .. }) {
                0x700000000
            } else {
                0
            },
            key_cu_lengths: 0x800000000,
            used_key_lengths: 0x900000000,
            block_table: 0xa00000000,
        },
    }
}
#[test]
fn three_live_shapes_have_original_geometry_workspace_and_layout() {
    for (shape, splits, grid, combine, layout, bytes, lse, partial, partial_lse) in [
        (
            Shape::Decode { sequences: 1 },
            32,
            [1, 32, 8],
            Some((Entry::Combine32, [8, 1, 1])),
            StorageLayout::HeadMajor,
            8192,
            128,
            524288,
            4096,
        ),
        (
            Shape::Decode { sequences: 16 },
            5,
            [1, 5, 128],
            Some((Entry::Combine8, [128, 1, 1])),
            StorageLayout::GroupMajor,
            131072,
            2048,
            1310720,
            10240,
        ),
        (
            Shape::Prefill { tokens: 2048 },
            0,
            [32, 1, 32],
            None,
            StorageLayout::HeadMajor,
            16777216,
            262144,
            0,
            0,
        ),
    ] {
        let l = fresh(shape).build().unwrap();
        assert_eq!(l.plan.splits, splits);
        assert_eq!(l.plan.layout, layout);
        assert_eq!(
            (
                l.plan.query_output_bytes,
                l.plan.lse_bytes,
                l.plan.partial_output_bytes,
                l.plan.partial_lse_bytes
            ),
            (bytes, lse, partial, partial_lse)
        );
        assert_eq!(l.forward.grid, grid);
        assert_eq!(l.forward.block, [128, 1, 1]);
        assert_eq!(l.forward.dynamic_shared, 81920);
        assert_eq!(l.combine.as_ref().map(|d| (d.entry, d.grid)), combine);
        if let Some(d) = l.combine {
            assert_eq!(d.block, [128, 1, 1]);
            assert_eq!(d.dynamic_shared, 0);
        }
        let b = fresh(shape).buffers;
        for (at, p) in [
            (0, b.query),
            (8, b.cache),
            (16, b.cache + 256),
            (112, b.output),
            (120, b.partial_output),
            (160, b.lse),
            (168, b.partial_lse),
            (224, b.query_cu_lengths),
            (232, b.key_cu_lengths),
            (248, b.used_key_lengths),
            (352, b.block_table),
        ] {
            assert_eq!(wide(&l.parameters, at), p);
        }
        assert_eq!(word(&l.parameters, 216), 0x3db504f3);
        assert_eq!(word(&l.parameters, 220), 0x3e0293ee);
        assert_eq!(word(&l.parameters, 368), 16);
        assert_eq!(wide(&l.parameters, 360), 512);
        assert_eq!(
            &l.parameters[440..444],
            &[1, u8::from(matches!(shape, Shape::Prefill { .. })), 1, 0]
        );
    }
}
#[test]
fn fresh_object_extents_and_metadata_contract_fail_closed() {
    for shape in [
        Shape::Decode { sequences: 0 },
        Shape::Decode { sequences: 2 },
        Shape::Decode { sequences: 128 },
        Shape::Prefill { tokens: 0 },
        Shape::Prefill { tokens: 2049 },
        Shape::Prefill { tokens: u32::MAX },
    ] {
        assert!(matches!(shape.plan(170), Err(Error::Unsupported)));
    }
    let mut a = fresh(Shape::Decode { sequences: 1 });
    a.device_sms = 169;
    assert!(matches!(a.build(), Err(Error::Unsupported)));
    for shape in [
        Shape::Decode { sequences: 1 },
        Shape::Decode { sequences: 16 },
        Shape::Prefill { tokens: 2048 },
    ] {
        for field in 0..8 {
            let mut a = fresh(shape);
            let at = match field {
                0 => &mut a.buffers.query,
                1 => &mut a.buffers.output,
                2 => &mut a.buffers.lse,
                3 => &mut a.buffers.cache,
                4 => &mut a.buffers.key_cu_lengths,
                5 => &mut a.buffers.used_key_lengths,
                6 => &mut a.buffers.block_table,
                _ => {
                    if matches!(shape, Shape::Prefill { .. }) {
                        &mut a.buffers.query_cu_lengths
                    } else {
                        &mut a.buffers.partial_lse
                    }
                }
            };
            // One i32 used-length at the final aligned address is valid;
            // test its first out-of-range address instead.
            *at = if field == 5 { 1 << 57 } else { (1 << 57) - 4 };
            assert!(a.build().is_err());
        }
        let mut a = fresh(shape);
        a.buffers.cache_blocks = 0;
        assert!(matches!(a.build(), Err(Error::Invalid)));
    }
    let mut edge = fresh(Shape::Decode { sequences: 1 });
    edge.buffers.used_key_lengths = (1 << 57) - 4;
    assert!(edge.build().is_ok());
    let mut a = fresh(Shape::Decode { sequences: 1 });
    a.buffers.query_cu_lengths = 0x700000000;
    assert!(matches!(a.build(), Err(Error::Invalid)));
    let mut a = fresh(Shape::Decode { sequences: 16 });
    a.buffers.partial_output = 0;
    assert!(matches!(a.build(), Err(Error::Invalid)));
    let mut a = fresh(Shape::Prefill { tokens: 2048 });
    a.buffers.partial_output = 0x500000000;
    assert!(matches!(a.build(), Err(Error::Invalid)));
}
#[test]
fn all_original_attention_operands_geometry_and_elf_parameters_match() {
    let job = std::path::Path::new("/workspaces/modelos/jobs/core-qwen8b-codex-vllm-capture-r7");
    if !job.join("prefill-provenance-r1.json").is_file() {
        eprintln!("SKIP external saved r7 production witnesses absent");
        return;
    }
    let code = r#"import json,sys
from pathlib import Path
job=Path(sys.argv[1]);checked={}
for file in ['provenance-r2.json','prefill-provenance-r1.json']:
 for e in json.loads((job/file).read_text())['executions']:
  for k in e['kernels']:
   if 'flash_fwd_splitkv_' not in k['name']:continue
   p=k['provenance']['launch']['parameters'];assert len(p)==1 and p[0]['offset']==0 and p[0]['size']==472
   c=k['loaded_module_candidates'][0];path=Path(c['file'])
   if path not in checked:checked[path]=str(path)
   assert path.is_file()
   print(k['name'],c['file'],c['file'],*k['grid'],*k['block'],k['dynamic_shared'],p[0]['hex'])
"#;
    let out = std::process::Command::new("python3")
        .args(["-c", code, job.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mut counts = [0; 4];
    let mut nonzero_padding = 0;
    for line in std::str::from_utf8(&out.stdout).unwrap().lines() {
        let x: Vec<_> = line.split_whitespace().collect();
        let mut p = decode(x[10]);
        assert_eq!(p.len(), 472);
        let shape = if p[465] == 1 {
            Shape::Decode {
                sequences: word(&p, 176),
            }
        } else {
            Shape::Prefill {
                tokens: word(&p, 212),
            }
        };
        let b = Buffers {
            query: wide(&p, 0),
            cache: wide(&p, 8),
            cache_blocks: 512,
            output: wide(&p, 112),
            lse: wide(&p, 160),
            partial_output: wide(&p, 120),
            partial_lse: wide(&p, 168),
            query_cu_lengths: wide(&p, 224),
            key_cu_lengths: wide(&p, 232),
            used_key_lengths: wide(&p, 248),
            block_table: wide(&p, 352),
        };
        let l = Attention {
            shape,
            device_sms: 170,
            buffers: b,
        }
        .build()
        .unwrap();
        let d = if x[0].contains("combine") {
            l.combine.as_ref().unwrap()
        } else {
            &l.forward
        };
        assert_eq!(d.entry.identity().1, x[0]);
        counts[match d.entry {
            Entry::Decode => 0,
            Entry::Prefill => 1,
            Entry::Combine32 => 2,
            Entry::Combine8 => 3,
        }] += 1;
        let padding = [
            108, 109, 110, 111, 377, 378, 379, 466, 467, 468, 469, 470, 471,
        ];
        nonzero_padding += usize::from(padding.iter().any(|&i| p[i] != 0));
        // Independently guarded by original-instruction disassembly test. No
        // meaningful field is masked; constructor always uses fresh zero pad.
        for i in padding {
            p[i] = 0;
        }
        assert_eq!(l.parameters.as_slice(), p, "{}", x[0]);
        let v: Vec<u32> = x[3..10].iter().map(|s| s.parse().unwrap()).collect();
        assert_eq!(d.grid, v[..3]);
        assert_eq!(d.block, v[3..6]);
        assert_eq!(d.dynamic_shared, v[6]);
        let bytes = std::fs::read(x[1]).unwrap();
        let cubin = Cubin::parse(&bytes).unwrap();
        let kernel = cubin.kernel(x[0]).unwrap();
        let params: Vec<_> = kernel.parameters().map(|p| p.unwrap()).collect();
        assert_eq!(params.len(), 1);
        assert_eq!((params[0].offset, params[0].bytes), (0, 472));
        let mut cb = vec![0; 4096];
        kernel.arguments(&mut cb, &[&l.parameters]).unwrap();
        assert_eq!(
            &cb[kernel.parameter_base as usize..kernel.parameter_base as usize + 472],
            l.parameters
        );
    }
    assert_eq!(counts, [72, 36, 36, 36]);
    assert_eq!(nonzero_padding, 180);
    eprintln!(
        "Matched180 original FA2 calls {:?}, all180 with nonzero unread padding",
        counts
    );
}

#[test]
fn packed_fresh_queries_keep_independent_varlen_batches() {
    for rows in [1,43,128] {
        let shape=Shape::PackedPrefill{tokens_per_sequence:rows};
        let mut attention=fresh(shape);attention.buffers.query_cu_lengths=0x700000000;
        let a=attention.build().unwrap();
        assert_eq!(a.forward.entry,Entry::Prefill);assert!(a.combine.is_none());
        assert_eq!(a.forward.grid,[rows.div_ceil(64),16,32]);
        for(at,value)in[(176,16),(180,rows),(184,rows),(212,rows*16),(444,0)] {
            assert_eq!(word(&a.parameters,at),value);
        }
        assert_eq!(a.plan.query_output_bytes,rows as u64*16*8192);
        assert_eq!(a.parameters[441],1);assert_eq!(a.parameters[465],0);
    }
    assert!(Shape::PackedPrefill{tokens_per_sequence:129}.plan(170).is_err());
}
