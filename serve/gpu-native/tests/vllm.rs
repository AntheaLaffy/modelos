// SPDX-License-Identifier: MIT
use modelos_gpu_native::{vllm::*, Cubin, Error};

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
fn config(rows: u32, p: &[u8]) -> FlashKvCache {
    FlashKvCache {
        rows,
        kv_heads: word(p, 80),
        head_dim: word(p, 84),
        block_size: word(p, 88),
        key: wide(p, 0),
        value: wide(p, 8),
        cache: wide(p, 16),
        slots: wide(p, 32),
        key_stride: wide(p, 64),
        value_stride: wide(p, 72),
        k_scale: wide(p, 96),
        v_scale: wide(p, 104),
    }
}
// Independent actual vLLM r5 calls: cupti-323 correlations 1827292/1766592,
// module88 SHA256 974f6ddc5d71ae1911b6e56393048186b4a0b38f63e91f8e35129991a51da779.
// Copies argument bytes only; never a production runtime address input.
const WITNESSES: [(u32, &str); 2] = [
    (
        1,
        concat!(
            "00702029097f000000682029097f0000000000c2067f0000000100c2067f0000",
            "0000ded0097f0000008000000000000000080000000000000001000000000000",
            "0004000000000000001800000000000008000000800000001000000000000000",
            "00b4a1030e7f000000b6a1030e7f00000000000000000000"
        ),
    ),
    (
        16,
        concat!(
            "00002729097f000000282429097f0000000000c2067f0000000100c2067f0000",
            "0000ded0097f0000008000000000000000080000000000000001000000000000",
            "0004000000000000001800000000000008000000800000001000000000000000",
            "00b4a1030e7f000000b6a1030e7f00000000000000000000"
        ),
    ),
];

#[test]
fn original_vllm_b1_b16_argument_bytes_and_geometry_match() {
    for (rows, hex) in WITNESSES {
        let witness = raw(hex);
        assert_eq!(witness.len(), 120);
        let c = config(rows, &witness);
        let l = c.build().unwrap();
        assert_eq!(l.parameters.as_slice(), &witness[..116]);
        assert_eq!(l.grid, [rows, 1, 1]);
        assert_eq!(l.block, [512, 1, 1]);
        assert_eq!(l.dynamic_shared, 0);
        for (i, [at, n]) in FLASH_KV_RANGES.iter().copied().enumerate() {
            assert_eq!(
                l.argument(i).unwrap(),
                &witness[at as usize..(at + n) as usize]
            );
        }
        assert_eq!(l.argument(16), Err(Error::Arguments));
        // Fresh row extent is data: cache layout and input strides stay fixed.
        for live in [3, 65, 2048] {
            let l = FlashKvCache { rows: live, ..c }.build().unwrap();
            assert_eq!(l.grid, [live, 1, 1]);
            assert_eq!(l.parameters.as_slice(), &witness[..116]);
        }
    }
}

#[test]
fn invalid_views_and_arithmetic_never_produce_a_launch() {
    let c = config(16, &raw(WITNESSES[1].1));
    for bad in [
        FlashKvCache { rows: 0, ..c },
        FlashKvCache {
            rows: u32::MAX,
            ..c
        },
        FlashKvCache { kv_heads: 0, ..c },
        FlashKvCache { head_dim: 0, ..c },
        FlashKvCache { block_size: 0, ..c },
        FlashKvCache {
            block_size: u32::MAX,
            ..c
        },
        FlashKvCache {
            key_stride: 1023,
            ..c
        },
        FlashKvCache {
            value_stride: 1023,
            ..c
        },
        FlashKvCache {
            key_stride: u64::MAX,
            ..c
        },
        FlashKvCache {
            value_stride: i64::MAX as u64,
            ..c
        },
        FlashKvCache {
            key: c.key + 2,
            ..c
        },
        FlashKvCache { value: 0, ..c },
        FlashKvCache {
            cache: (1 << 57) - 16,
            ..c
        },
        FlashKvCache {
            slots: c.slots + 4,
            ..c
        },
        FlashKvCache {
            k_scale: c.k_scale + 2,
            ..c
        },
        FlashKvCache { v_scale: 0, ..c },
        FlashKvCache {
            head_dim: i32::MAX as u32,
            kv_heads: 2,
            ..c
        },
    ] {
        assert!(bad.build().is_err());
    }
}

#[test]
fn selected_production_calls_and_original_elf_agree_with_the_descriptor() {
    let path = std::env::var("MODELOS_VLLM_PROVENANCE").unwrap_or_else(|_| {
        "/workspaces/modelos/jobs/core-qwen8b-codex-vllm-capture-r5/provenance-r1.json".into()
    });
    if !std::path::Path::new(&path).exists() {
        eprintln!(
            "SKIP external vLLM provenance absent; two portable witness/validation tests still run"
        );
        return;
    }
    let script = r#"import json,sys
for e in json.load(open(sys.argv[1]))['executions']:
 for k in e['kernels']:
  if 'reshape_and_cache_flash_kernel' not in k['name']:continue
  assert k['arguments_match_observed_entry']
  p=bytearray(116)
  for a in k['provenance']['launch']['parameters']:p[a['offset']:a['offset']+a['size']]=bytes.fromhex(a['hex'])
  print(*k['grid'],*k['block'],k['dynamic_shared'],k['loaded_module_candidates'][0]['file'],p.hex())
"#;
    let o = std::process::Command::new("python3")
        .args(["-c", script, &path])
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let mut count = 0;
    for line in std::str::from_utf8(&o.stdout).unwrap().lines() {
        let x: Vec<_> = line.split_whitespace().collect();
        let v: Vec<u32> = x[..7].iter().map(|s| s.parse().unwrap()).collect();
        let expected = raw(x[8]);
        let l = config(v[0], &expected).build().unwrap();
        assert_eq!(l.parameters.as_slice(), expected);
        assert_eq!(l.grid, v[..3]);
        assert_eq!(l.block, v[3..6]);
        assert_eq!(l.dynamic_shared, v[6]);
        let blob = std::fs::read(x[7]).unwrap();
        let cubin = Cubin::parse(&blob).unwrap();
        let kernel = cubin.kernel(FLASH_KV_ENTRY).unwrap();
        assert_eq!(kernel.parameter_bytes as usize,l.parameters.len());
        assert_eq!(kernel.parameter_bytes,116);
        let mut ranges: Vec<_> = kernel
            .parameters()
            .map(|p| {
                let p = p.unwrap();
                (p.ordinal, [u32::from(p.offset), u32::from(p.bytes)])
            })
            .collect();
        ranges.sort_by_key(|p| p.0);
        assert_eq!(
            ranges.iter().map(|p| p.1).collect::<Vec<_>>(),
            FLASH_KV_RANGES
        );
        let mut cb = vec![0; 4096];
        let args: Vec<_> = (0..16).map(|i| l.argument(i).unwrap()).collect();
        kernel.arguments(&mut cb, &args).unwrap();
        assert_eq!(
            &cb[kernel.parameter_base as usize..kernel.parameter_base as usize + 116],
            &l.parameters
        );
        count += 1;
    }
    assert_eq!(count, 72);
}

#[test]
fn all_selected_original_vllm_entries_load_without_binary_changes() {
    let path = std::env::var("MODELOS_VLLM_ENTRY_PROVENANCE").unwrap_or_else(|_| {
        "/workspaces/modelos/jobs/core-qwen8b-codex-vllm-capture-r7/provenance-r2.json".into()
    });
    if !std::path::Path::new(&path).exists() {
        eprintln!("SKIP external corrected r7 report absent; portable witness tests still run");
        return;
    }
    let fault_root = std::env::var("MODELOS_NATIVE_FAULT")
        .unwrap_or_else(|_| "/workspaces/modelos/assets/native-fault-r2".into());
    let fault_root = std::path::Path::new(&fault_root);
    if !(fault_root.join("fault.cubin").is_file() && fault_root.join("fault-asm.cubin").is_file()) {
        eprintln!("SKIP original libcuda assertion imports absent; no replacement is synthesized");
        return;
    }
    // Host-only linking at caller-chosen VAs, using actual original NVIDIA
    // device functions. No assertion code or syscall table is executed here.
    let table_blob = std::fs::read(fault_root.join("fault-asm.cubin")).unwrap();
    let table = Cubin::parse(&table_blob).unwrap();
    let mut table_image = vec![0; table.image_bytes().unwrap()];
    table.load(&mut table_image, 0x4100000000).unwrap();
    let table_address =
        0x4100000000 + table.function_offset("__cuda_syscall_asmFuncs").unwrap() as u64;
    let fault_blob = std::fs::read(fault_root.join("fault.cubin")).unwrap();
    let fault = Cubin::parse(&fault_blob).unwrap();
    let mut fault_image = vec![0; fault.image_bytes().unwrap()];
    fault
        .load_with(&mut fault_image, 0x4200000000, |name| {
            assert_eq!(name, "__cuda_syscall_asmFuncs");
            Some(table_address)
        })
        .unwrap();
    let assertion_address = 0x4200000000 + fault.function_offset("__assertfail").unwrap() as u64;
    let script = r#"import json,sys
from pathlib import Path
from serve.image.native_vllm import collect
seen=set();base=Path(sys.argv[1])
for report in [base,base.with_name('prefill-provenance-r1.json')]:
 entries,evidence=collect(report.parent/'kernel-capture',report,infer_entries=True)
 assert evidence['excluded_launches']==0
 launches={}
 for e in json.load(open(report))['executions']:
  for k in e['kernels']:
   for candidate in k['loaded_module_candidates']:
    launches.setdefault((k['name'],candidate['sha256']),k['provenance']['launch'])
 for entry in entries:
  key=entry['entry'],entry['provenance']['sha256']
  if key in seen:continue
  seen.add(key);launch=launches[key]
  print(entry['entry'],entry['path'],*[f"{p['offset']}:{p['size']}:{p['hex']}" for p in launch['parameters']])
"#;
    let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let out = std::process::Command::new("python3")
        .args(["-c", script, &path])
        .current_dir(repo)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mut count = 0;
    for line in std::str::from_utf8(&out.stdout).unwrap().lines() {
        let fields: Vec<_> = line.split_whitespace().collect();
        let blob = std::fs::read(fields[1]).unwrap();
        let cubin = Cubin::parse(&blob).unwrap();
        let mut image = vec![0; cubin.image_bytes().unwrap()];
        cubin
            .load_with(&mut image, 0x4000000000, |name| {
                assert_eq!(name, "__assertfail");
                Some(assertion_address)
            })
            .unwrap_or_else(|error| panic!("{}: {:?}", fields[0], error));
        let kernel = cubin.kernel(fields[0]).unwrap();
        let values: Vec<_> = fields[2..]
            .iter()
            .map(|field| {
                let part: Vec<_> = field.split(':').collect();
                let bytes = raw(part[2]);
                assert_eq!(bytes.len(), part[1].parse::<usize>().unwrap());
                (part[0].parse::<usize>().unwrap(), bytes)
            })
            .collect();
        let args: Vec<_> = values.iter().map(|p| p.1.as_slice()).collect();
        let mut cb = vec![0; 4096];
        kernel.arguments(&mut cb, &args).unwrap();
        for (offset, bytes) in values {
            let at = kernel.parameter_base as usize + offset;
            assert_eq!(&cb[at..at + bytes.len()], bytes);
        }
        count += 1;
    }
    assert_eq!(count, 34);
}

// Original r7 launch-argument witnesses. Padding outside argument ranges is zero.
const TRITON_WITNESSES: [(u32, &str, &str); 3] = [
    (1,"00982019e27f000000582119e27f0000003000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000","00202019e27f000000002019e27f000000e4a1f7e67f000000402019e27f00000100000000100000000000000000000000000000000000000000000000000000"),
    (16,"00802919e27f000000803519e27f0000000003000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000","00002219e27f000000002019e27f000000e4a1f7e67f000000002419e27f00001000000000100000000000000000000000000000000000000000000000000000"),
    (2048,"0000c06ee27f00000000c074e27f0000000080010000000000000000000000000000000000000000000000000000000000000000000000000000000000000000","0000406be27f00000000406ae27f000000e4a1f7e67f00000000406ce27f00000008000000100000000000000000000000000000000000000000000000000000"),
];
fn triton_config(name: &str, rows: u32, p: &[u8]) -> TritonLaunch {
    if name == SILU_ENTRY {
        SiluMul {
            rows,
            gate_up: wide(p, 0),
            output: wide(p, 8),
        }
        .build()
        .unwrap()
    } else {
        assert_eq!(name, RMS0_ENTRY);
        RmsNorm0 {
            rows,
            operands: [wide(p, 0), wide(p, 8), wide(p, 16), wide(p, 24)],
        }
        .build()
        .unwrap()
    }
}
#[test]
fn three_observed_shapes_match_original_silu_and_norm_arguments() {
    for (rows, silu, rms) in TRITON_WITNESSES {
        for (name, hex, count, grid, shared) in [
            (SILU_ENTRY, silu, 5, [rows * 24, 1, 1], 0),
            (RMS0_ENTRY, rms, 8, [rows, 1, 1], 32),
        ] {
            let expected = raw(hex);
            let l = triton_config(name, rows, &expected);
            assert_eq!(l.parameters.as_slice(), expected);
            assert_eq!(l.grid, grid);
            assert_eq!(l.block, [256, 1, 1]);
            assert_eq!(l.count, count);
            assert_eq!(l.dynamic_shared, shared);
            assert_eq!(l.argument(count as usize), Err(Error::Arguments));
            let fresh = triton_config(name, 3, &expected);
            assert_eq!(
                fresh.grid,
                if name == SILU_ENTRY {
                    [72, 1, 1]
                } else {
                    [3, 1, 1]
                }
            );
            let scalar = if name == SILU_ENTRY { 16 } else { 32 };
            assert_eq!(
                word(&fresh.parameters, scalar),
                if name == SILU_ENTRY { 3 * 12288 } else { 3 }
            );
        }
    }
}
#[test]
fn triton_descriptors_reject_invalid_extents_and_argument_ranges() {
    let silu = SiluMul {
        rows: 1,
        gate_up: 0x4200000000,
        output: 0x4300000000,
    };
    for bad in [
        SiluMul { rows: 0, ..silu },
        SiluMul {
            rows: 174763,
            ..silu
        },
        SiluMul { gate_up: 0, ..silu },
        SiluMul {
            output: silu.output + 2,
            ..silu
        },
        SiluMul {
            gate_up: (1 << 57) - 16,
            ..silu
        },
    ] {
        assert!(bad.build().is_err());
    }
    let norm = RmsNorm0 {
        rows: 1,
        operands: [0x4200000000, 0x4300000000, 0x4400000000, 0x4500000000],
    };
    for rows in [0, 524288, u32::MAX] {
        assert!(RmsNorm0 { rows, ..norm }.build().is_err());
    }
    for index in 0..4 {
        let mut bad = norm;
        bad.operands[index] = 0;
        assert!(bad.build().is_err());
        bad = norm;
        bad.operands[index] += 2;
        assert!(bad.build().is_err());
        bad = norm;
        bad.operands[index] = (1 << 57) - 16;
        assert!(bad.build().is_err());
    }
    let mut l = norm.build().unwrap();
    l.ranges[0] = [u32::MAX, 8];
    assert_eq!(l.argument(0), Err(Error::Bounds));
}
#[test]
fn all_actual_silu_and_norm_calls_across_decode_and_prefill_match() {
    let job = std::path::Path::new("/workspaces/modelos/jobs/core-qwen8b-codex-vllm-capture-r7");
    if !["provenance-r2.json", "prefill-provenance-r1.json"]
        .iter()
        .all(|p| job.join(p).is_file())
    {
        eprintln!("SKIP external r7 reports absent; portable shape witnesses still run");
        return;
    }
    let script = r#"import hashlib,json,sys
from pathlib import Path
for file in ['provenance-r2.json','prefill-provenance-r1.json']:
 for e in json.load(open(Path(sys.argv[1])/file))['executions']:
  for k in e['kernels']:
   if k['name'] not in ['triton_poi_fused_mul_silu_slice_1','triton_red_fused_fused_add_rms_norm_0']:continue
   assert k['arguments_match_observed_entry']
   c=k['loaded_module_candidates'][0];p=bytearray(64)
   for a in k['provenance']['launch']['parameters']:p[a['offset']:a['offset']+a['size']]=bytes.fromhex(a['hex'])
   if 'silu' in k['name']:
    elements=int.from_bytes(p[16:20],'little');assert elements%12288==0;rows=elements//12288
   else:
    rows=int.from_bytes(p[32:36],'little');assert int.from_bytes(p[36:40],'little')==4096
   digest=hashlib.sha256(Path(c['file']).read_bytes()).hexdigest();assert digest==c['sha256']
   print(k['name'],rows,*k['grid'],*k['block'],k['dynamic_shared'],c['file'],digest,p.hex())
"#;
    let out = std::process::Command::new("python3")
        .args(["-c", script, job.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mut counts = [0, 0];
    for line in std::str::from_utf8(&out.stdout).unwrap().lines() {
        let x: Vec<_> = line.split_whitespace().collect();
        let v: Vec<u32> = x[1..9].iter().map(|s| s.parse().unwrap()).collect();
        let expected = raw(x[11]);
        let l = triton_config(x[0], v[0], &expected);
        assert_eq!(l.parameters.as_slice(), expected);
        assert_eq!(l.grid, v[1..4]);
        assert_eq!(l.block, v[4..7]);
        assert_eq!(l.dynamic_shared, v[7]);
        let index = if x[0] == SILU_ENTRY { 0 } else { 1 };
        counts[index] += 1;
        assert_eq!(
            x[10],
            if index == 0 {
                SILU_CUBIN_SHA256
            } else {
                RMS0_CUBIN_SHA256
            }
        );
        let blob = std::fs::read(x[9]).unwrap();
        let c = Cubin::parse(&blob).unwrap();
        let k = c.kernel(x[0]).unwrap();
        let mut layout: Vec<_> = k
            .parameters()
            .map(|p| {
                let p = p.unwrap();
                (p.ordinal, [u32::from(p.offset), u32::from(p.bytes)])
            })
            .collect();
        layout.sort_by_key(|p| p.0);
        assert_eq!(layout.len(), l.count as usize);
        assert_eq!(
            layout.iter().map(|p| p.1).collect::<Vec<_>>(),
            l.ranges[..l.count as usize]
        );
        let args: Vec<_> = (0..l.count as usize)
            .map(|i| l.argument(i).unwrap())
            .collect();
        let mut cb = vec![0; 4096];
        k.arguments(&mut cb, &args).unwrap();
        for [offset, bytes] in &l.ranges[..l.count as usize] {
            let at = k.parameter_base as usize + *offset as usize;
            assert_eq!(
                &cb[at..at + *bytes as usize],
                &expected[*offset as usize..(*offset + *bytes) as usize]
            );
        }
    }
    assert_eq!(counts, [108, 108]);
}
