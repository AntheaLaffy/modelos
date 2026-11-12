// SPDX-License-Identifier: MIT
//! Compare standard captured vLLM linear calls to existing native constructors.
//! CPU-only, using witness bindings in tests; no CUDA or model execution.
use modelos_gpu_native::{
    gemm::WmmaGemm,
    gemv::Gemv,
    tensor_gemm::{TensorMatrix, Variant},
};
fn word(p: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(p[at..at + 4].try_into().unwrap())
}
fn wide(p: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(p[at..at + 8].try_into().unwrap())
}
#[test]
fn standard_vllm_linear_bytes_and_geometry_match_native_constructors() {
    let job = std::path::Path::new("/workspaces/modelos/jobs/core-qwen8b-codex-vllm-capture-r7");
    if !["provenance-r2.json", "prefill-provenance-r1.json"]
        .iter()
        .all(|p| job.join(p).is_file())
    {
        eprintln!("SKIP external standard r7 linear witnesses absent");
        return;
    }
    let code = r#"import json,sys
from pathlib import Path
for file in ['provenance-r2.json','prefill-provenance-r1.json']:
 for e in json.load(open(Path(sys.argv[1])/file))['executions']:
  for k in e['kernels']:
   if not ('gemvx' in k['name'] or 'Kernel2' in k['name']):continue
   p=k['provenance']['launch']['parameters'];assert len(p)==1
   print(k['name'],*k['grid'],*k['block'],k['dynamic_shared'],p[0]['hex'])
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
    let mut counts = [0, 0, 0];
    let mut padding = 0;
    for (row, line) in std::str::from_utf8(&out.stdout)
        .unwrap()
        .lines()
        .enumerate()
    {
        let x: Vec<_> = line.split_whitespace().collect();
        let name = x[0];
        let v: Vec<u32> = x[1..8].iter().map(|s| s.parse().unwrap()).collect();
        let mut expected: Vec<u8> = x[8]
            .as_bytes()
            .chunks_exact(2)
            .map(|b| u8::from_str_radix(std::str::from_utf8(b).unwrap(), 16).unwrap())
            .collect();
        let (actual, grid, block, shared) = if name.contains("gemvx") {
            let c = Gemv {
                columns: word(&expected, 68),
                inner: word(&expected, 64),
                lanes: word(&expected, 144),
                reserved: 0,
                input: wide(&expected, 16),
                weight: wide(&expected, 0),
                output: wide(&expected, 32),
            };
            let l = if name.contains("ELi7ELb0E") {
                c.build_128()
            } else {
                c.build()
            }
            .unwrap();
            counts[0] += 1;
            (l.parameters.to_vec(), l.grid, l.block, l.dynamic_shared)
        } else if name.contains("wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2") {
            let l = WmmaGemm {
                rows: word(&expected, 0),
                columns: word(&expected, 4),
                inner: word(&expected, 8),
                splits: word(&expected, 32),
                input: wide(&expected, 280),
                weight: wide(&expected, 288),
                source: wide(&expected, 296),
                output: wide(&expected, 304),
            }
            .build()
            .unwrap();
            // Existing documented C++ alignment padding, not a GPU operand.
            padding += usize::from(expected[260..264] != [0; 4]);
            expected[260..264].fill(0);
            counts[1] += 1;
            (l.parameters.to_vec(), l.grid, l.block, l.dynamic_shared)
        } else {
            let variant = if name.contains("_64x256_32x4_tn_align8") {
                Variant::Tile64x256K32FourStage
            } else if name.contains("_128x64_64x3_tn_align8") {
                Variant::Tile128x64K64ThreeStage
            } else {
                panic!("Unrecognized observed linear entry: {}", name)
            };
            let l = TensorMatrix {
                variant,
                rows: word(&expected, 0),
                columns: word(&expected, 4),
                inner: word(&expected, 8),
                splits: word(&expected, 32),
                input: wide(&expected, 344),
                weight: wide(&expected, 352),
                source: wide(&expected, 360),
                output: wide(&expected, 368),
                semaphore: wide(&expected, 48),
            }
            .build()
            .unwrap();
            counts[2] += 1;
            (l.parameters.to_vec(), l.grid, l.block, l.dynamic_shared)
        };
        assert_eq!(grid, v[..3], "grid row{} {}", row, name);
        assert_eq!(block, v[3..6], "block row{} {}", row, name);
        assert_eq!(shared, v[6], "shared row{} {}", row, name);
        let differences: Vec<_> = actual
            .iter()
            .zip(&expected)
            .enumerate()
            .filter_map(|(at, (a, b))| if a == b { None } else { Some((at, *a, *b)) })
            .collect();
        assert_eq!(actual.len(), expected.len());
        assert!(
            differences.is_empty(),
            "argument differences row{} {}: {:?}",
            row,
            name,
            differences
        );
    }
    assert_eq!(counts, [145, 144, 144]);
    eprintln!(
        "Matched linear calls {:?}; WMMA witnesses with ignored alignment padding: {}",
        counts, padding
    );
}
