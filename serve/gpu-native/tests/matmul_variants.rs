// SPDX-License-Identifier: MIT
//! Independent original driver calls, never a run-time parameter template.
use modelos_gpu_native::{
    gemm::{WmmaGemm, WmmaVariant},
    gemv::Gemv,
    tensor_gemm::{TensorMatrix, Variant},
};
#[test]
fn all_admitted_library_variants_reconstruct_the_original_live_arguments() {
    let Ok(root) = std::env::var("MODELOS_NATIVE_MATMUL_INVENTORY") else {
        return;
    };
    let script = r#"import json,pathlib,sys
r=json.load(open(pathlib.Path(sys.argv[1])/'inventory.json'))
assert r['pass_'] is True
for n in r['launches']:
 p=bytearray(max(a['offset']+a['size'] for a in n['parameters']))
 for a in n['parameters']:p[a['offset']:a['offset']+a['size']]=bytes.fromhex(a['hex'])
 print(n['name'],*n['grid'],*n['block'],n['dynamic_shared'],p.hex())
"#;
    let out = std::process::Command::new("python3")
        .args(["-c", script, &root])
        .output()
        .unwrap();
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    let mut w = 0;
    let mut t = 0;
    let mut v = 0;
    let mut reductions = 0;
    let u32at = |p: &[u8], i: usize| u32::from_le_bytes(p[i..i + 4].try_into().unwrap());
    let u64at = |p: &[u8], i: usize| u64::from_le_bytes(p[i..i + 8].try_into().unwrap());
    for line in text.lines() {
        let f: Vec<_> = line.split_whitespace().collect();
        let name = f[0];
        let args: Vec<u32> = f[1..8].iter().map(|n| n.parse().unwrap()).collect();
        let mut expected: Vec<u8> = f[8]
            .as_bytes()
            .chunks_exact(2)
            .map(|b| u8::from_str_radix(std::str::from_utf8(b).unwrap(), 16).unwrap())
            .collect();
        let (actual, grid, block, shared) = if name.contains("wmma") {
            // LinearCombinationRelu<float>::Params aligns alpha_ptr to8:
            // p260..264 is padding, and contains actual host stack bytes.
            expected[260..264].fill(0);
            let variant = if name.contains("32x32_64x2") {
                WmmaVariant::Tile32K64TwoStage
            } else if name.contains("32x32_128x2") {
                WmmaVariant::Tile32K128TwoStage
            } else if name.contains("16x16_128x1") {
                WmmaVariant::Tile16K128OneStage
            } else {
                WmmaVariant::Tile16K128TwoStage
            };
            let l = WmmaGemm {
                rows: u32at(&expected, 0),
                columns: u32at(&expected, 4),
                inner: u32at(&expected, 8),
                splits: u32at(&expected, 32),
                input: u64at(&expected, 280),
                weight: u64at(&expected, 288),
                source: u64at(&expected, 296),
                output: u64at(&expected, 304),
            }
            .build_variant(variant)
            .unwrap();
            w += 1;
            (l.parameters.to_vec(), l.grid, l.block, l.dynamic_shared)
        } else if name.contains("gemm_relu") {
            // BF16 threshold is a16-bit load at p336. p338..344 aligns
            // the next64-bit pointer (LDC.64 p344); it is not live data.
            expected[338..344].fill(0);
            let variant = if name.contains("128x128_32x4") {
                Variant::Tile128x128K32FourStage
            } else if name.contains("256x128_32x3") {
                Variant::Tile256x128K32ThreeStage
            } else if name.contains("64x64_32x10") {
                Variant::Tile64x64K32TenStage
            } else if name.contains("64x64_64x6") {
                Variant::Tile64x64K64SixStage
            } else if name.contains("64x64_32x6") {
                Variant::Tile64x64K32SixStage
            } else if name.contains("128x64_64x3") {
                Variant::Tile128x64K64ThreeStage
            } else if name.contains("128x64_32x6") {
                Variant::Tile128x64K32SixStage
            } else if name.contains("64x128_64x3") {
                Variant::Tile64x128K64ThreeStage
            } else if name.contains("64x256_32x4") {
                Variant::Tile64x256K32FourStage
            } else if name.contains("128x256_32x3") {
                Variant::Tile128x256K32ThreeStage
            } else {
                panic!("unsupported tensor op {name}")
            };
            let l = TensorMatrix {
                variant,
                rows: u32at(&expected, 0),
                columns: u32at(&expected, 4),
                inner: u32at(&expected, 8),
                splits: u32at(&expected, 32),
                input: u64at(&expected, 344),
                weight: u64at(&expected, 352),
                source: u64at(&expected, 360),
                output: u64at(&expected, 368),
                semaphore: u64at(&expected, 48),
            }
            .build()
            .unwrap();
            t += 1;
            (l.parameters.to_vec(), l.grid, l.block, l.dynamic_shared)
        } else if name.contains("gemvx") {
            let l = Gemv {
                columns: u32at(&expected, 68),
                inner: u32at(&expected, 64),
                lanes: u32at(&expected, 144),
                reserved: 0,
                input: u64at(&expected, 16),
                weight: u64at(&expected, 0),
                output: u64at(&expected, 32),
            }
            .build()
            .unwrap();
            v += 1;
            (l.parameters.to_vec(), l.grid, l.block, l.dynamic_shared)
        } else if name.contains("splitKreduce") {
            // Inline scalars are selected by the original p44=0. Device scalar
            // addresses are inactive, as in the existing 28-call reduction oracle.
            assert_eq!(u32at(&expected, 44), 0);
            expected[96..112].fill(0);
            let parts = u32at(&expected, 40);
            let l = WmmaGemm {
                rows: u32at(&expected, 12),
                columns: u32at(&expected, 8),
                inner: parts * 64,
                splits: parts,
                input: 0x4200000000,
                weight: 0x4300000000,
                source: u64at(&expected, 72),
                output: u64at(&expected, 64),
            }
            .reduction()
            .unwrap();
            reductions += 1;
            (l.parameters.to_vec(), l.grid, [32, 16, 1], 0)
        } else {
            panic!("unknown class {name}")
        };
        assert!(
            actual == expected,
            "{name}: differences {:?}",
            actual
                .iter()
                .zip(&expected)
                .enumerate()
                .filter_map(|(i, (a, b))| if a != b { Some((i, a, b)) } else { None })
                .collect::<Vec<_>>()
        );
        assert_eq!(grid, &args[..3]);
        assert_eq!(block, &args[3..6]);
        assert_eq!(shared, args[6]);
    }
    assert!(w >= 18 && t >= 26 && v == 5 && reductions >= 10);
}

#[test]
fn qwen_matmul_policy_keeps_original_choices_or_exact_measured_unsplit() {
    let Ok(root) = std::env::var("MODELOS_NATIVE_MATMUL_INVENTORY") else {
        return;
    };
    let script = r#"import json,pathlib,struct,sys
from serve.image.native_programs import PRODUCTION
names={entry:role for role,_,entry in PRODUCTION}
for n in json.load(open(pathlib.Path(sys.argv[1])/'inventory.json'))['launches']:
 if 'splitKreduce' in n['name']:continue
 dims={s[0]:int(s[1:]) for s in n['phase'].split(':')[1:]}
 p=bytes.fromhex(n['parameters'][0]['hex'])
 splits=1 if 'gemvx' in n['name'] else struct.unpack_from('<I',p,32)[0]
 serial=int('gemm_relu' in n['name'] and struct.unpack_from('<I',p,28)[0]==0 and splits>1)
 print(dims['m'],dims['n'],dims['k'],names[n['name']],splits,serial)
"#;
    let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let out = std::process::Command::new("python3")
        .args(["-c", script, &root])
        .current_dir(repo)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).unwrap();
    let mut count = 0;
    for line in text.lines() {
        let f: Vec<_> = line.split_whitespace().collect();
        let (role, splits, serial) = modelos_gpu_native::model::linear_recipe(
            f[0].parse().unwrap(),
            f[1].parse().unwrap(),
            f[2].parse().unwrap(),
            8,
        )
        .unwrap();
        let measured=if matches!(f[0],"4"|"16") {
            match (f[1],f[2]) {
                ("4096","1024")=>Some("gemm_unsplit_qkv"),
                ("6144","1024")=>Some("gemm_unsplit_gate_up"),
                ("1024","2048")=>Some("gemm_unsplit_output"),
                ("1024","3072") if f[0]=="16"=>Some("gemm_unsplit_down"),
                _=>None,
            }
        } else {None};
        if let Some(name)=measured {
            assert_eq!(role.name(),name,"{line}");assert_eq!(splits,1);assert!(!serial);
        } else {
            assert_eq!(role.name(), f[3], "{line}");
            assert_eq!(splits.to_string(), f[4], "{line}");
            assert_eq!(u32::from(serial).to_string(), f[5], "{line}");
        }
        count += 1;
    }
    assert!(count == 57 || count == 75, "only retained57 or full plan75 inventory is qualified");
}
