// SPDX-License-Identifier: MIT
//! The recipe's launches against the original driver's live calls.
const WMMA: [(&str, &str); 3] = [
    ("32x32_64x2", "gemm_w32_k64"),
    ("32x32_128x2", "gemm_w32_k128"),
    ("16x16_128x1", "gemm_w16_stage1"),
];
const TENSOR: [(&str, &str); 10] = [
    ("128x128_32x4", "prefill_qkv_gemm"),
    ("256x128_32x3", "prefill_gate_up_gemm"),
    ("64x64_32x10", "prefill_output_gemm"),
    ("64x64_64x6", "prefill_down_gemm"),
    ("64x64_32x6", "gemm_t64_k32_s6"),
    ("128x64_64x3", "gemm_t128x64_k64"),
    ("128x64_32x6", "gemm_t128x64_k32"),
    ("64x128_64x3", "gemm_t64x128_k64"),
    ("64x256_32x4", "gemm_t64x256_k32"),
    ("128x256_32x3", "gemm_t128x256_k32"),
];
fn entry(table: &[(&'static str, &'static str)], name: &str, default: &'static str) -> &'static str {
    table.iter().find(|(key, _)| name.contains(key)).map_or(default, |(_, entry)| entry)
}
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
    let recipe = super::forward::recipes();
    let (mut w, mut t, mut v, mut reductions) = (0, 0, 0, 0);
    let u32at = |p: &[u8], i: usize| i64::from(u32::from_le_bytes(p[i..i + 4].try_into().unwrap()));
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
        let launch = |entry: &str, args: &[i64], addresses: &[u64]| {
            recipe.launch_frame::<{modelos_core::gpu::program::MAX_PARAMETERS}>(recipe.entry(entry.as_bytes()).unwrap(), args, addresses).unwrap()
        };
        let l = if name.contains("wmma") {
            // LinearCombinationRelu<float>::Params aligns alpha_ptr to 8:
            // p260..264 is padding, and contains actual host stack bytes.
            expected[260..264].fill(0);
            w += 1;
            let addresses = [280, 288, 296, 304].map(|at| u64at(&expected, at));
            let shape = [u32at(&expected, 0), u32at(&expected, 4), u32at(&expected, 8), u32at(&expected, 32), 0];
            launch(entry(&WMMA, name, "gemm"), &shape, &addresses)
        } else if name.contains("gemm_relu") {
            // BF16 threshold is a 16-bit load at p336. p338..344 aligns
            // the next 64-bit pointer (LDC.64 p344); it is not live data.
            expected[338..344].fill(0);
            t += 1;
            let addresses = [344, 352, 360, 368].map(|at| u64at(&expected, at));
            let shape = [u32at(&expected, 0), u32at(&expected, 4), u32at(&expected, 8), u32at(&expected, 32), u64at(&expected, 48) as i64];
            launch(TENSOR.iter().find(|(key, _)| name.contains(key)).unwrap_or_else(|| panic!("unsupported tensor op {name}")).1, &shape, &addresses)
        } else if name.contains("gemvx") {
            v += 1;
            let lanes = u32at(&expected, 144);
            let shape = [1, u32at(&expected, 68), u32at(&expected, 64), lanes, 64 / lanes];
            launch("gemv", &shape, &[16, 0, 32].map(|at| u64at(&expected, at)))
        } else if name.contains("splitKreduce") {
            // Inline scalars are selected by the original p44=0. Device scalar
            // addresses are inactive, as in the existing 28-call reduction oracle.
            assert_eq!(u32at(&expected, 44), 0);
            expected[96..112].fill(0);
            reductions += 1;
            let parts = u32at(&expected, 40);
            let shape = [u32at(&expected, 12), u32at(&expected, 8), parts * 64, parts, 16];
            launch("splitk", &shape, &[u64at(&expected, 64), u64at(&expected, 72)])
        } else {
            panic!("unknown class {name}")
        };
        let actual = &l.parameters[..l.bytes];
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
        assert_eq!((l.grid, l.block, l.shared), (args[..3].try_into().unwrap(), args[3..6].try_into().unwrap(), args[6]));
    }
    assert!(w >= 18 && t >= 26 && v == 5 && reductions >= 10);
}
