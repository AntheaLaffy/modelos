// SPDX-License-Identifier: MIT
use modelos_models::qwen3::native;
use native::tensor_gemm::{TensorMatrix, Variant};
fn at(p: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(p[i..i + 4].try_into().unwrap())
}
#[test]
fn all_original_prefill_linears_match_every_parameter_byte() {
    let path = "/workspaces/kernels/20261103T040556Z-compose-batch/schedule.json";
    if !std::path::Path::new(path).exists() {
        eprintln!("SKIP external original tensorop records absent");
        return;
    }
    let script = r#"import json,struct,sys
for n in json.load(open(sys.argv[1]))['frames']['prefill_512_p0']:
 if 'gemm_relu' not in n['entry']:continue
 p=bytes.fromhex(n['parameters'][0]['hex'])
 print(n['label'].split('/')[-1],*struct.unpack_from('<I',p),*struct.unpack_from('<4Q',p,344),*n['grid'],*n['block'],n['shared'],p.hex(),n['module']['path'],n['entry'])
"#;
    let out = std::process::Command::new("python3")
        .args(["-c", script, path])
        .output()
        .unwrap();
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    let mut counts = [0u32; 4];
    for line in text.lines() {
        let x: Vec<_> = line.split_whitespace().collect();
        let v: Vec<u64> = x[1..13].iter().map(|n| n.parse().unwrap()).collect();
        let (index, variant) = match x[0] {
            "qkv" => (0, Variant::Tile128x128K32FourStage),
            "attn_out" => (1, Variant::Tile64x64K32TenStage),
            "gate_up" => (2, Variant::Tile256x128K32ThreeStage),
            "down" => (3, Variant::Tile64x64K64SixStage),
            _ => panic!("unknown linear"),
        };
        let expected: Vec<_> = (0..x[13].len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&x[13][i..i + 2], 16).unwrap())
            .collect();
        // Shapes come from the original call record, exactly as the current
        // Matrix factory takes them from the admitted Image/live shape.
        let matrix = TensorMatrix {
            variant,
            rows: at(&expected, 0),
            columns: at(&expected, 4),
            inner: at(&expected, 8),
            splits: at(&expected, 32),
            input: v[1],
            weight: v[2],
            source: v[3],
            output: v[4],
            semaphore: u64::from_le_bytes(expected[48..56].try_into().unwrap()),
        };
        if counts[index] == 0 {
            admit(&std::fs::read(x[14]).unwrap(), x[15], &matrix);
        }
        counts[index] += 1;
        assert_eq!(v[3], v[4]);
        let l = matrix.build().unwrap();
        assert_eq!(l.parameters.as_slice(), expected);
        assert_eq!(l.grid, [v[5] as u32, v[6] as u32, v[7] as u32]);
        assert_eq!(l.block, [v[8] as u32, v[9] as u32, v[10] as u32]);
        assert_eq!(l.dynamic_shared, v[11] as u32);
    }
    assert_eq!(counts, [28; 4]);
}

// Exercise the actual ELF parser, relocations, source binding and QMD resource
// admission at a row count absent from the original 512-row corpus.
fn admit(blob: &[u8], name: &str, matrix: &TensorMatrix) {
    use modelos_core::gpu::{entry, launch, Cubin};
    let cubin = Cubin::parse(blob).unwrap();
    let kernel = cubin.kernel(name).unwrap();
    assert_eq!(kernel.local_bytes, 0);
    assert_eq!(kernel.parameter_bytes, 440);
    let mut image = vec![0; cubin.image_bytes().unwrap()];
    cubin
        .load_with(&mut image, 0x4200000000, |name| {
            panic!("unexpected external {name}")
        })
        .unwrap();
    let l = TensorMatrix {
        rows: 65,
        input: 0x4400000000,
        weight: 0x4500000000,
        source: 0x4600000000,
        output: 0x4600000000,
        ..*matrix
    }
    .build()
    .unwrap();
    let mut bank = vec![0; 2048];
    let windows = entry::DriverWindows {
        local: 0x4000000000,
        shared: 0x4100000000,
    };
    let prototype =
        entry::template(cubin, name, 0x4200000000, 0x4300000000, &mut bank, &windows).unwrap();
    let p = entry::rebind(&prototype, 0x4300000000, &mut bank, &l.parameters, &windows).unwrap();
    let config = launch::Launch {
        program: p.program,
        code_bytes: p.code_bytes,
        registers: p.registers,
        barriers: p.barriers,
        shared_bytes: p.shared_section_bytes.max(1024) + l.dynamic_shared,
        local_bytes: 0,
        grid: l.grid,
        block: l.block,
        constants: p.constants,
        release_address: 0x4700000000,
        release_value: 73,
    };
    launch::qmd(&config).unwrap();
    launch::constant_geometry(&mut bank, &config).unwrap();
}
