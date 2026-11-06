// SPDX-License-Identifier: MIT
use modelos_gpu_native::tensor_gemm::{Kind, TensorGemm};
fn at(p: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(p[i..i + 4].try_into().unwrap())
}
#[test]
fn new_prefill_rows_use_source_geometry_and_disable_unused_modes() {
    for rows in [1, 5, 65, 513, 8192] {
        for kind in [Kind::Qkv, Kind::Output, Kind::GateUp, Kind::Down] {
            let c = TensorGemm {
                kind,
                rows,
                input: 0x4200000000,
                weight: 0x4300000000,
                output: 0x4400000000,
            };
            let l = c.build().unwrap();
            assert_eq!(at(&l.parameters, 0), rows);
            let (tm, tn, n): (u32, u32, u32) = match kind {
                Kind::Qkv => (128, 128, 4096),
                Kind::Output => (64, 64, 1024),
                Kind::GateUp => (128, 256, 6144),
                Kind::Down => (64, 64, 1024),
            };
            assert_eq!(l.grid, [rows.div_ceil(tm) * 8, (n / tn).div_ceil(8), 1]);
            assert_eq!(&l.parameters[40..56], &[0; 16]);
            assert_eq!(&l.parameters[376..], &[0; 64]);
            assert_eq!(at(&l.parameters, 312), 1f32.to_bits());
            assert_eq!(at(&l.parameters, 336), 0x7fff);
        }
    }
    for rows in [0, u32::MAX] {
        assert!(TensorGemm {
            kind: Kind::Down,
            rows,
            input: 16,
            weight: 32,
            output: 48
        }
        .build()
        .is_err());
    }
    assert!(TensorGemm {
        kind: Kind::Qkv,
        rows: 5,
        input: 17,
        weight: 32,
        output: 48
    }
    .build()
    .is_err());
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
        let kind = match x[0] {
            "qkv" => Kind::Qkv,
            "attn_out" => Kind::Output,
            "gate_up" => Kind::GateUp,
            "down" => Kind::Down,
            _ => panic!("unknown linear"),
        };
        if counts[kind as usize] == 0 {
            admit(&std::fs::read(x[14]).unwrap(), x[15], kind);
        }
        counts[kind as usize] += 1;
        assert_eq!(v[3], v[4]);
        let l = TensorGemm {
            kind,
            rows: v[0] as u32,
            input: v[1],
            weight: v[2],
            output: v[4],
        }
        .build()
        .unwrap();
        let expected: Vec<_> = (0..x[13].len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&x[13][i..i + 2], 16).unwrap())
            .collect();
        assert_eq!(l.parameters.as_slice(), expected);
        assert_eq!(l.grid, [v[5] as u32, v[6] as u32, v[7] as u32]);
        assert_eq!(l.block, [v[8] as u32, v[9] as u32, v[10] as u32]);
        assert_eq!(l.dynamic_shared, v[11] as u32);
    }
    assert_eq!(counts, [28; 4]);
}

// Exercise the actual ELF parser, relocations, source binding and QMD resource
// admission at a row count absent from the original 512-row corpus.
fn admit(blob: &[u8], name: &str, kind: Kind) {
    use modelos_gpu_native::{ffi::*, launch::Launch, Cubin};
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
    let l = TensorGemm {
        kind,
        rows: 65,
        input: 0x4400000000,
        weight: 0x4500000000,
        output: 0x4600000000,
    }
    .build()
    .unwrap();
    let mut bank = vec![0; 2048];
    let mut p = std::mem::MaybeUninit::uninit();
    let windows = DriverWindows {
        local: 0x4000000000,
        shared: 0x4100000000,
    };
    unsafe {
        assert_eq!(
            mos_native_entry_template(
                blob.as_ptr(),
                blob.len(),
                name.as_ptr(),
                name.len(),
                0x4200000000,
                0x4300000000,
                bank.as_mut_ptr(),
                bank.len(),
                &windows,
                p.as_mut_ptr()
            ),
            0
        );
        let mut p = p.assume_init();
        let prototype = p;
        assert_eq!(
            mos_native_rebind(
                &prototype,
                0x4300000000,
                bank.as_mut_ptr(),
                bank.len(),
                l.parameters.as_ptr(),
                440,
                &windows,
                &mut p
            ),
            0
        );
        let config = Launch {
            program: p.program,
            code_bytes: p.code_bytes,
            registers: p.registers,
            shared_bytes: p.shared_section_bytes.max(1024) + l.dynamic_shared,
            local_bytes: 0,
            grid: l.grid,
            block: l.block,
            constants: p.constants,
            release_address: 0x4700000000,
            release_value: 73,
        };
        let mut q = [0u32; 96];
        assert_eq!(
            mos_native_qmd(&config, q.as_mut_ptr(), bank.as_mut_ptr(), bank.len()),
            0
        );
    }
}
