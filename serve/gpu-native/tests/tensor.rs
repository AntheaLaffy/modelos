// SPDX-License-Identifier: MIT
use modelos_gpu_native::tensor::*;
#[test]
fn bf16_argmax_extents_and_unpublished_parameter_failures() {
    use modelos_gpu_native::ffi::mos_native_argmax_parameters;
    for (rows, columns) in [(1, 1), (5, 151936), (64, 151936), (513, 257)] {
        let c = Bf16Argmax {
            input: 0x100000000,
            output: 0x200000000,
            rows,
            columns,
        };
        let p = c.parameters().unwrap();
        assert_eq!(&p[..8], &c.input.to_le_bytes());
        assert_eq!(&p[8..16], &c.output.to_le_bytes());
        assert_eq!(&p[16..20], &rows.to_le_bytes());
        assert_eq!(&p[20..24], &columns.to_le_bytes());
    }
    for (input, output, rows, columns) in [
        (2, 8, 0, 1),
        (2, 8, 1, 0),
        (3, 8, 1, 1),
        (2, 9, 1, 1),
        (0x1000, 0x1008, 5, 151936),
        ((1 << 57) - 2, 8, 1, 2),
        (2, (1 << 57) - 8, 2, 1),
        (u64::MAX - 1, 8, 1, 2),
    ] {
        let c = Bf16Argmax {
            input,
            output,
            rows,
            columns,
        };
        let mut p = [0xa5; 24];
        unsafe { assert_ne!(mos_native_argmax_parameters(&c, p.as_mut_ptr()), 0) };
        assert_eq!(p, [0xa5; 24]);
    }
}

#[test]
fn compiled_source_argmax_needs_no_stack_runtime_or_parameter_blob() {
    let Ok(root) = std::env::var("MODELOS_NATIVE_ARGMAX") else {
        return;
    };
    let data = std::fs::read(std::path::Path::new(&root).join("argmax.cubin")).unwrap();
    let c = modelos_gpu_native::Cubin::parse(&data).unwrap();
    let k = c.kernel("modelos_argmax_bf16").unwrap();
    assert_eq!(k.local_bytes, 0);
    assert_eq!(k.static_shared, 64);
    assert_eq!(k.parameter_bytes, 24);
    let mut params: Vec<_> = k.parameters().collect::<Result<_, _>>().unwrap();
    params.sort_by_key(|p| p.ordinal);
    assert_eq!(
        params
            .iter()
            .map(|p| (p.offset, p.bytes))
            .collect::<Vec<_>>(),
        [(0, 8), (8, 8), (16, 4), (20, 4)]
    );
    c.load(&mut vec![0; c.image_bytes().unwrap()], 0x4200000000)
        .unwrap();
}
fn config(kind: u32, rows: u32) -> TensorKernel {
    TensorKernel {
        hidden_size:1024,vocab_size:151936,
        kind,
        rows,
        device_cores: 170,
        max_threads_per_sm: 1536,
        input: 0x4000000,
        output: 0x5000000,
        weight: 0x6000000,
        workspace: 0x7000000,
        semaphores: 0x8000000,
    }
}
fn word(p: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(p[at..at + 4].try_into().unwrap())
}
#[test]
fn b1_b5_b64_follow_source_index_and_reduce_policies() {
    for (rows, block) in [(1, [512, 1, 1]), (5, [128, 4, 1]), (64, [32, 16, 1])] {
        let e = config(EMBEDDING, rows).build().unwrap();
        assert_eq!(word(&e.data, 440), rows);
        assert_eq!(word(&e.data, 208), 2);
        assert_eq!(e.argument(6).unwrap(), (config(EMBEDDING,rows).vocab_size as u64).to_le_bytes());
        let c = config(CAST_LOGITS, rows).build().unwrap();
        assert_eq!(c.grid, [(rows * config(CAST_LOGITS,rows).vocab_size + 511) / 512, 1, 1]);
        assert_eq!([c.data[28], c.data[36]], [15, 6]);
        let a = config(ARGMAX, rows).build().unwrap();
        assert_eq!(a.block, block);
        assert_eq!(a.grid, [rows, if rows == 64 { 8 } else { 19 }, 1]);
        assert_eq!(a.workspace_bytes, 16 * rows as u64 * a.grid[1] as u64);
        assert_eq!(a.semaphore_bytes, 4 * rows as u64);
        assert_eq!(a.data[1056..1058], [0, 1]);
        // The generated OffsetCalculator must divide all row indices exactly.
        let (d, magic, shift) = (word(&a.data, 496), word(&a.data, 500), word(&a.data, 504));
        for n in [0, rows - 1, rows, rows * 3 + 1, i32::MAX as u32] {
            let t = (n as u64 * magic as u64) >> 32;
            assert_eq!((t + n as u64) >> shift, (n / d) as u64);
        }
    }
    // B64 x128 prefill has8192 embedding rows but only64 output logits rows.
    assert!(config(EMBEDDING, 8192).build().is_ok());
    assert!(config(CAST_LOGITS, 8192).build().is_err());
    assert!(config(EMBEDDING, 1 << 21).build().is_err());
    assert!(config(ARGMAX, 0).build().is_err());
    let mut c = config(CAST_LOGITS, 5);
    c.input += 2;
    assert!(c.build().is_err());
    c = config(ARGMAX, 5);
    c.workspace = 0;
    assert!(c.build().is_err());
}
#[test]
fn production_tensor_calls_match_all_defined_source_fields() {
    let path = "/workspaces/kernels/20261103T040556Z-compose-batch/schedule.json";
    if !std::path::Path::new(path).exists() {
        eprintln!("SKIP external tensor corpus absent; portable checks still run");
        return;
    }
    let script = r#"import json,struct,sys
for n in json.load(open(sys.argv[1]))['nodes']:
 e=n['entry'];p=bytearray(max(a['offset']+a['size'] for a in n['parameters']))
 for a in n['parameters']:p[a['offset']:a['offset']+a['size']]=bytes.fromhex(a['hex'])
 q=lambda at:struct.unpack_from('<Q',p,at)[0]
 w=lambda at:struct.unpack_from('<I',p,at)[0]
 if 'indexSelectSmallIndex' in e:kind=0;rows=w(440);ptr=[q(432),q(0),q(216),0,0]
 elif 'unrolled_elementwise_kernel' in e:kind=1;rows=w(0)//151936;ptr=[q(16),q(8),0,0,0]
 elif 'ArgMaxOps' in e:kind=2;rows=w(32);ptr=[q(1000),q(1008),0,q(1032),q(1040)]
 else:continue
 print(kind,rows,*ptr,*n['grid'],*n['block'],n['shared'],len(n['parameters']),*[v for a in n['parameters'] for v in (a['offset'],a['size'])],p.hex())
"#;
    let o = std::process::Command::new("python3")
        .args(["-c", script, path])
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let mut seen = [0; 3];
    for line in std::str::from_utf8(&o.stdout).unwrap().lines() {
        let f: Vec<_> = line.split_whitespace().collect();
        let v: Vec<u64> = f[..15].iter().map(|s| s.parse().unwrap()).collect();
        let mut c = config(v[0] as u32, v[1] as u32);
        c.input = v[2];
        c.output = v[3];
        c.weight = v[4];
        c.workspace = v[5];
        c.semaphores = v[6];
        let l = c.build().unwrap();
        assert_eq!(l.grid, [v[7] as u32, v[8] as u32, v[9] as u32]);
        assert_eq!(l.block, [v[10] as u32, v[11] as u32, v[12] as u32]);
        assert_eq!(l.dynamic_shared, v[13] as u32);
        assert_eq!(l.count, v[14] as u32);
        for i in 0..l.count as usize {
            assert_eq!(
                l.ranges[i],
                [
                    f[15 + i * 2].parse().unwrap(),
                    f[16 + i * 2].parse().unwrap()
                ]
            );
        }
        let expected: Vec<u8> = f
            .last()
            .unwrap()
            .as_bytes()
            .chunks_exact(2)
            .map(|b| u8::from_str_radix(std::str::from_utf8(b).unwrap(), 16).unwrap())
            .collect();
        // C++ constructors intentionally leave empty functors, unused dimension
        // slots and padding uninitialized. Compare every defined source field.
        let ranges: Vec<(usize, usize)> = match c.kind {
            EMBEDDING => {
                let mut r = vec![(648, 12), (664, 8)];
                for at in [0, 216] {
                    r.extend([(at, 16), (at + 108, 8), (at + 208, 4)]);
                }
                r.extend([(432, 12), (540, 4), (640, 4)]);
                r
            }
            CAST_LOGITS => vec![(0, 4), (8, 16), (28, 1), (32, 5), (40, 4)],
            ARGMAX => vec![
                (8, 4),
                (16, 64),
                (80, 1),
                (84, 20),
                (392, 4),
                (492, 16),
                (796, 8),
                (1000, 56),
                (1056, 2),
                (1060, 4),
            ],
            _ => unreachable!(),
        };
        for (at, len) in ranges {
            assert_eq!(
                &l.data[at..at + len],
                &expected[at..at + len],
                "kind{} offset{}",
                c.kind,
                at
            );
        }
        seen[c.kind as usize] += 1;
    }
    assert_eq!(seen, [1, 1, 1]);
}
