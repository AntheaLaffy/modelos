// SPDX-License-Identifier: MIT
use modelos_models::qwen3::native;
use native::{helpers::*, Error};
fn config(kind: u32, rows: u32) -> Helper {
    Helper {
        hidden_size: 1024,
        intermediate_size: 3072,
        query_heads: 16,
        kv_heads: 8,
        head_dim: 128,
        kind,
        rows,
        bindings: [0x4000000, 0x5000000, 0x6000000, 0x7000000, 0],
        kv_slots: 2048 * 5 + 1,
        epsilon_bits: 1e-6f32.to_bits(),
        reserved: NORM_ABI_UPSTREAM,
    }
}
fn wide(p: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(p[at..at + 8].try_into().unwrap())
}
fn word(p: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(p[at..at + 4].try_into().unwrap())
}
fn argument(launch: &HelperLaunch, index: usize) -> Result<&[u8], Error> {
    if index >= launch.count as usize {
        return Err(Error::Arguments);
    }
    let [at, bytes] = launch.ranges[index];
    launch
        .data
        .get(at as usize..(at + bytes) as usize)
        .ok_or(Error::Bounds)
}
#[test]
fn uncaptured_rows_keep_argument_boundaries_and_real_work_geometry() {
    for rows in [1, 5, 65, 513] {
        for kind in RMS_NORM..=SILU_MUL {
            let c = config(kind, rows);
            let l = c.build().unwrap();
            match kind {
                // sglang::RMSNormParams{input,weight,output,input_stride,output_stride,num_tokens,eps}
                RMS_NORM => {
                    assert_eq!(l.count, 1);
                    assert_eq!(l.ranges[0], [0, 48]);
                    assert_eq!(l.block, [c.hidden_size / 8, 1, 1]);
                    assert_eq!(wide(&l.data, 24), c.hidden_size as u64);
                    assert_eq!(wide(&l.data, 32), c.hidden_size as u64);
                    assert_eq!(word(&l.data, 40), rows);
                    assert_eq!(word(&l.data, 44), 1e-6f32.to_bits());
                    assert_eq!(l.dynamic_shared, 0);
                }
                // fused_add_rmsnorm_reg_kernel(input, residual, weight, vec_hidden_size, eps)
                ADD_RMS_NORM => {
                    assert_eq!(l.count, 5);
                    assert_eq!(l.ranges, [[0, 8], [8, 8], [16, 8], [24, 4], [28, 4]]);
                    assert_eq!(argument(&l, 3).unwrap(), (c.hidden_size / 16).to_le_bytes());
                    assert_eq!(argument(&l, 4).unwrap(), 1e-6f32.to_le_bytes());
                    assert_eq!(l.dynamic_shared, 0);
                }
                QK_NORM | ROPE => {
                    assert_eq!(l.grid, [3 * rows, 1, 1]);
                    assert_eq!(word(&l.data, 64), rows);
                    assert_eq!(wide(&l.data, 8), c.bindings[0]);
                }
                KV_STORE => {
                    assert_eq!(l.block, [32, 4, 1]);
                    assert_eq!(wide(&l.data, 0), c.bindings[0] + 4096);
                    assert_eq!(wide(&l.data, 8), c.bindings[0] + 6144);
                    assert_eq!(wide(&l.data, 88), 10241);
                    assert_eq!(wide(&l.data, 96), 0);
                    assert_eq!(word(&l.data, 80), rows);
                }
                SILU_MUL => {
                    assert_eq!(l.grid, [(rows * 192 + 255) / 256, 1, 1]);
                    assert_eq!(word(&l.data, 20), rows);
                    assert_eq!(l.block, [256, 1, 1]);
                }
                _ => unreachable!(),
            }
            assert_eq!(argument(&l, l.count as usize), Err(Error::Arguments));
        }
    }
}
#[test]
fn invalid_bindings_are_rejected_before_a_launch_is_returned() {
    for kind in RMS_NORM..=SILU_MUL {
        let mut c = config(kind, 5);
        c.bindings[0] += 2;
        assert!(c.build().is_err());
        c = config(kind, 5);
        c.rows = 0;
        assert!(c.build().is_err());
        c = config(kind, 5);
        c.rows = u32::MAX;
        assert!(c.build().is_err());
    }
    let mut c = config(KV_STORE, 5);
    c.kv_slots = 0;
    assert!(c.build().is_err());
    let mut c = config(RMS_NORM, 5);
    c.epsilon_bits = f32::NAN.to_bits();
    assert!(c.build().is_err());
    assert!(c.build().is_err());
    let c = config(QK_NORM, 5);
    assert_eq!(c.build().unwrap().grid, [15, 1, 1]);
}
#[test]
fn all_production_helper_calls_match_source_fields_and_compiler_argument_ranges() {
    let path = "/workspaces/kernels/20261103T040556Z-compose-batch/schedule.json";
    if !std::path::Path::new(path).exists() {
        eprintln!("SKIP external helper CUDA corpus absent; portable ABI checks still run");
        return;
    }
    // Decode independent CUDA records into semantic bindings. Only C++ padding
    // is cleared, never a scalar, iterator increment, or pointer field.
    let script = r#"import json,struct,sys
for n in json.load(open(sys.argv[1]))['nodes']:
 e=n['entry'];args=n['parameters'];p=bytearray(max(a['offset']+a['size'] for a in args))
 for a in args:p[a['offset']:a['offset']+a['size']]=bytes.fromhex(a['hex'])
 q=lambda at:struct.unpack_from('<Q',p,at)[0]
 w=lambda at:struct.unpack_from('<I',p,at)[0]
 if 'RMSNormKernel_object' in e and 'fused_add' not in e:kind=0;row=q(40);bindings=[q(0),q(16),q(24),0,0];eps=w(48);slots=0
 elif 'fused_add_rmsnorm' in e:kind=1;row=q(40);bindings=[q(0),q(16),q(32),0,0];eps=w(48);slots=0
 elif 'fused_qknorm_half_warp' in e:kind=2;row=w(64);bindings=[q(0),q(48),q(56),0,0];eps=w(40);slots=0;p[44:48]=bytes(4);p[68:72]=bytes(4)
 elif 'fused_rope_kernel' in e:kind=3;row=w(64);bindings=[q(0),q(16),q(24),0,0];eps=0;slots=0;p[68:72]=bytes(4)
 elif 'store_kvcache_kernel' in e:kind=4;row=w(80);bindings=[q(0)-4096,q(16),q(24),q(32),0];eps=0;slots=q(88);p[84:88]=bytes(4)
 elif 'act_and_mul_kernel' in e:kind=5;row=w(20);bindings=[q(0),q(8),0,0,0];eps=0;slots=0
 else:continue
 print(kind,row,*bindings,slots,eps,len(args),*[x for a in args for x in (a['offset'],a['size'])],p.hex())
"#;
    let o = std::process::Command::new("python3")
        .args(["-c", script, path])
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let mut counts = [0; 6];
    for line in std::str::from_utf8(&o.stdout).unwrap().lines() {
        let f: Vec<_> = line.split_whitespace().collect();
        let v: Vec<u64> = f[..10].iter().map(|s| s.parse().unwrap()).collect();
        let c = Helper {
            hidden_size: 1024,
            intermediate_size: 3072,
            query_heads: 16,
            kv_heads: 8,
            head_dim: 128,
            kind: v[0] as u32,
            rows: v[1] as u32,
            bindings: v[2..7].try_into().unwrap(),
            kv_slots: v[7],
            epsilon_bits: v[8] as u32,
            reserved: NORM_ABI_UPSTREAM,
        };
        let l = c.build().unwrap();
        // The norms are the vendored upstream kernels now, not the captured FlashInfer/CuTe ones:
        // their argument contract is stated in the test above, not by the capture.
        if c.kind <= ADD_RMS_NORM {
            counts[c.kind as usize] += 1;
            continue;
        }
        assert_eq!(l.count, v[9] as u32);
        let raw = f.last().unwrap().as_bytes();
        let bytes: Vec<u8> = raw
            .chunks_exact(2)
            .map(|v| u8::from_str_radix(std::str::from_utf8(v).unwrap(), 16).unwrap())
            .collect();
        for i in 0..l.count as usize {
            let at: usize = f[10 + 2 * i].parse().unwrap();
            let len: usize = f[11 + 2 * i].parse().unwrap();
            assert_eq!(l.ranges[i], [at as u32, len as u32]);
            assert_eq!(
                argument(&l, i).unwrap(),
                &bytes[at..at + len],
                "kind{} call{}",
                c.kind,
                counts[c.kind as usize]
            );
        }
        counts[c.kind as usize] += 1;
    }
    assert_eq!(counts, [1, 56, 28, 28, 28, 28]);
}

#[test]
fn image_geometry_covers_wider_hidden_and_query_rows() {
    let mut c = config(KV_STORE, 3);
    c.hidden_size = 4096;
    c.intermediate_size = 12288;
    c.query_heads = 32;
    let p = c.build().unwrap();
    let wide = |at| u64::from_le_bytes(p.data[at..at + 8].try_into().unwrap());
    assert_eq!(wide(0), c.bindings[0] + 8192);
    assert_eq!(wide(8), c.bindings[0] + 10240);
    assert_eq!(wide(40), 12288);
    c.kind = SILU_MUL;
    c.bindings[1] = 0x5000000;
    let p = c.build().unwrap();
    assert_eq!(p.grid, [9, 1, 1]);
    assert_eq!(&p.data[16..20], &12288u32.to_le_bytes());
}
