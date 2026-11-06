// SPDX-License-Identifier: MIT
use modelos_gpu_native::{copy::*, ffi::mos_native_copy_parameters, Cubin, Error};
fn config(rows: u32) -> CounterCopy {
    CounterCopy {
        source: 0x600000000000,
        destination: 0x600000010000,
        rows,
        reserved: 0,
    }
}
#[test]
fn counter_reset_covers_int64_slots_and_uncaptured_rows() {
    for rows in [1, 5, 64, 65, 255, 256, 257, 513, 8192] {
        let c = config(rows);
        let l = c.build().unwrap();
        assert_eq!(l.bytes, 8 * u64::from(rows));
        assert_eq!(l.grid, [1, rows.div_ceil(256), 1]);
        assert_eq!(l.block, [128, 1, 1]);
        // Interpret source offset arithmetic independently: one contiguous
        // vector, with masked tail and no use of the two inactive fields.
        let n = u32::from_le_bytes(l.data[48..52].try_into().unwrap());
        let cols = u32::from_le_bytes(l.data[60..64].try_into().unwrap());
        let stride = u32::from_le_bytes(l.data[72..76].try_into().unwrap());
        let mut visited = vec![false; rows as usize];
        for tile in 0..l.grid[1] {
            for lane in 0..256 {
                let offset = tile * 256 + lane;
                if offset < n {
                    let source_index = offset / cols * stride + offset % cols;
                    assert_eq!(source_index, offset);
                    assert!(!visited[offset as usize]);
                    visited[offset as usize] = true;
                }
            }
        }
        assert!(visited.iter().all(|v| *v));
        assert_eq!(l.argument(20), Err(Error::Arguments));
    }
}
#[test]
fn invalid_extents_do_not_publish_arguments() {
    let mut c = config(5);
    let mut out = c.build().unwrap();
    for rows in [0, 8193, u32::MAX] {
        c.rows = rows;
        assert_eq!(unsafe { mos_native_copy_parameters(&c, &mut out) }, -22);
        assert_eq!(out.data, config(5).build().unwrap().data);
    }
    c = config(5);
    c.destination = c.source + 16;
    assert!(c.build().is_err());
    c.destination = c.source;
    assert!(c.build().is_ok());
    c.source = u64::MAX - 15;
    assert!(c.build().is_err());
    c.source = (1 << 57) - 16;
    assert!(c.build().is_err());
    c = config(5);
    c.source += 8;
    assert!(c.build().is_err());
    c = config(5);
    c.reserved = 1;
    assert!(c.build().is_err());
    assert_eq!(
        unsafe { mos_native_copy_parameters(core::ptr::null(), &mut out) },
        -22
    );
    assert_eq!(
        unsafe { mos_native_copy_parameters(&config(5), &mut out) },
        0
    );
}
#[test]
fn actual_copy_call_matches_all_bytes_and_selected_compiler_ranges() {
    let path = "/workspaces/kernels/20261103T040556Z-compose-batch/schedule.json";
    if !std::path::Path::new(path).exists() {
        eprintln!("SKIP external CUDA copy corpus absent; portable semantics still checked");
        return;
    }
    let script = r#"import json,struct,sys
for n in json.load(open(sys.argv[1]))['nodes']:
 if n['entry']!='_small_copy_kernel':continue
 p=bytearray(112)
 for a in n['parameters']:p[a['offset']:a['offset']+a['size']]=bytes.fromhex(a['hex'])
 print(struct.unpack_from('<Q',p,0)[0],struct.unpack_from('<Q',p,24)[0],struct.unpack_from('<I',p,48)[0],*n['grid'],*n['block'],n['shared'],p.hex())
"#;
    let result = std::process::Command::new("python3")
        .args(["-c", script, path])
        .output()
        .unwrap();
    assert!(result.status.success());
    let text = std::str::from_utf8(&result.stdout).unwrap();
    let mut count = 0;
    for line in text.lines() {
        let f: Vec<_> = line.split_whitespace().collect();
        let v: Vec<u64> = f[..10].iter().map(|s| s.parse().unwrap()).collect();
        let c = CounterCopy {
            source: v[0],
            destination: v[1],
            rows: v[2] as u32,
            reserved: 0,
        };
        let l = c.build().unwrap();
        let expected: Vec<u8> = f[10]
            .as_bytes()
            .chunks_exact(2)
            .map(|v| u8::from_str_radix(std::str::from_utf8(v).unwrap(), 16).unwrap())
            .collect();
        assert_eq!(l.data.as_slice(), expected);
        assert_eq!(l.grid, [v[3] as u32, v[4] as u32, v[5] as u32]);
        assert_eq!(l.block, [v[6] as u32, v[7] as u32, v[8] as u32]);
        assert_eq!(l.dynamic_shared, v[9] as u32);
        let blob =
            std::fs::read("/workspaces/kernels/20261103T040556Z-compose-batch/module-203-45.cubin")
                .unwrap();
        let kernel = Cubin::parse(&blob)
            .unwrap()
            .kernel("_small_copy_kernel")
            .unwrap();
        assert_eq!(kernel.parameter_bytes, 112);
        for p in kernel.parameters() {
            let p = p.unwrap();
            assert_eq!(
                l.ranges[p.ordinal as usize],
                [u32::from(p.offset), u32::from(p.bytes)]
            );
        }
        count += 1;
    }
    assert_eq!(count, 1);
}
