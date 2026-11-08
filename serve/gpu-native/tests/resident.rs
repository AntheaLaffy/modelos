// SPDX-License-Identifier: MIT
//! Cached entry metadata is immutable; all arguments and CB addresses are new.
use modelos_gpu_native::{ffi::*, Cubin};
use std::mem::MaybeUninit;

fn compare(blob: &[u8], entry: &str) {
    let cubin = Cubin::parse(blob).unwrap();
    let kernel = cubin.kernel(entry).unwrap();
    let mut layout: Vec<_> = kernel.parameters().collect::<Result<_, _>>().unwrap();
    layout.sort_by_key(|p| p.ordinal);
    let mut flat = vec![0; kernel.parameter_bytes as usize];
    for p in &layout {
        for i in 0..p.bytes as usize {
            flat[p.offset as usize + i] = (i as u8).wrapping_add(p.ordinal as u8 * 7);
        }
    }
    let args: Vec<_> = layout
        .iter()
        .map(|p| Argument {
            data: flat[p.offset as usize..].as_ptr(),
            bytes: p.bytes as usize,
        })
        .collect();
    let size = kernel.constant(0).unwrap().size;
    let (mut template, mut direct) = (vec![0xa5; size + 64], vec![0xa5; size + 64]);
    let windows = DriverWindows {
        local: 0x4000000000,
        shared: 0x4100000000,
    };
    let mut prototype = MaybeUninit::uninit();
    unsafe {
        assert_eq!(
            mos_native_entry_template(
                blob.as_ptr(),
                blob.len(),
                entry.as_ptr(),
                entry.len(),
                0x4200000000,
                0x4300000000,
                template.as_mut_ptr(),
                template.len(),
                &windows,
                prototype.as_mut_ptr()
            ),
            0
        );
        let prototype = prototype.assume_init();
        let mut cached = template.clone();
        let before = template.clone();
        let (mut a, mut b) = (MaybeUninit::uninit(), MaybeUninit::uninit());
        assert_eq!(
            mos_native_rebind(
                &prototype,
                0x4400000000,
                cached.as_mut_ptr(),
                cached.len(),
                flat.as_ptr(),
                flat.len(),
                &windows,
                a.as_mut_ptr()
            ),
            0
        );
        assert_eq!(
            mos_native_bind(
                blob.as_ptr(),
                blob.len(),
                entry.as_ptr(),
                entry.len(),
                0x4200000000,
                0x4400000000,
                direct.as_mut_ptr(),
                direct.len(),
                args.as_ptr(),
                args.len(),
                &windows,
                b.as_mut_ptr()
            ),
            0
        );
        assert_eq!(template, before);
        assert_eq!(cached, direct, "constant bank mismatch: {entry}");
        let (a, b) = (a.assume_init(), b.assume_init());
        assert_eq!(
            (
                a.program,
                a.image_bytes,
                a.constant0_bytes,
                a.code_bytes,
                a.registers,
                a.shared_section_bytes,
                a.local_bytes,
                a.parameter_base,
                a.parameter_bytes
            ),
            (
                b.program,
                b.image_bytes,
                b.constant0_bytes,
                b.code_bytes,
                b.registers,
                b.shared_section_bytes,
                b.local_bytes,
                b.parameter_base,
                b.parameter_bytes
            )
        );
        for i in 0..8 {
            assert_eq!(
                (a.constants[i].address, a.constants[i].bytes),
                (b.constants[i].address, b.constants[i].bytes)
            );
        }
        for (address, capacity, length, base) in [
            (0, template.len(), flat.len(), prototype.parameter_base),
            (
                (1 << 57) - 64,
                template.len(),
                flat.len(),
                prototype.parameter_base,
            ),
            (0x4400000000, size - 1, flat.len(), prototype.parameter_base),
            (
                0x4400000000,
                template.len(),
                flat.len() + 1,
                prototype.parameter_base,
            ),
            (0x4400000000, template.len(), flat.len(), 0x370),
        ] {
            let mut bank = template.clone();
            let old = bank.clone();
            let mut out = prototype;
            let mut invalid = prototype;
            invalid.parameter_base = base;
            assert_ne!(
                mos_native_rebind(
                    &invalid,
                    address,
                    bank.as_mut_ptr(),
                    capacity,
                    flat.as_ptr(),
                    length,
                    &windows,
                    &mut out
                ),
                0
            );
            assert_eq!(bank, old);
            assert_eq!(out.constants[0].address, prototype.constants[0].address);
        }
    }
}

#[test]
fn immutable_entry_template_matches_fresh_elf_binding_byte_for_byte() {
    compare(include_bytes!("open.cubin"), "native_affine");
    let Ok(root) = std::env::var("MODELOS_NATIVE_PROGRAMS") else {
        return;
    };
    let source="import json,sys; x=json.load(open(sys.argv[1]+'/programs.json')); print(x['payload']['file']); [print(r['role'],r['offset'],r['bytes'],r['entry'],sep='\\t') for r in x['programs']]";
    let output = std::process::Command::new("python3")
        .args(["-c", source, &root])
        .output()
        .unwrap();
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).unwrap();
    let mut lines = text.lines();
    let data = std::fs::read(std::path::Path::new(&root).join(lines.next().unwrap())).unwrap();
    let mut count = 0;
    for line in lines {
        let f: Vec<_> = line.split('\t').collect();
        if f[0] == "assertfail" {
            continue;
        }
        let offset = f[1].parse::<usize>().unwrap();
        let bytes = f[2].parse::<usize>().unwrap();
        compare(&data[offset..offset + bytes], f[3]);
        count += 1;
    }
    assert!(count == 28 || count == 29 || count == 31 || count == 33 || count == 34);
}
