// SPDX-License-Identifier: MIT
use modelos_gpu_native::{Cubin, Error};
use std::path::Path;
#[test]
fn function_lookup_rejects_data_and_out_of_section_definitions() {
    let original = std::fs::read("tests/open.cubin").unwrap();
    let c = Cubin::parse(&original).unwrap();
    let text = c.kernel("native_affine").unwrap().text;
    let table = c.find(".symtab").unwrap();
    let strings = c.section(table.link).unwrap().data().unwrap();
    let symbol = table
        .data()
        .unwrap()
        .chunks_exact(24)
        .position(|s| {
            let at = u32::from_le_bytes(s[..4].try_into().unwrap()) as usize;
            strings[at..].starts_with(b"native_affine\0")
        })
        .unwrap();
    let headers = u64::from_le_bytes(original[40..48].try_into().unwrap()) as usize;
    let table_start = u64::from_le_bytes(
        original[headers + table.index * 64 + 24..][..8]
            .try_into()
            .unwrap(),
    ) as usize;
    let at = table_start + symbol * 24;
    for (field, value) in [
        (4, vec![0x11]),
        (6, 0xfff1u16.to_le_bytes().to_vec()),
        (8, (text.size as u64).to_le_bytes().to_vec()),
        (8, 1u64.to_le_bytes().to_vec()),
    ] {
        let mut blob = original.clone();
        blob[at + field..at + field + value.len()].copy_from_slice(&value);
        assert!(Cubin::parse(&blob)
            .unwrap()
            .function_offset("native_affine")
            .is_err());
    }
}
#[test]
fn captured_sm120_modules() {
    // Local qualified builder exports; no closed binaries enter the repository.
    // Portable CI exercises the open PTX fixture via MODELOS_NATIVE_CUBINS.
    let path = std::env::var("MODELOS_NATIVE_CUBINS")
        .unwrap_or_else(|_| "/workspaces/kernels/20261103T040556Z-compose-batch".into());
    if !Path::new(&path).is_dir() {
        eprintln!("captured cubins unavailable: {path}");
        return;
    }
    let mut kernels = 0;
    let mut modules = 0;
    let mut parameters = 0;
    let mut external_modules = 0;
    for row in include_str!("production.tsv").lines() {
        let fields: Vec<_> = row.split('\t').collect();
        let file = Path::new(&path).join(fields[0]);
        let pin = std::process::Command::new("sha256sum")
            .arg(&file)
            .output()
            .unwrap();
        assert!(pin.status.success());
        assert_eq!(
            std::str::from_utf8(&pin.stdout)
                .unwrap()
                .split_whitespace()
                .next()
                .unwrap(),
            fields[5]
        );
        let b = std::fs::read(&file).unwrap();
        let c = Cubin::parse(&b).unwrap();
        modules += 1;
        let name = fields[1];
        let k = c
            .kernel(name)
            .unwrap_or_else(|e| panic!("{file:?}:{name}: {e:?}"));
        kernels += 1;
        assert_eq!(k.registers.to_string(), fields[2], "registers {name}");
        assert_eq!(k.static_shared.to_string(), fields[3], "shared {name}");
        let mut layout: Vec<_> = k.parameters().collect::<Result<_, _>>().unwrap();
        layout.sort_by_key(|p| p.ordinal);
        parameters += layout.len();
        let actual = layout
            .iter()
            .map(|p| format!("{}:{}:{}", p.ordinal, p.offset, p.bytes))
            .collect::<Vec<_>>()
            .join(",");
        assert_eq!(
            actual, fields[4],
            "independent cuFuncGetParamInfo oracle: {name}"
        );
        assert_eq!(k.parameter_base, 0x380);
        let n = c.image_bytes().unwrap();
        let mut image = vec![0xcc; n];
        let external = [
            "module-203-43.cubin",
            "module-203-39.cubin",
            "module-203-31.cubin",
            "module-203-32.cubin",
        ]
        .contains(&fields[0]);
        if external {
            assert_eq!(c.load(&mut image, 0x4000000), Err(Error::Unsupported));
            external_modules += 1;
        } else {
            c.load(&mut image, 0x4000000).unwrap();
        }
        let mut resolved = 0;
        c.load_with(&mut image, 0x4000000, |name| {
            assert_eq!(name, "__assertfail");
            resolved += 1;
            Some(0xfeedfac00)
        })
        .unwrap();
        assert_eq!(resolved > 0, external);
        if external {
            assert!(image.windows(8).any(|v| v == 0xfeedfac00u64.to_le_bytes()));
        }
        let values: Vec<Vec<u8>> = layout
            .iter()
            .map(|p| vec![(p.ordinal + 1) as u8; p.bytes as usize])
            .collect();
        let args: Vec<&[u8]> = values.iter().map(|v| v.as_slice()).collect();
        let mut bank = vec![0; 65536];
        let bytes = k.arguments(&mut bank, &args).unwrap();
        assert!(bytes >= k.parameter_base as usize + k.parameter_bytes as usize);
        for p in &layout {
            let at = k.parameter_base as usize + p.offset as usize;
            assert!(bank[at..at + p.bytes as usize]
                .iter()
                .all(|&v| v == (p.ordinal + 1) as u8));
        }
        if !args.is_empty() {
            assert_eq!(
                k.arguments(&mut bank, &args[..args.len() - 1]),
                Err(Error::Arguments)
            );
        }
    }
    assert!(modules > 0 && kernels > 0 && parameters > 0);
    eprintln!("SM120 modules={modules} kernels={kernels} parameters={parameters} modules_requiring_external_device_symbols={external_modules}");
}
#[test]
fn malformed_elf_is_rejected_without_panicking() {
    let b = std::fs::read("tests/open.cubin").unwrap();
    for end in 0..64 {
        assert!(Cubin::parse(&b[..end]).is_err(), "truncated at {end}");
    }
    for at in [0, 4, 5, 18, 49, 58] {
        let mut corrupt = b.clone();
        corrupt[at] = 255;
        assert!(Cubin::parse(&corrupt).is_err());
    }
}
#[test]
fn open_kernel_layout_and_relocations() {
    let b = std::fs::read("tests/open.cubin").unwrap();
    let c = Cubin::parse(&b).unwrap();
    let k = c.kernel("native_affine").unwrap();
    assert_eq!(k.parameter_base, 0x380);
    assert_eq!(k.parameter_bytes, 20);
    let mut p: Vec<_> = k.parameters().collect::<Result<_, _>>().unwrap();
    p.sort_by_key(|p| p.ordinal);
    assert_eq!(
        p.iter()
            .map(|p| (p.ordinal, p.offset, p.bytes))
            .collect::<Vec<_>>(),
        vec![(0, 0, 8), (1, 8, 4), (2, 12, 4), (3, 16, 4)]
    );
    let mut image = vec![0; c.image_bytes().unwrap()];
    c.load(&mut image, 0x4000000).unwrap();
    assert_eq!(
        &image[k.program_offset().unwrap()..][..16],
        &k.text.data().unwrap()[..16]
    );
    let n = image.len();
    assert!(image[n - 4096..].iter().all(|&x| x == 0));
    assert_eq!(c.load(&mut image[..n - 1], 0x4000000), Err(Error::Bounds));
    assert_eq!(c.load(&mut image, 3), Err(Error::Bounds));
}

#[test]
fn malformed_kernel_parameter_metadata_is_rejected() {
    let source = std::fs::read("tests/open.cubin").unwrap();
    let c = Cubin::parse(&source).unwrap();
    let section = c.find(".nv.info.native_affine").unwrap();
    let section_start = section.data().unwrap().as_ptr() as usize - source.as_ptr() as usize;
    let mut at = 0;
    while at < section.size {
        let data = section.data().unwrap();
        let form = data[at];
        let attr = data[at + 1];
        let size = u16::from_le_bytes(data[at + 2..at + 4].try_into().unwrap()) as usize;
        if attr == 0x17 {
            let mut corrupt = source.clone();
            // A parameter offset beyond the declared bank must never index output.
            corrupt[section_start + at + 10..section_start + at + 12].fill(255);
            assert!(matches!(
                Cubin::parse(&corrupt).unwrap().kernel("native_affine"),
                Err(Error::Invalid)
            ));
            return;
        }
        at += 4 + if form == 4 { size } else { 0 };
    }
    panic!("open compiler fixture has no parameter metadata");
}
