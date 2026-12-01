// SPDX-License-Identifier: MIT
//! The sole published hybrid Image, or explicit retained producer metadata.
use modelos_core::image::NativeHeader;
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::PathBuf,
};
#[path = "paths.rs"]
mod paths;
pub fn image() -> PathBuf {
    std::env::var_os("MODELOS_QWEN35_IMAGE")
        .map(PathBuf::from)
        .unwrap_or_else(|| paths::root("model_disks").join("qwen3.8-27b-nvfp4-recipe-r3/image.bin"))
}
pub fn input() -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    if let Some(root) = std::env::var_os("MODELOS_HYBRID_PREVIEW") {
        let root = PathBuf::from(root);
        return (
            std::fs::read(root.join("header.bin")).unwrap(),
            std::fs::read(root.join("directory.bin")).unwrap(),
            std::fs::read(root.join("schema.bin")).unwrap(),
        );
    }
    published_input()
}
pub fn published_input() -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut file = File::open(image()).unwrap();
    let mut page = vec![0; 4096];
    file.read_exact(&mut page).unwrap();
    let h = NativeHeader::parse(&page, file.metadata().unwrap().len()).unwrap();
    let mut directory = vec![0; h.directory().bytes as usize];
    file.seek(SeekFrom::Start(h.directory().offset)).unwrap();
    file.read_exact(&mut directory).unwrap();
    let d = h.bind(&directory).unwrap();
    let schema = if let Some(data) = d.tensor_inline_named(b"modelos.qwen3_5").unwrap() {
        data.to_vec()
    } else {
        let tensor = d.tensor_named(b"modelos.qwen3_5").unwrap();
        let mut data = vec![0; tensor.bytes as usize];
        file.seek(SeekFrom::Start(tensor.offset)).unwrap();
        file.read_exact(&mut data).unwrap();
        data
    };
    (page, directory, schema)
}

/// Read the retained producer's original module slices directly into the
/// emulated upload payload. No image or second build is written. Python's CSV
/// library reads the existing TSV receipt; module bytes remain raw evidence.
pub fn preview_programs(header: NativeHeader) -> Vec<u8> {
    let root =
        PathBuf::from(std::env::var_os("MODELOS_HYBRID_PREVIEW").expect("MTP metadata receipt"));
    let output = std::process::Command::new("python3")
        .arg("-c")
        .arg(
            r#"import csv, pathlib, sys
payload = bytearray(int(sys.argv[2]))
with open(sys.argv[1], newline='') as stream:
    for offset, size, name in csv.reader(stream, delimiter='\t'):
        at, count = int(offset), int(size)
        module = pathlib.Path(name).read_bytes()
        assert len(module) == count and at >= 0 and at + count <= len(payload)
        payload[at:at + count] = module
sys.stdout.buffer.write(payload)
"#,
        )
        .arg(root.join("programs.tsv"))
        .arg(header.programs().bytes.to_string())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}
