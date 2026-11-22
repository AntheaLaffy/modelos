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
        .unwrap_or_else(|| paths::root("model_disks").join("qwen3.8-27b-nvfp4/image.bin"))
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
