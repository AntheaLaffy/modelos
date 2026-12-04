// SPDX-License-Identifier: MIT
//! The sole published hybrid Image, or explicit retained producer metadata.
#[path = "../../tools/native_input.rs"]
pub mod source_input;
use modelos_core::image::Part;
use modelos_core::gpu::program::Step;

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
pub fn source() -> Vec<u8> {
    std::fs::read(std::env::var_os("MODELOS_HYBRID_SOURCE").map(PathBuf::from).unwrap_or_else(|| image().with_file_name("hybrid-source.bin"))).unwrap()
}
pub fn input() -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    if let Some(root) = std::env::var_os("MODELOS_HYBRID_PREVIEW") {
        let root = PathBuf::from(root);
        let page = std::fs::read(root.join("header.bin")).unwrap();
        let suffix = std::fs::read(root.join("directory.bin")).unwrap();
        let image = modelos_core::image::Directory::from_suffix(&suffix, u64::from_le_bytes(page[16..24].try_into().unwrap())).unwrap();
        return (page, image.part(Part::Live).unwrap().unwrap().to_vec(), std::fs::read(root.join("schema.bin")).unwrap());
    }
    published_input()
}
pub fn published_input() -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut file = File::open(image()).unwrap();
    #[cfg(test)]
    let _lease = paths::image_lease();
    let (image, _, page) = paths::image_directory(&image());
    let directory = image.part(Part::Live).unwrap().unwrap().to_vec();
    let d = image.native.unwrap();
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

/// Read original module slices into the emulated upload payload.
pub fn preview_programs(programs: modelos_core::image::FileRange) -> Vec<u8> {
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
        .arg(programs.bytes.to_string())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}
pub fn lower(
    wave: &modelos_models::qwen3_5::forward::Wave<'_, '_>, op: &str, layer: u32,
    operands: &[modelos_core::model::graph::Resolved],
    sink: &mut impl FnMut(Step<'_>) -> modelos_core::gpu::Result<()>,
) -> modelos_core::gpu::Result<()> {
    let mut storage = vec![core::mem::MaybeUninit::uninit(); 4096];
    let mut ports = wave.copy_ports(true, &mut storage)?;
    wave.lower(op, layer, operands, &mut ports, &mut |command, _, _| sink(command))
}
/// Walk one round's composed stages without a Sequence; `lower` emits each.
pub fn walk_mask(
    wave: &modelos_models::qwen3_5::forward::Wave<'_, '_>,
    layout: &modelos_models::qwen3_5::workspace::Layout, arena: u64, mask: u32,
    mut lower: impl FnMut(&str, u32, &[modelos_core::model::graph::Resolved]) -> modelos_core::gpu::Result<()>,
) -> modelos_core::gpu::Result<()> {
    use modelos_core::{gpu::Error, model::graph::compose};
    let graph = wave.model.architecture().with_facts(layout.facts());
    compose(
        &graph,
        wave,
        0..wave.model.schema().facts().layers,
        mask,
        layout.rows(),
        (arena, layout.offsets()),
        |_| Error::Invalid,
        |op, layer, _, o| lower(op, layer, o),
    )
    .map(|_| ())
}
pub fn walk(
    wave: &modelos_models::qwen3_5::forward::Wave<'_, '_>,
    layout: &modelos_models::qwen3_5::workspace::Layout, arena: u64, sample: bool,
    mut sink: impl FnMut(modelos_core::gpu::program::Step<'_>) -> modelos_core::gpu::Result<()>,
) -> modelos_core::gpu::Result<()> {
    let mask = modelos_models::qwen::arch::mask(layout.is_prompt(), true, sample);
    let mut bytes = Vec::new();
    let mut storage = vec![core::mem::MaybeUninit::uninit(); 4096];
    let mut ports = wave.copy_ports(sample, &mut storage)?;
    let result = walk_mask(wave, layout, arena, mask, |op, layer, o| wave.lower(op, layer, o, &mut ports, &mut |command, _, _| {
        match &command {
            Step::Copy { source, destination, bytes: count } => {
                bytes.push(0); bytes.extend(source.to_le_bytes()); bytes.extend(destination.to_le_bytes()); bytes.extend(count.to_le_bytes());
            }
            Step::Kernel { role, parameters, grid, block, shared } => {
                bytes.push(1); bytes.extend_from_slice(role);
                bytes.extend((parameters.len() as u32).to_le_bytes()); bytes.extend_from_slice(parameters);
                for x in grid.into_iter().chain(block).chain([shared]) { bytes.extend(x.to_le_bytes()); }
            }
        }
        sink(command)
    }));
    if let Some(dir) = std::env::var_os("MODELOS_OP_RECORDS") {
        let file = format!("hybrid-{}-{mask}-{}-{}-{}.bin", layout.rows(), wave.inputs.summary.rows, wave.inputs.verification.is_some(), wave.initialize_slots.len());
        std::fs::write(std::path::Path::new(&dir).join(file), bytes).unwrap();
    }
    result
}

pub fn tag(role: &[u8]) -> (u32, modelos_models::qwen3_5::Op) {
    (u32::from_le_bytes(role[..4].try_into().unwrap()), modelos_models::qwen3_5::Op::from_word(u32::from_le_bytes(role[4..8].try_into().unwrap())).unwrap())
}
