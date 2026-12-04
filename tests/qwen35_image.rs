// SPDX-License-Identifier: MIT
//! Host inspection of the common Image and its model-owned opaque metadata.
#[path = "../tools/arch/specialization.rs"]
mod specialization;
#[path = "../tools/native_input.rs"]
pub mod source_input;
use self::{source_input::InputHeader, specialization::Table};
use modelos_core::{
    gpu::Cubin,
    image::{
        modules::upload::{ModuleInfo, Layout},
        ProgramPayload,
    },
};
use modelos_models::qwen3_5::image::{Layer, Schema};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::PathBuf,
};
fn model<T>(result: modelos_core::gpu::Result<T>) -> Result<T, Box<dyn std::error::Error>> {
    result.map_err(|e| format!("qwen3_5 Image schema: {e:?}").into())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let path = args
        .next()
        .ok_or("native hybrid Image path or --preview METADATA")?;
    let (bytes, page, directory, data, code) = if path == "--preview" {
        let root = PathBuf::from(args.next().ok_or("preview metadata directory")?);
        let page = std::fs::read(root.join("header.bin"))?;
        let bytes = u64::from_le_bytes(page[16..24].try_into()?);
        let h = InputHeader::parse(&page, bytes)?;
        let mut code = vec![0; h.programs().bytes as usize];
        for row in std::fs::read_to_string(root.join("programs.tsv"))?.lines() {
            let columns: Vec<_> = row.split('\t').collect();
            if columns.len() != 3 {
                return Err("invalid source Program TSV".into());
            }
            let at: usize = columns[0].parse()?;
            let size: usize = columns[1].parse()?;
            let raw = std::fs::read(columns[2])?;
            if raw.len() != size {
                return Err("original source Program size changed".into());
            }
            code.get_mut(at..at.checked_add(size).ok_or("Program range overflow")?)
                .ok_or("Program outside source bank")?
                .copy_from_slice(&raw);
        }
        (
            bytes,
            page,
            std::fs::read(root.join("directory.bin"))?,
            std::fs::read(root.join("schema.bin"))?,
            code,
        )
    } else {
        let mut stream = File::open(path)?;
        let bytes = stream.metadata()?.len();
        let mut page = vec![0; 4096];
        stream.read_exact(&mut page)?;
        let h = InputHeader::parse(&page, bytes)?;
        let mut tail = [0; 512];
        stream.seek(SeekFrom::End(-512))?;
        stream.read_exact(&mut tail)?;
        let span = modelos_core::image::Directory::directory_range(&tail, bytes)?;
        let mut directory = vec![0; span.bytes as usize];
        stream.seek(SeekFrom::Start(span.offset))?;
        stream.read_exact(&mut directory)?;
        let image = modelos_core::image::Directory::from_suffix(&directory, bytes)?;
        let directory = image.part(modelos_core::image::Part::Live)?.unwrap().to_vec();
        let d = h.bind(&directory)?;
        let data = if let Some(data) = d.tensor_inline_named(b"modelos.qwen3_5")? {
            data.to_vec()
        } else {
            let meta = d.tensor_named(b"modelos.qwen3_5")?;
            let mut data = vec![0; meta.bytes as usize];
            stream.seek(SeekFrom::Start(meta.offset))?;
            stream.read_exact(&mut data)?;
            data
        };
        let source = h.programs();
        let mut code = vec![0; source.bytes as usize];
        stream.seek(SeekFrom::Start(source.offset))?;
        stream.read_exact(&mut code)?;
        (bytes, page, directory, data, code)
    };
    let h = InputHeader::parse(&page, bytes)?;
    let d = h.bind(&directory)?;
    let meta = d.tensor_named(b"modelos.qwen3_5")?;
    if data.len() as u64 != meta.bytes {
        return Err("private schema size differs".into());
    }
    let inline = d.tensor_inline_named(b"modelos.qwen3_5")?;
    let mismatches = inline.map_or(0, |bytes| {
        bytes.iter().zip(&data).filter(|(a, b)| a != b).count()
    });
    let schema = model(Schema::parse(inline.unwrap_or(&data), d))?;
    let mut linear = 0;
    let mut full = 0;
    for i in 0..schema.layers() {
        match model(schema.layer(i))? {
            Layer::GatedDelta => linear += 1,
            Layer::Attention => full += 1,
        }
    }
    let source = h.programs();
    let payload = ProgramPayload::new(source, &code);
    let programs: &[modelos_core::image::Program<'_>] = Box::leak(d.programs().collect::<Vec<_>>().into_boxed_slice());
    let mut modules: Vec<_> = programs.iter().enumerate().map(|(i, &p)| ModuleInfo::new(p, i)).collect();
    let layout = model(Layout::for_image(&mut modules, payload))?;
    let mut functions = Vec::new();
    for i in 0..programs.len() {
        let p = programs[i];
        if !p.function_only {
            continue;
        }
        let c = model(Cubin::parse(payload.module(p)))?;
        let name = std::str::from_utf8(p.entry)?;
        let base = 0x400000000 + modules[i as usize].owner as u64 * (1 << 28);
        functions.push((name, base + model(c.function_offset(name))? as u64));
    }
    let mut linked = 0;
    for i in 0..programs.len() {
        if modules[i as usize].owner != i as usize {
            continue;
        }
        let p = programs[i];
        let c = model(Cubin::parse(payload.module(p)))?;
        let mut relocated = vec![0; model(c.image_bytes())?];
        let base = 0x400000000 + i as u64 * (1 << 28);
        c.load_with(&mut relocated, base, |name| {
            functions.iter().find(|v| v.0 == name).map(|v| v.1)
        })
        .map_err(|e| {
            format!(
                "original module relocation {}: {e:?}",
                String::from_utf8_lossy(p.entry)
            )
        })?;
        linked += 1;
    }
    println!("native_image_bytes={bytes} views={} programs={} templates={} compiled_records={} inline_bytes={} inline_bank_mismatches={mismatches} gdn_layers={linear} attention_layers={full} state_slots={} linked_modules={linked} callable_functions={} scratch_bytes={}; host metadata/relocation over diagnostic aliases only, no Mapping/upload/activation/GPU/inference",schema.count(),d.metadata().program_count,schema.templates(),Table::parse(schema.original).unwrap().count(),inline.map_or(0,|b|b.len()),schema.state_slots(),functions.len(),layout.scratch_bytes);
    Ok(())
}

#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW to a source plan's small metadata directory"]
fn original_source_schema_checks_every_view_layer_and_shape_template() {
    let path = std::path::PathBuf::from(
        std::env::var_os("MODELOS_HYBRID_PREVIEW").expect("source Image metadata preview"),
    );
    let page = std::fs::read(path.join("header.bin")).unwrap();
    let bytes = u64::from_le_bytes(page[16..24].try_into().unwrap());
    let h = InputHeader::parse(&page, bytes).unwrap();
    let directory = std::fs::read(path.join("directory.bin")).unwrap();
    let d = h.bind(&directory).unwrap();
    let data = std::fs::read(path.join("schema.bin")).unwrap();
    let s = Schema::parse(&data, d).unwrap();
    assert!(s.count() > 0);
    assert!(s.templates() > 0);
    for i in 0..s.count() {
        let view = s.view(i).unwrap();
        let t = d.tensor(i);
        assert_eq!((view.offset, view.bytes), (t.offset, t.bytes));
    }
    assert!(Schema::parse(&data[..data.len() - 1], d).is_err());
    println!(
        "original model schema views={} layers={} templates={} differences=0; metadata only",
        s.count(),
        s.layers(),
        s.templates()
    );
}
