// SPDX-License-Identifier: MIT
//! Production graph parser/composer, symbolic ports, no device execution.
#[path = "../native_input.rs"]
pub mod source_input;
use self::source_input::InputHeader;
use modelos_models::qwen;
use modelos_core::{
    image::{MappedPart, NativeBinding},
    model::graph::Graph,
};
use serde_json::{json, Value};
use std::{
    fs,
    io::{Read, Seek, SeekFrom},
    path::Path,
};
#[allow(dead_code)]
#[path = "../../tests/support/hybrid_input.rs"]
mod hybrid_input;
#[allow(dead_code)]
#[path = "../../tests/support/gpu_program.rs"]
mod owner;
mod graph;
mod recipe;
fn describe(bytes: &[u8], geometry: Value, rows: u32) -> Value {
    let g = Graph::parse(bytes).unwrap();
    let buffers:Vec<_>=(0..g.buffers()).map(|i|{
        let b=g.buffer(i).unwrap();
        json!({"name":g.name(b.name),"element":b.element,"dims":b.dims.map(|t|[t.kind,t.value])})
    }).collect();
    let stages:Vec<_>=(0..g.stages()).map(|i|{
        let s=g.stage(i).unwrap();
        json!({"op":g.name(s.op),"first":s.first,"last":s.last,"every":s.every,
            "residues":s.residues,"segment":s.segment,
            "operands":s.operands[..s.count as usize].iter().map(|o|[o.kind,o.index]).collect::<Vec<_>>()})
    }).collect();
    json!({"geometry":geometry,"rows":rows,"facts":(0..g.facts()).map(|i|g.fact(i).unwrap()).collect::<Vec<_>>(),
        "buffers":buffers,"stages":stages,
        "shapes":g.shape_classes().map(|shape| json!({"id":shape.id.0,"batch_slots":shape.batch_slots,"candidates":shape.candidates,
            "staging":{"descriptors":shape.staging.descriptors,"push_words":shape.staging.push_words,"kernels":shape.staging.kernels},
            "passes":shape.passes().map(|p|json!({"id":p.id,"rows":p.rows,"segments":p.segments})).collect::<Vec<_>>()
        })).collect::<Vec<_>>()})
}
fn dump(kind: &str, output: &Path, rows: u32) {
    fs::create_dir_all(output).unwrap();
    let mut bytes = vec![0; 64 << 10];
    let (n, geometry) = if kind.starts_with("q27") {
        use modelos_models::qwen3_5::{self, workspace::Layout};
        let (p, d, s) = hybrid_input::input();
        let h = InputHeader::parse(&p, u64::from_le_bytes(p[16..24].try_into().unwrap())).unwrap();
        let directory = h.bind(&d).unwrap();
        let mut owners = owner::Owner::new();
        let weights = owners.map(0x100000000, h.weights().bytes);
        let rotary = owners.map(0x1000000000, h.rotary().bytes);
        let parts = [
            MappedPart {
                source: h.weights(),
                mapping: &weights,
                more: &[],
            },
            MappedPart {
                source: h.rotary(),
                mapping: &rotary,
                more: &[],
            },
        ];
        let model =
            qwen::binding::Model::bind_hybrid(NativeBinding::new(directory, &parts), &s).unwrap();
        let layout = if kind == "q27-prompt" {
            {
                let chunk = model.schema().compiled().unique(modelos_models::qwen3_5::Op::PrefillKkt).unwrap().constants()[3];
                Layout::for_shape(model.schema(), rows, Some((1, rows.div_ceil(chunk)))).unwrap()
            }
        } else {
            Layout::for_shape(model.schema(), rows, None).unwrap()
        };
        let built = graph::hybrid(&model, &layout);
        bytes = built;
        let n = bytes.len();
        let f = model.schema().facts();
        (
            n,
            json!({"layers":f.layers,"hidden":f.hidden,"intermediate":f.intermediate,
            "query_heads":f.query_heads,"kv_heads":f.kv_heads,"head_dim":f.head_dim,"vocab":f.vocab}),
        )
    } else {
        use modelos_models::flash;
        let path = std::env::var("MODELOS_FLASH_PARTS")
            .unwrap_or_else(|_| "/local-nvme/model-disks/flash-live8/flash-parts.raw".into());
        let mut f = fs::File::open(path).unwrap();
        let mut h = [0; 512];
        f.read_exact(&mut h).unwrap();
        assert_eq!(&h[..8], b"MOSFLC01");
        let u = |i| u64::from_le_bytes(h[i..i + 8].try_into().unwrap());
        let mut data = vec![0; u(56) as usize];
        f.seek(SeekFrom::Start(u(48))).unwrap();
        f.read_exact(&mut data).unwrap();
        let model = flash::Model::parse(&data).unwrap();
        let architecture = model.architecture(0).unwrap();
        let n = architecture.len();
        bytes[..n].copy_from_slice(architecture);
        let f = model.facts();
        (
            n,
            json!({"layers":f.layers,"hidden":f.hidden,"intermediate":f.intermediate,
            "query_heads":f.query_heads,"kv_heads":f.kv_heads,"head_dim":f.head_dim,"vocab":f.vocab}),
        )
    };
    fs::write(output.join(format!("{kind}.bin")), &bytes[..n]).unwrap();
    fs::write(
        output.join(format!("{kind}.json")),
        serde_json::to_vec_pretty(&describe(&bytes[..n], geometry, rows)).unwrap(),
    )
    .unwrap();
    println!("{kind}: {n} bytes");
}
fn main() {
    let a: Vec<_> = std::env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("dump") => dump(
            &a[2],
            Path::new(&a[3]),
            a.get(4).map(|s| s.parse().unwrap()).unwrap_or(1),
        ),
        Some("dense-recipe") => image_record(Path::new(&a[2]), Path::new(&a[3]), |d| recipe::record(None, Some(d)).0),
        Some("records") => for pair in a[2..].chunks_exact(2) {
            let image = Path::new(&pair[0]);
            let output = Path::new(&pair[1]);
            fs::create_dir_all(output).unwrap();
            let manifest: Value = serde_json::from_slice(&fs::read(image.with_file_name("image.json")).unwrap()).unwrap();
            if manifest["architecture"] == "qwen3_5" {
                image_record(image, &output.join("arch.bin"), |directory| {
                    let schema = directory.tensor_inline_named(b"modelos.qwen3_5").unwrap().unwrap();
                    let model = qwen::binding::Model::bind_hybrid(NativeBinding::new(directory, &[]), schema).unwrap();
                    let layout = modelos_models::qwen3_5::workspace::Layout::for_shape(model.schema(), 1, None).unwrap();
                    graph::hybrid(&model, &layout)
                });
                image_record(image, &output.join("recipe.bin"), recipe::hybrid);
                image_record(image, &output.join("program.bin"), |d| graph::hybrid_program(d.metadata().batch));
            } else {
                image_record(image, &output.join("arch.bin"), dense_graph);
                image_record(image, &output.join("recipe.bin"), |d| recipe::record(None, Some(d)).0);
            }
        },
        Some("dense-graph") => image_record(Path::new(&a[2]), Path::new(&a[3]), dense_graph),
        Some("hybrid-program") => image_record(Path::new(&a[2]), Path::new(&a[3]), |d| graph::hybrid_program(d.metadata().batch)),
        Some("hybrid-recipe") => image_record(Path::new(&a[2]), Path::new(&a[3]), recipe::hybrid),
        _ => panic!("dump <q27|q27-prompt|flash> <output-dir> [rows]"),
    }
}
/// The dense `modelos.arch` record of an Image, from its directory's geometry.
fn image_record(image: &Path, output: &Path, record: impl FnOnce(modelos_core::image::NativeDirectory<'_>) -> Vec<u8>) {
    let mut file = fs::File::open(image).unwrap();
    let total = file.metadata().unwrap().len();
    file.seek(SeekFrom::End(-512)).unwrap();
    let mut tail = [0; 512];
    file.read_exact(&mut tail).unwrap();
    let range = modelos_core::image::Directory::directory_range(&tail, total).unwrap();
    let mut bytes = vec![0; range.bytes as usize];
    file.seek(SeekFrom::Start(range.offset)).unwrap();
    file.read_exact(&mut bytes).unwrap();
    let directory = modelos_core::image::Directory::from_suffix(&bytes, total).unwrap();
    fs::write(output, record(directory.native.unwrap())).unwrap();
}

fn dense_graph(directory: modelos_core::image::NativeDirectory<'_>) -> Vec<u8> {
    let f = directory.metadata();
    graph::dense(f.layers, f.hidden, f.intermediate, f.query_heads, f.kv_heads, f.head_dim, f.rows, f.batch)
}
