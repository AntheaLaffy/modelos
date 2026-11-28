// SPDX-License-Identifier: MIT
//! Production graph parser/composer, symbolic ports, no device execution.
use modelos_core::{
    image::{MappedPart, NativeBinding, NativeHeader},
    model::graph::{self, Graph, Places, Resolved, Vocabulary},
};
use serde_json::{json, Value};
use std::{
    cell::RefCell,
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
fn describe(bytes: &[u8], geometry: Value, rows: u32) -> Value {
    let g = Graph::parse(bytes).unwrap();
    let buffers:Vec<_>=(0..g.buffers()).map(|i|{
        let b=g.buffer(i).unwrap();
        json!({"name":g.name(b.name).unwrap(),"element":b.element,"dims":b.dims.map(|t|[t.kind,t.value])})
    }).collect();
    let stages:Vec<_>=(0..g.stages()).map(|i|{
        let s=g.stage(i).unwrap();
        json!({"op":g.name(s.op).unwrap(),"first":s.first,"last":s.last,"every":s.every,
            "residues":s.residues,"segment":s.segment,
            "operands":s.operands[..s.count as usize].iter().map(|o|[o.kind,o.index]).collect::<Vec<_>>()})
    }).collect();
    json!({"geometry":geometry,"rows":rows,"facts":(0..g.facts()).map(|i|g.fact(i).unwrap()).collect::<Vec<_>>(),
        "buffers":buffers,"stages":stages})
}
fn dump(kind: &str, output: &Path, rows: u32) {
    fs::create_dir_all(output).unwrap();
    let mut bytes = vec![0; 64 << 10];
    let (n, geometry) = if kind.starts_with("q27") {
        use modelos_models::qwen3_5::{self, workspace::Layout};
        let (p, d, s) = hybrid_input::input();
        let h = NativeHeader::parse(&p, u64::from_le_bytes(p[16..24].try_into().unwrap())).unwrap();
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
            qwen3_5::Model::bind(NativeBinding::new(directory, &parts).unwrap(), &s).unwrap();
        let layout = if kind == "q27-prompt" {
            Layout::for_prompt(model.schema(), rows, 1, rows.div_ceil(64)).unwrap()
        } else {
            Layout::for_rows(model.schema(), rows).unwrap()
        };
        let n = qwen3_5::arch::round(&model, &layout, true, &mut bytes).unwrap();
        let f = model.facts();
        (
            n,
            json!({"layers":f.layers,"hidden":f.hidden,"intermediate":f.intermediate,
            "query_heads":f.query_heads,"kv_heads":f.kv_heads,"head_dim":f.head_dim,"vocab":f.vocab}),
        )
    } else {
        use modelos_models::flash;
        let path = std::env::var("MODELOS_FLASH_PARTS")
            .unwrap_or_else(|_| "/local-nvme/model-disks/flash-parts.raw".into());
        let mut f = fs::File::open(path).unwrap();
        let mut h = [0; 512];
        f.read_exact(&mut h).unwrap();
        assert_eq!(&h[..8], b"MOSFLC01");
        let u = |i| u64::from_le_bytes(h[i..i + 8].try_into().unwrap());
        let mut data = vec![0; u(56) as usize];
        f.seek(SeekFrom::Start(u(48))).unwrap();
        f.read_exact(&mut data).unwrap();
        let model = flash::Model::parse(&data).unwrap();
        let n = flash::arch::prompt_pass(&model, &mut bytes).unwrap();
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
struct Ports;
impl Places for Ports {
    fn weight(&self, l: u32, r: u32) -> modelos_core::Result<(u64, u64)> {
        Ok((
            0x100000000 + (l as u64) * 0x100000 + (r as u64) * 0x1000,
            4096,
        ))
    }
    fn state(&self, r: u32) -> modelos_core::Result<(u64, u64)> {
        Ok((0x200000000 + (r as u64) * 0x1000, 4096))
    }
    fn live(&self, l: u32, r: u32) -> modelos_core::Result<(u64, u64)> {
        Ok((
            0x300000000 + (l as u64) * 0x100000 + (r as u64) * 0x1000,
            4096,
        ))
    }
}
struct Trace(RefCell<Vec<Value>>);
impl Vocabulary for Trace {
    fn emit(
        &self,
        op: &str,
        layer: u32,
        rows: u32,
        operands: &[Resolved],
    ) -> modelos_core::Result<()> {
        self.0.borrow_mut().push(json!({"op":op,"layer":layer,"rows":rows,
            "operands":operands.iter().map(|o|json!([o.kind,o.value,o.bytes])).collect::<Vec<_>>()}));
        Ok(())
    }
}
fn trace(bytes: &[u8], layers: u32, rows: u32) -> Vec<Value> {
    let g = Graph::parse(bytes).unwrap();
    let t = Trace(RefCell::new(Vec::new()));
    graph::compose(&g, &t, &Ports, 0..layers, u32::MAX, rows, 0x400000000).unwrap();
    t.0.into_inner()
}
fn main() {
    let a: Vec<_> = std::env::args().collect();
    match a.get(1).map(String::as_str){
        Some("dump")=>dump(&a[2],Path::new(&a[3]),a.get(4).map(|s|s.parse().unwrap()).unwrap_or(1)),
        Some("compare")=>{
            let r=trace(&fs::read(&a[2]).unwrap(),a[4].parse().unwrap(),a[5].parse().unwrap());
            let g=trace(&fs::read(&a[3]).unwrap(),a[4].parse().unwrap(),a[5].parse().unwrap());
            let differences:Vec<_>=(0..r.len().max(g.len())).filter_map(|i|
                (r.get(i)!=g.get(i)).then(||json!({"stage":i,"reference":r.get(i),"generated":g.get(i)}))).collect();
            println!("reference={} generated={} differences={}",r.len(),g.len(),differences.len());
            fs::write(&a[6],serde_json::to_vec_pretty(&json!({"reference_instances":r.len(),
                "generated_instances":g.len(),"differences":differences,
                "scope":"production parser/composer, symbolic ports; no GPU or kernel arithmetic"})).unwrap()).unwrap();
        },
        _=>panic!("dump <q27-decode|q27-prompt|flash> <output-dir> [rows] | compare <reference> <generated> <layers> <rows> <report>"),
    }
}
