// SPDX-License-Identifier: MIT
//! Production graph parser/composer, symbolic ports, no device execution.
use modelos_core::{
    image::{MappedPart, NativeBinding, NativeHeader},
    model::graph::{self, Graph, Places, Resolved},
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
#[allow(dead_code)]
mod native_batch;
mod native_inventory;
mod native_flash;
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
            {
                let chunk = model
                    .schema()
                    .compiled()
                    .unwrap()
                    .prefill(model.schema())
                    .unwrap()
                    .1
                    .chunk;
                Layout::for_prompt(model.schema(), rows, 1, rows.div_ceil(chunk)).unwrap()
            }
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
impl Trace {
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
    graph::compose(
        &g,
        &Ports,
        0..layers,
        u32::MAX,
        rows,
        0x400000000,
        core::convert::identity,
        |op, layer, rows, operands| t.emit(op, layer, rows, operands),
    ).unwrap();
    t.0.into_inner()
}

#[derive(Default)]
struct SourceGroup {
    layer: u64,
    operation: String,
    first: usize,
    last: usize,
    nodes: Vec<String>,
    targets: std::collections::BTreeMap<String, usize>,
    reads: std::collections::BTreeSet<String>,
    writes: std::collections::BTreeSet<String>,
    outputs: std::collections::BTreeSet<String>,
}
fn compare_independent(a: &[String]) {
    let reference = fs::read(&a[2]).unwrap();
    let generated = fs::read(&a[3]).unwrap();
    let layers: u32 = a[4].parse().unwrap();
    let rows: u32 = a[5].parse().unwrap();
    let native = trace(&reference, layers, rows);
    let raw = trace(&generated, layers, rows);
    let mut groups: Vec<SourceGroup> = Vec::new();
    for (index, call) in raw.iter().enumerate() {
        let desc: Value = serde_json::from_str(call["op"].as_str().unwrap()).unwrap();
        let layer = call["layer"].as_u64().unwrap();
        let operation = desc["macro"].as_str().unwrap();
        if groups
            .last()
            .is_none_or(|g| g.layer != layer || g.operation != operation)
        {
            groups.push(SourceGroup {
                layer,
                operation: operation.into(),
                first: index,
                ..Default::default()
            });
        }
        let group = groups.last_mut().unwrap();
        group.last = index;
        let fragment = desc["source"]["fragment"].as_str().unwrap();
        let qualify = |name: &str| format!("{layer}:{fragment}:{name}");
        let node = qualify(desc["source"]["node"].as_str().unwrap());
        group.nodes.push(node.clone());
        group.writes.insert(node.clone());
        for input in desc["flow"]["reads"].as_array().unwrap() {
            group.reads.insert(qualify(input.as_str().unwrap()));
        }
        if desc["phase_output"].as_bool() == Some(true) {
            group.outputs.insert(node);
        }
        *group
            .targets
            .entry(desc["target"].as_str().unwrap().into())
            .or_default() += 1;
    }
    // Logical region boundaries come from FX dependency IDs, not native operands.
    let mut writer = std::collections::BTreeMap::new();
    for (i, group) in groups.iter().enumerate() {
        for node in &group.writes {
            writer.insert(node.clone(), i);
        }
    }
    let mut crossing = Vec::new();
    for (i, group) in groups.iter().enumerate() {
        for input in group.reads.difference(&group.writes) {
            if let Some(&from) = writer.get(input) {
                if from != i {
                    crossing.push((from, input.clone()));
                }
            }
        }
    }
    for (from, output) in crossing {
        groups[from].outputs.insert(output);
    }
    let projected: Vec<_> = groups.iter().map(|g| json!({
        "layer":g.layer,"op":g.operation,"first_aten_stage":g.first,"last_aten_stage":g.last,
        "aten_nodes":g.nodes,"targets":g.targets,
        "input_values":g.reads.difference(&g.writes).collect::<Vec<_>>(),"output_values":g.outputs
    })).collect();
    let mut name_differences = 0;
    let differences: Vec<_> = (0..native.len().max(projected.len())).map(|i| {
        let n = native.get(i); let p = projected.get(i);
        let same_name = n.zip(p).is_some_and(|(n,p)|n["op"]==p["op"] && n["layer"]==p["layer"]);
        if !same_name { name_differences += 1; }
        json!({"stage":i,"native":n,"exported":p,
            "operation_or_layer_differs":!same_name,
            "interface_difference":"native compound scratch/state/live arguments versus independently derived FX value flow; no interface equivalence assumed"})
    }).collect();
    let ng = Graph::parse(&reference).unwrap();
    let eg = Graph::parse(&generated).unwrap();
    let mut offsets = [0; graph::MAX_BUFFERS];
    let native_bytes = ng.layout(rows, &mut offsets).unwrap();
    let generated_bytes = eg.layout(rows, &mut offsets).unwrap();
    let manifest: Value =
        serde_json::from_slice(&fs::read(format!("{}.json", &a[3])).unwrap()).unwrap();
    // Match equal names within each layer by occurrence. Retain both original
    // orders and all unmatched regions; this is descriptive, not equivalence.
    let mut available: std::collections::BTreeMap<
        (u64, String),
        std::collections::VecDeque<usize>,
    > = std::collections::BTreeMap::new();
    for (i, p) in projected.iter().enumerate() {
        available
            .entry((
                p["layer"].as_u64().unwrap(),
                p["op"].as_str().unwrap().into(),
            ))
            .or_default()
            .push_back(i);
    }
    let mut aligned = Vec::new();
    let mut matched = 0;
    let mut native_only = 0;
    for (i, n) in native.iter().enumerate() {
        let key = (
            n["layer"].as_u64().unwrap(),
            n["op"].as_str().unwrap().to_string(),
        );
        let source_index = available.get_mut(&key).and_then(|q| q.pop_front());
        if source_index.is_some() {
            matched += 1;
        } else {
            native_only += 1;
        }
        aligned.push(json!({"native_index":i,"source_index":source_index,"native":n,
            "exported":source_index.map(|j|&projected[j]),
            "status":if source_index.is_some(){"same layer/name; interfaces not equivalent"}else{"native-only region"}}));
    }
    let mut source_only = 0;
    for queue in available.values() {
        for &i in queue {
            source_only += 1;
            aligned.push(json!({"native_index":null,"source_index":i,"native":null,
                "exported":&projected[i],"status":"export-only region"}));
        }
    }
    println!("aligned common={matched} native-only={native_only} export-only={source_only}");
    let report = json!({
        "independent_generator":manifest["independent"],
        "alignment":{"matched_names":matched,"native_only":native_only,"export_only":source_only,
            "method":"same layer/name by occurrence; order retained by native/source indices, no interface equivalence"},
        "aligned_regions":aligned,
        "native_stage_instances":native.len(),"exported_aten_instances":raw.len(),
        "exported_source_regions":projected.len(),"operation_name_or_layer_differences":name_differences,
        "stage_interface_differences":differences.len(),"differences":differences,
        "storage":{"native_buffers":ng.buffers(),"generated_buffers":eg.buffers(),
            "native_arena_bytes":native_bytes,"generated_arena_bytes":generated_bytes},
        "generated_weight_and_live_roles":manifest["roles"],
        "definition_adapters":manifest["schemas"]["adapters"],
        "scope":"Both binaries parsed/composed by production code. FX region projection is descriptive. ATen flow and native fused interfaces differ; no numerical/kernel/runtime equivalence."
    });
    fs::write(&a[6], serde_json::to_vec_pretty(&report).unwrap()).unwrap();
    println!("native={} independent-aten={} source-regions={} names/layers-differ={} different-interfaces={}",
        native.len(),raw.len(),projected.len(),name_differences,native.len().max(projected.len()));
}

fn replay_plan(a: &[String]) {
    let bytes = fs::read(&a[2]).unwrap();
    let layers: u32 = a[3].parse().unwrap();
    let rows: u32 = a[4].parse().unwrap();
    let graph = Graph::parse(&bytes).unwrap();
    let mut offsets = [0; graph::MAX_BUFFERS];
    let arena_bytes = graph.layout(rows, &mut offsets).unwrap();
    let plan = json!({
        "graph": describe(&bytes, Value::Null, rows),
        "calls": trace(&bytes, layers, rows),
        "arena": {"base": 0x400000000u64, "bytes": arena_bytes,
            "offsets": &offsets[..graph.buffers() as usize]},
        "scope": "production parser/layout/compose; external Places remain symbolic, CPU weights bind by parsed role"
    });
    fs::write(&a[5], serde_json::to_vec(&plan).unwrap()).unwrap();
}
fn native_rms(a: &[String]) {
    use modelos_core::memory::state::transfer::MappedRange;
    use modelos_models::qwen3_5::{self, norm};
    let bytes=fs::read(&a[2]).unwrap();
    let layers:u32=a[3].parse().unwrap();
    let rows:u32=a[4].parse().unwrap();
    let graph=Graph::parse(&bytes).unwrap();
    let arena_base=0x40000000000u64;
    let recorder=Trace(RefCell::new(Vec::new()));
    graph::compose(
        &graph,
        &Ports,
        0..layers,
        u32::MAX,
        rows,
        arena_base,
        core::convert::identity,
        |op, layer, rows, operands| recorder.emit(op, layer, rows, operands),
    ).unwrap();
    let calls=recorder.0.into_inner();
    let (p,d,s)=hybrid_input::input();
    let header=NativeHeader::parse(&p,u64::from_le_bytes(p[16..24].try_into().unwrap())).unwrap();
    let directory=header.bind(&d).unwrap();
    let mut owners=owner::Owner::new();
    let weights=owners.map(0x100000000,header.weights().bytes);
    let rotary=owners.map(0x1000000000,header.rotary().bytes);
    let parts=[MappedPart {source:header.weights(),mapping:&weights,more:&[]},
        MappedPart {source:header.rotary(),mapping:&rotary,more:&[]}];
    let model=qwen3_5::Model::bind(NativeBinding::new(directory,&parts).unwrap(),&s).unwrap();
    let (program,norm)=model.compiled().unwrap().norm(norm::Kind::Rms).unwrap();
    let kernel=model.programs().nth(program as usize).unwrap().unwrap();
    let final_weight=model.final_norm().unwrap().range();
    let mut offsets=[0;graph::MAX_BUFFERS];
    let arena_bytes=graph.layout(rows,&mut offsets).unwrap();
    let arena=owners.map(arena_base,arena_bytes);
    let manifest:Value=serde_json::from_slice(&fs::read(format!("{}.json",&a[2])).unwrap()).unwrap();
    let ids_mapping=owners.map(0x50000000000,rows as u64*8);
    let ids=MappedRange::new(&ids_mapping,0,rows as u64*8).unwrap();
    let mut embedding_bindings=Vec::new();
    let mut bindings=Vec::new();
    for call in &calls {
        let desc:Value=serde_json::from_str(call["op"].as_str().unwrap()).unwrap();
        if a[1]=="native-bindings" && desc["target"]=="aten.embedding.default" && desc["source"]["fragment"]=="embedding" {
            let output_index=desc["outputs"]["operand"].as_u64().unwrap() as usize;
            let weight_index=desc["args"][0]["operand"].as_u64().unwrap() as usize;
            let ids_index=desc["args"][1]["operand"].as_u64().unwrap() as usize;
            let source=(0..graph.stages()).map(|i|graph.stage(i).unwrap()).find(|stage|
                stage.first as u64==call["layer"].as_u64().unwrap() && graph.name(stage.op).unwrap()==call["op"].as_str().unwrap()).unwrap();
            let ids_role=source.operands[ids_index];let weight_role=source.operands[weight_index];
            assert_eq!(ids_role.kind,graph::Operand::LIVE);
            assert_eq!(weight_role.kind,graph::Operand::WEIGHT);
            assert_eq!(manifest["roles"]["live"][ids_role.index as usize]["meta"]["dtype"],"torch.int64");
            let output=&call["operands"][output_index];
            assert_eq!(output[0],0);
            let output=MappedRange::new(&arena,output[1].as_u64().unwrap()-arena.virtual_address(),output[2].as_u64().unwrap()).unwrap();
            let spec=model.compiled().unwrap().unique(qwen3_5::Op::Embedding).unwrap();
            let (grid,_,_)=spec.launch_witness();let facts=model.facts();
            let tensor=model.embedding().unwrap();let weight=tensor.range();
            let invocation=qwen3_5::tensor::embedding(rows,facts.hidden,facts.vocab,grid[0],ids,weight,output).unwrap();
            let kernel=model.programs().nth(spec.program as usize).unwrap().unwrap();
            embedding_bindings.push(json!({"source_node":desc["source"],"layer":call["layer"],
                "source_weight_role":[weight_role.kind,weight_role.index],"source_ids_role":[ids_role.kind,ids_role.index],
                "symbolic_source_ids":call["operands"][ids_index],"ids":[ids.address(),ids.bytes()],
                "weight":[weight.address(),weight.bytes()],"output":[output.address(),output.bytes()],
                "columns":facts.hidden,"vocab":facts.vocab,"program":spec.program,
                "entry":String::from_utf8_lossy(kernel.entry),"origin":kernel.origin.map(String::from_utf8_lossy),
                "program_source":{"image":hybrid_input::image().display().to_string(),"offset":kernel.offset,"bytes":kernel.bytes},
                "weight_source":{"image":hybrid_input::image().display().to_string(),
                    "offset":header.weights().offset+weight.address()-weights.virtual_address(),"bytes":weight.bytes()},
                "hf_tensor":"model.language_model.embed_tokens.weight","native_op":invocation.op as u32,
                "grid":invocation.grid,"block":invocation.block,"shared":invocation.shared,"parameters":invocation.parameters()}));
            continue;
        }
        if desc["trace_vocabulary"]["definition"]!="rmsnorm_h5120" {continue;}
        let input_index=desc["args"][0]["operand"].as_u64().unwrap() as usize;
        let weight_index=desc["args"][1]["operand"].as_u64().unwrap() as usize;
        let output_index=desc["outputs"]["operand"].as_u64().unwrap() as usize;
        let operands=call["operands"].as_array().unwrap();
        let view=|index:usize| {
            let item=&operands[index];
            assert_eq!(item[0],0);
            MappedRange::new(&arena,item[1].as_u64().unwrap()-arena.virtual_address(),item[2].as_u64().unwrap()).unwrap()
        };
        let hidden=desc["output_meta"]["shape"].as_array().unwrap().last().unwrap().as_str().unwrap().parse::<u32>().unwrap();
        assert_eq!(hidden,norm.columns);
        let source=(0..graph.stages()).map(|i|graph.stage(i).unwrap()).find(|stage|
            stage.first as u64==call["layer"].as_u64().unwrap() && graph.name(stage.op).unwrap()==call["op"].as_str().unwrap()).unwrap();
        let role=source.operands[weight_index];
        assert_eq!(role.kind,graph::Operand::WEIGHT);
        let target=manifest["roles"]["weights"][role.index as usize]["target"].as_str().unwrap();
        let (weight,hf_tensor)=if desc["source"]["fragment"]=="final_norm" {
            (final_weight,"model.language_model.norm.weight".to_string())
        } else {
            let index=call["layer"].as_u64().unwrap() as u32;
            let layer=model.layer(index).unwrap();
            let weight=match target {
                "input_layernorm.weight"=>layer.input_norm.range(),
                "post_attention_layernorm.weight"=>layer.output_norm.range(),
                _=>continue,
            };
            (weight,format!("model.language_model.layers.{index}.{target}"))
        };
        let input=view(input_index);let output=view(output_index);
        let invocation=norm.build(rows,norm::Kind::Rms,[input,weight,output]).unwrap();
        bindings.push(json!({"source_node":desc["source"],"layer":call["layer"],
            "source_weight_role":[role.kind,role.index],"source_tensor":target,"hf_tensor":hf_tensor,
            "weight_source":{"image":hybrid_input::image().display().to_string(),
                "offset":header.weights().offset+weight.address()-weights.virtual_address(),"bytes":weight.bytes()},
            "input":[input.address(),input.bytes()],"weight":[weight.address(),weight.bytes()],
            "output":[output.address(),output.bytes()],"native_op":invocation.op as u32,
            "grid":invocation.grid,"block":invocation.block,"shared":invocation.shared,
            "parameters":invocation.parameters(),"weight_adapter":"stored BF16 offset weight passed unchanged; compiled entry's Gemma bias requires separate program witness"}));
    }
    let report=json!({"scope":"CPU-only generated exact-width RMS and optional embedding operands to existing Image-specialized builders; emulated Mapping owners, no GPU launch, no runtime installation or numeric kernel equivalence",
        "rows":rows,"arena_base":arena_base,"composed_operations":calls.len(),"bound_operations":bindings.len()+embedding_bindings.len(),"unbound_operations":calls.len()-bindings.len()-embedding_bindings.len(),
        "program":program,"entry":String::from_utf8_lossy(kernel.entry),"origin":kernel.origin.map(String::from_utf8_lossy),
        "columns":norm.columns,"epsilon":f32::from_bits(norm.epsilon_bits),"rows_per_cta":norm.rows_per_cta,
        "program_source":{"image":hybrid_input::image().display().to_string(),"offset":kernel.offset,"bytes":kernel.bytes},
        "weight_source":{"image":hybrid_input::image().display().to_string(),
            "offset":header.weights().offset+final_weight.address()-weights.virtual_address(),"bytes":final_weight.bytes()},
        "embedding_bindings":embedding_bindings,"bindings":bindings});
    fs::write(&a[5],serde_json::to_vec_pretty(&report).unwrap()).unwrap();
    println!("native candidate bindings={}, program={}, width={}",report["bound_operations"],program,norm.columns);
}
fn main() {
    let a: Vec<_> = std::env::args().collect();
    match a.get(1).map(String::as_str){
        Some("dump")=>dump(&a[2],Path::new(&a[3]),a.get(4).map(|s|s.parse().unwrap()).unwrap_or(1)),
        Some("compare-independent")=>compare_independent(&a),
        Some("replay-plan")=>replay_plan(&a),
        Some("native-rms")=>native_rms(&a),
        Some("native-bindings")=>native_rms(&a),
        Some("native-compounds")=>native_batch::run(&a[2],a[3].parse().unwrap(),&a[4]),
        Some("native-inventory")=>native_inventory::run(&a[2],&a[3]),
        Some("native-flash")=>native_flash::run(&a[2],&a[3],a[4].parse().unwrap()),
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
        _=>panic!("native-bindings|native-rms <graph> <layers> <rows> <output> | replay-plan <graph> <layers> <rows> <output> | dump <q27-decode|q27-prompt|flash> <output-dir> [rows] | compare[-independent] <reference> <generated> <layers> <rows> <report>"),
    }
}
