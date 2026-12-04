// SPDX-License-Identifier: MIT
//! Image-time lowering of the hybrid operations, including exact matrix frames.
use super::*;
use modelos_models::qwen3_5::{image::Schema, norm, Op};
#[path = "specialization.rs"]
pub mod specialization;
use specialization::{Source, Spec};

fn word(b: &[u8], at: usize) -> u32 { u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) }
fn wide(b: &[u8], at: usize) -> u64 { u64::from_le_bytes(b[at..at + 8].try_into().unwrap()) }
/// Original source-bank metadata is consumed only while publishing Recipe frames.
pub struct Original {
    pub frame: super::Frame,
    pub shape: [u32; 3],
    pub patches: Vec<(usize, u64)>,
    pub reset: Option<(u64, u32)>,
}
pub fn original(kind: u32, raw: &[u8]) -> modelos_core::gpu::Result<Original> {
    let (magic, bytes): (&[u8], _) = match kind {
        1 => (b"MOSFP4P1", 2488), 2 => (b"MOSF8P01", 1044),
        3 => (b"MOSNVJ01", 704), 4 => (b"MOSTMQ01", 320),
        _ => return Err(modelos_core::gpu::Error::Unsupported),
    };
    if raw.len() != bytes || &raw[..8] != magic || word(raw, 8) != 1 {
        return Err(modelos_core::gpu::Error::Invalid);
    }
    let (shape, geometry, parameters, patches, reset) = match kind {
        1 => {
            let patches = (0..6).map(|i| {
                let p = 88 + i * 16; (word(raw, p) as usize, word(raw, p + 4), 0)
            }).collect::<Vec<_>>();
            ([word(raw, 32), word(raw, 36), word(raw, 40)], 60, 184, patches, None)
        }
        2 => {
            let patches = (0..9).map(|i| {
                let p = 92 + i * 24; (word(raw, p) as usize, word(raw, p + 4), wide(raw, p + 16))
            }).collect();
            ([word(raw, 32), word(raw, 36), word(raw, 40)], 44, 308, patches, Some((wide(raw, 84), word(raw, 72))))
        }
        3 => ([word(raw, 16), word(raw, 20), word(raw, 24)], 32, 64,
            [(0,72),(0,192),(1,64),(1,128),(2,80),(2,88),(3,584),(4,592)].map(|(a,b)| (a,b,0)).to_vec(), None),
        4 => ([word(raw, 16), word(raw, 20), word(raw, 24)], 32, 64,
            [(0,16),(1,24),(2,32),(3,40),(0,128)].map(|(a,b)| (a,b,0)).to_vec(), None),
        _ => unreachable!(),
    };
    let mut p = Prog::new(patches.len() as u32, 0, 0);
    let grid = [0,4,8].map(|i| p.k(word(raw, geometry + i).into()));
    let block = [12,16,20].map(|i| p.k(word(raw, geometry + i).into()));
    let shared = p.k(word(raw, if kind == 1 {84} else if kind == 2 {68} else {28}).into());
    let mut f = frame((raw.len() - parameters) as u32, p, grid, block, shared);
    f.seed = raw[parameters..].to_vec();
    f.fields = patches.iter().enumerate().map(|(i, (_, offset, _))| (*offset, 8, false, R::A(i as u32))).collect();
    if kind == 2 { f.workspace = Some(f.prog.k(wide(raw, 76) as i64)); }
    Ok(Original { frame: f, shape, patches: patches.into_iter().map(|(operand, _, addend)| (operand, addend)).collect(), reset })
}
struct Template {
    kind: u32, program: u32, entry: u32, shape: [u32; 3],
    patches: Vec<(usize, u64)>, reset: Option<(u64, u32)>,
}
struct Builder<'a, 'b> {
    schema: &'b Schema<'a>, compiled: &'b specialization::Table<'a>, entries: &'b mut Vec<Entry>, templates: Vec<Template>,
}
impl Stage {
    fn input(&mut self, name: &'static str) -> R {
        if !self.ports.is_empty() && !matches!(name,
            "gathered" | "first_layer" | "max_threads_per_sm" | "tokens" | "requests" |
            "partition" | "blocks" | "cores" | "causal" | "kv_slots" | "materialized" |
            "semaphore_bytes" | "zero_bytes" | "prompt.tokens" | "prompt.sequences" | "prompt.chunks" | "prompt.maximum") {
            let i = self.ports.iter().position(|n| *n == name).unwrap_or_else(|| { self.ports.push(name); self.ports.len() - 1 });
            self.operands = self.ports.len() as u32; self.prog.extra = self.operands;
            return self.o(i as u32);
        }
        if let Some(i) = self.inputs.iter().position(|n| *n == name) { return R::A(i as u32); }
        let r = R::A(self.inputs.len() as u32);
        self.inputs.push(name); self.prog.args += 1; r
    }
    fn clear(&mut self, when: R, destination: R, bytes: R) {
        let (zero, size) = (self.input("Zeros"), self.input("zero_bytes"));
        let mark = self.mark();
        self.launch(mark, 6, when, R::K(0), &[bytes, size], &[zero, destination], "");
    }
}
fn stage(name: &'static str, rows: u32) -> Stage {
    let ports: &[&str] = match name {
        "embedding" => &["", "ids", "Zeros", "Residual"],
        "input_norm" | "final_norm" => &["Residual", "Hidden"],
        "gated_delta" | "gdn_projections" | "gdn_output" => &["Hidden", "Packed", "GateBa", "Qkv", "Value", "Normalized", "", "Zeros", "gdn_indices"],
        "gdn_prompt" => &["Hidden", "Packed", "GateBa", "Qkv", "Value", "Normalized", "", "Zeros", "prompt.indices", "prompt.has_initial", "prompt.indptr", "prompt.chunk_indices", "prompt.chunk_offsets"],
        "attention" => &["Hidden", "Packed", "Query", "Key", "Gate", "KeyFp8", "ValueFp8", "Attention", "Normalized", "", "Zeros", "positions", "store_indices", "table.indices"],
        "feed_forward" => &["Residual", "Hidden", "GateUp", "Activation", "QuantFp4", "ScaleFp4", "Zeros", "expert_mask"],
        "draft" => &["", "draft_ids", "draft_hidden"],
        "sample" => &["Hidden", "HeadHidden", "Logits", "LogitsFloat", "SamplePartial", "Semaphores", "Zeros", "Tokens"],
        _ => unreachable!(),
    };
    let mut s = Stage::new(name, &[], ports.len() as u32);
    s.ports = ports.to_vec();
    s.name.extend(rows.to_le_bytes());
    s
}
impl<'a, 'b> Builder<'a, 'b> {
    fn new(schema: &'b Schema<'a>, source: &'b Source<'a>, frames: &mut Vec<Frame>, entries: &'b mut Vec<Entry>) -> Self {
        let compiled = &source.table;
        entries.push(Entry { name: "promote_layers", frame: frames.len() as u32, consts: vec![] });
        frames.push(promotion());
        for (op, name, base) in [(Op::RmsNorm,"hybrid_rms_norm","rms_norm"), (Op::ResidualNorm,"hybrid_add_rms_norm","add_rms_norm")] {
            let spec = compiled.unique(op).unwrap();
            let (_,block,shared) = spec.launch_witness();
            let frame = entries.iter().find(|e| e.name == base).unwrap().frame;
            entries.push(Entry {name,frame,consts:vec![spec.constants()[1].into(),block[0].into(),shared.into()]});
        }
        let mut templates = vec![];
        for (i, &(program, kind, raw)) in source.templates.iter().enumerate() {
            let Original { frame, shape, patches, reset } = original(kind, raw).unwrap();
            let entry = entries.len() as u32;
            entries.push(Entry { name: Box::leak(format!("template/{i}").into_boxed_str()), frame: frames.len() as u32, consts: vec![] });
            frames.push(frame);
            templates.push(Template { kind, program, entry, shape, patches, reset });
        }
        Self { schema, compiled, entries, templates }
    }
    fn entry(&self, s: &mut Stage, name: &str) -> R {
        s.prog.k(self.entries.iter().position(|e| e.name == name).unwrap() as i64)
    }
    fn call(&self, s: &mut Stage, when: R, entry: R, args: &[R], addresses: &[R], shape: Option<[R; 7]>, program: u32, op: Op) {
        let mut all = shape.map(Vec::from).unwrap_or_default(); all.extend(args);
        let mark = s.mark();
        let l = s.launch(mark, 0, when, entry, &all, addresses, "");
        l.role = program.to_le_bytes().into_iter().chain((op as u32).to_le_bytes()).collect();
    }
    fn leaf(&self, s: &mut Stage, when: R, entry: &str, args: &[R], addresses: &[R], shape: Option<[R; 7]>, program: u32, op: Op) {
        let entry = self.entry(s, entry); self.call(s, when, entry, args, addresses, shape, program, op);
    }
    fn template(&self, s: &mut Stage, when: R, kind: &[u32], shape: [u32; 3], addresses: &[R], op: Op) {
        let t = self.templates.iter().find(|t| kind.contains(&t.kind) && t.shape == shape).unwrap();
        if let Some((offset, bytes)) = t.reset {
            let (zero, at, bytes) = (s.input("Zeros"), s.prog.addk(addresses[5], offset as i64), s.prog.k(bytes.into()));
            s.launch(s.mark(), 2, when, R::K(0), &[bytes], &[zero, at], "");
        }
        let args: Vec<_> = t.patches.iter().map(|(operand, addend)| s.prog.addk(addresses[*operand], *addend as i64)).collect();
        let entry = s.prog.k(t.entry.into());
        self.call(s, when, entry, &args, &[], None, t.program, if t.kind == 3 {Op::Fp8Nvjet} else {op});
    }
    fn norm(&self, s: &mut Stage, rows: u32, kind: norm::Kind, addresses: [R; 3]) {
        let op = match kind { norm::Kind::Rms => Op::RmsNorm, norm::Kind::Residual => Op::ResidualNorm };
        let spec = self.compiled.unique(op).unwrap();
        let c = spec.constants();
        let args = [rows, c[0], c[2]].map(|x| s.prog.k(x.into()));
        let entry = match kind {norm::Kind::Rms => "hybrid_rms_norm", norm::Kind::Residual => "hybrid_add_rms_norm"};
        let when = s.prog.k(1);
        self.leaf(s, when, entry, &args, &addresses, None, spec.program, op);
    }

    fn fp8(&self, s: &mut Stage, rows: u32, columns: u32, inner: u32, names: [&'static str;4], input: R, output: R) {
        let table = &self.compiled;
        let q = table.unique(Op::Fp8Quant).unwrap();
        let (qc, (_, qb, _)) = (q.constants(), q.launch_witness());
        let [weight, scale, alpha, weight_scale] = names.map(|n| s.input(n));
        let quant = s.input("QuantFp8");
        let when = s.prog.k(1);
        let args = [inner, inner, qc[1], qc[2], rows, qb[0]].map(|x| s.prog.k(x.into()));
        self.leaf(s, when, "fp8_quant", &args, &[input, quant, scale], None, q.program, Op::Fp8Quant);
        if rows == 1 {
            let spec = table.select(Op::Fp8Gemv, |c| c[..2] == [columns, inner]).unwrap();
            let (_, block, shared) = spec.launch_witness();
            let args = [columns,spec.constants()[2],block[0],shared].map(|x| s.prog.k(x.into()));
            self.leaf(s, when, "fp8_gemv", &args, &[output,quant,weight,alpha], None, spec.program, Op::Fp8Gemv);
        } else {
            let workspace = s.input("Fp8Workspace");
            // Nvjet consumes weight scale before input scale, XMMA the reverse.
            let nvjet = self.templates.iter().any(|t| t.kind == 3 && t.shape == [rows,columns,inner]);
            let addresses = if nvjet { vec![quant,weight,output,weight_scale,scale] } else { vec![quant,weight,output,scale,weight_scale,workspace] };
            self.template(s, when, &[2,3], [rows,columns,inner], &addresses, Op::Fp8Gemm);
        }
    }
    fn fp4_multiply(&self, s: &mut Stage, when: R, rows: u32, columns: u32, inner: u32, names: [&'static str;4], output: R) {
        let [weight, _, alpha, weight_scale] = names.map(|n| s.input(n));
        let (input, scale) = (s.input("QuantFp4"), s.input("ScaleFp4"));
        self.template(s, when, &[1], [rows,columns,inner], &[input,weight,scale,weight_scale,alpha,output], Op::Fp4Gemm);
    }
    fn fp4(&self, s: &mut Stage, when: R, rows: u32, columns: u32, inner: u32, names: [&'static str;4], input: R, output: R) {
        let (scale, quant, scales) = (s.input(names[1]), s.input("QuantFp4"), s.input("ScaleFp4"));
        if self.templates.iter().any(|t| t.kind == 4 && t.shape == [rows,inner,inner]) {
            self.template(s, when, &[4], [rows,inner,inner], &[input,scale,quant,scales], Op::Fp4QuantTma);
        } else {
            let spec = self.compiled.unique(Op::Fp4Quant).unwrap();
            let (g,b,_) = spec.launch_witness();
            let shape = [g[0],g[1],g[2],b[0],b[1],b[2],0].map(|x| s.prog.k(x.into()));
            let args = [1,rows,inner,inner,spec.constants()[0]].map(|x| s.prog.k(x.into()));
            self.leaf(s, when, "fp4_quant", &args, &[input,scale,quant,scales], Some(shape), spec.program, Op::Fp4Quant);
        }
        self.fp4_multiply(s, when, rows, columns, inner, names, output);
    }
    fn gate(&self, s: &mut Stage, rows: u32, verification: R) {
        let table = &self.compiled;
        let f = self.schema.facts();
        let vh = self.schema.linear_geometry()[1];
        let (input, weight, output, workspace) = (s.input("Hidden"),s.input("ba"),s.input("GateBa"),s.input("GateWorkspace"));
        let always = s.prog.k(1);
        if rows == 1 {
            let args = [1,2*vh,f.hidden,32,4].map(|x| s.prog.k(x.into()));
            self.leaf(s, always, "gemv128", &args, &[input,weight,output], None, table.unique(Op::GateVector).unwrap().program, Op::GateVector);
        } else {
            let spec = (0..table.count()).map(|i| table.get(i).unwrap()).find(|s| {
                let c = s.constants();
                matches!(s.op, Op::GateMatrix | Op::GateTensor) && c[..2] == [2*vh, f.hidden]
                    && (c[4] == rows || (c[4] == 0 && rows == 16 && s.op == Op::GateMatrix))
            }).unwrap();
            let name = match (spec.op, spec.constants()[5]) {
                (Op::GateMatrix, 0) => "gemm",
                (Op::GateMatrix, 1) => "gemm_w32_k128",
                (Op::GateTensor, 0) => "gemm_t128x64_k64",
                _ => panic!("unsupported gate specialization"),
            };
            let split = if spec.op == Op::GateMatrix {s.prog.eqk(verification,0)} else {always};
            let splits = s.prog.k(spec.constants()[2].into()); let one = s.prog.k(1);
            let count = s.prog.sel(split,splits,one); let dest = s.prog.sel(split,workspace,output);
            let args = [s.prog.k(rows.into()),s.prog.k((2*vh).into()),s.prog.k(f.hidden.into()),count,s.prog.k(0)];
            self.leaf(s, always, name, &args, &[input,weight,output,dest], None, spec.program, spec.op);
            let reduce = [args[0],args[1],args[2],count,s.prog.k(16)];
            self.leaf(s, split, "splitk", &reduce, &[workspace,output], None, table.unique(Op::GateReduction).unwrap().program, Op::GateReduction);
        }
    }
    fn gdn_projections(&self, rows: u32) -> Stage {
        let mut s = stage("gdn_projections", rows);
        let f = self.schema.facts(); let [kh,vh,kd,vd,_] = self.schema.linear_geometry();
        let (hidden,packed) = (s.input("Hidden"),s.input("Packed"));
        self.fp8(&mut s,rows,2*kh*kd+2*vh*vd,f.hidden,MIX,hidden,packed);
        let verify = s.prog.k(1); self.gate(&mut s,rows,verify);
        s
    }
    fn gdn_output(&self, rows: u32) -> Stage {
        let mut s = stage("gdn_output", rows);
        let f = self.schema.facts(); let [_,vh,_,vd,_] = self.schema.linear_geometry();
        let (input,output) = (s.input("Normalized"),s.input("Hidden"));
        self.fp8(&mut s,rows,f.hidden,vh*vd,OUT,input,output);
        s
    }
    fn gdn(&self, rows: u32) -> Stage {
        let mut s = stage("gated_delta", rows);
        let f = self.schema.facts();
        let [kh,vh,kd,vd,_] = self.schema.linear_geometry();
        let channels = 2*kh*kd+vh*vd;
        let hidden = s.input("Hidden"); let packed = s.input("Packed");
        self.fp8(&mut s, rows, channels+vh*vd, f.hidden, MIX, hidden, packed);
        let never = s.prog.k(0); self.gate(&mut s, rows, never);
        let [convolution, recurrent, normalization] = [Op::Convolution, Op::Recurrence, Op::GatedNorm]
            .map(|op| self.compiled.unique(op).unwrap());
        let always = s.prog.k(1);
        let conv = ["Qkv","Z","B","A","Packed","GateBa","conv_state","conv_weight","gdn_indices"].map(|n| s.input(n));
        let shape = [rows,channels.div_ceil(convolution.constants()[0]),1,convolution.launch_witness().1[0],1,1,0].map(|x| s.prog.k(x.into()));
        self.leaf(&mut s, always, "gdn_convolution", &[], &conv, Some(shape), convolution.program, Op::Convolution);
        let recurrence = ["Qkv","A","B","a_log","dt_bias","Value","recurrent_state","recurrent_state","gdn_indices"].map(|n| s.input(n));
        let shape = [vd.div_ceil(recurrent.constants()[0]),rows*vh,1,recurrent.launch_witness().1[0],1,1,recurrent.launch_witness().2].map(|x| s.prog.k(x.into()));
        let scale = s.prog.k(recurrent.constants()[2].into());
        self.leaf(&mut s, always, "gdn_recurrence", &[scale], &recurrence, Some(shape), recurrent.program, Op::Recurrence);
        let norm = ["Value","Normalized","gdn_norm","Z","Rstd"].map(|n| s.input(n));
        let args = [vd,rows*vh,normalization.constants()[2]].map(|x| s.prog.k(x.into()));
        let shape = [rows*vh,1,1,normalization.launch_witness().1[0],1,1,0].map(|x| s.prog.k(x.into()));
        self.leaf(&mut s, always, "gdn_norm", &args, &norm, Some(shape), normalization.program, Op::GatedNorm);
        let normalized = s.input("Normalized");
        self.fp8(&mut s, rows, f.hidden, vh*vd, OUT, normalized, hidden);
        s
    }
    fn attend(&self, s: &mut Stage, rows: u32, value: R, stride: u32, scales: [R;2], cache: [R;2]) {
        let f = self.schema.facts(); let table = &self.compiled;
        let (q,k,h) = (f.query_heads*f.head_dim,f.kv_heads*f.head_dim,f.head_dim);
        let (tokens, requests, partition, blocks) = (s.input("tokens"),s.input("requests"),s.input("partition"),s.input("blocks"));
        let (zero,one,always) = (s.prog.k(0),s.prog.k(1),s.prog.k(1));
        let division = table.unique(Op::KvDivide).unwrap(); let conversion = table.unique(Op::KvFloat8).unwrap();
        let input_key = s.input("Key");
        for (input,stride,scale,divided,fp8) in [(input_key,k,scales[0],"KeyDiv","KeyFp8"),(value,stride,scales[1],"ValueDiv","ValueFp8")] {
            let (divided,fp8) = (s.input(divided),s.input(fp8));
            let args = [tokens,s.prog.k(k.into()),s.prog.k(stride.into()),s.prog.k(k.into())];
            self.leaf(s, always, "kv_divide", &args, &[divided,input,scale], None, division.program, Op::KvDivide);
            let args = [s.prog.mulk(tokens,k.into()),s.prog.k(conversion.constants()[1].into()),s.prog.k(conversion.constants()[2].into())];
            self.leaf(s, always, "float8", &args, &[fp8,divided], None, conversion.program, Op::KvFloat8);
        }
        let store = table.unique(Op::KvStore).unwrap(); let (_,b,_) = store.launch_witness();
        let w = s.prog.k(k.into()); let slots = s.input("kv_slots");
        let args = [w,w,w,w,one,tokens,slots,zero,s.prog.k(store.constants()[2].into()),s.prog.k(b[1].into())];
        let (kf,vf,indices) = (s.input("KeyFp8"),s.input("ValueFp8"),s.input("store_indices"));
        self.leaf(s, always, "kv_store_fp8", &args, &[kf,vf,cache[0],cache[1],indices], None, store.program, Op::KvStore);
        let (partial,attention,lse) = (s.input("AttentionPartial"),s.input("Attention"),s.input("AttentionLse"));
        let dest = s.prog.sel(partition,partial,attention); let lse_ptr = s.prog.sel(partition,lse,zero);
        let causal = s.input("causal");
        for prefill in [false,true] {
            let spec = table.attention(prefill).unwrap().0; let c = spec.constants(); let (_,b,shared) = spec.launch_witness();
            let when = s.prog.eqk(causal,i64::from(prefill));
            let mut args: Vec<_> = [1,f.kv_heads,c[0],0,k,k,h,k,k,h,f.query_heads,q,h].map(|x| s.prog.k(x.into())).to_vec();
            args[3] = requests;
            args.extend((0..3).map(|i| s.prog.k((c[2+2*i] as u64 | ((c[3+2*i] as u64)<<32)) as i64)));
            args.extend([s.prog.k(c[8].into()),tokens,blocks,partition]);
            let shape = [blocks,one,s.prog.k(f.kv_heads.into()),s.prog.k(b[0].into()),s.prog.k(b[1].into()),s.prog.k(b[2].into()),s.prog.k(shared.into())];
            let a = ["Query","table.indices","table.kv_indptr","table.last_page","table.query_indptr","table.requests","table.query_tiles","table.kv_tiles","table.merge_indptr","table.output_indptr","table.valid","table.chunk_size","table.total_rows"].map(|n| s.input(n));
            let addresses = [a[0],cache[0],cache[1],a[1],a[2],a[3],zero,a[4],dest,lse_ptr,a[5],a[6],a[7],a[8],a[9],a[10],a[11],a[12]];
            self.leaf(s, when, "paged_attention", &args, &addresses, Some(shape), spec.program, spec.op);
        }
        let spec = table.unique(Op::AttentionMerge).unwrap(); let (_,b,shared) = spec.launch_witness();
        let shape = [s.input("cores"),one,one,s.prog.k(b[0].into()),s.prog.k(b[1].into()),s.prog.k(b[2].into()),s.prog.k(shared.into())];
        let (indptr,total) = (s.input("table.merge_indptr"),s.input("table.total_rows"));
        let args = [tokens,s.prog.k(f.query_heads.into())];
        self.leaf(s, partition, "attention_merge", &args, &[partial,lse,indptr,attention,zero,total], Some(shape), spec.program, Op::AttentionMerge);
        let spec = table.unique(Op::SigmoidGate).unwrap();
        let (c,(_,b,_)) = (spec.constants(),spec.launch_witness());
        let shape = [tokens,s.prog.k(c[0].div_ceil(c[2]).into()),one,s.prog.k(b[0].into()),one,one,zero];
        let args = [q,q].map(|x| s.prog.k(x.into()));
        let (gate,normalized) = (s.input("Gate"),s.input("Normalized"));
        self.leaf(s, always, "sigmoid_gate", &args, &[normalized,attention,gate], Some(shape), spec.program, Op::SigmoidGate);
        let row_bytes = i64::from(q)*2; let skip = s.prog.mulk(tokens,row_bytes);
        let tail = s.prog.add(normalized,skip); let padded = s.prog.k(rows.into());
        let left = s.prog.sub(padded,tokens); let bytes = s.prog.mulk(left,row_bytes);
        s.clear(always,tail,bytes);
    }
    fn attention(&self, rows: u32) -> Stage {
        let mut s = stage("attention", rows);
        let f = self.schema.facts(); let (q,k) = (f.query_heads*f.head_dim,f.kv_heads*f.head_dim); let packed = 2*q+2*k;
        let (hidden,projection) = (s.input("Hidden"),s.input("Packed"));
        self.fp8(&mut s, rows, packed, f.hidden, MIX, hidden, projection);
        let spec = self.compiled.unique(Op::QkRopeGate).unwrap();
        let (_, block, shared) = spec.launch_witness();
        let (key,value) = (s.prog.addk(projection,i64::from(q)*4),s.prog.addk(projection,i64::from(2*q+k)*2));
        let args = [packed,packed,q,k,q,self.schema.rotary_geometry()[0],rows].map(|x| s.prog.k(x.into()));
        let a = ["Query","Key","Gate","query_norm","key_norm","rotary","positions","axis_map"].map(|n| s.input(n));
        let shape = [rows,spec.constants()[0]+spec.constants()[1],1,block[0],1,1,shared].map(|x| s.prog.k(x.into()));
        let always = s.prog.k(1);
        self.leaf(&mut s, always, "rope_packed", &args, &[projection,key,a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7]], Some(shape), spec.program, Op::QkRopeGate);
        let scales = ["key_scale","value_scale"].map(|n| s.input(n));
        let cache = ["key_cache","value_cache"].map(|n| s.input(n));
        self.attend(&mut s,rows,value,packed,scales,cache);
        let normalized = s.input("Normalized");
        self.fp8(&mut s,rows,f.hidden,q,OUT,normalized,hidden);
        s
    }
    fn mtp_projection(&self, s: &mut Stage, rows: u32, kind: modelos_models::qwen3_5::mtp::Weight, weight: &'static str, input: R, output: R) {
        let p = self.schema.mtp().projection(kind, rows).unwrap();
        let weight = s.input(weight); let always = s.prog.k(1);
        if p.mode == 0 {
            let args = [1,p.columns,p.inner,32,4].map(|x| s.prog.k(x.into()));
            self.leaf(s, always, "gemv128", &args, &[input,weight,output], None, p.program, Op::GateVector);
            return;
        }
        let entry = match (p.mode,p.variant) {
            (1|2,0) => "gemm", (1|2,_) => "gemm_w32_k128",
            (_,0) => "gemm_t128x64_k64", _ => "gemm_t256x64_k32",
        };
        let (op, dest) = if p.mode == 1 { (Op::GateMatrix,output) }
            else if p.mode == 4 { (Op::GateTensor,output) }
            else { (if p.mode == 2 {Op::GateMatrix} else {Op::GateTensor},s.input("MtpWorkspace")) };
        let semaphore = if p.mode == 4 {
            let (semaphores, bytes) = (s.input("Semaphores"),s.input("semaphore_bytes"));
            s.clear(always,semaphores,bytes); semaphores
        } else { s.prog.k(0) };
        let args = [s.prog.k(rows.into()),s.prog.k(p.columns.into()),s.prog.k(p.inner.into()),s.prog.k(p.splits.into()),semaphore];
        self.leaf(s, always, entry, &args, &[input,weight,output,dest], None, p.program, op);
        if p.mode == 2 || p.mode == 3 {
            let args = [args[0],args[1],args[2],args[3],s.prog.k(if p.mode == 2 {16} else {p.reduction_rows.into()})];
            self.leaf(s, always, "splitk", &args, &[dest,output], None, p.reduction, Op::GateReduction);
        }
    }
    fn draft(&self, rows: u32) -> Stage {
        use modelos_models::qwen3_5::mtp::Weight;
        let mut s = stage("draft", rows);
        let f = self.schema.facts(); let d = self.schema.mtp();
        let [program, threads, shared] = d.input();
        let a = ["draft_ids","embedding","mtp.embedding_norm","draft_hidden","mtp.hidden_norm","MtpConcat"].map(|n| s.input(n));
        let half = s.prog.addk(a[5], i64::from(f.hidden)*2); let r = s.prog.k(rows.into()); let always = s.prog.k(1);
        let shape = [rows*2,1,1,threads,1,1,shared].map(|x| s.prog.k(x.into()));
        self.leaf(&mut s, always, "mtp_input", &[r], &[a[0],a[1],a[2],a[3],a[4],a[5],half], Some(shape), program, Op::MtpInput);
        let (residual,hidden,packed) = (s.input("Residual"),s.input("Hidden"),s.input("Packed"));
        self.mtp_projection(&mut s,rows,Weight::Fc,"mtp.fc",a[5],residual);
        let input_norm = s.input("mtp.input_norm"); self.norm(&mut s,rows,norm::Kind::Rms,[residual,input_norm,hidden]);
        self.mtp_projection(&mut s,rows,Weight::Qkv,"mtp.qkv",hidden,packed);
        let q = f.query_heads*f.head_dim; let k = f.kv_heads*f.head_dim; let stride = 2*q+2*k;
        let key = s.prog.addk(packed,i64::from(q)*4); let value = s.prog.addk(packed,i64::from(2*q+k)*2);
        let (program,rope,_) = d.rotary(self.schema);
        let a = ["Query","Key","Gate","query_norm","key_norm","rotary","positions"].map(|n| s.input(n));
        let args = [rope.query_heads,rope.kv_heads,rope.head_dim,rope.rotary_dim].map(|x| s.prog.k(x.into()));
        let shape = [rows,rope.query_heads+rope.kv_heads,1,rope.threads,1,1,rope.shared].map(|x| s.prog.k(x.into()));
        self.leaf(&mut s, always, "rope_mtp", &args, &[packed,key,a[0],a[1],a[2],a[3],a[4],a[5],a[6]], Some(shape), program, Op::MtpRope);
        let scales = ["key_scale","value_scale"].map(|n| s.input(n)); let cache = ["key_cache","value_cache"].map(|n| s.input(n));
        self.attend(&mut s,rows,value,stride,scales,cache);
        let normalized = s.input("Normalized");
        self.mtp_projection(&mut s,rows,Weight::Output,"mtp.output",normalized,hidden);
        let output_norm = s.input("mtp.output_norm"); self.norm(&mut s,rows,norm::Kind::Residual,[hidden,residual,output_norm]);
        let (gate_up,activation) = (s.input("GateUp"),s.input("Activation"));
        self.mtp_projection(&mut s,rows,Weight::GateUp,"mtp.gate_up",hidden,gate_up);
        let args = [rows,f.intermediate].map(|x| s.prog.k(x.into()));
        let program = self.compiled.unique(Op::SiluMul).unwrap().program;
        self.leaf(&mut s,always,"silu",&args,&[gate_up,activation],None,program,Op::SiluMul);
        self.mtp_projection(&mut s,rows,Weight::Down,"mtp.down",activation,hidden);
        let weight = s.input("mtp.norm"); self.norm(&mut s,rows,norm::Kind::Residual,[hidden,residual,weight]);
        s
    }
    fn gdn_prompt(&self, rows: u32) -> Stage {
        let mut s = stage("gdn_prompt", rows);
        let f = self.schema.facts(); let table = &self.compiled;
        let specs = [Op::PrefillConvolution, Op::PrefillGating, Op::PrefillL2,
            Op::PrefillCumsum, Op::PrefillKkt, Op::PrefillRecompute,
            Op::PrefillState, Op::PrefillOutput, Op::PrefillNorm]
            .map(|op| table.unique(op).unwrap());
        let materializer = table.unique(Op::PrefillQkv).unwrap();
        let [kh,vh,kd,vd,_] = self.schema.linear_geometry();
        let keys = kh*kd; let values = vh*vd; let channels = 2*keys+values; let packed_width = channels+values;
        let [tokens,sequences,chunks,maximum] = ["prompt.tokens","prompt.sequences","prompt.chunks","prompt.maximum"].map(|n| s.input(n));
        let (hidden,packed) = (s.input("Hidden"),s.input("Packed"));
        self.fp8(&mut s,rows,packed_width,f.hidden,MIX,hidden,packed);
        let never = s.prog.k(0); self.gate(&mut s,rows,never);
        let (one,always) = (s.prog.k(1),s.prog.k(1));
        let conv_grid_y = s.prog.divck(maximum,specs[0].constants()[0].into());
        let shape = [sequences,conv_grid_y,s.prog.k(channels.div_ceil(specs[0].constants()[1]).into())];
        let addresses = ["Packed","conv_weight","conv_state","prompt.indices","prompt.has_initial","prompt.indptr","Qkv"].map(|n| s.input(n));
        self.prefill_call(&mut s,0,&[tokens],&addresses,shape,&specs);
        let qkv = s.input("Qkv"); let key = s.prog.addk(qkv,i64::from(keys)*2); let value = s.prog.addk(qkv,i64::from(keys)*4);
        let addresses = [qkv,key,value,s.input("PromptQ"),s.input("PromptK"),s.input("PromptV")];
        let args = [tokens,s.prog.k(channels.into()),s.prog.k(kd.into()),s.prog.k(channels.into()),s.prog.k(kd.into()),s.prog.k(channels.into()),s.prog.k(kd.into())];
        let shape = [s.prog.divck(tokens,materializer.constants()[3].into()),s.prog.k((kh+vh).into()),one,s.prog.k(materializer.launch_witness().1[0].into()),one,one,s.prog.k(materializer.launch_witness().2.into())];
        self.leaf(&mut s,always,"prefill_qkv",&args,&addresses,Some(shape),materializer.program,Op::PrefillQkv);
        let key_rows = s.prog.mulk(tokens,kh.into()); let value_rows = s.prog.mulk(tokens,vh.into());
        for (input,output) in [("PromptQ","PromptQNorm"),("PromptK","PromptKNorm")] {
            let addresses = [s.input(input),s.input(output)]; let args = [s.prog.k(specs[2].constants()[3].into()),key_rows];
            let shape = [s.prog.divck(key_rows,specs[2].constants()[1].into()),one,one];
            self.prefill_call(&mut s,2,&args,&addresses,shape,&specs);
        }
        let ba = s.input("GateBa"); let a = s.prog.addk(ba,i64::from(vh)*2);
        let addresses = [s.input("PromptG"),s.input("PromptBeta"),s.input("a_log"),a,ba,s.input("dt_bias")];
        let args = [s.prog.k((vh*2).into())]; let shape = [tokens,one,s.prog.k(vh.div_ceil(specs[1].constants()[1]).into())];
        self.prefill_call(&mut s,1,&args,&addresses,shape,&specs);
        let chunk_shape = [chunks,s.prog.k(vh.into()),one];
        let addresses = ["PromptG","PromptCumulative","prompt.indptr","prompt.chunk_indices"].map(|n| s.input(n));
        self.prefill_call(&mut s,3,&[tokens],&addresses,chunk_shape,&specs);
        for (stage,names) in [
            (4, &["PromptKNorm","PromptCumulative","PromptBeta","PromptA","prompt.indptr","prompt.chunk_indices"][..]),
            (5, &["PromptKNorm","PromptV","PromptBeta","PromptW","PromptU","PromptA","PromptCumulative","prompt.indptr","prompt.chunk_indices"][..]),
        ] {
            let addresses: Vec<_> = names.iter().map(|n| s.input(n)).collect();
            self.prefill_call(&mut s,stage,&[tokens],&addresses,chunk_shape,&specs);
        }
        let addresses = ["PromptKNorm","PromptU","PromptW","PromptVNew","PromptCumulative","PromptH","recurrent_state","prompt.indices","prompt.indptr","prompt.chunk_offsets"].map(|n| s.input(n));
        let args = [s.prog.k((vh*vd*kd).into()),tokens]; let shape = [s.prog.k(vd.div_ceil(32).into()),s.prog.mulk(sequences,vh.into()),one];
        self.prefill_call(&mut s,6,&args,&addresses,shape,&specs);
        let addresses = ["PromptQNorm","PromptKNorm","PromptVNew","PromptH","PromptCumulative","Value","prompt.indptr","prompt.chunk_indices"].map(|n| s.input(n));
        let args = [s.prog.k(specs[7].constants()[7].into()),tokens]; let shape = [s.prog.k(vd.div_ceil(64).into()),chunks,s.prog.k(vh.into())];
        self.prefill_call(&mut s,7,&args,&addresses,shape,&specs);
        let z = s.prog.addk(packed,i64::from(channels)*2);
        let addresses = [s.input("Value"),s.input("Normalized"),s.input("gdn_norm"),z,s.input("Rstd")];
        let args = [s.prog.k(vd.into()),s.prog.k(packed_width.into()),value_rows,s.prog.k(specs[2].constants()[3].into())];
        let shape = [s.prog.divck(value_rows,specs[8].constants()[1].into()),one,one];
        self.prefill_call(&mut s,8,&args,&addresses,shape,&specs);
        let skip = s.prog.mulk(tokens,i64::from(values)*2); let normalized = s.input("Normalized"); let dest = s.prog.add(normalized,skip);
        let capacity = s.prog.k(rows.into()); let left = s.prog.sub(capacity,tokens); let bytes = s.prog.mulk(left,i64::from(values)*2);
        s.clear(always,dest,bytes);
        self.fp8(&mut s,rows,f.hidden,values,OUT,normalized,hidden);
        s
    }
    fn prefill_call(&self, s: &mut Stage, stage: usize, args: &[R], addresses: &[R], grid: [R;3], specs: &[Spec;9]) {
        let names = ["prefill_convolution","prefill_gating","prefill_l2","prefill_cumsum","prefill_kkt","prefill_recompute","prefill_state","prefill_output","prefill_norm"];
        let spec = specs[stage]; let (_,block,shared) = spec.launch_witness(); let one = s.prog.k(1); let always = s.prog.k(1);
        let shape = [grid[0],grid[1],grid[2],s.prog.k(block[0].into()),one,one,s.prog.k(shared.into())];
        self.leaf(s,always,names[stage],args,addresses,Some(shape),spec.program,spec.op);
    }
    fn index_select(&self, promotion: bool) -> Stage {
        let mut s = Stage::new(if promotion { "promote" } else { "index_select" }, &[], 3);
        let spec = self.compiled.unique(Op::Embedding).unwrap();
        let columns = s.input("columns"); let vocab = s.input("vocab");
        let one = s.prog.k(1); let cap = s.prog.k(spec.launch_witness().0[0].into());
        let addresses = [s.o(0), s.o(1), s.o(2)];
        if promotion {
            let layers = s.input("layers"); let words = s.prog.mul(columns, layers);
            let blocks = s.prog.divck(words, spec.launch_witness().1[0].into());
            let cores = s.input("cores"); let capacity = s.prog.mulk(cores, 8);
            let blocks = s.prog.min(blocks, capacity);
            let source = s.input("source_layer_stride"); let destination = s.input("destination_layer_stride");
            let program = self.schema.directory.programs().position(|p| p.role == b"state/promote")
                .unwrap_or(self.schema.facts().program_count as usize) as u32;
            self.leaf(&mut s, one, "promote_layers", &[columns,vocab,blocks,columns,layers,destination,source], &addresses, None, program, Op::Embedding);
        } else {
            let (rows, blocks, stride) = (s.input("rows"), s.input("blocks"), s.input("stride"));
            let blocks = s.prog.min(blocks, cap);
            self.leaf(&mut s, one, "embedding", &[rows,columns,vocab,blocks,stride], &addresses, None, spec.program, Op::Embedding);
        }
        s
    }
    fn outer(&self, rows: u32, name: &'static str) -> Stage {
        let mut s = stage(name, rows);
        let (residual, hidden) = (s.input("Residual"), s.input("Hidden"));
        if name == "input_norm" {
            let first = s.input("first_layer");
            // Every layer overwrites the same lower tiles; upper tiles stay zero
            // until this round drains. Reset once before any GDN consumes them.
            if rows > 16 {
                let (matrix, tokens) = (s.input("PromptA"), s.input("prompt.tokens"));
                let vh = self.schema.linear_geometry()[1];
                let chunk = self.compiled.unique(Op::PrefillKkt).unwrap().constants()[3];
                let bytes = s.prog.mulk(tokens, i64::from(vh) * i64::from(chunk) * 2);
                s.clear(first, matrix, bytes);
            }
            let weight = s.input("input_norm");
            // The first layer reads the embedding; later layers add the residual.
            let before = s.launches.len();
            self.norm(&mut s, rows, norm::Kind::Rms, [residual, weight, hidden]);
            s.launches[before].when = first;
            let later = s.prog.eqk(first, 0);
            let before = s.launches.len();
            self.norm(&mut s, rows, norm::Kind::Residual, [hidden, residual, weight]);
            s.launches[before].when = later;
        } else if name == "final_norm" {
            let weight = s.input("final_norm");
            self.norm(&mut s, rows, norm::Kind::Residual, [hidden, residual, weight]);
        } else {
            let f = self.schema.facts();
            let spec = self.compiled.unique(Op::Embedding).unwrap();
            let blocks = spec.launch_witness().0[0];
            let args = [rows,f.hidden,f.vocab,blocks,f.hidden].map(|x| s.prog.k(x.into()));
            let (ids, weight, always) = (s.input("ids"), s.input("embedding"), s.prog.k(1));
            self.leaf(&mut s, always, "embedding", &args, &[residual,weight,ids], None, spec.program, Op::Embedding);
        }
        s
    }
    fn sample(&self, rows: u32) -> Stage {
        let mut s = stage("sample", rows);
        let f = self.schema.facts();
        let (hidden, gathered, head) = (s.input("Hidden"),s.input("gathered"),s.input("HeadHidden"));
        let input = s.prog.sel(gathered,head,hidden);
        let (logits, always) = (s.input("Logits"),s.prog.k(1));
        self.fp4(&mut s,always,rows,f.vocab,f.hidden,HEAD,input,logits);
        let spec = self.compiled.unique(Op::LogitsFloat32).unwrap();
        let (_,block,shared) = spec.launch_witness();
        let args = [rows,f.vocab,f.vocab,f.vocab,spec.constants()[0],block[0],shared].map(|x| s.prog.k(x.into()));
        let fp32 = s.input("LogitsFloat");
        self.leaf(&mut s,always,"logits_cast",&args,&[logits,fp32],None,spec.program,Op::LogitsFloat32);
        let args = [s.prog.k(rows.into()),s.prog.k(f.vocab.into()),s.input("cores"),s.input("max_threads_per_sm")];
        let addresses = [fp32,s.input("Tokens"),s.input("SamplePartial"),s.input("Semaphores")];
        let entry = self.entry(&mut s,"argmax");
        let sizes = s.pair();
        s.launch(s.mark(),3,always,entry,&args,&addresses,"").out = sizes.0;
        let zero = s.input("Zeros");
        let mark = s.mark();
        let needed = s.prog.ltk(0,sizes.1);
        s.launch(mark,2,needed,R::K(0),&[sizes.1],&[zero,addresses[3]],"");
        let program = self.compiled.unique(Op::ArgMax).unwrap().program;
        self.call(&mut s,always,entry,&args,&addresses,None,program,Op::ArgMax);
        s
    }
    fn feed_forward(&self, rows: u32) -> Stage {
        let mut s = stage("feed_forward", rows);
        let f = self.schema.facts();
        let (hidden, residual, weight) = (s.input("Hidden"),s.input("Residual"),s.input("output_norm"));
        self.norm(&mut s, rows, norm::Kind::Residual, [hidden,residual,weight]);
        let (gate_up, activation, always) = (s.input("GateUp"),s.input("Activation"),s.prog.k(1));
        self.fp4(&mut s, always, rows, f.intermediate * 2, f.hidden, GU, hidden, gate_up);
        let materialized = s.input("materialized"); let fused = s.prog.eqk(materialized, 0);
        let args = [rows,f.intermediate].map(|x| s.prog.k(x.into()));
        let program = self.compiled.unique(Op::SiluMul).unwrap().program;
        self.leaf(&mut s, materialized, "silu", &args, &[gate_up,activation], None, program, Op::SiluMul);
        self.fp4(&mut s, materialized, rows, f.hidden, f.intermediate, DOWN, activation, hidden);
        let spec = self.compiled.unique(Op::Fp4SiluQuant).unwrap();
        let (g,b,_) = spec.launch_witness();
        let shape = [g[0],g[1],g[2],b[0],b[1],b[2],0].map(|x| s.prog.k(x.into()));
        let (scale, quant, scales, mask) = (s.input(DOWN[1]),s.input("QuantFp4"),s.input("ScaleFp4"),s.input("expert_mask"));
        let args = [rows,f.intermediate,1,1].map(|x| s.prog.k(x.into()));
        self.leaf(&mut s, fused, "fp4_silu_quant", &args, &[gate_up,scale,quant,scales,mask], Some(shape), spec.program, Op::Fp4SiluQuant);
        self.fp4_multiply(&mut s, fused, rows, f.hidden, f.intermediate, DOWN, hidden);
        s
    }
}
const MIX: [&str;4] = ["mix.weight","mix.scale","mix.alpha","mix.weight_scale"];
const OUT: [&str;4] = ["out.weight","out.scale","out.alpha","out.weight_scale"];
const GU: [&str;4] = ["gate_up.weight","gate_up.scale","gate_up.alpha","gate_up.weight_scale"];
const HEAD: [&str;4] = ["head.weight","head.scale","head.alpha","head.weight_scale"];
const DOWN: [&str;4] = ["down.weight","down.scale","down.alpha","down.weight_scale"];
pub(super) fn stages(schema: &Schema<'_>, source: &Source<'_>, frames: &mut Vec<Frame>, entries: &mut Vec<Entry>) -> Vec<Stage> {
    let b = Builder::new(schema, source, frames, entries);
    let mut out = vec![b.index_select(false), b.index_select(true)];
    for rows in [1,16,128,2048] { for name in ["embedding","input_norm","final_norm"] { out.push(b.outer(rows,name)); } if rows <= 16 {out.push(b.sample(rows));} out.push(b.gdn_projections(rows)); out.push(b.gdn_output(rows)); out.push(b.feed_forward(rows)); out.push(b.gdn(rows)); out.push(b.attention(rows)); out.push(b.draft(rows)); if rows > 16 {out.push(b.gdn_prompt(rows));} }
    // Related row variants and verification projections consume one declared
    // operand order. Remap only operand registers, retaining scalar inputs.
    let family = |s: &Stage| match &s.name[..s.name.len()-4] {
        b"gdn_projections" | b"gdn_output" => b"gated_delta".to_vec(),
        name => name.to_vec(),
    };
    for name in ["embedding","input_norm","final_norm","gated_delta","gdn_prompt","attention","feed_forward","draft","sample"] {
        let mut ports = vec![];
        for s in out.iter().filter(|s| family(s) == name.as_bytes()) {
            for port in &s.ports { if !ports.contains(port) { ports.push(*port); } }
        }
        for s in out.iter_mut().filter(|s| family(s) == name.as_bytes()) {
            let remap = |r: R| match r {
                R::E(i) => R::E(ports.iter().position(|n| *n == s.ports[i as usize]).unwrap() as u32),
                r => r,
            };
            for op in s.prog.ops.iter_mut().chain(s.launches.iter_mut().flat_map(|l| l.ops.iter_mut())) {
                for code in &mut op[1..] { if *code >> 24 == 1 { *code = Prog::code(remap(R::E(*code & 0xff_ffff))); } }
            }
            for l in &mut s.launches {
                for r in [&mut l.when, &mut l.entry, &mut l.out].into_iter().chain(l.args.iter_mut()).chain(l.addrs.iter_mut()) { *r = remap(*r); }
            }
            s.ports = ports.clone(); s.operands = ports.len() as u32; s.prog.extra = s.operands;
        }
    }
    out
}

/// Variable-length verification visits these data stages for each Request and
/// temporal row. The Rust caller supplies row identities, never launch arguments.
pub(super) fn verification(schema: &Schema<'_>, source: &Source<'_>, entry: &dyn Fn(&str) -> i64) -> Vec<Stage> {
    let conv = source.table.unique(Op::Convolution).unwrap();
    let [kh, vh, _, _, _] = schema.linear_geometry();
    let (mtp_program, recurrence) = schema.mtp().gdn(schema).unwrap();
    let mut out = vec![];
    for name in ["gdn_verify_begin","gdn_verify_row","gdn_verify_finish"] {
        let mut s = Stage::new(name,&[],0);
        let always = s.prog.k(1);
        let [kh,vh,cols] = [kh,vh,recurrence.state_columns].map(|v| s.prog.k(v.into()));
        let values = s.prog.mulk(vh,128); let keys = s.prog.mulk(kh,256); let channels = s.prog.add(keys,values);
        let state = s.input("conv_state");
        let copy = |s: &mut Stage| {
            let [source, destination, bytes] = ["copy.source", "copy.destination", "copy.bytes"].map(|n| s.input(n));
            s.launch(s.mark(),2,always,R::K(0),&[bytes],&[source,destination],"");
        };
        match name {
            "gdn_verify_begin" => { copy(&mut s); }
            "gdn_verify_row" => {
                let token = s.input("token"); let ba = s.prog.mulk(vh,2); let packed = s.prog.add(channels,values);
                let widths = [packed,ba,channels,values,vh,vh];
                let mut views: Vec<R> = ["projected_qkvz","projected_ba","conv.qkv","conv.z","conv.b","conv.a"].map(|n| s.input(n)).to_vec();
                for (view,width) in views.iter_mut().zip(widths) {
                    let bytes = s.prog.mulk(width,2); let offset = s.prog.mul(token,bytes); *view = s.prog.add(*view,offset);
                }
                let indices = s.input("indices"); let request = s.input("request"); let offset = s.prog.mulk(request,4); let indices = s.prog.add(indices,offset);
                let weight = s.input("conv_weight");
                let tile = s.prog.k(conv.constants()[0].into()); let grid_y = s.prog.divc(channels,tile); let threads = s.prog.k(conv.launch_witness().1[0].into()); let one = s.prog.k(1); let zero = s.prog.k(0);
                let args = [one,grid_y,one,threads,one,one,zero];
                let e = s.prog.k(entry("gdn_convolution"));
                s.launch(s.mark(),0,always,e,&args,&[views[2],views[3],views[4],views[5],views[0],views[1],state,weight,indices],"").role = conv.program.to_le_bytes().into_iter().chain((Op::Convolution as u32).to_le_bytes()).collect();
                copy(&mut s);
            }
            _ => {
                let requests = s.input("requests"); let one = s.prog.k(1); let zero = s.prog.k(0); let threads = s.prog.k(256);
                let mut args = vec![requests,vh,one,threads,one,one,zero,kh,vh,cols];
                args.extend([recurrence.bias as u32,u32::from(recurrence.norm_bfloat16),recurrence.scale_bits,recurrence.epsilon_bits].map(|v| s.prog.k(v.into())));
                let state_slot = s.prog.mulk(values,128); args.extend([channels,vh,vh,values,state_slot]);
                let addresses = ["qkv","a","b","a_log","dt_bias","state_indices","cu_seqlens","accepted","recurrent_state","z","norm_weight","normalized"].map(|n| s.input(n));
                let e = s.prog.k(entry("gdn_mtp"));
                s.launch(s.mark(),0,always,e,&args,&addresses,"").role = mtp_program.to_le_bytes().into_iter().chain((Op::Recurrence as u32).to_le_bytes()).collect();
            }
        }
        out.push(s);
    }
    out
}
