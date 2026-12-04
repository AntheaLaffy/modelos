// SPDX-License-Identifier: MIT
//! The architecture graphs an Image carries as its `modelos.arch` record.
//! The dense Qwen3 graph is the one-row, one-request decode of the Image's
//! geometry: the embedding and metadata stages, the per-layer stages, then the
//! final norm, select, head and sample. The runtime supplies each round's rows,
//! requests and outputs as the graph's facts.
use modelos_core::{gpu::{program::{zero_copies, StagingLayout}, Result}, model::graph::{Operand, PassShape, Graph, ShapeClassId, Term, Writer}};
use super::recipe::hybrid::specialization::Table;
use modelos_models::qwen::{arch::segment as seg, binding::Model};
use modelos_models::qwen3_5::{
    image::Schema, workspace::{Buffer, Layout, COUNT},
};

/// Dense stages in order. The live ports are IDS 0 through VALUE 25 and the
/// weights EMBEDDING 0 through DOWN 10, as the dense runtime numbers them.
const DENSE: [(&str, &[Operand]); 15] = [
    ("embedding", &[Operand::live(0), Operand::live(8), Operand::weight(0)]),
    ("metadata", &[Operand::live(3), Operand::live(6), Operand::live(7)]),
    ("input_norm", &[Operand::live(8), Operand::live(9), Operand::weight(3)]),
    ("qkv", &[Operand::live(9), Operand::weight(4), Operand::live(10), Operand::live(16)]),
    (
        "attention",
        &[
            Operand::live(10),
            Operand::weight(5),
            Operand::weight(6),
            Operand::live(20),
            Operand::live(1),
            Operand::live(24),
            Operand::live(25),
            Operand::live(2),
            Operand::live(4),
            Operand::live(5),
            Operand::live(6),
            Operand::live(7),
            Operand::live(14),
            Operand::live(15),
            Operand::live(11),
            Operand::live(23),
        ],
    ),
    ("output", &[Operand::live(11), Operand::weight(7), Operand::live(9), Operand::live(16)]),
    ("post_norm", &[Operand::live(9), Operand::live(8), Operand::weight(8)]),
    ("gate_up", &[Operand::live(9), Operand::weight(9), Operand::live(12), Operand::live(16)]),
    ("activation", &[Operand::live(12), Operand::live(13)]),
    ("down", &[Operand::live(13), Operand::weight(10), Operand::live(9), Operand::live(16)]),
    ("residual", &[]), // residual addition is fused into the next norm
    ("final_norm", &[Operand::live(9), Operand::live(8), Operand::weight(1)]),
    ("select", &[Operand::live(9), Operand::live(17)]),
    ("head", &[Operand::live(17), Operand::weight(2), Operand::live(18), Operand::live(16)]),
    ("sample", &[Operand::live(18), Operand::live(21), Operand::live(22), Operand::live(19)]),
];

pub fn dense(
    layers: u32,
    hidden: u32,
    intermediate: u32,
    query_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    rows: u32,
    batch: u32,
) -> Vec<u8> {
    let mut w = Writer::<9, 0, 15, 256>::new([
        layers,
        1,
        hidden,
        intermediate,
        query_heads,
        kv_heads,
        head_dim,
        1,
        1,
    ]);
    for (i, (op, operands)) in DENSE.into_iter().enumerate() {
        let (first, last, every, residues, segment) = match i {
            0 | 1 => (0, 0, 0, 0, 0),
            2..=10 => (0, layers - 1, 1, 1, 0),
            11 => (layers, layers, 0, 0, 0),
            _ => (layers, layers, 0, 0, 1),
        };
        w.stage(op, first, last, every, residues, segment, operands)
            .unwrap();
    }
    let kernels = layers as usize * 17 + 7;
    w.shape(ShapeClassId(1), batch, 1,
        StagingLayout::for_launches(0, kernels, kernels, batch as usize + 1).unwrap(),
        &[PassShape { id: 0, rows, segments: 0b11 }]).unwrap();
    let mut out = vec![0; 8 << 10];
    let n = w.finish(&mut out).unwrap();
    out.truncate(n);
    out
}

/// The Image declares hybrid buffer geometry; only round dimensions and
/// kernel-selected workspaces are facts. Graph::layout owns placement.
pub fn hybrid(model: &Model<'_, Schema<'_>>) -> Vec<u8> {
    use modelos_models::qwen3_5::{binding::Layer, image::Layer as Kind, mtp};
    let schema = model.schema();
    let f = schema.facts();
    let (h, i) = (f.hidden, f.intermediate);
    let (q, k) = (f.query_heads * f.head_dim, f.kv_heads * f.head_dim);
    let [kh, vh, kd, vd, _] = schema.linear_geometry();
    let v = vh * vd;
    let channels = 2 * kh * kd + v;
    let chunk = Table::parse(schema.original).unwrap().unique(modelos_models::qwen3_5::Op::PrefillKkt).unwrap().constants()[3];
    let fp8_workspace = (0..schema.templates()).filter_map(|i| {
        let (_, kind, frame) = schema.template_record(i).unwrap();
        (kind == 2).then(|| u64::from_le_bytes(frame[76..84].try_into().unwrap()) as u32)
    }).max().unwrap_or(0);
    let mut w = Writer::<7, COUNT, 512, 16384>::new([0; 7]);
    let (one, r, sample, prompt) = (Term::constant(1), Term::rows(), Term::fact(0), Term::fact(2));
    for index in 0..COUNT {
        // Buffer is repr(usize), contiguous from zero through COUNT - 1.
        let b = unsafe { core::mem::transmute::<usize, Buffer>(index) };
        use Buffer::*;
        let (element, dims) = match b {
            MtpTarget => (2, [Term::constant(f.rows.min(modelos_models::qwen3_5::workspace::PROMPT_WAVE_ROWS)), Term::constant(h), one]),
            Residual | Hidden => (2, [r, Term::constant(h), one]),
            Packed => (2, [r, Term::constant((channels + v).max(2 * q + 2 * k)), one]),
            QuantFp8 => (1, [r, Term::constant(h.max(q).max(v)), one]),
            GateBa => (2, [r, Term::constant(2 * vh), one]),
            Qkv => (2, [r, Term::constant(channels), one]),
            Z | Value => (2, [r, Term::constant(v), one]),
            A | B => (2, [r, Term::constant(vh), one]),
            Normalized => (2, [r, Term::constant(v.max(q)), one]),
            Rstd => (4, [r, Term::constant(vh), one]),
            Query | Gate | Attention => (2, [r, Term::constant(q), one]),
            Key | KeyDiv | ValueDiv => (2, [r, Term::constant(k), one]),
            KeyFp8 | ValueFp8 => (1, [r, Term::constant(k), one]),
            GateUp => (2, [r, Term::constant(2 * i), one]),
            Activation => (2, [r, Term::constant(i), one]),
            QuantFp4 => (1, [r, Term::constant(h.max(i)), one]),
            Logits => (2, [sample, Term::constant(f.vocab), one]),
            LogitsFloat => (4, [sample, Term::constant(f.vocab), one]),
            ScaleFp4 => (128 * h.max(i).div_ceil(64) * 4, [Term::blocks(128), one, one]),
            Fp8Workspace => (1, [Term::constant(fp8_workspace), one, one]),
            GateWorkspace => (64, [r, Term::constant(vh), one]),
            AttentionPartial => (2, [r, Term::constant(q), Term::fact(4)]),
            AttentionLse => (4, [r, Term::constant(f.query_heads), Term::fact(4)]),
            SamplePartial => (16, [sample, Term::constant(f.vocab.div_ceil(512).div_ceil(16)), one]),
            Semaphores => (1, [Term::fact(5), one, one]),
            Tokens | Zeros => (0, [one; 3]),
            PromptQ | PromptK | PromptQNorm | PromptKNorm => (2, [prompt, Term::constant(kh * kd), one]),
            PromptV | PromptU | PromptVNew => (2, [prompt, Term::constant(v), one]),
            PromptG | PromptBeta | PromptCumulative => (4, [prompt, Term::constant(vh), one]),
            PromptA => (2, [prompt, Term::constant(vh), Term::constant(chunk)]),
            PromptW => (2, [prompt, Term::constant(vh), Term::constant(kd)]),
            PromptH => (2, [Term::fact(1), Term::constant(vh * vd), Term::constant(kd)]),
            HeadHidden => (2, [Term::fact(3), Term::constant(h), one]),
            MtpConcat => (2, [r, Term::constant(2 * h), one]),
            MtpWorkspace => (1, [Term::fact(6), one, one]),
        };
        w.buffer(index as u32, &format!("{b:?}"), element, dims).unwrap();
    }
    let ports = super::recipe::record(Some(model.schema()), None).1;
    let mut stage = |op: &str, recipe: &str, segment: u32, layer: u32, l: &Layer| {
        let (_, names) = ports.iter().find(|(name, _)| &name[..name.len()-4] == recipe.as_bytes()).unwrap();
        let mut operands: Vec<_> = names.iter().map(|&name| {
            if name.is_empty() { return Operand { kind: Operand::STATE, index: 0 }; }
            if let Some(index) = (0..COUNT).find(|&i| {
                // The same contiguous discriminant range as the declarations.
                format!("{:?}", unsafe { core::mem::transmute::<usize, Buffer>(i) }) == name
            }) {
                return if index == Buffer::Zeros as usize { Operand::live(5) }
                    else if index == Buffer::Tokens as usize { Operand::live(6) }
                    else { Operand { kind: Operand::BUFFER, index: index as u32 } };
            }
            if let Some(role) = ["ids","positions","gdn_indices","store_indices","expert_mask","Zeros","Tokens","table.indices",
                "prompt.indices","prompt.has_initial","prompt.indptr","prompt.chunk_indices","prompt.chunk_offsets","draft_ids","draft_hidden",
                "table.kv_indptr","table.last_page","table.query_indptr","table.requests","table.query_tiles","table.kv_tiles",
                "table.merge_indptr","table.output_indptr","table.valid","table.chunk_size","table.total_rows",
                "key_cache","value_cache","conv_state","recurrent_state"].iter().position(|n| *n == name) {
                return Operand::live(role as u32);
            }
            let ordinal = if let Some(field) = name.strip_prefix("mtp.") {
                let name = match field {
                    "fc" => mtp::Weight::Fc.name(), "qkv" => mtp::Weight::Qkv.name(), "output" => mtp::Weight::Output.name(),
                    "gate_up" => mtp::Weight::GateUp.name(), "down" => mtp::Weight::Down.name(),
                    "embedding_norm" => b"mtp.pre_fc_norm_embedding.weight", "hidden_norm" => b"mtp.pre_fc_norm_hidden.weight",
                    "input_norm" => b"mtp.layers.0.input_layernorm.weight", "output_norm" => b"mtp.layers.0.post_attention_layernorm.weight",
                    "norm" => b"mtp.norm.weight", _ => unreachable!(),
                };
                model.schema().named(name).unwrap().ordinal
            } else {
                let gdn = l.kind == Kind::GatedDelta;
                let tensor = if let Some((group, field)) = name.split_once('.') {
                    let base = match group {
                        "gate_up" => "mlp.gate_up_proj", "down" => "mlp.down_proj", "head" => "lm_head",
                        "mix" if gdn => "linear_attn.in_proj_qkvz", "out" if gdn => "linear_attn.out_proj",
                        "mix" => "qkv_proj", "out" => "o_proj", _ => unreachable!(),
                    };
                    let fp4 = matches!(group, "gate_up" | "down" | "head");
                    let suffix = match field {
                        "weight" => "weight", "scale" if fp4 => "input_scale_inv", "scale" => "input_scale",
                        "alpha" if fp4 => "alpha", "alpha" => "sm120_fp8_alpha",
                        "weight_scale" if fp4 => "weight_scale_interleaved", "weight_scale" => "weight_scale", _ => unreachable!(),
                    };
                    if group == "head" { format!("{base}.{suffix}") }
                    else { format!("model.layers.{layer}.{base}.{suffix}") }
                } else {
                    let suffix = match name {
                        "embedding" => "model.embed_tokens.weight", "final_norm" => "model.norm.weight",
                        "input_norm" => "input_layernorm.weight", "output_norm" => "post_attention_layernorm.weight",
                        "ba" => "linear_attn.in_proj_ba.weight", "conv_weight" => "linear_attn.attn.conv_weights",
                        "a_log" => "linear_attn.attn.A_log", "dt_bias" => "linear_attn.attn.dt_bias", "gdn_norm" => "linear_attn.norm.weight",
                        "query_norm" => "q_norm.weight", "key_norm" => "k_norm.weight", "rotary" => "rotary_emb.cos_sin_cache",
                        "axis_map" => "rotary_emb.axis_map", "key_scale" if recipe == "draft" => "attn._k_scale",
                        "value_scale" if recipe == "draft" => "attn._v_scale", "key_scale" => "attn.k_scale", "value_scale" => "attn.v_scale", _ => unreachable!(),
                    };
                    if matches!(name, "embedding" | "final_norm") { suffix.to_string() }
                    else if recipe == "draft" { format!("mtp.layers.0.self_attn.{suffix}") }
                    else { format!("model.layers.{layer}.{suffix}") }
                };
                model.schema().named(tensor.as_bytes()).unwrap().ordinal
            };
            Operand::weight(ordinal)
        }).collect();
        if segment == seg::MTP_NORM { operands.extend([Operand { kind: Operand::BUFFER, index: Buffer::MtpTarget as u32 }, Operand { kind: Operand::STATE, index: 0 }]); }
        w.once(op, layer, segment, &operands).unwrap();
    };
    let layers = model.schema().facts().layers;
    let mut bound = model.layers();
    let mut l = bound.next().unwrap().unwrap();
    stage("embedding", "embedding", seg::COMMON, 0, &l);
    for layer in 0..layers {
        if layer != 0 { l = bound.next().unwrap().unwrap(); }
        stage("input_norm", "input_norm", seg::COMMON, layer, &l);
        match l.kind {
            Kind::GatedDelta => {
                stage("gated_delta", "gated_delta", seg::DECODE_MIXING, layer, &l);
                stage("gated_delta", "gdn_prompt", seg::PROMPT_MIXING, layer, &l);
            }
            Kind::Attention => stage("attention", "attention", seg::COMMON, layer, &l),
        }
        stage("feed_forward", "feed_forward", seg::COMMON, layer, &l);
    }
    stage("final_norm", "final_norm", seg::NORM, layers-1, &l);
    stage("final_norm", "final_norm", seg::MTP_NORM, layers-1, &l);
    stage("draft", "draft", seg::DRAFT, layers-1, &l);
    stage("sample", "sample", seg::DECODE_SAMPLE, layers-1, &l);
    stage("sample", "sample", seg::PROMPT_SAMPLE, layers-1, &l);
    let mut out = vec![0; 512 << 10];
    let n = w.finish(&mut out).unwrap();
    let maximum = Layout::for_shape(schema, &Graph::parse(&out[..n]).unwrap(), f.rows.min(modelos_models::qwen3_5::workspace::PROMPT_WAVE_ROWS),
        Some((f.batch, f.rows.min(modelos_models::qwen3_5::workspace::PROMPT_WAVE_ROWS).div_ceil(chunk) + f.batch - 1))).unwrap();
    let staging = hybrid_staging(model, maximum.bytes()).unwrap();
    let slots = 16;
    let has_mtp = modelos_models::qwen3_5::state::Layout::for_tokens(model.schema(), 1).unwrap().has_mtp();
    for (class, rows, mtp) in [(1, slots, true), (2, slots, false), (3, model.schema().facts().rows.min(64), true), (4, model.schema().facts().rows.min(64), false)] {
        if mtp && !has_mtp { continue; }
        let passes = [PassShape { id: 0, rows, segments: 1 },
            PassShape { id: 1, rows: 64, segments: 1 }, PassShape { id: 2, rows: 1, segments: 1 }];
        w.shape(ShapeClassId(class), slots, if has_mtp { 3 } else { 1 }, staging, &passes[..if mtp { 3 } else { 1 }]).unwrap();
    }
    let n = w.finish(&mut out).unwrap();
    out.truncate(n);
    let layout = Layout::for_shape(schema, &Graph::parse(&out).unwrap(), 1, None).unwrap();
    for (out, fact) in out[32..].chunks_exact_mut(4).zip(layout.facts()) { out.copy_from_slice(fact); }
    out
}

/// The complete Hybrid Step order; request ordinals bind runtime data only.
pub fn hybrid_program(directory: modelos_core::image::NativeDirectory<'_>) -> Vec<u8> {
    use modelos_models::qwen3_5::Op;
    let schema = Schema::parse(directory.tensor_inline_named(b"modelos.qwen3_5").unwrap().unwrap(), directory).unwrap();
    let table = Table::parse(schema.original).unwrap();
    let mut w = Writer::<4, 0, 256, 4096>::new([
        table.unique(Op::PrefillKkt).unwrap().constants()[3],
        table.unique(Op::PrefillConvolution).unwrap().constants()[0],
        table.attention(false).unwrap().1, table.attention(true).unwrap().1,
    ]);
    let batch = directory.metadata().batch;
    w.once("target", 0, 0, &[]).unwrap();
    w.once("accept", 0, 0, &[]).unwrap();
    for i in 0..batch {
        w.once("columns", i, 0, &[]).unwrap();
        w.once("next", i, 0, &[]).unwrap();
    }
    for i in 0..batch {
        for op in ["indices", "prime_metadata", "prime_state", "prime_hidden", "prime_ids", "prime",
            "second_metadata", "second_hidden", "second_ids", "second"] {
            w.once(op, i, 0, &[]).unwrap();
        }
    }
    let mut out = vec![0; 128 << 10];
    let n = w.finish(&mut out).unwrap();
    out.truncate(n);
    out
}

// Command envelopes are published with the recipes, never inferred at runtime.
fn hybrid_staging(model: &Model<'_, Schema<'_>>, workspace_bytes: u64) -> Result<StagingLayout> {
    let bank = 0;
    let target = {
        let f = model.schema().facts();
        let state = modelos_models::qwen3_5::state::Layout::for_tokens(model.schema(), 1)?;
        let counts = state.layer_counts();
        let kernels = ((counts[1] as usize * 20 + ((counts[0] as usize) * 24)) + 6);
        let [conv, recurrent] = state.cell_bytes();
        let clears = (((zero_copies(0, 0, conv, 4096).count()
            + zero_copies(0, 0, recurrent, 4096).count()) * counts[0] as usize)
            * f.batch as usize);
        let [_, vh, _, vd, _] = model.schema().linear_geometry();
        let chunk = Table::parse(model.schema().original)?.unique(modelos_models::qwen3_5::Op::PrefillKkt)?.constants()[3];
        let matrix = (((u64::from(f.rows.min(modelos_models::qwen3_5::workspace::PROMPT_WAVE_ROWS))
            * u64::from(vh))
            * u64::from(chunk))
            * 2);
        let resets = zero_copies(0, 0, matrix, 4096).count();
        let columns = (f.query_heads as u64 * f.head_dim as u64).max(vh as u64 * vd as u64);
        let tails =
            (zero_copies(0, 0, f.rows.min(modelos_models::qwen3_5::workspace::PROMPT_WAVE_ROWS) as u64 * columns * 2, 4096).count()
                * f.layers as usize);
        let copies = ((((((clears + resets)
            + (counts[0] as usize + counts[1] as usize) * 2)
            + tails)
            + f.batch as usize)
            + zero_copies(0, 0, f.batch as u64 * f.hidden as u64 * 2, 4096).count())
            + 6
            + f.batch as usize);
        StagingLayout::for_launches(bank, kernels, kernels, copies)
    }?;
        let descriptor = model.schema().mtp();
        let mut projections = 0;
        for weight in modelos_models::qwen3_5::mtp::Weight::ALL {
            let mut maximum = 0;
            for rows in [1, 16, modelos_models::qwen3_5::workspace::PROMPT_WAVE_ROWS] {
                let p = descriptor.projection(weight, rows)?;
                maximum = maximum.max(if matches!(p.mode, 2 | 3) { 2 } else { 1 });
            }
            projections += maximum;
        }
        // Original fixed calls: input; three norms; rope; SiLU; seven
        // attention calls; quantize/head/logits/sample. Only the five MTP
        // projections can add their original split-K reduction calls.
        let kernels = 17 + projections;
        // Each projection may clear a semaphore plane, and attention may
        // clear its padded tail. Each plane is inside this actual workspace.
        // The other COPYs are metadata, last-hidden gather and sampler reset.
        let clears = zero_copies(0, 0, workspace_bytes, 4096).count();
        let copies = ((clears * 6) + 3);
        let draft = StagingLayout::for_launches(bank, kernels, kernels, copies)?;
        let count = ((model.schema().facts().batch as usize) * 2);
        let selects = (2 * modelos_models::qwen3_5::state::Layout::for_tokens(model.schema(), 1)?.layer_counts()[0] as usize + 8)
            * model.schema().facts().batch as usize + 1;
        let selection = StagingLayout::for_launches(bank, selects, selects, count)?;
        Ok(StagingLayout {
            descriptors: (target.descriptors + (draft.descriptors * count) + selection.descriptors),
            push_words: (target.push_words + (draft.push_words * count) + selection.push_words),
            kernels: (target.kernels + (draft.kernels * count) + selection.kernels),
        })
}
