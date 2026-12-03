// SPDX-License-Identifier: MIT
//! The architecture graphs an Image carries as its `modelos.arch` record.
//! The dense Qwen3 graph is the one-row, one-request decode of the Image's
//! geometry: the embedding and metadata stages, the per-layer stages, then the
//! final norm, select, head and sample. The runtime supplies each round's rows,
//! requests and outputs as the graph's facts.
use modelos_core::{gpu::{program::{zero_copies, StagingLayout}, Result}, model::graph::{Operand, PassShape, ShapeClassId, Term, Writer}};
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

/// The hybrid graph holds every stage variant; a round's mask (`arch::mask`)
/// selects the segments it visits. Buffer extents are facts: the owner-charged
/// workspace of `layout`, which a round replaces with its own.
pub fn hybrid(model: &Model<'_, Schema<'_>>, layout: &Layout) -> Vec<u8> {
    use modelos_models::qwen3_5::{binding::{Layer, Mixing}, mtp};
    let mut facts = [0; COUNT + 1];
    for b in Buffer::ALL { facts[b as usize] = layout.buffer_bytes(b) as u32; }
    facts[COUNT] = layout.rows();
    let mut w = Writer::<{ COUNT + 1 }, COUNT, 512, 16384>::new(facts);
    for b in Buffer::ALL {
        w.buffer(b as u32, b.name(), 1, [Term::fact(b as u32), Term::constant(1), Term::constant(1)]).unwrap();
    }
    let ports = super::recipe::record(Some(model.schema()), None).1;
    let mut stage = |op: &str, recipe: &str, segment: u32, layer: u32, l: &Layer<'_>| {
        let (_, names) = ports.iter().find(|(name, _)| &name[..name.len()-4] == recipe.as_bytes()).unwrap();
        let mut operands: Vec<_> = names.iter().map(|&name| {
            if name.is_empty() { return Operand { kind: Operand::STATE, index: 0 }; }
            if let Some(b) = Buffer::ALL.into_iter().find(|b| b.name() == name) {
                return match b { Buffer::Zeros => Operand::live(5), Buffer::Tokens => Operand::live(6),
                    _ => Operand { kind: Operand::BUFFER, index: b as u32 } };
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
            } else if let Some((group, field)) = name.split_once('.') {
                let tensor = match group {
                    "gate_up" | "down" | "head" => {
                        let head;
                        let w = match group { "gate_up" => &l.gate_up, "down" => &l.down, _ => {head = model.head().unwrap(); &head} };
                        match field { "weight" => w.weight, "scale" => w.input_scale_inv, "alpha" => w.alpha, "weight_scale" => w.weight_scale, _ => unreachable!() }
                    }
                    "mix" | "out" => {
                        let (mix, out) = match &l.mixing { Mixing::GatedDelta(w) => (&w.qkvz, &w.output), Mixing::Attention(w) => (&w.qkv, &w.output) };
                        let w = if group == "mix" { mix } else { out };
                        match field { "weight" => w.weight, "scale" => w.input_scale, "alpha" => w.alpha, "weight_scale" => w.weight_scale, _ => unreachable!() }
                    }
                    _ => unreachable!(),
                };
                tensor.view.ordinal
            } else {
                match name {
                    "embedding" => model.schema().named(b"model.embed_tokens.weight").unwrap().ordinal,
                    "final_norm" => model.schema().named(b"model.norm.weight").unwrap().ordinal,
                    "input_norm" => l.input_norm.view.ordinal, "output_norm" => l.output_norm.view.ordinal,
                    "ba" | "conv_weight" | "a_log" | "dt_bias" | "gdn_norm" => {
                        let Mixing::GatedDelta(w) = &l.mixing else { unreachable!() };
                        match name { "ba" => w.ba, "conv_weight" => w.convolution, "a_log" => w.a_log, "dt_bias" => w.dt_bias, _ => w.norm }.view.ordinal
                    }
                    _ if recipe == "draft" => model.schema().named(format!("mtp.layers.0.self_attn.{}", match name {
                        "query_norm" => "q_norm.weight", "key_norm" => "k_norm.weight", "rotary" => "rotary_emb.cos_sin_cache",
                        "key_scale" => "attn._k_scale", "value_scale" => "attn._v_scale", _ => unreachable!(),
                    }).as_bytes()).unwrap().ordinal,
                    _ => {
                        let Mixing::Attention(w) = &l.mixing else { unreachable!() };
                        match name { "query_norm" => w.query_norm, "key_norm" => w.key_norm, "rotary" => w.rotary,
                            "axis_map" => w.axis_map, "key_scale" => w.key_scale, "value_scale" => w.value_scale, _ => unreachable!() }.view.ordinal
                    }
                }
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
        match &l.mixing {
            Mixing::GatedDelta(_) => {
                stage("gated_delta", "gated_delta", seg::DECODE_MIXING, layer, &l);
                stage("gated_delta", "gdn_prompt", seg::PROMPT_MIXING, layer, &l);
            }
            Mixing::Attention(_) => stage("attention", "attention", seg::COMMON, layer, &l),
        }
        stage("feed_forward", "feed_forward", seg::COMMON, layer, &l);
    }
    stage("final_norm", "final_norm", seg::NORM, layers-1, &l);
    stage("final_norm", "final_norm", seg::MTP_NORM, layers-1, &l);
    stage("draft", "draft", seg::DRAFT, layers-1, &l);
    stage("sample", "sample", seg::DECODE_SAMPLE, layers-1, &l);
    stage("sample", "sample", seg::PROMPT_SAMPLE, layers-1, &l);
    let staging = hybrid_staging(model).unwrap();
    let slots = 16;
    let has_mtp = modelos_models::qwen3_5::state::Layout::for_tokens(model.schema(), 1).unwrap().has_mtp();
    for (class, rows, mtp) in [(1, slots, true), (2, slots, false), (3, model.schema().facts().rows.min(64), true), (4, model.schema().facts().rows.min(64), false)] {
        if mtp && !has_mtp { continue; }
        let passes = [PassShape { id: 0, rows, segments: 1 },
            PassShape { id: 1, rows: 64, segments: 1 }, PassShape { id: 2, rows: 1, segments: 1 }];
        w.shape(ShapeClassId(class), slots, if has_mtp { 3 } else { 1 }, staging, &passes[..if mtp { 3 } else { 1 }]).unwrap();
    }
    let mut out = vec![0; 512 << 10];
    let n = w.finish(&mut out).unwrap();
    out.truncate(n);
    out
}

/// The complete Hybrid Step order; request ordinals bind runtime data only.
pub fn hybrid_program(batch: u32) -> Vec<u8> {
    let mut w = Writer::<0, 0, 256, 4096>::new([]);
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
fn hybrid_staging(model: &Model<'_, Schema<'_>>) -> Result<StagingLayout> {
    let bank = 0;
    let target = {
        let f = model.schema().facts();
        let state = modelos_models::qwen3_5::state::Layout::for_tokens(model.schema(), 1)?;
        let counts = state.layer_counts();
        let kernels = ((counts[1] as usize * 20 + ((counts[0] as usize) * 24)) + 6);
        let [conv, recurrent] = state.cell_bytes();
        let clears = (((zero_copies::<()>(0, 0, conv, 4096).count()
            + zero_copies::<()>(0, 0, recurrent, 4096).count()) * counts[0] as usize)
            * f.batch as usize);
        let [_, vh, _, vd, _] = model.schema().linear_geometry();
        let chunk = model.schema().compiled().unique(modelos_models::qwen3_5::Op::PrefillKkt)?.constants()[3];
        let matrix = (((u64::from(f.rows.min(modelos_models::qwen3_5::workspace::PROMPT_WAVE_ROWS))
            * u64::from(vh))
            * u64::from(chunk))
            * 2);
        let resets = zero_copies::<()>(0, 0, matrix, 4096).count();
        let columns = (f.query_heads as u64 * f.head_dim as u64).max(vh as u64 * vd as u64);
        let tails =
            (zero_copies::<()>(0, 0, f.rows.min(modelos_models::qwen3_5::workspace::PROMPT_WAVE_ROWS) as u64 * columns * 2, 4096).count()
                * f.layers as usize);
        let copies = ((((((clears + resets)
            + (counts[0] as usize + counts[1] as usize) * 2)
            + tails)
            + f.batch as usize)
            + zero_copies::<()>(0, 0, f.batch as u64 * f.hidden as u64 * 2, 4096).count())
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
        let clears = zero_copies::<()>(0, 0, modelos_models::qwen3_5::workspace::Layout::maximum(model.schema())?.bytes(), 4096).count();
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
