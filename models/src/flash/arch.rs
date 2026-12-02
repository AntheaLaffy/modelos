// SPDX-License-Identifier: MIT
//! Flash's rounds as architecture graphs (`modelos_core::model::graph`),
//! built from the Image's geometry and state schema: the data the OS's one
//! composer walks (design.md §5 "Per-model code", quotes 171 and 399).
//!
//! So far the graph holds, for every layer, the attention half (the
//! hyper-connection read, the GDN recurrence or the QSA attention, and the
//! write fused with the feed-forward half's norm) and the feed-forward read
//! with the router, the shared Expert and the routed/shared combine
//! (`docs/todo.md` item 4), with embedding before layer 0 and PLE before
//! layer 1, as in Strata Prefill::run_impl. The
//! operations are registered in `flash::vocabulary`.
use super::vocabulary as V;
use super::Model;
use modelos_core::model::graph::{Operand, ShapeClassId, Term, Writer as Builder};
use modelos_core::{Error, Result};

/// Bytes a Flash graph takes, with room to grow.
pub const GRAPH_BYTES: usize = 16 << 10;
/// The Image's complete Flash execution graph at its declared row capacity.
pub const EXECUTION_CLASS: ShapeClassId = ShapeClassId(1);
/// `prompt_pass` declares every segment from ATTENTION through WINDOW_JOIN.
pub const EXECUTION_SEGMENTS: u32 = (1 << (segment::WINDOW_JOIN + 1)) - 1;

#[path = "native_ffn.rs"]
mod native_ffn;
pub use native_ffn::{decode_ffn, decode_ffn_buffer};

#[path = "native_mtp_ffn.rs"]
mod native_mtp_ffn;
pub use native_mtp_ffn::{draft_ffn, draft_ffn_buffer};

#[path = "native_mtp_graph.rs"]
mod native_mtp_graph;
pub use native_mtp_graph::{draft_rest, draft_rest_buffer, DraftRestBuffers};

#[path = "native_mtp_front.rs"]
mod native_mtp_front;
pub use native_mtp_front::{draft_forward, draft_front, DraftForwardBuffers, DraftFrontBuffers};

#[path = "native_layer.rs"]
mod native_layer;
pub use native_layer::{decode_layer, NativeLayerBuffers};

#[path = "native_ple_graph.rs"]
mod native_ple;
pub use native_ple::{decode_ple, decode_ple_buffer};

#[path = "native_commit_graph.rs"]
mod native_commit;
pub use native_commit::decode_commit;

/// The graph's facts, in order.
pub mod fact {
    pub const LAYERS: u32 = 0;
    pub const HIDDEN: u32 = 1;
    pub const STREAMS: u32 = 2;
    pub const LOW_RANK: u32 = 3;
    /// Hidden width times the hyper-connection streams.
    pub const WIDE: u32 = 4;
    pub const VALUE: u32 = 5;
    /// The GDN projection's channels: value plus two key widths.
    pub const CHANNELS: u32 = 6;
    pub const HEADS: u32 = 7;
    pub const HEADS2: u32 = 8;
    /// QSA: query width, twice it (query and gate), key/value width, index
    /// width, index query width, the index's pooled rows, and the selected
    /// ids a row (the index's top k and three).
    pub const QUERY: u32 = 9;
    pub const QUERY2: u32 = 10;
    pub const KV: u32 = 11;
    pub const INDEX: u32 = 12;
    pub const INDEX_QUERY: u32 = 13;
    pub const POOLED: u32 = 14;
    pub const SELECTED: u32 = 15;
    /// The router: Experts a layer and those each row takes.
    pub const EXPERTS: u32 = 16;
    pub const TOP_K: u32 = 17;
    /// The shared Expert's intermediate width.
    pub const FF: u32 = 18;
    pub const COUNT: usize = 19;
}

/// The graph's buffers, in order.
pub mod buffer {
    pub const RESIDUAL: u32 = 0;
    pub const SCALES: u32 = 1;
    pub const NORMALIZED: u32 = 2;
    pub const LOW_RANK: u32 = 3;
    pub const LOW_RANK_BF16: u32 = 4;
    pub const GATED: u32 = 5;
    pub const MIXED: u32 = 6;
    pub const MIXED_BF16: u32 = 7;
    pub const MIXED_F16: u32 = 8;
    pub const MIXED_LOW: u32 = 9;
    pub const INJECTION: u32 = 10;
    pub const QKV: u32 = 11;
    pub const Z: u32 = 12;
    pub const AB: u32 = 13;
    pub const GATE: u32 = 14;
    pub const BETA: u32 = 15;
    pub const CONVOLVED: u32 = 16;
    pub const VALUE: u32 = 17;
    pub const VALUE_F16: u32 = 18;
    /// The attention half's output, GDN's or QSA's, which the write adds.
    pub const OUTPUT: u32 = 19;
    pub const SCRATCH: u32 = 20;
    pub const CHUNKS: u32 = 21;
    pub const KEYS: u32 = 22;
    pub const VALUES: u32 = 23;
    pub const QUERY_GATE: u32 = 24;
    pub const QUERY: u32 = 25;
    pub const INDEX_KEY: u32 = 26;
    pub const INDEX_QUERY: u32 = 27;
    pub const SCORES: u32 = 28;
    pub const IDS: u32 = 29;
    pub const ATTENTION: u32 = 30;
    pub const ATTENTION_F16: u32 = 31;
    /// The router's logits, and the Experts and weights each row takes.
    pub const LOGITS: u32 = 32;
    pub const ROUTE_IDS: u32 = 33;
    pub const ROUTE_WEIGHTS: u32 = 34;
    pub const SHARED_GATE: u32 = 35;
    pub const SHARED_UP: u32 = 36;
    pub const SHARED_HIDDEN: u32 = 37;
    pub const SHARED_OUTPUT: u32 = 38;
    pub const SHARED_SCALAR: u32 = 39;
    pub const EMBEDDINGS: u32 = 40;
    pub const PLE_KEY: u32 = 41;
    pub const PLE_QUERY: u32 = 42;
    /// The Experts' input, quantized to Q8_1 rows for the grouped kernels.
    pub const EXPERT_Q81: u32 = 43;
}

/// The recurrence and attention scratch, which Strata sizes once (64 MiB).
const SCRATCH_BYTES: u32 = 64 << 20;
/// A GDN chunk's workspace a head: two 32x32 blocks and 32 values.
const CHUNK_WORDS: u32 = 2 * 32 * 32 + 32;

type Writer = Builder<{ fact::COUNT }, 48, 22, 2048>;
/// The routed Expert group, with its layer supplied by the stage instance.
pub const EXPERT_GROUP: u32 = 0;

const fn b(index: u32) -> Operand {
    Operand {
        kind: Operand::BUFFER,
        index,
    }
}
const fn c(value: u32) -> Operand {
    Operand {
        kind: Operand::CONSTANT,
        index: value,
    }
}
const fn live(port: u32) -> Operand {
    Operand::live(port)
}
/// A buffer of one fact's elements for every row.
const fn row(index: u32, name: &str, element: u32, fact: u32) -> (u32, &str, u32, [Term; 3]) {
    let one = Term::constant(1);
    (index, name, element, [Term::rows(), Term::fact(fact), one])
}
/// A buffer of Q8_1 rows (36 bytes a block of 32) for the interleaving kernel.
const fn quant(index: u32, name: &str, width: u32) -> (u32, &str, u32, [Term; 3]) {
    (
        index,
        name,
        36,
        [Term::rows(), Term::constant(width / 32), Term::constant(1)],
    )
}
/// The interleaved copy of a Q8_1 buffer, at the source's maximum of eight.
const fn inter(index: u32, name: &str, width: u32) -> (u32, &str, u32, [Term; 3]) {
    (
        index,
        name,
        68,
        [
            Term::constant(width / 32),
            Term::constant(8),
            Term::constant(1),
        ],
    )
}
/// Quantize `source` of `width` and interleave it into `(quantized, interleaved)`.
fn quantize<const F: usize, const B: usize, const S: usize, const N: usize>(
    w: &mut Builder<F, B, S, N>,
    layer: u32,
    segment: u32,
    source: Operand,
    (q, il): (u32, u32),
    width: u32,
) -> Result<()> {
    let rows: [(&str, &[Operand]); 2] = [
        ("native_quantize", &[source, b(q), c(width)]),
        ("native_interleave", &[b(q), b(il), c(width)]),
    ];
    w.ops(layer, segment, &rows)
}
/// The original MMVQ kernel of `role` over a quantized pair into `output`.
fn mmvq<const F: usize, const B: usize, const S: usize, const N: usize>(
    w: &mut Builder<F, B, S, N>,
    layer: u32,
    segment: u32,
    (q, il): (u32, u32),
    (output, role, flag): (u32, u32, u32),
) -> Result<()> {
    w.once(
        "native_mmvq",
        layer,
        segment,
        &[b(q), b(il), b(output), c(role), c(flag)],
    )
}

/// The segments of a prompt pass's layer: the attention half, then the
/// feed-forward read and the router, whose result the host reads before the
/// Experts' segment is composed.
pub mod segment {
    pub const ATTENTION: u32 = 0;
    pub const ROUTE: u32 = 1;
    /// Independent of routing; can run while the host groups Experts.
    pub const SHARED: u32 = 2;
    /// Routed/shared sum and HC write, after every group has fenced.
    pub const EXPERTS: u32 = 3;
    /// Embedding and PLE, once before layer 0.
    pub const PRELUDE: u32 = 4;
    /// The decode head's output mixer. Prefill/MTP consume RESIDUAL directly
    /// and do not select this segment (Strata Prefill::run_impl/draft_kv).
    pub const HEAD: u32 = 5;
    /// Draft prompt K/V from raw final residuals and known next-token rows.
    pub const MTP: u32 = 6;
    /// One or more routed groups, separately recordable for bounded sources.
    pub const GROUPS: u32 = 7;
    /// CPU input mirror, selected by an owner that may run CPU Experts.
    pub const INPUT: u32 = 8;
    /// Host-readable Join declaration after route readback, before groups.
    pub const JOIN: u32 = 9;
    /// Captured windows use their actual Live routing-key port.
    pub const WINDOW_JOIN: u32 = 11;
    /// E-9's capacity-sized identity rows, once before its first batch.
    pub const MTP_SETUP: u32 = 12;
    /// Accepted-prefix state writes, before CPU Version publication.
    pub const COMMIT: u32 = 13;
}

/// Input buffers of the decode graph. Positions retain the Verifier's full
/// window capacity even when a round uses fewer rows: the query, key and
/// index positions are three planes whose origins use that capacity.
pub mod window_input {
    pub const TOKENS: u32 = 0;
    pub const STEPS: u32 = 1;
    pub const POSITIONS: u32 = 2;
    pub const EMBEDDINGS: u32 = 3;
    pub const RESIDUAL: u32 = 4;
}

/// Decode's input copies, native embedding and stream broadcast. The two
/// compute stages name original kernels in the registered Image vocabulary.
pub fn decode_prelude(model: &Model<'_>, max_rows: u32, out: &mut [u8]) -> Result<usize> {
    use window_input::*;
    let g = model.geometry();
    let heads = g
        .heads
        .checked_add(g.kv_heads)
        .and_then(|n| n.checked_add(g.idx_heads))
        .ok_or(Error::Invalid)?;
    let mut w = Builder::<4, 5, 5, 256>::new([max_rows, heads, g.n, g.hc]);
    let (one, rows) = (Term::constant(1), Term::rows());
    w.buffers(&[
        (TOKENS, "tokens", 4, [rows, one, one]),
        (STEPS, "steps", 4, [rows, Term::constant(4), one]),
        (
            POSITIONS,
            "positions",
            4,
            [Term::fact(0), Term::fact(1), one],
        ),
    ])?;
    for (destination, source) in [
        (TOKENS, V::NATIVE_WINDOW_TOKENS),
        (STEPS, V::NATIVE_WINDOW_STEPS),
        (POSITIONS, V::NATIVE_WINDOW_POSITIONS),
    ] {
        w.once(
            "mapped_i32",
            0,
            segment::PRELUDE,
            &[Operand::live(source), b(destination)],
        )?;
    }
    w.buffers(&[
        row(EMBEDDINGS, "embeddings", 4, 2),
        (
            RESIDUAL,
            "residual",
            4,
            [rows, Term::fact(2), Term::fact(3)],
        ),
    ])?;
    w.ops(
        0,
        segment::PRELUDE,
        &[
            ("native_embedding", &[b(TOKENS), b(EMBEDDINGS)]),
            ("broadcast_streams", &[b(EMBEDDINGS), b(RESIDUAL)]),
        ],
    )?;
    w.finish(out)
}

/// A native GDN layer's frame. QKV and convolved rows remain owned until
/// verification Commit consumes them; different layers need distinct frames.
pub mod decode_gdn_buffer {
    pub const MIXED_QUANTIZED: u32 = 0;
    pub const MIXED_INTERLEAVED: u32 = 1;
    pub const QKV: u32 = 2;
    pub const Z: u32 = 3;
    pub const CONVOLVED: u32 = 4;
    pub const GATE: u32 = 5;
    pub const BETA: u32 = 6;
    pub const VALUE: u32 = 7;
    pub const VALUE_QUANTIZED: u32 = 8;
    pub const VALUE_INTERLEAVED: u32 = 9;
    pub const OUTPUT: u32 = 10;
}

/// The original native GDN sequence from actual mixed rows through the
/// output projection. HC supplies GDN_MIXED; only the solo keep word is Live.
/// The caller retains this layer's frame through verification Commit.
pub fn decode_gdn(
    model: &Model<'_>,
    layer: u32,
    self_commit: bool,
    out: &mut [u8],
) -> Result<usize> {
    use decode_gdn_buffer::*;
    let g = model.geometry();
    if layer >= g.layers
        || g.is_qsa(layer)
        || g.n == 0
        || g.n % 32 != 0
        || g.zv == 0
        || g.zv % 32 != 0
    {
        return Err(Error::Invalid);
    }
    let channels = g.channels().ok_or(Error::Capacity)?;
    let mut w = Builder::<4, 11, 10, 512>::new([g.n, channels, g.hv, g.zv]);
    // Source cp is 2/4/8. Reserve the source maximum for a reusable frame;
    // the operation writes only the active cp, with no capture geometry.
    w.buffers(&[
        quant(MIXED_QUANTIZED, "mixed_q81", g.n),
        inter(MIXED_INTERLEAVED, "mixed_il", g.n),
        row(QKV, "qkv", 4, 1),
        row(Z, "z", 4, 3),
        row(CONVOLVED, "convolved", 4, 1),
        row(GATE, "gate", 4, 2),
        row(BETA, "beta", 4, 2),
        row(VALUE, "value", 4, 3),
        quant(VALUE_QUANTIZED, "value_q81", g.zv),
        inter(VALUE_INTERLEAVED, "value_il", g.zv),
        row(OUTPUT, "output", 4, 0),
    ])?;
    let at = segment::ATTENTION;
    let mixed = Operand::live(V::GDN_MIXED);
    let keep = if self_commit {
        Operand::live(V::GDN_KEEP)
    } else {
        c(0)
    };
    let phase = |n| {
        [
            mixed,
            b(QKV),
            b(Z),
            keep,
            b(CONVOLVED),
            b(GATE),
            b(BETA),
            b(VALUE),
            c(n),
        ]
    };
    let args = (MIXED_QUANTIZED, MIXED_INTERLEAVED);
    quantize(&mut w, layer, at, mixed, args, g.n)?;
    mmvq(&mut w, layer, at, args, (QKV, 8, 0))?;
    // Verifier::record_window's ordinary dependency order: QKV, convolution,
    // alpha/beta, Z, recurrence. Separate phases let the graph express it.
    w.once("native_gdn_phase", layer, at, &phase(0))?;
    w.once("native_gdn_phase", layer, at, &phase(1))?;
    mmvq(&mut w, layer, at, args, (Z, 9, 0))?;
    w.once("native_gdn_phase", layer, at, &phase(2))?;
    let args = (VALUE_QUANTIZED, VALUE_INTERLEAVED);
    quantize(&mut w, layer, at, b(VALUE), args, g.zv)?;
    mmvq(&mut w, layer, at, args, (OUTPUT, 10, 0))?;
    w.finish(out)
}

/// Flash's prompt pass so far, for the Image's geometry and state schema,
/// into `out`; returns the graph's bytes.
pub fn prompt_pass(model: &Model<'_>, out: &mut [u8]) -> Result<usize> {
    let g = model.geometry();
    let (_, _, pooled) = model.index_shape(0)?;
    let product = |a: u32, b: u32| a.checked_mul(b).ok_or(Error::Invalid);
    let channels = product(g.hk, g.s)?
        .checked_mul(2)
        .and_then(|k| k.checked_add(g.zv))
        .ok_or(Error::Invalid)?;
    let query = product(g.heads, g.head_dim)?;
    let mut w = Writer::new([
        g.layers,
        g.n,
        g.hc,
        g.lr,
        product(g.n, g.hc)?,
        g.zv,
        channels,
        g.hv,
        product(g.hv, 2)?,
        query,
        product(query, 2)?,
        product(g.kv_heads, g.head_dim)?,
        g.idx_dim,
        product(g.idx_heads, g.idx_dim)?,
        pooled,
        g.index_capacity().ok_or(Error::Invalid)?,
        g.experts,
        g.top_k,
        g.ff,
    ]);
    let (one, rows) = (Term::constant(1), Term::rows());
    use buffer as B;
    use fact as F;
    w.buffers(&[
        row(B::RESIDUAL, "residual", 4, F::WIDE),
        row(B::SCALES, "scales", 4, F::STREAMS),
        row(B::NORMALIZED, "normalized", 2, F::WIDE),
        row(B::LOW_RANK, "low_rank", 4, F::LOW_RANK),
        row(B::LOW_RANK_BF16, "low_rank_bf16", 2, F::LOW_RANK),
        row(B::GATED, "gated", 4, F::WIDE),
        row(B::MIXED, "mixed", 4, F::HIDDEN),
        row(B::MIXED_BF16, "mixed_bf16", 2, F::HIDDEN),
        row(B::MIXED_F16, "mixed_f16", 2, F::HIDDEN),
        row(B::MIXED_LOW, "mixed_low", 2, F::HIDDEN),
        (B::INJECTION, "injection", 4, [rows, Term::constant(8), one]),
        row(B::QKV, "qkv", 4, F::CHANNELS),
        row(B::Z, "z", 4, F::VALUE),
        row(B::AB, "ab", 4, F::HEADS2),
        row(B::GATE, "gate", 4, F::HEADS),
        row(B::BETA, "beta", 4, F::HEADS),
        row(B::CONVOLVED, "convolved", 4, F::CHANNELS),
        row(B::VALUE, "value", 4, F::VALUE),
        row(B::VALUE_F16, "value_f16", 2, F::VALUE),
        row(B::OUTPUT, "output", 4, F::HIDDEN),
        (B::SCRATCH, "scratch", SCRATCH_BYTES, [one, one, one]),
        (
            B::CHUNKS,
            "chunks",
            4,
            [
                Term::blocks(32),
                Term::fact(F::HEADS),
                Term::constant(CHUNK_WORDS),
            ],
        ),
        row(B::KEYS, "keys", 4, F::KV),
        row(B::VALUES, "values", 4, F::KV),
        row(B::QUERY_GATE, "query_gate", 4, F::QUERY2),
        row(B::QUERY, "query", 4, F::QUERY),
        row(B::INDEX_KEY, "index_key", 4, F::INDEX),
        row(B::INDEX_QUERY, "index_query", 4, F::INDEX_QUERY),
        (
            B::SCORES,
            "scores",
            4,
            [Term::constant(256), Term::fact(F::POOLED), one],
        ),
        row(B::IDS, "ids", 4, F::SELECTED),
        row(B::ATTENTION, "attention", 4, F::QUERY),
        row(B::ATTENTION_F16, "attention_f16", 2, F::QUERY),
        row(B::LOGITS, "logits", 4, F::EXPERTS),
        row(B::ROUTE_IDS, "route_ids", 4, F::TOP_K),
        row(B::ROUTE_WEIGHTS, "route_weights", 4, F::TOP_K),
        row(B::SHARED_GATE, "shared_gate", 4, F::FF),
        row(B::SHARED_UP, "shared_up", 4, F::FF),
        row(B::SHARED_HIDDEN, "shared_hidden", 2, F::FF),
        row(B::SHARED_OUTPUT, "shared_output", 4, F::HIDDEN),
        (B::SHARED_SCALAR, "shared_scalar", 4, [rows, one, one]),
        row(B::EMBEDDINGS, "embeddings", 4, F::HIDDEN),
        row(B::PLE_KEY, "ple_key", 4, F::WIDE),
        row(B::PLE_QUERY, "ple_query", 4, F::WIDE),
        quant(B::EXPERT_Q81, "expert_q81", g.n),
    ])?;
    let last = g.layers - 1;
    let every = g.attention_interval;
    // A GDN layer is every layer but the last of each interval; that last one
    // is QSA.
    let all = u32::MAX >> (32 - every);
    let qsa = 1 << (every - 1);
    let gdn = all & !qsa;
    let read = |half: u32, normalized: u32| {
        [
            c(half),
            c(normalized),
            b(B::RESIDUAL),
            b(B::SCALES),
            b(B::NORMALIZED),
            b(B::LOW_RANK),
            b(B::LOW_RANK_BF16),
            b(B::GATED),
            b(B::MIXED),
            b(B::MIXED_BF16),
            b(B::MIXED_F16),
            b(B::MIXED_LOW),
            b(B::INJECTION),
        ]
    };
    // Layer 0 reads the embedding unnormalized. PLE changes the residual
    // before layer 1, so that half must normalize after PLE too. Only later
    // attention halves reuse the preceding feed-forward write's norm.
    use segment::{ATTENTION, EXPERTS, GROUPS, INPUT, ROUTE, SHARED};
    w.once(
        "embedding",
        0,
        segment::PRELUDE,
        &[b(B::EMBEDDINGS), b(B::RESIDUAL), live(V::PROMPT_TOKENS)],
    )?;
    w.once(
        "ple",
        1,
        ATTENTION,
        &[
            live(V::PLE_INPUT),
            b(B::RESIDUAL),
            b(B::MIXED_BF16),
            b(B::MIXED_LOW),
            b(B::PLE_KEY),
            b(B::PLE_QUERY),
            b(B::MIXED),
            b(B::SCALES),
            b(B::GATED),
        ],
    )?;
    w.once("hc_read", 0, ATTENTION, &read(0, 0))?;
    if last > 0 {
        w.once("hc_read", 1, ATTENTION, &read(0, 0))?;
    }
    if last > 1 {
        w.stage("hc_read", 2, last, 1, 1, ATTENTION, &read(0, 1))?;
    }
    let [bf16, low, f16] = [B::MIXED_BF16, B::MIXED_LOW, B::MIXED_F16].map(b);
    w.stage(
        "gdn",
        0,
        last,
        every,
        gdn,
        ATTENTION,
        &[
            bf16,
            low,
            f16,
            b(B::QKV),
            b(B::Z),
            b(B::AB),
            b(B::GATE),
            b(B::BETA),
            b(B::CONVOLVED),
            b(B::VALUE),
            b(B::VALUE_F16),
            b(B::OUTPUT),
            b(B::SCRATCH),
            b(B::CHUNKS),
        ],
    )?;
    w.stage(
        "qsa",
        0,
        last,
        every,
        qsa,
        ATTENTION,
        &[
            f16,
            bf16,
            low,
            b(B::KEYS),
            b(B::VALUES),
            b(B::QUERY_GATE),
            b(B::QUERY),
            b(B::INDEX_KEY),
            b(B::INDEX_QUERY),
            b(B::SCORES),
            b(B::IDS),
            b(B::ATTENTION),
            b(B::ATTENTION_F16),
            b(B::OUTPUT),
            b(B::SCRATCH),
        ],
    )?;
    // The write adds the half's output back into the streams and fuses the
    // feed-forward half's norm of the same layer.
    w.each(
        "hc_write",
        last,
        ATTENTION,
        &[
            c(0),
            b(B::RESIDUAL),
            b(B::OUTPUT),
            b(B::INJECTION),
            c(1),
            c(0),
            c(1),
            b(B::SCALES),
            b(B::NORMALIZED),
        ],
    )?;
    // The feed-forward half reads the norm the attention write fused in, and
    // the router picks each row's Experts (Strata: `bf16_proj` of
    // `ffn_gate_inp`, then `route`). The host reads the router's result before
    // the Experts' segment is composed.
    let shared = [
        b(B::MIXED),
        b(B::MIXED_F16),
        b(B::SHARED_GATE),
        b(B::SHARED_UP),
        b(B::SHARED_HIDDEN),
        b(B::SHARED_OUTPUT),
        b(B::SHARED_SCALAR),
        b(B::SCRATCH),
    ];
    let router = [
        bf16,
        low,
        b(B::LOGITS),
        b(B::ROUTE_IDS),
        b(B::ROUTE_WEIGHTS),
    ];
    let join = |keys| {
        [
            c(EXPERT_GROUP),
            live(keys),
            live(V::JOIN_STRATEGY),
            live(V::JOIN_TABLE),
            Operand::fact(F::TOP_K),
            Operand::fact(F::EXPERTS),
        ]
    };
    for (op, segment, operands) in [
        ("hc_read", ROUTE, &read(1, 1) as &[_]),
        ("router", ROUTE, &router),
        (
            "route_readback",
            ROUTE,
            &[b(B::ROUTE_IDS), live(V::ROUTE_READBACK)],
        ),
        (
            "expert_input_readback",
            INPUT,
            &[b(B::MIXED), live(V::EXPERT_INPUT)],
        ),
        ("shared", SHARED, &shared),
        (
            "native_expert_quantize",
            SHARED,
            &[b(B::MIXED), b(B::EXPERT_Q81), c(g.n)],
        ),
        (
            "expert_groups",
            GROUPS,
            &[
                live(V::GROUP_PLAN),
                live(V::JOIN_STRATEGY),
                live(V::JOIN_TABLE),
            ],
        ),
    ] {
        w.each(op, last, segment, operands)?;
    }
    let combine = |next: u32| {
        [
            live(V::ROUTED_OUTPUT),
            live(V::EXPERT_SLOTS),
            b(B::ROUTE_WEIGHTS),
            b(B::SHARED_OUTPUT),
            b(B::SHARED_SCALAR),
            b(B::RESIDUAL),
            b(B::INJECTION),
            b(B::OUTPUT),
            c(next),
            b(B::SCALES),
            b(B::NORMALIZED),
        ]
    };
    // PLE intervenes after layer 0: do not normalize the residual before
    // that writer. Other non-final layers fuse the next attention norm.
    w.once("combine", 0, EXPERTS, &combine(0))?;
    if last > 1 {
        w.stage("combine", 1, last - 1, 1, 1, EXPERTS, &combine(1))?;
    }
    if last > 0 {
        w.once("combine", last, EXPERTS, &combine(0))?;
    }
    w.once("hc_output", last, segment::HEAD, &read(0, 0)[2..])?;
    w.once(
        "mtp_prompt",
        last,
        segment::MTP,
        &[b(B::RESIDUAL), live(V::MTP_INPUT), live(V::MTP_RECORDS)],
    )?;
    for (segment, keys) in [
        (segment::JOIN, V::ROUTE_READBACK),
        (segment::WINDOW_JOIN, V::WINDOW_KEYS),
    ] {
        w.each(
            modelos_core::model::join::OPERATION,
            last,
            segment,
            &join(keys),
        )?;
    }
    w.finish(out)
}

/// E-9's reusable prompt-region buffers. Their capacity is independent of
/// an active batch's rows, including its final partial batch.
pub mod draft_buffer {
    pub const TOKENS: u32 = 0;
    pub const EMBEDDINGS: u32 = 1;
    pub const EMBEDDED: u32 = 2;
    pub const HIDDEN: u32 = 3;
    pub const PROJECTED: u32 = 4;
    pub const RESIDUAL: u32 = 5;
    pub const GATED: u32 = 6;
    pub const NORMALIZED: u32 = 7;
    pub const LOW: u32 = 8;
    pub const LOW_BF16: u32 = 9;
    pub const SCALES: u32 = 10;
    pub const MIXED: u32 = 11;
    pub const MIXED_F16: u32 = 12;
    pub const KEY: u32 = 13;
    pub const VALUE: u32 = 14;
    pub const QUANTIZED: u32 = 15;
    pub const IDENTITY: u32 = 16;
    pub const BOUNDS: u32 = 17;
}

/// Strata Prefill::draft_kv's Q8_0 path (E-9). The owner supplies exact
/// next-token/residual slices for each mtp::Batch, its four bound integers,
/// the drafter tensors via Places::weight, and retained MMQ fixup storage.
/// Select MTP_SETUP for the first batch only, MTP for every batch. This is
/// graph data for the OS composer, not another model-owned graph walker.
/// Without `include_cache` the graph stops at the E-9 input branches through
/// add_streams, before HC or KV writes: the full drafter supplies its own
/// injection-producing native HC after this prefix, and unused suffix buffers
/// may be bound away when the common Writer appends this fragment.
pub fn draft_prefix_graph(
    model: &Model<'_>,
    capacity: u32,
    units: u32,
    options: super::mtp::Options,
    include_cache: bool,
    out: &mut [u8],
) -> Result<usize> {
    use super::mtp::tensor as W;
    use draft_buffer as B;
    let g = model.geometry();
    let wide = g.n.checked_mul(g.hc).ok_or(Error::Invalid)?;
    let kv = g.kv_heads.checked_mul(g.head_dim).ok_or(Error::Invalid)?;
    let stream_rows = capacity.checked_mul(g.hc).ok_or(Error::Invalid)?;
    let quantized = super::mmq::q8_bytes(stream_rows, g.n).map_err(|_| Error::Invalid)?;
    let mut w = Builder::<7, 18, 16, 512>::new([
        capacity,
        g.n,
        g.hc,
        wide,
        g.lr,
        kv,
        u32::try_from(quantized).map_err(|_| Error::Capacity)?,
    ]);
    let (one, fact) = (Term::constant(1), Term::fact);
    let wide_row = |index, name, element, width| (index, name, element, [fact(0), width, one]);
    w.buffers(&[
        wide_row(B::TOKENS, "tokens", 4, one),
        wide_row(B::EMBEDDINGS, "embeddings", 4, fact(1)),
        wide_row(B::EMBEDDED, "embedded", 4, fact(1)),
        wide_row(B::HIDDEN, "hidden", 4, fact(3)),
        wide_row(B::PROJECTED, "projected", 4, fact(3)),
        wide_row(B::RESIDUAL, "residual", 4, fact(3)),
        wide_row(B::GATED, "gated", 4, fact(3)),
        wide_row(B::NORMALIZED, "normalized", 2, fact(3)),
        wide_row(B::LOW, "low", 4, fact(4)),
        wide_row(B::LOW_BF16, "low_bf16", 2, fact(4)),
        wide_row(B::SCALES, "scales", 4, fact(2)),
        wide_row(B::MIXED, "mixed", 4, fact(1)),
        wide_row(B::MIXED_F16, "mixed_f16", 2, fact(1)),
        wide_row(B::KEY, "key", 4, fact(5)),
        wide_row(B::VALUE, "value", 4, fact(5)),
        (B::QUANTIZED, "quantized", 1, [fact(6), one, one]),
        (B::IDENTITY, "identity", 4, [fact(0), fact(2), one]),
        (B::BOUNDS, "bounds", 4, [Term::constant(4), one, one]),
    ])?;
    let mtp = segment::MTP;
    w.ops(
        0,
        segment::MTP_SETUP,
        &[("mtp_identity", &[c(stream_rows), b(B::IDENTITY)])],
    )?;
    w.ops(
        0,
        mtp,
        &[
            (
                "mtp_inputs",
                &[
                    live(V::MTP_NEXT_TOKENS),
                    live(V::MTP_BOUNDS),
                    b(B::TOKENS),
                    b(B::BOUNDS),
                ],
            ),
            ("native_embedding", &[b(B::TOKENS), b(B::EMBEDDINGS)]),
        ],
    )?;
    let projection = |factor, columns, tensor, input, output| {
        [
            c(factor),
            c(columns),
            c(units),
            Operand::weight(tensor),
            b(input),
            b(output),
            b(B::QUANTIZED),
            b(B::BOUNDS),
            b(B::IDENTITY),
            live(V::MTP_MMQ_FIXUP),
        ]
    };
    let rms = |input, tensor, cols, factor, groups| {
        [
            b(input),
            Operand::weight(tensor),
            c(cols),
            c(factor),
            c(groups),
        ]
    };
    let (columns, factor, groups) = if options.hidden_per_stream {
        (g.n, g.hc, g.hc)
    } else {
        (wide, 1, 1)
    };
    w.ops(
        0,
        mtp,
        &[
            ("mtp_rms", &rms(B::EMBEDDINGS, W::EMBEDDING_NORM, g.n, 1, 1)),
            (
                "mtp_projection",
                &projection(1, g.n, W::EMBEDDING, B::EMBEDDINGS, B::EMBEDDED),
            ),
            ("mtp_hidden", &[live(V::MTP_RESIDUAL), b(B::HIDDEN)]),
            (
                "mtp_rms",
                &rms(B::HIDDEN, W::HIDDEN_NORM, columns, factor, groups),
            ),
            (
                "mtp_projection",
                &projection(g.hc, g.n, W::HIDDEN, B::HIDDEN, B::PROJECTED),
            ),
            (
                "mtp_add",
                &[b(B::PROJECTED), b(B::EMBEDDED), b(B::RESIDUAL)],
            ),
        ],
    )?;
    if !include_cache {
        return w.finish(out);
    }
    w.ops(
        0,
        mtp,
        &[
            (
                "mtp_hc",
                &[
                    b(B::RESIDUAL),
                    Operand::weight(W::HC_NORM),
                    Operand::weight(W::HC_DOWN),
                    Operand::weight(W::HC_UP),
                    b(B::SCALES),
                    b(B::NORMALIZED),
                    b(B::LOW),
                    b(B::LOW_BF16),
                    b(B::GATED),
                    b(B::MIXED),
                    b(B::MIXED_F16),
                ],
            ),
            (
                "mtp_projection",
                &projection(1, kv, W::KEY, B::MIXED, B::KEY),
            ),
            (
                "mtp_projection",
                &projection(1, kv, W::VALUE, B::MIXED, B::VALUE),
            ),
            (
                "mtp_rms",
                &rms(B::KEY, W::KEY_NORM, g.head_dim, g.kv_heads, 1),
            ),
            (
                "mtp_cache",
                &[b(B::KEY), b(B::VALUE), c(u32::from(options.rotate_cache))],
            ),
        ],
    )?;
    w.finish(out)
}

/// Per-layer native QSA frame. Raw index keys and the tail snapshot remain
/// retained through Commit; other layers must not reuse this frame meanwhile.
pub mod decode_qsa_buffer {
    pub const MIXED_QUANTIZED: u32 = 0;
    pub const MIXED_INTERLEAVED: u32 = 1;
    pub const INDEX_KEY: u32 = 2;
    pub const INDEX_QUERY: u32 = 3;
    pub const KEY: u32 = 4;
    pub const VALUE: u32 = 5;
    pub const QUERY_GATE: u32 = 6;
    pub const QUERY: u32 = 7;
    pub const SNAPSHOT: u32 = 8;
    pub const SCORES: u32 = 9;
    pub const IDS: u32 = 10;
    pub const SCRATCH: u32 = 11;
    pub const ATTENTION: u32 = 12;
    pub const GATED: u32 = 13;
    pub const GATED_QUANTIZED: u32 = 14;
    pub const GATED_INTERLEAVED: u32 = 15;
    pub const OUTPUT: u32 = 16;
}
/// Native QSA from the HC mixed rows through the original output projection.
/// Only mixed rows and published Step/position planes are external operands.
pub fn decode_qsa(model: &Model<'_>, layer: u32, out: &mut [u8]) -> Result<usize> {
    use decode_qsa_buffer::*;
    let g = model.geometry();
    let q = g.heads.checked_mul(g.head_dim).ok_or(Error::Capacity)?;
    let kv = g.kv_heads.checked_mul(g.head_dim).ok_or(Error::Capacity)?;
    let iq = g.idx_heads.checked_mul(g.idx_dim).ok_or(Error::Capacity)?;
    let cap = g.index_capacity().ok_or(Error::Capacity)?;
    let (block, width, pooled) = model.index_shape(layer / g.attention_interval)?;
    let tail = block
        .checked_sub(1)
        .and_then(|n| n.checked_mul(width))
        .ok_or(Error::Capacity)?;
    let scratch = super::native_qsa::attention_scratch_floats(g.heads, g.head_dim, cap)
        .map_err(|_| Error::Invalid)?;
    let mut w = Builder::<10, 17, 14, 1024>::new([
        g.n,
        g.idx_dim,
        iq,
        kv,
        q.checked_mul(2).ok_or(Error::Capacity)?,
        q,
        tail,
        pooled,
        cap,
        u32::try_from(scratch).map_err(|_| Error::Capacity)?,
    ]);
    w.buffers(&[
        quant(MIXED_QUANTIZED, "mixed_q81", g.n),
        inter(MIXED_INTERLEAVED, "mixed_il", g.n),
        row(INDEX_KEY, "index_key", 4, 1),
        row(INDEX_QUERY, "index_query", 4, 2),
        row(KEY, "key", 4, 3),
        row(VALUE, "value", 4, 3),
        row(QUERY_GATE, "query_gate", 4, 4),
        row(QUERY, "query", 4, 5),
        row(SNAPSHOT, "index_tail_snapshot", 4, 6),
        row(SCORES, "scores", 4, 7),
        row(IDS, "ids", 4, 8),
        row(SCRATCH, "partials", 4, 9),
        row(ATTENTION, "attention", 4, 5),
        row(GATED, "gated", 4, 5),
        quant(GATED_QUANTIZED, "gated_q81", q),
        inter(GATED_INTERLEAVED, "gated_il", q),
        row(OUTPUT, "output", 4, 0),
    ])?;
    let at = segment::ATTENTION;
    let mixed = live(V::GDN_MIXED);
    let args = (MIXED_QUANTIZED, MIXED_INTERLEAVED);
    quantize(&mut w, layer, at, mixed, args, g.n)?;
    w.ops(
        layer,
        at,
        &[
            ("native_qsa_index_projection", &[mixed, b(INDEX_KEY), c(23)]),
            (
                "native_qsa_index_projection",
                &[mixed, b(INDEX_QUERY), c(24)],
            ),
        ],
    )?;
    mmvq(&mut w, layer, at, args, (KEY, 18, 0))?;
    mmvq(&mut w, layer, at, args, (VALUE, 19, 0))?;
    w.ops(
        layer,
        at,
        &[(
            "native_qsa_kv",
            &[
                b(KEY),
                b(VALUE),
                live(V::QSA_INDEX_STEPS),
                live(V::QSA_KEY_POSITIONS),
            ],
        )],
    )?;
    mmvq(&mut w, layer, at, args, (QUERY_GATE, 17, 0))?;
    w.ops(
        layer,
        at,
        &[
            (
                "native_qsa_query",
                &[b(QUERY_GATE), live(V::QSA_QUERY_POSITIONS), b(QUERY)],
            ),
            (
                "native_qsa_index",
                &[
                    b(INDEX_KEY),
                    b(INDEX_QUERY),
                    live(V::QSA_INDEX_STEPS),
                    live(V::QSA_INDEX_POSITIONS),
                    b(SNAPSHOT),
                    b(SCORES),
                    b(IDS),
                ],
            ),
            (
                "native_qsa_attention",
                &[
                    b(QUERY),
                    b(QUERY_GATE),
                    live(V::QSA_INDEX_STEPS),
                    b(IDS),
                    b(SCRATCH),
                    b(ATTENTION),
                    b(GATED),
                ],
            ),
        ],
    )?;
    let args = (GATED_QUANTIZED, GATED_INTERLEAVED);
    quantize(&mut w, layer, at, b(GATED), args, q)?;
    mmvq(&mut w, layer, at, args, (OUTPUT, 20, 0))?;
    w.finish(out)
}

/// A native head's frame, separate from the retained final residuals.
pub mod decode_head_buffer {
    pub const LOW: u32 = 0;
    pub const SCALES: u32 = 1;
    pub const MIXED: u32 = 2;
    pub const SCRATCH: u32 = 3;
    pub const QUANTIZED: u32 = 4;
    pub const INTERLEAVED: u32 = 5;
    pub const LOGITS: u32 = 6;
    pub const IDS: u32 = 7;
}

/// Original final mixer, native head projection and greedy pick. Row
/// selection comes from the Image's original-library MMVQ binding.
pub fn decode_head(model: &Model<'_>, out: &mut [u8]) -> Result<usize> {
    use super::native_head::Tensor;
    use decode_head_buffer::*;
    let weights = model.prompt().weights();
    let g = model.geometry();
    let head = weights
        .head_tensor(Tensor::Full)
        .map_err(|_| Error::Invalid)?;
    let role = weights
        .head_global(Tensor::Full)
        .map_err(|_| Error::Invalid)?;
    let scratch =
        g.lr.checked_add(g.hc)
            .and_then(|n| n.checked_mul(2))
            .and_then(|n| n.checked_add(1))
            .and_then(|n| n.checked_mul(g.hc))
            .ok_or(Error::Capacity)?;
    let mut w = Builder::<5, 8, 5, 256>::new([g.lr, g.hc, g.n, scratch, head.ne1]);
    w.buffers(&[
        row(LOW, "head_low", 4, 0),
        row(SCALES, "head_scales", 4, 1),
        row(MIXED, "head_mixed", 4, 2),
        row(SCRATCH, "head_partials", 4, 3),
        quant(QUANTIZED, "head_q81", g.n),
        inter(INTERLEAVED, "head_interleaved", g.n),
        row(LOGITS, "head_logits", 4, 4),
        (
            IDS,
            "head_ids",
            4,
            [Term::rows(), Term::constant(1), Term::constant(1)],
        ),
    ])?;
    // The single-row vocabulary operation is a no-op, as in Strata's head.
    let at = segment::HEAD;
    let args = (QUANTIZED, INTERLEAVED);
    w.ops(
        0,
        at,
        &[(
            "native_head_mix",
            &[
                live(V::MTP_RESIDUAL),
                b(LOW),
                b(SCALES),
                b(MIXED),
                b(SCRATCH),
            ],
        )],
    )?;
    quantize(&mut w, 0, at, b(MIXED), args, g.n)?;
    mmvq(&mut w, 0, at, args, (LOGITS, role, 1))?;
    w.ops(
        0,
        at,
        &[("native_greedy", &[b(LOGITS), b(IDS), c(head.ne1)])],
    )?;
    w.finish(out)
}
