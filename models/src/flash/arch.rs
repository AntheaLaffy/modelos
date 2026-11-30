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
use super::Model;
use modelos_core::model::graph::{Operand, ShapeClassId, Term};
use modelos_core::{Error, Result};

/// Bytes a Flash graph takes, with room to grow.
pub const GRAPH_BYTES: usize = 16 << 10;
/// Revision of the Flash graph contract retained by the shared compiler.
pub const EXECUTION_GRAPH_VERSION: u64 = 1;
/// Revision of the Flash Live/weight vocabulary consumed by that graph.
pub const EXECUTION_VOCABULARY_ABI: u32 = 1;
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
}

/// The recurrence and attention scratch, which Strata sizes once (64 MiB).
const SCRATCH_BYTES: u32 = 64 << 20;
/// A GDN chunk's workspace a head: two 32x32 blocks and 32 values.
const CHUNK_WORDS: u32 = 2 * 32 * 32 + 32;

type Writer = modelos_core::model::graph::Writer<{ fact::COUNT }, 48, 22, 2048>;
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
    /// Original device count/order/place and fenced integer metadata readback.
    pub const JOIN_ROWS: u32 = 10;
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

/// The input segment of a decode window, composed without a window template.
/// `max_rows` is the deployment's window capacity, independently of this
/// round's rows and of the shapes present in a reference capture.
pub fn decode_inputs(model: &Model<'_>, max_rows: u32, out: &mut [u8]) -> Result<usize> {
    decode_prelude_graph(model, max_rows, false, false, out)
}

/// Decode's input copies, native embedding and stream broadcast. The two
/// compute stages name original kernels in the registered Image vocabulary.
pub fn decode_prelude(model: &Model<'_>, max_rows: u32, out: &mut [u8]) -> Result<usize> {
    decode_prelude_graph(model, max_rows, true, false, out)
}

/// Initial native decode half: inputs, embedding, broadcast, then the first
/// attention HC read. Later halves will fold their preceding write.
pub fn decode_attention_read(model: &Model<'_>, max_rows: u32, out: &mut [u8]) -> Result<usize> {
    decode_prelude_graph(model, max_rows, true, true, out)
}

fn decode_prelude_graph(
    model: &Model<'_>,
    max_rows: u32,
    embedding: bool,
    hc: bool,
    out: &mut [u8],
) -> Result<usize> {
    let g = model
        .prompt()
        .weights()
        .geometry()
        .map_err(|_| Error::Invalid)?;
    let heads = g
        .heads
        .checked_add(g.kv_heads)
        .and_then(|n| n.checked_add(g.idx_heads))
        .ok_or(Error::Invalid)?;
    if max_rows == 0 || heads == 0 {
        return Err(Error::Invalid);
    }
    let mut w =
        modelos_core::model::graph::Writer::<4, 10, 6, 256>::new([max_rows, heads, g.n, g.hc]);
    let one = Term::constant(1);
    w.buffer(window_input::TOKENS, "tokens", 4, [Term::rows(), one, one])?;
    w.buffer(
        window_input::STEPS,
        "steps",
        4,
        [Term::rows(), Term::constant(4), one],
    )?;
    w.buffer(
        window_input::POSITIONS,
        "positions",
        4,
        [Term::fact(0), Term::fact(1), one],
    )?;
    for (destination, source) in [
        (
            window_input::TOKENS,
            super::vocabulary::NATIVE_WINDOW_TOKENS,
        ),
        (window_input::STEPS, super::vocabulary::NATIVE_WINDOW_STEPS),
        (
            window_input::POSITIONS,
            super::vocabulary::NATIVE_WINDOW_POSITIONS,
        ),
    ] {
        w.stage(
            "mapped_i32",
            0,
            0,
            0,
            0,
            segment::PRELUDE,
            &[
                Operand {
                    kind: Operand::LIVE,
                    index: source,
                },
                b(destination),
            ],
        )?;
    }
    if embedding {
        w.buffer(
            window_input::EMBEDDINGS,
            "embeddings",
            4,
            [Term::rows(), Term::fact(2), one],
        )?;
        w.buffer(
            window_input::RESIDUAL,
            "residual",
            4,
            [Term::rows(), Term::fact(2), Term::fact(3)],
        )?;
        w.stage(
            "native_embedding",
            0,
            0,
            0,
            0,
            segment::PRELUDE,
            &[b(window_input::TOKENS), b(window_input::EMBEDDINGS)],
        )?;
        w.stage(
            "broadcast_streams",
            0,
            0,
            0,
            0,
            segment::PRELUDE,
            &[b(window_input::EMBEDDINGS), b(window_input::RESIDUAL)],
        )?;
    }
    if hc {
        let width =
            g.lr.checked_add(g.hc)
                .and_then(|n| n.checked_mul(2))
                .and_then(|n| n.checked_add(1))
                .and_then(|n| n.checked_mul(g.hc))
                .ok_or(Error::Capacity)?;
        for (index, name, columns) in [
            (5, "hc_low", g.lr),
            (6, "hc_scales", g.hc),
            (7, "hc_injection", g.hc),
            (8, "hc_mixed", g.n),
            (9, "hc_partials", width),
        ] {
            w.buffer(index, name, 4, [Term::rows(), Term::constant(columns), one])?;
        }
        w.stage(
            "native_hc",
            0,
            0,
            0,
            0,
            segment::PRELUDE,
            &[
                c(0),
                c(0),
                b(window_input::RESIDUAL),
                b(5),
                b(6),
                b(7),
                b(8),
                b(9),
            ],
        )?;
    }
    w.finish(out)
}

/// Original native Q8 attention over the selected cache and index ids. The
/// four launches share one recorder and undo V's rotation before the gate.
pub fn decode_qsa_attention(model: &Model<'_>, layer: u32, out: &mut [u8]) -> Result<usize> {
    let g = model
        .prompt()
        .weights()
        .geometry()
        .map_err(|_| Error::Invalid)?;
    if layer >= g.layers
        || g.attention_interval < 2
        || layer % g.attention_interval != g.attention_interval - 1
    {
        return Err(Error::Invalid);
    }
    let capacity = g.idx_top_k.checked_add(3).ok_or(Error::Capacity)?;
    let scratch = super::native_qsa::attention_scratch_floats(g.heads, g.head_dim, capacity)
        .map_err(|_| Error::Invalid)?;
    let mut w = modelos_core::model::graph::Writer::<3, 3, 1, 128>::new([
        g.heads,
        g.head_dim,
        u32::try_from(scratch).map_err(|_| Error::Capacity)?,
    ]);
    w.buffer(
        0,
        "attention_partials",
        4,
        [Term::rows(), Term::fact(2), Term::constant(1)],
    )?;
    w.buffer(
        1,
        "attention",
        4,
        [Term::rows(), Term::fact(0), Term::fact(1)],
    )?;
    w.buffer(2, "gated", 4, [Term::rows(), Term::fact(0), Term::fact(1)])?;
    let live = |index| Operand {
        kind: Operand::LIVE,
        index,
    };
    w.stage(
        "native_qsa_attention",
        layer,
        layer,
        0,
        0,
        segment::ATTENTION,
        &[
            live(super::vocabulary::QSA_QUERY),
            live(super::vocabulary::QSA_QUERY_GATE),
            live(super::vocabulary::QSA_INDEX_STEPS),
            live(super::vocabulary::QSA_IDS),
            b(0),
            b(1),
            b(2),
        ],
    )?;
    w.finish(out)
}

/// Native Q8 cache append and query preparation, after their projections.
/// Position planes and the four-word Steps are owner-published Live operands.
pub fn decode_qsa_prepare(model: &Model<'_>, layer: u32, out: &mut [u8]) -> Result<usize> {
    let g = model
        .prompt()
        .weights()
        .geometry()
        .map_err(|_| Error::Invalid)?;
    if layer >= g.layers
        || g.attention_interval < 2
        || layer % g.attention_interval != g.attention_interval - 1
    {
        return Err(Error::Invalid);
    }
    let mut w = modelos_core::model::graph::Writer::<2, 1, 2, 128>::new([g.heads, g.head_dim]);
    w.buffer(0, "query", 4, [Term::rows(), Term::fact(0), Term::fact(1)])?;
    let live = |index| Operand {
        kind: Operand::LIVE,
        index,
    };
    w.stage(
        "native_qsa_kv",
        layer,
        layer,
        0,
        0,
        segment::ATTENTION,
        &[
            live(super::vocabulary::QSA_KEY),
            live(super::vocabulary::QSA_VALUE),
            live(super::vocabulary::QSA_INDEX_STEPS),
            live(super::vocabulary::QSA_KEY_POSITIONS),
        ],
    )?;
    w.stage(
        "native_qsa_query",
        layer,
        layer,
        0,
        0,
        segment::ATTENTION,
        &[
            live(super::vocabulary::QSA_QUERY_GATE),
            live(super::vocabulary::QSA_QUERY_POSITIONS),
            b(0),
        ],
    )?;
    w.finish(out)
}

/// Native QSA index phase. The owner retains the raw index keys and this
/// layer's frame through Commit; query normalization updates its Live product.
pub fn decode_qsa_index(model: &Model<'_>, layer: u32, out: &mut [u8]) -> Result<usize> {
    let g = model
        .prompt()
        .weights()
        .geometry()
        .map_err(|_| Error::Invalid)?;
    if layer >= g.layers
        || g.attention_interval < 2
        || layer % g.attention_interval != g.attention_interval - 1
    {
        return Err(Error::Invalid);
    }
    let (block, width, pooled) = model.index_shape(layer / g.attention_interval)?;
    let tail = block
        .checked_sub(1)
        .and_then(|n| n.checked_mul(width))
        .ok_or(Error::Capacity)?;
    let capacity = g.idx_top_k.checked_add(3).ok_or(Error::Capacity)?;
    let mut w = modelos_core::model::graph::Writer::<3, 3, 1, 128>::new([tail, pooled, capacity]);
    let one = Term::constant(1);
    w.buffer(
        0,
        "index_tail_snapshot",
        4,
        [Term::rows(), Term::fact(0), one],
    )?;
    w.buffer(1, "index_scores", 4, [Term::rows(), Term::fact(1), one])?;
    w.buffer(2, "index_ids", 4, [Term::rows(), Term::fact(2), one])?;
    let live = |index| Operand {
        kind: Operand::LIVE,
        index,
    };
    w.stage(
        "native_qsa_index",
        layer,
        layer,
        0,
        0,
        segment::ATTENTION,
        &[
            live(super::vocabulary::QSA_INDEX_KEY),
            live(super::vocabulary::QSA_INDEX_QUERY),
            live(super::vocabulary::QSA_INDEX_STEPS),
            live(super::vocabulary::QSA_INDEX_POSITIONS),
            b(0),
            b(1),
            b(2),
        ],
    )?;
    w.finish(out)
}

/// Native verifier GDN suffix, with projection inputs supplied as retained
/// Live views. The complete decode graph will connect its native projections
/// to these operands; no capture template participates in this slice.
pub fn decode_gdn_suffix(
    model: &Model<'_>,
    layer: u32,
    self_commit: bool,
    out: &mut [u8],
) -> Result<usize> {
    let g = model
        .prompt()
        .weights()
        .geometry()
        .map_err(|_| Error::Invalid)?;
    if layer >= g.layers
        || g.attention_interval < 2
        || layer % g.attention_interval == g.attention_interval - 1
    {
        return Err(Error::Invalid);
    }
    let channels =
        g.hk.checked_mul(g.s)
            .and_then(|n| n.checked_mul(2))
            .and_then(|n| n.checked_add(g.zv))
            .ok_or(Error::Capacity)?;
    let mut w = modelos_core::model::graph::Writer::<3, 4, 1, 128>::new([channels, g.hv, g.zv]);
    let one = Term::constant(1);
    for (i, name, fact) in [
        (0, "convolved", 0),
        (1, "gate", 1),
        (2, "beta", 1),
        (3, "value", 2),
    ] {
        w.buffer(i, name, 4, [Term::rows(), Term::fact(fact), one])?;
    }
    let live = |index| Operand {
        kind: Operand::LIVE,
        index,
    };
    w.stage(
        "native_gdn",
        layer,
        layer,
        0,
        0,
        segment::ATTENTION,
        &[
            live(super::vocabulary::GDN_MIXED),
            live(super::vocabulary::GDN_QKV),
            live(super::vocabulary::GDN_Z),
            if self_commit {
                live(super::vocabulary::GDN_KEEP)
            } else {
                c(0)
            },
            b(0),
            b(1),
            b(2),
            b(3),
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
    let g = model
        .prompt()
        .weights()
        .geometry()
        .map_err(|_| Error::Invalid)?;
    if layer >= g.layers
        || g.attention_interval < 2
        || layer % g.attention_interval == g.attention_interval - 1
        || g.n == 0
        || g.n % 32 != 0
        || g.zv == 0
        || g.zv % 32 != 0
    {
        return Err(Error::Invalid);
    }
    let channels =
        g.hk.checked_mul(g.s)
            .and_then(|n| n.checked_mul(2))
            .and_then(|n| n.checked_add(g.zv))
            .ok_or(Error::Capacity)?;
    let mut w =
        modelos_core::model::graph::Writer::<4, 11, 10, 512>::new([g.n, channels, g.hv, g.zv]);
    let one = Term::constant(1);
    w.buffer(
        MIXED_QUANTIZED,
        "mixed_q81",
        36,
        [Term::rows(), Term::constant(g.n / 32), one],
    )?;
    // Source cp is 2/4/8. Reserve the source maximum for a reusable frame;
    // the operation writes only the active cp, with no capture geometry.
    w.buffer(
        MIXED_INTERLEAVED,
        "mixed_il",
        68,
        [Term::constant(g.n / 32), Term::constant(8), one],
    )?;
    for (index, name, fact) in [
        (QKV, "qkv", 1),
        (Z, "z", 3),
        (CONVOLVED, "convolved", 1),
        (GATE, "gate", 2),
        (BETA, "beta", 2),
        (VALUE, "value", 3),
    ] {
        w.buffer(index, name, 4, [Term::rows(), Term::fact(fact), one])?;
    }
    w.buffer(
        VALUE_QUANTIZED,
        "value_q81",
        36,
        [Term::rows(), Term::constant(g.zv / 32), one],
    )?;
    w.buffer(
        VALUE_INTERLEAVED,
        "value_il",
        68,
        [Term::constant(g.zv / 32), Term::constant(8), one],
    )?;
    w.buffer(OUTPUT, "output", 4, [Term::rows(), Term::fact(0), one])?;
    let live = |index| Operand {
        kind: Operand::LIVE,
        index,
    };
    let mut stage =
        |op, args: &[Operand]| w.stage(op, layer, layer, 0, 0, segment::ATTENTION, args);
    stage(
        "native_quantize",
        &[
            live(super::vocabulary::GDN_MIXED),
            b(MIXED_QUANTIZED),
            c(g.n),
        ],
    )?;
    stage(
        "native_interleave",
        &[b(MIXED_QUANTIZED), b(MIXED_INTERLEAVED), c(g.n)],
    )?;
    stage(
        "native_mmvq",
        &[b(MIXED_QUANTIZED), b(MIXED_INTERLEAVED), b(QKV), c(8), c(0)],
    )?;
    let mut gdn = [
        live(super::vocabulary::GDN_MIXED),
        b(QKV),
        b(Z),
        if self_commit {
            live(super::vocabulary::GDN_KEEP)
        } else {
            c(0)
        },
        b(CONVOLVED),
        b(GATE),
        b(BETA),
        b(VALUE),
        c(0),
    ];
    // Verifier::record_window's ordinary dependency order: QKV, convolution,
    // alpha/beta, Z, recurrence. Separate phases let the graph express it.
    stage("native_gdn_phase", &gdn)?;
    gdn[8] = c(1);
    stage("native_gdn_phase", &gdn)?;
    stage(
        "native_mmvq",
        &[b(MIXED_QUANTIZED), b(MIXED_INTERLEAVED), b(Z), c(9), c(0)],
    )?;
    gdn[8] = c(2);
    stage("native_gdn_phase", &gdn)?;
    stage("native_quantize", &[b(VALUE), b(VALUE_QUANTIZED), c(g.zv)])?;
    stage(
        "native_interleave",
        &[b(VALUE_QUANTIZED), b(VALUE_INTERLEAVED), c(g.zv)],
    )?;
    stage(
        "native_mmvq",
        &[
            b(VALUE_QUANTIZED),
            b(VALUE_INTERLEAVED),
            b(OUTPUT),
            c(10),
            c(0),
        ],
    )?;
    w.finish(out)
}

/// Flash's prompt pass so far, for the Image's geometry and state schema,
/// into `out`; returns the graph's bytes.
pub fn prompt_pass(model: &Model<'_>, out: &mut [u8]) -> Result<usize> {
    let g = model
        .prompt()
        .weights()
        .geometry()
        .map_err(|_| Error::Invalid)?;
    if g.layers == 0 || g.attention_interval < 2 || g.attention_interval > 32 {
        return Err(Error::Invalid);
    }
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
        g.idx_top_k.checked_add(3).ok_or(Error::Invalid)?,
        g.experts,
        g.top_k,
        g.ff,
    ]);
    let one = Term::constant(1);
    let rows = Term::rows();
    let f = Term::fact;
    use buffer as B;
    w.buffer(B::RESIDUAL, "residual", 4, [rows, f(fact::WIDE), one])?;
    w.buffer(B::SCALES, "scales", 4, [rows, f(fact::STREAMS), one])?;
    w.buffer(B::NORMALIZED, "normalized", 2, [rows, f(fact::WIDE), one])?;
    w.buffer(B::LOW_RANK, "low_rank", 4, [rows, f(fact::LOW_RANK), one])?;
    w.buffer(
        B::LOW_RANK_BF16,
        "low_rank_bf16",
        2,
        [rows, f(fact::LOW_RANK), one],
    )?;
    w.buffer(B::GATED, "gated", 4, [rows, f(fact::WIDE), one])?;
    w.buffer(B::MIXED, "mixed", 4, [rows, f(fact::HIDDEN), one])?;
    w.buffer(B::MIXED_BF16, "mixed_bf16", 2, [rows, f(fact::HIDDEN), one])?;
    w.buffer(B::MIXED_F16, "mixed_f16", 2, [rows, f(fact::HIDDEN), one])?;
    w.buffer(B::MIXED_LOW, "mixed_low", 2, [rows, f(fact::HIDDEN), one])?;
    w.buffer(B::INJECTION, "injection", 4, [rows, Term::constant(8), one])?;
    w.buffer(B::QKV, "qkv", 4, [rows, f(fact::CHANNELS), one])?;
    w.buffer(B::Z, "z", 4, [rows, f(fact::VALUE), one])?;
    w.buffer(B::AB, "ab", 4, [rows, f(fact::HEADS2), one])?;
    w.buffer(B::GATE, "gate", 4, [rows, f(fact::HEADS), one])?;
    w.buffer(B::BETA, "beta", 4, [rows, f(fact::HEADS), one])?;
    w.buffer(B::CONVOLVED, "convolved", 4, [rows, f(fact::CHANNELS), one])?;
    w.buffer(B::VALUE, "value", 4, [rows, f(fact::VALUE), one])?;
    w.buffer(B::VALUE_F16, "value_f16", 2, [rows, f(fact::VALUE), one])?;
    w.buffer(B::OUTPUT, "output", 4, [rows, f(fact::HIDDEN), one])?;
    w.buffer(B::SCRATCH, "scratch", SCRATCH_BYTES, [one, one, one])?;
    w.buffer(
        B::CHUNKS,
        "chunks",
        4,
        [
            Term::blocks(32),
            f(fact::HEADS),
            Term::constant(CHUNK_WORDS),
        ],
    )?;
    w.buffer(B::KEYS, "keys", 4, [rows, f(fact::KV), one])?;
    w.buffer(B::VALUES, "values", 4, [rows, f(fact::KV), one])?;
    w.buffer(B::QUERY_GATE, "query_gate", 4, [rows, f(fact::QUERY2), one])?;
    w.buffer(B::QUERY, "query", 4, [rows, f(fact::QUERY), one])?;
    w.buffer(B::INDEX_KEY, "index_key", 4, [rows, f(fact::INDEX), one])?;
    w.buffer(
        B::INDEX_QUERY,
        "index_query",
        4,
        [rows, f(fact::INDEX_QUERY), one],
    )?;
    w.buffer(
        B::SCORES,
        "scores",
        4,
        [Term::constant(256), f(fact::POOLED), one],
    )?;
    w.buffer(B::IDS, "ids", 4, [rows, f(fact::SELECTED), one])?;
    w.buffer(B::ATTENTION, "attention", 4, [rows, f(fact::QUERY), one])?;
    w.buffer(
        B::ATTENTION_F16,
        "attention_f16",
        2,
        [rows, f(fact::QUERY), one],
    )?;
    w.buffer(B::LOGITS, "logits", 4, [rows, f(fact::EXPERTS), one])?;
    w.buffer(B::ROUTE_IDS, "route_ids", 4, [rows, f(fact::TOP_K), one])?;
    w.buffer(
        B::ROUTE_WEIGHTS,
        "route_weights",
        4,
        [rows, f(fact::TOP_K), one],
    )?;
    w.buffer(B::SHARED_GATE, "shared_gate", 4, [rows, f(fact::FF), one])?;
    w.buffer(B::SHARED_UP, "shared_up", 4, [rows, f(fact::FF), one])?;
    w.buffer(
        B::SHARED_HIDDEN,
        "shared_hidden",
        2,
        [rows, f(fact::FF), one],
    )?;
    w.buffer(
        B::SHARED_OUTPUT,
        "shared_output",
        4,
        [rows, f(fact::HIDDEN), one],
    )?;
    w.buffer(B::SHARED_SCALAR, "shared_scalar", 4, [rows, one, one])?;
    w.buffer(B::EMBEDDINGS, "embeddings", 4, [rows, f(fact::HIDDEN), one])?;
    w.buffer(B::PLE_KEY, "ple_key", 4, [rows, f(fact::WIDE), one])?;
    w.buffer(B::PLE_QUERY, "ple_query", 4, [rows, f(fact::WIDE), one])?;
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
    use segment::{ATTENTION, EXPERTS, GROUPS, INPUT, PRELUDE, ROUTE, SHARED};
    w.stage(
        "embedding",
        0,
        0,
        0,
        0,
        PRELUDE,
        &[b(B::EMBEDDINGS), b(B::RESIDUAL)],
    )?;
    w.stage(
        "ple",
        1,
        1,
        0,
        0,
        ATTENTION,
        &[
            Operand {
                kind: Operand::LIVE,
                index: super::vocabulary::PLE_INPUT,
            },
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
    w.stage("hc_read", 0, 0, 0, 0, ATTENTION, &read(0, 0))?;
    if last > 0 {
        w.stage("hc_read", 1, 1, 0, 0, ATTENTION, &read(0, 0))?;
    }
    if last > 1 {
        w.stage("hc_read", 2, last, 1, 1, ATTENTION, &read(0, 1))?;
    }
    w.stage(
        "gdn",
        0,
        last,
        every,
        gdn,
        ATTENTION,
        &[
            b(B::MIXED_BF16),
            b(B::MIXED_LOW),
            b(B::MIXED_F16),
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
            b(B::MIXED_F16),
            b(B::MIXED_BF16),
            b(B::MIXED_LOW),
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
    w.stage(
        "hc_write",
        0,
        last,
        1,
        1,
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
    w.stage("hc_read", 0, last, 1, 1, ROUTE, &read(1, 1))?;
    w.stage(
        "router",
        0,
        last,
        1,
        1,
        ROUTE,
        &[
            b(B::MIXED_BF16),
            b(B::MIXED_LOW),
            b(B::LOGITS),
            b(B::ROUTE_IDS),
            b(B::ROUTE_WEIGHTS),
        ],
    )?;
    w.stage(
        "route_readback",
        0,
        last,
        1,
        1,
        ROUTE,
        &[
            b(B::ROUTE_IDS),
            Operand {
                kind: Operand::LIVE,
                index: super::vocabulary::ROUTE_READBACK,
            },
        ],
    )?;
    w.stage(
        "expert_input_readback",
        0,
        last,
        1,
        1,
        INPUT,
        &[
            b(B::MIXED),
            Operand {
                kind: Operand::LIVE,
                index: super::vocabulary::EXPERT_INPUT,
            },
        ],
    )?;
    w.stage(
        "shared",
        0,
        last,
        1,
        1,
        SHARED,
        &[
            b(B::MIXED),
            b(B::MIXED_F16),
            b(B::SHARED_GATE),
            b(B::SHARED_UP),
            b(B::SHARED_HIDDEN),
            b(B::SHARED_OUTPUT),
            b(B::SHARED_SCALAR),
            b(B::SCRATCH),
        ],
    )?;
    w.stage(
        "expert_groups",
        0,
        last,
        1,
        1,
        GROUPS,
        &[
            Operand {
                kind: Operand::LIVE,
                index: super::vocabulary::GROUP_PLAN,
            },
            Operand {
                kind: Operand::LIVE,
                index: super::vocabulary::JOIN_STRATEGY,
            },
            Operand {
                kind: Operand::LIVE,
                index: super::vocabulary::JOIN_TABLE,
            },
        ],
    )?;
    let combine = |next: u32| {
        [
            Operand {
                kind: Operand::LIVE,
                index: super::vocabulary::ROUTED_OUTPUT,
            },
            Operand {
                kind: Operand::LIVE,
                index: super::vocabulary::EXPERT_SLOTS,
            },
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
    w.stage("combine", 0, 0, 0, 0, EXPERTS, &combine(0))?;
    if last > 1 {
        w.stage("combine", 1, last - 1, 1, 1, EXPERTS, &combine(1))?;
    }
    if last > 0 {
        w.stage("combine", last, last, 0, 0, EXPERTS, &combine(0))?;
    }
    w.stage(
        "hc_output",
        last,
        last,
        0,
        0,
        segment::HEAD,
        &read(0, 0)[2..],
    )?;
    w.stage(
        "mtp_prompt",
        last,
        last,
        0,
        0,
        segment::MTP,
        &[
            b(B::RESIDUAL),
            Operand {
                kind: Operand::LIVE,
                index: super::vocabulary::MTP_INPUT,
            },
            Operand {
                kind: Operand::LIVE,
                index: super::vocabulary::MTP_RECORDS,
            },
        ],
    )?;
    w.stage(
        modelos_core::model::join::OPERATION,
        0,
        last,
        1,
        1,
        segment::JOIN,
        &[
            c(EXPERT_GROUP),
            Operand {
                kind: Operand::LIVE,
                index: super::vocabulary::ROUTE_READBACK,
            },
            Operand {
                kind: Operand::LIVE,
                index: super::vocabulary::JOIN_STRATEGY,
            },
            Operand {
                kind: Operand::LIVE,
                index: super::vocabulary::JOIN_TABLE,
            },
            Operand {
                kind: Operand::FACT,
                index: fact::TOP_K,
            },
            Operand {
                kind: Operand::FACT,
                index: fact::EXPERTS,
            },
        ],
    )?;
    {
        use super::vocabulary as V;
        let live = |index| Operand {
            kind: Operand::LIVE,
            index,
        };
        w.stage(
            "join_rows",
            0,
            last,
            1,
            1,
            segment::JOIN_ROWS,
            &[
                b(B::ROUTE_IDS),
                live(V::JOIN_SEED),
                live(V::JOIN_WORKSPACE),
                live(V::JOIN_DEVICE_COUNTS),
                live(V::JOIN_DEVICE_SLOTS),
                live(V::JOIN_DEVICE_SOURCE),
                live(V::JOIN_DEVICE_BOUNDS),
                live(V::JOIN_COUNTS),
                live(V::JOIN_SLOTS),
                live(V::JOIN_SOURCE),
                live(V::JOIN_BOUNDS),
                live(V::JOIN_ORDER),
                live(V::JOIN_TABLE),
            ],
        )?;
    }
    w.stage(
        modelos_core::model::join::OPERATION,
        0,
        last,
        1,
        1,
        segment::WINDOW_JOIN,
        &[
            c(EXPERT_GROUP),
            Operand {
                kind: Operand::LIVE,
                index: super::vocabulary::WINDOW_KEYS,
            },
            Operand {
                kind: Operand::LIVE,
                index: super::vocabulary::JOIN_STRATEGY,
            },
            Operand {
                kind: Operand::LIVE,
                index: super::vocabulary::JOIN_TABLE,
            },
            Operand {
                kind: Operand::FACT,
                index: fact::TOP_K,
            },
            Operand {
                kind: Operand::FACT,
                index: fact::EXPERTS,
            },
        ],
    )?;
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
pub fn draft_kv(
    model: &Model<'_>,
    capacity: u32,
    units: u32,
    options: super::mtp::Options,
    out: &mut [u8],
) -> Result<usize> {
    draft_prefix_graph(model, capacity, units, options, true, out)
}

/// The same E-9 input branches through add_streams, before HC or KV writes.
/// The full drafter supplies its own injection-producing native HC after
/// this prefix. Buffer/fact roles stay identical to draft_kv; unused suffix
/// buffers may be bound away when the common Writer appends this fragment.
pub fn draft_inputs(
    model: &Model<'_>,
    capacity: u32,
    units: u32,
    options: super::mtp::Options,
    out: &mut [u8],
) -> Result<usize> {
    draft_prefix_graph(model, capacity, units, options, false, out)
}

fn draft_prefix_graph(
    model: &Model<'_>,
    capacity: u32,
    units: u32,
    options: super::mtp::Options,
    include_cache: bool,
    out: &mut [u8],
) -> Result<usize> {
    use super::{mtp::tensor as W, vocabulary as V};
    use draft_buffer as B;
    let g = model
        .prompt()
        .weights()
        .geometry()
        .map_err(|_| Error::Invalid)?;
    if capacity == 0 || capacity > model.prompt().chunk() || units == 0 {
        return Err(Error::Invalid);
    }
    let wide = g.n.checked_mul(g.hc).ok_or(Error::Invalid)?;
    let kv = g.kv_heads.checked_mul(g.head_dim).ok_or(Error::Invalid)?;
    let stream_rows = capacity.checked_mul(g.hc).ok_or(Error::Invalid)?;
    let quantized = super::mmq::q8_bytes(stream_rows, g.n).map_err(|_| Error::Invalid)?;
    let mut w = modelos_core::model::graph::Writer::<7, 18, 16, 512>::new([
        capacity,
        g.n,
        g.hc,
        wide,
        g.lr,
        kv,
        u32::try_from(quantized).map_err(|_| Error::Capacity)?,
    ]);
    let one = Term::constant(1);
    for (index, name, element, width) in [
        (B::TOKENS, "tokens", 4, one),
        (B::EMBEDDINGS, "embeddings", 4, Term::fact(1)),
        (B::EMBEDDED, "embedded", 4, Term::fact(1)),
        (B::HIDDEN, "hidden", 4, Term::fact(3)),
        (B::PROJECTED, "projected", 4, Term::fact(3)),
        (B::RESIDUAL, "residual", 4, Term::fact(3)),
        (B::GATED, "gated", 4, Term::fact(3)),
        (B::NORMALIZED, "normalized", 2, Term::fact(3)),
        (B::LOW, "low", 4, Term::fact(4)),
        (B::LOW_BF16, "low_bf16", 2, Term::fact(4)),
        (B::SCALES, "scales", 4, Term::fact(2)),
        (B::MIXED, "mixed", 4, Term::fact(1)),
        (B::MIXED_F16, "mixed_f16", 2, Term::fact(1)),
        (B::KEY, "key", 4, Term::fact(5)),
        (B::VALUE, "value", 4, Term::fact(5)),
    ] {
        w.buffer(index, name, element, [Term::fact(0), width, one])?;
    }
    w.buffer(B::QUANTIZED, "quantized", 1, [Term::fact(6), one, one])?;
    w.buffer(
        B::IDENTITY,
        "identity",
        4,
        [Term::fact(0), Term::fact(2), one],
    )?;
    w.buffer(B::BOUNDS, "bounds", 4, [Term::constant(4), one, one])?;
    let live = |index| Operand {
        kind: Operand::LIVE,
        index,
    };
    let weight = |index| Operand {
        kind: Operand::WEIGHT,
        index,
    };
    w.stage(
        "mtp_identity",
        0,
        0,
        0,
        0,
        segment::MTP_SETUP,
        &[c(stream_rows), b(B::IDENTITY)],
    )?;
    w.stage(
        "mtp_inputs",
        0,
        0,
        0,
        0,
        segment::MTP,
        &[
            live(V::MTP_NEXT_TOKENS),
            live(V::MTP_BOUNDS),
            b(B::TOKENS),
            b(B::BOUNDS),
        ],
    )?;
    w.stage(
        "native_embedding",
        0,
        0,
        0,
        0,
        segment::MTP,
        &[b(B::TOKENS), b(B::EMBEDDINGS)],
    )?;
    let projection = |factor, columns, tensor, input, output| {
        [
            c(factor),
            c(columns),
            c(units),
            weight(tensor),
            b(input),
            b(output),
            b(B::QUANTIZED),
            b(B::BOUNDS),
            b(B::IDENTITY),
            live(V::MTP_MMQ_FIXUP),
        ]
    };
    let rms = |input, tensor, cols, factor, groups| {
        [b(input), weight(tensor), c(cols), c(factor), c(groups)]
    };
    w.stage(
        "mtp_rms",
        0,
        0,
        0,
        0,
        segment::MTP,
        &rms(B::EMBEDDINGS, W::EMBEDDING_NORM, g.n, 1, 1),
    )?;
    w.stage(
        "mtp_projection",
        0,
        0,
        0,
        0,
        segment::MTP,
        &projection(1, g.n, W::EMBEDDING, B::EMBEDDINGS, B::EMBEDDED),
    )?;
    w.stage(
        "mtp_hidden",
        0,
        0,
        0,
        0,
        segment::MTP,
        &[live(V::MTP_RESIDUAL), b(B::HIDDEN)],
    )?;
    let (columns, factor, groups) = if options.hidden_per_stream {
        (g.n, g.hc, g.hc)
    } else {
        (wide, 1, 1)
    };
    w.stage(
        "mtp_rms",
        0,
        0,
        0,
        0,
        segment::MTP,
        &rms(B::HIDDEN, W::HIDDEN_NORM, columns, factor, groups),
    )?;
    w.stage(
        "mtp_projection",
        0,
        0,
        0,
        0,
        segment::MTP,
        &projection(g.hc, g.n, W::HIDDEN, B::HIDDEN, B::PROJECTED),
    )?;
    w.stage(
        "mtp_add",
        0,
        0,
        0,
        0,
        segment::MTP,
        &[b(B::PROJECTED), b(B::EMBEDDED), b(B::RESIDUAL)],
    )?;
    if !include_cache {
        return w.finish(out);
    }
    w.stage(
        "mtp_hc",
        0,
        0,
        0,
        0,
        segment::MTP,
        &[
            b(B::RESIDUAL),
            weight(W::HC_NORM),
            weight(W::HC_DOWN),
            weight(W::HC_UP),
            b(B::SCALES),
            b(B::NORMALIZED),
            b(B::LOW),
            b(B::LOW_BF16),
            b(B::GATED),
            b(B::MIXED),
            b(B::MIXED_F16),
        ],
    )?;
    for (tensor, output) in [(W::KEY, B::KEY), (W::VALUE, B::VALUE)] {
        w.stage(
            "mtp_projection",
            0,
            0,
            0,
            0,
            segment::MTP,
            &projection(1, kv, tensor, B::MIXED, output),
        )?;
    }
    w.stage(
        "mtp_rms",
        0,
        0,
        0,
        0,
        segment::MTP,
        &rms(B::KEY, W::KEY_NORM, g.head_dim, g.kv_heads, 1),
    )?;
    w.stage(
        "mtp_cache",
        0,
        0,
        0,
        0,
        segment::MTP,
        &[b(B::KEY), b(B::VALUE), c(u32::from(options.rotate_cache))],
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
    let g = model
        .prompt()
        .weights()
        .geometry()
        .map_err(|_| Error::Invalid)?;
    if layer >= g.layers
        || g.attention_interval < 2
        || layer % g.attention_interval != g.attention_interval - 1
    {
        return Err(Error::Invalid);
    }
    let q = g.heads.checked_mul(g.head_dim).ok_or(Error::Capacity)?;
    let kv = g.kv_heads.checked_mul(g.head_dim).ok_or(Error::Capacity)?;
    let iq = g.idx_heads.checked_mul(g.idx_dim).ok_or(Error::Capacity)?;
    let cap = g.idx_top_k.checked_add(3).ok_or(Error::Capacity)?;
    let (block, width, pooled) = model.index_shape(layer / g.attention_interval)?;
    let tail = block
        .checked_sub(1)
        .and_then(|n| n.checked_mul(width))
        .ok_or(Error::Capacity)?;
    let scratch = super::native_qsa::attention_scratch_floats(g.heads, g.head_dim, cap)
        .map_err(|_| Error::Invalid)?;
    let mut w = modelos_core::model::graph::Writer::<10, 17, 14, 1024>::new([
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
    let one = Term::constant(1);
    if g.n % 32 != 0 || q % 32 != 0 {
        return Err(Error::Invalid);
    }
    for (i, name, element, dims) in [
        (
            MIXED_QUANTIZED,
            "mixed_q81",
            36,
            [Term::rows(), Term::constant(g.n / 32), one],
        ),
        (
            MIXED_INTERLEAVED,
            "mixed_il",
            68,
            [Term::constant(g.n / 32), Term::constant(8), one],
        ),
        (
            INDEX_KEY,
            "index_key",
            4,
            [Term::rows(), Term::fact(1), one],
        ),
        (
            INDEX_QUERY,
            "index_query",
            4,
            [Term::rows(), Term::fact(2), one],
        ),
        (KEY, "key", 4, [Term::rows(), Term::fact(3), one]),
        (VALUE, "value", 4, [Term::rows(), Term::fact(3), one]),
        (
            QUERY_GATE,
            "query_gate",
            4,
            [Term::rows(), Term::fact(4), one],
        ),
        (QUERY, "query", 4, [Term::rows(), Term::fact(5), one]),
        (
            SNAPSHOT,
            "index_tail_snapshot",
            4,
            [Term::rows(), Term::fact(6), one],
        ),
        (SCORES, "scores", 4, [Term::rows(), Term::fact(7), one]),
        (IDS, "ids", 4, [Term::rows(), Term::fact(8), one]),
        (SCRATCH, "partials", 4, [Term::rows(), Term::fact(9), one]),
        (
            ATTENTION,
            "attention",
            4,
            [Term::rows(), Term::fact(5), one],
        ),
        (GATED, "gated", 4, [Term::rows(), Term::fact(5), one]),
        (
            GATED_QUANTIZED,
            "gated_q81",
            36,
            [Term::rows(), Term::constant(q / 32), one],
        ),
        (
            GATED_INTERLEAVED,
            "gated_il",
            68,
            [Term::constant(q / 32), Term::constant(8), one],
        ),
        (OUTPUT, "output", 4, [Term::rows(), Term::fact(0), one]),
    ] {
        w.buffer(i, name, element, dims)?;
    }
    let live = |index| Operand {
        kind: Operand::LIVE,
        index,
    };
    let mut stage =
        |op, args: &[Operand]| w.stage(op, layer, layer, 0, 0, segment::ATTENTION, args);
    stage(
        "native_quantize",
        &[
            live(super::vocabulary::GDN_MIXED),
            b(MIXED_QUANTIZED),
            c(g.n),
        ],
    )?;
    stage(
        "native_interleave",
        &[b(MIXED_QUANTIZED), b(MIXED_INTERLEAVED), c(g.n)],
    )?;
    stage(
        "native_qsa_index_projection",
        &[live(super::vocabulary::GDN_MIXED), b(INDEX_KEY), c(23)],
    )?;
    stage(
        "native_qsa_index_projection",
        &[live(super::vocabulary::GDN_MIXED), b(INDEX_QUERY), c(24)],
    )?;
    for (role, output) in [(18, KEY), (19, VALUE)] {
        stage(
            "native_mmvq",
            &[
                b(MIXED_QUANTIZED),
                b(MIXED_INTERLEAVED),
                b(output),
                c(role),
                c(0),
            ],
        )?;
    }
    stage(
        "native_qsa_kv",
        &[
            b(KEY),
            b(VALUE),
            live(super::vocabulary::QSA_INDEX_STEPS),
            live(super::vocabulary::QSA_KEY_POSITIONS),
        ],
    )?;
    stage(
        "native_mmvq",
        &[
            b(MIXED_QUANTIZED),
            b(MIXED_INTERLEAVED),
            b(QUERY_GATE),
            c(17),
            c(0),
        ],
    )?;
    stage(
        "native_qsa_query",
        &[
            b(QUERY_GATE),
            live(super::vocabulary::QSA_QUERY_POSITIONS),
            b(QUERY),
        ],
    )?;
    stage(
        "native_qsa_index",
        &[
            b(INDEX_KEY),
            b(INDEX_QUERY),
            live(super::vocabulary::QSA_INDEX_STEPS),
            live(super::vocabulary::QSA_INDEX_POSITIONS),
            b(SNAPSHOT),
            b(SCORES),
            b(IDS),
        ],
    )?;
    stage(
        "native_qsa_attention",
        &[
            b(QUERY),
            b(QUERY_GATE),
            live(super::vocabulary::QSA_INDEX_STEPS),
            b(IDS),
            b(SCRATCH),
            b(ATTENTION),
            b(GATED),
        ],
    )?;
    stage("native_quantize", &[b(GATED), b(GATED_QUANTIZED), c(q)])?;
    stage(
        "native_interleave",
        &[b(GATED_QUANTIZED), b(GATED_INTERLEAVED), c(q)],
    )?;
    stage(
        "native_mmvq",
        &[
            b(GATED_QUANTIZED),
            b(GATED_INTERLEAVED),
            b(OUTPUT),
            c(20),
            c(0),
        ],
    )?;
    w.finish(out)
}

/// Native MoE router from actual FFN mixed rows to device top-10 ids/weights.
/// The common Join consumes these buffers; routing selects no transfer policy.
pub fn decode_router(model: &Model<'_>, layer: u32, out: &mut [u8]) -> Result<usize> {
    let g = model
        .prompt()
        .weights()
        .geometry()
        .map_err(|_| Error::Invalid)?;
    if layer >= g.layers {
        return Err(Error::Invalid);
    }
    let mut w = modelos_core::model::graph::Writer::<2, 3, 2, 128>::new([g.experts, g.top_k]);
    let one = Term::constant(1);
    w.buffer(0, "logits", 4, [Term::rows(), Term::fact(0), one])?;
    w.buffer(1, "route_ids", 4, [Term::rows(), Term::fact(1), one])?;
    w.buffer(2, "route_weights", 4, [Term::rows(), Term::fact(1), one])?;
    w.stage(
        "native_mmvf",
        layer,
        layer,
        0,
        0,
        segment::ROUTE,
        &[
            Operand {
                kind: Operand::LIVE,
                index: super::vocabulary::GDN_MIXED,
            },
            b(0),
            c(27),
            c(0),
        ],
    )?;
    w.stage(
        "native_router",
        layer,
        layer,
        0,
        0,
        segment::ROUTE,
        &[b(0), b(1), b(2)],
    )?;
    w.finish(out)
}

/// Native shared Expert. The original gate/up and down consume Q8_1; the
/// BF16 scalar gate is applied by the original sigmoid/scale after down.
pub fn decode_shared(model: &Model<'_>, layer: u32, out: &mut [u8]) -> Result<usize> {
    let weights = model.prompt().weights();
    let g = weights.geometry().map_err(|_| Error::Invalid)?;
    if layer >= g.layers || g.n != 2560 || g.ff != 640 {
        return Err(Error::Invalid);
    }
    for (role, ni, no) in [
        (28, g.n, 1),
        (29, g.n, g.ff),
        (30, g.n, g.ff),
        (31, g.ff, g.n),
    ] {
        let w = weights.tensor(layer, role).map_err(|_| Error::Invalid)?;
        if (w.ne0, w.ne1.max(1)) != (ni, no) {
            return Err(Error::Invalid);
        }
    }
    let mut w = modelos_core::model::graph::Writer::<2, 6, 7, 256>::new([g.n, g.ff]);
    let one = Term::constant(1);
    w.buffer(
        0,
        "mixed_q81",
        36,
        [Term::rows(), Term::constant(g.n / 32), one],
    )?;
    w.buffer(1, "gate", 4, [Term::rows(), Term::fact(1), one])?;
    w.buffer(2, "up", 4, [Term::rows(), Term::fact(1), one])?;
    w.buffer(
        3,
        "hidden_q81",
        36,
        [Term::rows(), Term::constant(g.ff / 32), one],
    )?;
    w.buffer(4, "shared", 4, [Term::rows(), Term::fact(0), one])?;
    w.buffer(5, "scalar", 4, [Term::rows(), one, one])?;
    let mixed = Operand {
        kind: Operand::LIVE,
        index: super::vocabulary::GDN_MIXED,
    };
    let mut stage = |op, args: &[Operand]| w.stage(op, layer, layer, 0, 0, segment::SHARED, args);
    stage("native_quantize", &[mixed, b(0), c(g.n)])?;
    // For these compiled 640-output shapes the Image's original IL row
    // binding is zero; the shared gate/up use their plain wrappers.
    stage("native_mmvq", &[b(0), c(0), b(1), c(29), c(0)])?;
    stage("native_mmvq", &[b(0), c(0), b(2), c(30), c(0)])?;
    stage("native_shared_swiglu", &[b(1), b(2), b(3)])?;
    stage("native_mmvq", &[b(3), c(0), b(4), c(31), c(0)])?;
    stage("native_mmvf", &[mixed, b(5), c(28), c(0)])?;
    stage("native_shared_scale", &[b(5), b(4)])?;
    w.finish(out)
}

/// Native final HC mixer from raw final residuals. The head's mixed rows
/// are separate from those residuals, which the MTP layer consumes unchanged.
pub fn decode_head_mix(model: &Model<'_>, out: &mut [u8]) -> Result<usize> {
    let g = model
        .prompt()
        .weights()
        .geometry()
        .map_err(|_| Error::Invalid)?;
    let scratch =
        g.lr.checked_add(g.hc)
            .and_then(|n| n.checked_mul(2))
            .and_then(|n| n.checked_add(1))
            .and_then(|n| n.checked_mul(g.hc))
            .ok_or(Error::Capacity)?;
    let mut w = modelos_core::model::graph::Writer::<4, 4, 1, 64>::new([g.lr, g.hc, g.n, scratch]);
    let one = Term::constant(1);
    for (index, name, fact) in [
        (0, "head_low", 0),
        (1, "head_scales", 1),
        (2, "head_mixed", 2),
        (3, "head_partials", 3),
    ] {
        w.buffer(index, name, 4, [Term::rows(), Term::fact(fact), one])?;
    }
    w.stage(
        "native_head_mix",
        0,
        0,
        0,
        0,
        segment::HEAD,
        &[
            Operand {
                kind: Operand::LIVE,
                index: super::vocabulary::MTP_RESIDUAL,
            },
            b(0),
            b(1),
            b(2),
            b(3),
        ],
    )?;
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
    let g = weights.geometry().map_err(|_| Error::Invalid)?;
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
    let mut w = modelos_core::model::graph::Writer::<5, 8, 5, 256>::new([
        g.lr, g.hc, g.n, scratch, head.ne1,
    ]);
    let one = Term::constant(1);
    for (index, name, fact) in [
        (LOW, "head_low", 0),
        (SCALES, "head_scales", 1),
        (MIXED, "head_mixed", 2),
        (SCRATCH, "head_partials", 3),
    ] {
        w.buffer(index, name, 4, [Term::rows(), Term::fact(fact), one])?;
    }
    w.buffer(
        QUANTIZED,
        "head_q81",
        36,
        [Term::rows(), Term::constant(g.n / 32), one],
    )?;
    w.buffer(
        INTERLEAVED,
        "head_interleaved",
        68,
        [Term::constant(g.n / 32), Term::constant(8), one],
    )?;
    w.buffer(LOGITS, "head_logits", 4, [Term::rows(), Term::fact(4), one])?;
    w.buffer(IDS, "head_ids", 4, [Term::rows(), one, one])?;
    let mut stage = |op, args: &[Operand]| w.stage(op, 0, 0, 0, 0, segment::HEAD, args);
    stage(
        "native_head_mix",
        &[
            Operand {
                kind: Operand::LIVE,
                index: super::vocabulary::MTP_RESIDUAL,
            },
            b(LOW),
            b(SCALES),
            b(MIXED),
            b(SCRATCH),
        ],
    )?;
    stage("native_quantize", &[b(MIXED), b(QUANTIZED), c(g.n)])?;
    // The single-row vocabulary operation is a no-op, as in Strata's head.
    stage("native_interleave", &[b(QUANTIZED), b(INTERLEAVED), c(g.n)])?;
    stage(
        "native_mmvq",
        &[b(QUANTIZED), b(INTERLEAVED), b(LOGITS), c(role), c(1)],
    )?;
    stage("native_greedy", &[b(LOGITS), b(IDS), c(head.ne1)])?;
    w.finish(out)
}

/// Original native routed/shared sum. The owner fences CPU/Expert writers
/// through the existing GroupPlan exchange before this graph consumes them.
pub fn decode_combine(model: &Model<'_>, layer: u32, hits: bool, out: &mut [u8]) -> Result<usize> {
    let g = model
        .prompt()
        .weights()
        .geometry()
        .map_err(|_| Error::Invalid)?;
    if layer >= g.layers || (g.n, g.top_k) != (2560, 10) {
        return Err(Error::Invalid);
    }
    let mut w = modelos_core::model::graph::Writer::<1, 1, 1, 96>::new([g.n]);
    w.buffer(
        0,
        "combined",
        4,
        [Term::rows(), Term::fact(0), Term::constant(1)],
    )?;
    use super::vocabulary as V;
    let live = |index| Operand {
        kind: Operand::LIVE,
        index,
    };
    let args = [
        live(V::ROUTED_OUTPUT),
        live(V::NATIVE_ROUTE_WEIGHTS),
        live(V::NATIVE_SHARED),
        b(0),
        c(u32::from(hits)),
        live(V::NATIVE_HITS),
        live(V::NATIVE_HIT_DESTINATIONS),
        live(V::NATIVE_HIT_COUNT),
    ];
    w.stage(
        "native_combine",
        layer,
        layer,
        0,
        0,
        segment::EXPERTS,
        &args[..if hits { 8 } else { 5 }],
    )?;
    w.finish(out)
}

/// Native residual write before PLE and after the final FFN. Middle halves
/// use the native HC read's existing `previous` operands to fold the write.
pub fn decode_boundary_write(model: &Model<'_>, layer: u32, out: &mut [u8]) -> Result<usize> {
    let g = model
        .prompt()
        .weights()
        .geometry()
        .map_err(|_| Error::Invalid)?;
    if layer >= g.layers || (g.n, g.hc) != (2560, 4) {
        return Err(Error::Invalid);
    }
    let mut w = modelos_core::model::graph::Writer::<0, 0, 1, 32>::new([]);
    use super::vocabulary as V;
    let live = |index| Operand {
        kind: Operand::LIVE,
        index,
    };
    w.stage(
        "native_hc_write",
        layer,
        layer,
        0,
        0,
        segment::EXPERTS,
        &[
            live(V::NATIVE_RESIDUAL),
            live(V::NATIVE_BLOCK_OUTPUT),
            live(V::NATIVE_INJECTION),
        ],
    )?;
    w.finish(out)
}
