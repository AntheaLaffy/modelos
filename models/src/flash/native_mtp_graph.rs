// SPDX-License-Identifier: MIT
//! MtpDrafter::record_rest as data for the common graph composer.
use super::*;
use crate::flash::{
    mtp::tensor as W, native_head::Tensor, native_mtp_head, native_qsa, vocabulary as V,
};
use modelos_core::model::graph::{Graph, Writer};

pub mod draft_rest_buffer {
    pub const QUERY_GATE: u32 = 0;
    pub const QUERY: u32 = 1;
    pub const ATTENTION_SCRATCH: u32 = 2;
    pub const ATTENTION: u32 = 3;
    pub const GATED: u32 = 4;
    pub const GATED_Q81: u32 = 5;
    pub const ATTENTION_OUTPUT: u32 = 6;
    pub const LOW: u32 = 7;
    pub const SCALES: u32 = 8;
    pub const INJECTION: u32 = 9;
    pub const MIXED: u32 = 10;
    pub const HC_SCRATCH: u32 = 11;
    pub const LOGITS: u32 = 12;
    pub const IDS: u32 = 13;
    pub const PROBABILITIES: u32 = 14;
    pub const TOP_SCRATCH: u32 = 15;
    pub const HEAD_Q81: u32 = 16;
}

/// The charged owner needs the resident FFN's workspace and the first-use
/// probability counter. No state Commit or initialization happens here.
#[derive(Clone, Copy, Debug)]
pub struct DraftRestBuffers {
    pub combined: u32,
    pub top_scratch: u32,
}

/// One query, after the native front pass has written its own KV cache and
/// produced residual, attention injection and plain Q8_1 mixed input. The
/// owner supplies original step/positions/identity IDs and a selected row,
/// plus chain/mapped output destinations. It zero-initializes TOP_SCRATCH
/// before the first reader and holds the entire round through drainage.
/// `capacity` counts dense ID cells; `draft` is the mapped output slot.
pub fn draft_rest(
    model: &Model<'_>,
    capacity: u32,
    draft: u32,
    out: &mut [u8],
) -> Result<(usize, DraftRestBuffers)> {
    use draft_rest_buffer::*;
    let weights = model.prompt().weights();
    let g = model.geometry();
    if (g.n, g.hc, g.lr) != (2560, 4, 320)
        || capacity == 0
        || capacity > i32::MAX as u32
        || draft > i32::MAX as u32
    {
        return Err(Error::Invalid);
    }
    for role in [
        W::QUERY,
        W::OUTPUT,
        W::FFN_NORM,
        W::FFN_DOWN,
        W::FFN_UP,
        W::FFN_INJECT,
        W::MIXER_NORM,
        W::MIXER_DOWN,
        W::MIXER_UP,
    ] {
        weights.draft_tensor(role).map_err(|_| Error::Invalid)?;
    }
    let head = weights
        .head_tensor(Tensor::Draft)
        .map_err(|_| Error::Invalid)?;
    weights
        .head_tensor(Tensor::Vocabulary)
        .map_err(|_| Error::Invalid)?;
    let global = |r| weights.draft_global(r).map_err(|_| Error::Invalid);
    let query_width = g.heads.checked_mul(g.head_dim).ok_or(Error::Capacity)?;
    let scratch = native_qsa::attention_scratch_floats(g.heads, g.head_dim, capacity)
        .map_err(|_| Error::Invalid)?;
    let scratch = u32::try_from(scratch).map_err(|_| Error::Capacity)?;
    let hc_scratch = g.hc * (2 * (g.lr + g.hc) + 1);
    let mut w = Writer::<0, 36, 24, 2048>::new([]);
    let one = Term::constant(1);
    for (i, name, columns, element) in [
        (QUERY_GATE, "mtp_query_gate", query_width * 2, 4),
        (QUERY, "mtp_query", query_width, 4),
        (ATTENTION_SCRATCH, "mtp_attn_scratch", scratch, 4),
        (ATTENTION, "mtp_attention", query_width, 4),
        (GATED, "mtp_gated", query_width, 4),
        (GATED_Q81, "mtp_gated_q81", query_width / 32, 36),
        (ATTENTION_OUTPUT, "mtp_attention_output", g.n, 4),
        (LOW, "mtp_hc_low", g.lr, 4),
        (SCALES, "mtp_hc_scales", g.hc, 4),
        (INJECTION, "mtp_ffn_injection", g.hc, 4),
        (MIXED, "mtp_hc_mixed", g.n, 4),
        (HC_SCRATCH, "mtp_hc_scratch", hc_scratch, 4),
        (LOGITS, "mtp_head_logits", head.ne1, 4),
        (IDS, "mtp_head_ids", 1, 4),
        (PROBABILITIES, "mtp_head_probabilities", 1, 4),
        (
            TOP_SCRATCH,
            "mtp_top_scratch",
            native_mtp_head::TOP_ROW_BYTES as u32,
            1,
        ),
        (HEAD_Q81, "mtp_head_q81", g.n / 32, 36),
    ] {
        w.buffer(
            i,
            name,
            element,
            [Term::rows(), Term::constant(columns), one],
        )?;
    }
    let residual = Operand::live(V::NATIVE_RESIDUAL);

    for (op, segment, operands) in [
        (
            "native_mmvq",
            segment::ATTENTION,
            &[
                Operand::live(V::NATIVE_MTP_QUANTIZED),
                c(0),
                b(QUERY_GATE),
                c(global(W::QUERY)?),
                c(1),
            ] as &[_],
        ),
        (
            "native_mtp_attention",
            segment::ATTENTION,
            &[
                c(capacity),
                b(QUERY_GATE),
                Operand::live(V::NATIVE_WINDOW_POSITIONS),
                b(QUERY),
                Operand::live(V::NATIVE_WINDOW_STEPS),
                Operand::live(V::NATIVE_MTP_IDS),
                b(ATTENTION_SCRATCH),
                b(ATTENTION),
                b(GATED),
            ],
        ),
        (
            "native_quantize",
            segment::ATTENTION,
            &[b(GATED), b(GATED_Q81), c(query_width)],
        ),
        (
            "native_mmvq",
            segment::ATTENTION,
            &[
                b(GATED_Q81),
                c(0),
                b(ATTENTION_OUTPUT),
                c(global(W::OUTPUT)?),
                c(1),
            ],
        ),
        (
            "native_mtp_hc",
            segment::ATTENTION,
            &[
                c(1),
                c(1),
                residual,
                b(LOW),
                b(SCALES),
                b(INJECTION),
                b(MIXED),
                b(HC_SCRATCH),
                b(ATTENTION_OUTPUT),
                Operand::live(V::NATIVE_INJECTION),
            ],
        ),
    ] {
        w.stage(op, 0, 0, 0, 0, segment, operands)?;
    }
    let mut raw = [0; GRAPH_BYTES];
    let n = draft_ffn(model, &mut raw)?;
    let mut ffn = [Operand::default(); 19];
    w.append(
        &Graph::parse(&raw[..n])?,
        &[(Operand::live(V::GDN_MIXED), b(MIXED))],
        &mut ffn,
    )?;
    let combined = ffn[draft_ffn_buffer::OUTPUT as usize];
    w.stage(
        "native_hc_write",
        0,
        0,
        0,
        0,
        segment::EXPERTS,
        &[residual, combined, b(INJECTION)],
    )?;
    // The original default does the post before the no-inject output mixer.
    // Reuse HC workspace only after the FFN consumed its mixed row.

    for (op, segment, operands) in [
        (
            "native_mtp_hc",
            segment::HEAD,
            &[
                c(2),
                c(0),
                residual,
                b(LOW),
                b(SCALES),
                c(0),
                b(MIXED),
                b(HC_SCRATCH),
            ] as &[_],
        ),
        (
            "native_quantize",
            segment::HEAD,
            &[b(MIXED), b(HEAD_Q81), c(g.n)],
        ),
        (
            "native_mmvq",
            segment::HEAD,
            &[
                b(HEAD_Q81),
                c(0),
                b(LOGITS),
                c(weights
                    .head_global(Tensor::Draft)
                    .map_err(|_| Error::Invalid)?),
                c(1),
            ],
        ),
        (
            "native_greedy",
            segment::HEAD,
            &[b(LOGITS), b(IDS), c(head.ne1)],
        ),
        (
            "native_mtp_head_tail",
            segment::HEAD,
            &[
                c(draft),
                b(LOGITS),
                b(IDS),
                b(PROBABILITIES),
                b(TOP_SCRATCH),
                residual,
                Operand::live(V::NATIVE_MTP_ROW),
                Operand::live(V::NATIVE_MTP_NEXT_RESIDUAL),
                Operand::live(V::NATIVE_MTP_NEXT_TOKEN),
                Operand::live(V::NATIVE_MTP_OUTPUT),
                Operand::live(V::NATIVE_MTP_PROBABILITY),
            ],
        ),
    ] {
        w.stage(op, 0, 0, 0, 0, segment, operands)?;
    }
    Ok((
        w.finish(out)?,
        DraftRestBuffers {
            combined: combined.index,
            top_scratch: TOP_SCRATCH,
        },
    ))
}

#[cfg(test)]
#[path = "native_mtp_graph_tests.rs"]
mod tests;
