// SPDX-License-Identifier: MIT
//! Original resident MTP FFN as graph data for the common composer.
use super::*;
use crate::flash::{mtp::tensor as W, native_mtp_experts::ScratchLayout, vocabulary as V};

pub mod draft_ffn_buffer {
    pub const LOGITS: u32 = 0;
    pub const IDS: u32 = 1;
    pub const WEIGHTS: u32 = 2;
    pub const SHARED_Q81: u32 = 3;
    pub const GATE: u32 = 4;
    pub const UP: u32 = 5;
    pub const HIDDEN_Q81: u32 = 6;
    pub const SHARED: u32 = 7;
    pub const SCALAR: u32 = 8;
    pub const POINTERS: u32 = 9;
    pub const STARTS: u32 = 10;
    pub const COUNTS: u32 = 11;
    pub const TOKENS: u32 = 12;
    pub const DESTINATIONS: u32 = 13;
    pub const ROUTED_Q80: u32 = 14;
    pub const ROUTED_SCALES: u32 = 15;
    pub const SCRATCH: u32 = 16;
    pub const PARTS: u32 = 17;
    pub const OUTPUT: u32 = 18;
}

/// MtpDrafter::record_rest's one-row FFN. The existing shared mixed-row
/// port GDN_MIXED is an input; append binds it to the MTP HC's output.
/// Separate shared/route/groups/combine segments preserve the owner's
/// rendezvous points. This graph chooses no transfer or execution policy.
pub fn draft_ffn(model: &Model<'_>, out: &mut [u8]) -> Result<usize> {
    use draft_ffn_buffer::*;
    let weights = model.prompt().weights();
    let g = model.geometry();
    if (g.n, g.ff, g.experts, g.top_k) != (2560, 640, 512, 10) {
        return Err(Error::Invalid);
    }
    for role in [
        W::ROUTER,
        W::SHARED_GATE,
        W::SHARED_UP,
        W::SHARED_DOWN,
        W::SHARED_SCALAR,
    ] {
        weights.draft_tensor(role).map_err(|_| Error::Invalid)?;
    }
    weights.draft_experts().map_err(|_| Error::Invalid)?;
    let global = |r| weights.draft_global(r).map_err(|_| Error::Invalid);
    let scratch = ScratchLayout::new(1).map_err(|_| Error::Invalid)?;
    let mut w = modelos_core::model::graph::Writer::<0, 19, 11, 1024>::new([]);
    let one = Term::constant(1);
    for (i, name, columns, element) in [
        (LOGITS, "mtp_router_logits", g.experts, 4),
        (IDS, "mtp_ids", g.top_k, 4),
        (WEIGHTS, "mtp_weights", g.top_k, 4),
        (SHARED_Q81, "mtp_shared_q81", g.n / 32, 36),
        (GATE, "mtp_gate", g.ff, 4),
        (UP, "mtp_up", g.ff, 4),
        (HIDDEN_Q81, "mtp_hidden_q81", g.ff / 32, 36),
        (SHARED, "mtp_shared", g.n, 4),
        (SCALAR, "mtp_scalar", 1, 4),
        (POINTERS, "mtp_group_pointers", g.top_k, 8),
        (STARTS, "mtp_group_starts", g.top_k + 1, 4),
        (COUNTS, "mtp_group_counts", 2, 4),
        (TOKENS, "mtp_group_tokens", g.top_k, 4),
        (DESTINATIONS, "mtp_group_dst", g.top_k, 4),
        (ROUTED_Q80, "mtp_routed_q80", g.n / 32, 34),
        (ROUTED_SCALES, "mtp_routed_scales", g.n / 32, 4),
        (SCRATCH, "mtp_s2_scratch", scratch.bytes as u32, 1),
        (PARTS, "mtp_parts", g.n * g.top_k, 4),
        (OUTPUT, "mtp_combined", g.n, 4),
    ] {
        w.buffer(
            i,
            name,
            element,
            [Term::rows(), Term::constant(columns), one],
        )?;
    }
    let mixed = Operand {
        kind: Operand::LIVE,
        index: V::GDN_MIXED,
    };

    w.stage(
        "native_quantize",
        0,
        0,
        0,
        0,
        segment::SHARED,
        &[mixed, b(SHARED_Q81), c(g.n)],
    )?;
    w.stage(
        "native_mmvq",
        0,
        0,
        0,
        0,
        segment::SHARED,
        &[
            b(SHARED_Q81),
            c(0),
            b(GATE),
            c(global(W::SHARED_GATE)?),
            c(1),
        ],
    )?;
    w.stage(
        "native_mmvq",
        0,
        0,
        0,
        0,
        segment::SHARED,
        &[b(SHARED_Q81), c(0), b(UP), c(global(W::SHARED_UP)?), c(1)],
    )?;
    w.stage(
        "native_shared_swiglu",
        0,
        0,
        0,
        0,
        segment::SHARED,
        &[b(GATE), b(UP), b(HIDDEN_Q81)],
    )?;
    w.stage(
        "native_mmvq",
        0,
        0,
        0,
        0,
        segment::SHARED,
        &[
            b(HIDDEN_Q81),
            c(0),
            b(SHARED),
            c(global(W::SHARED_DOWN)?),
            c(1),
        ],
    )?;
    w.stage(
        "native_mmvf",
        0,
        0,
        0,
        0,
        segment::SHARED,
        &[mixed, b(SCALAR), c(global(W::SHARED_SCALAR)?), c(1)],
    )?;
    w.stage(
        "native_shared_scale",
        0,
        0,
        0,
        0,
        segment::SHARED,
        &[b(SCALAR), b(SHARED)],
    )?;
    w.stage(
        "native_mmvf",
        0,
        0,
        0,
        0,
        segment::ROUTE,
        &[mixed, b(LOGITS), c(global(W::ROUTER)?), c(1)],
    )?;
    w.stage(
        "native_router",
        0,
        0,
        0,
        0,
        segment::ROUTE,
        &[b(LOGITS), b(IDS), b(WEIGHTS)],
    )?;
    w.stage(
        "native_mtp_experts",
        0,
        0,
        0,
        0,
        segment::GROUPS,
        &[
            mixed,
            b(IDS),
            b(POINTERS),
            b(STARTS),
            b(COUNTS),
            b(TOKENS),
            b(DESTINATIONS),
            b(ROUTED_Q80),
            b(ROUTED_SCALES),
            b(SCRATCH),
            b(PARTS),
        ],
    )?;
    w.stage(
        "native_combine",
        0,
        0,
        0,
        0,
        segment::EXPERTS,
        &[b(PARTS), b(WEIGHTS), b(SHARED), b(OUTPUT), c(0)],
    )?;
    w.finish(out)
}
#[cfg(test)]
#[path = "native_mtp_ffn_tests.rs"]
mod tests;
