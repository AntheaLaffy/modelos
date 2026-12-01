// SPDX-License-Identifier: MIT
//! One native FFN graph, with the existing route/Join/exchange split points.
use super::*;
pub mod decode_ffn_buffer {
    pub const LOW: u32 = 0;
    pub const SCALES: u32 = 1;
    pub const INJECTION: u32 = 2;
    pub const MIXED: u32 = 3;
    pub const SCRATCH: u32 = 4;
    pub const LOGITS: u32 = 5;
    pub const IDS: u32 = 6;
    pub const WEIGHTS: u32 = 7;
    pub const SHARED_Q81: u32 = 8;
    pub const GATE: u32 = 9;
    pub const UP: u32 = 10;
    pub const HIDDEN_Q81: u32 = 11;
    pub const SHARED: u32 = 12;
    pub const SCALAR: u32 = 13;
    pub const EXPERT_Q81: u32 = 14;
    pub const COMBINED: u32 = 15;
}
/// The owner's GroupPlan supplies published groups and their actual sources.
/// `hits` describes its original separate GPU-hit output, not a placement choice.
pub fn decode_ffn(model: &Model<'_>, layer: u32, hits: bool, out: &mut [u8]) -> Result<usize> {
    use super::super::vocabulary as V;
    use decode_ffn_buffer::*;
    let g = model.geometry();
    if layer >= g.layers
        || (g.n, g.hc, g.lr, g.ff, g.experts, g.top_k) != (2560, 4, 320, 640, 512, 10)
    {
        return Err(Error::Invalid);
    }
    let scratch =
        g.lr.checked_add(g.hc)
            .and_then(|v| v.checked_mul(2))
            .and_then(|v| v.checked_add(1))
            .and_then(|v| v.checked_mul(g.hc))
            .ok_or(Error::Capacity)?;
    let mut w = modelos_core::model::graph::Writer::<0, 16, 19, 512>::new([]);
    let one = Term::constant(1);
    for (i, name, columns, element) in [
        (LOW, "ffn_low", g.lr, 4),
        (SCALES, "ffn_scales", g.hc, 4),
        (INJECTION, "ffn_injection", g.hc, 4),
        (MIXED, "ffn_mixed", g.n, 4),
        (SCRATCH, "ffn_partials", scratch, 4),
        (LOGITS, "router_logits", g.experts, 4),
        (IDS, "route_ids", g.top_k, 4),
        (WEIGHTS, "route_weights", g.top_k, 4),
        (SHARED_Q81, "shared_q81", g.n / 32, 36),
        (GATE, "shared_gate", g.ff, 4),
        (UP, "shared_up", g.ff, 4),
        (HIDDEN_Q81, "shared_hidden_q81", g.ff / 32, 36),
        (SHARED, "shared", g.n, 4),
        (SCALAR, "shared_scalar", 1, 4),
        (EXPERT_Q81, "expert_q81", g.n / 32, 36),
        (COMBINED, "combined", g.n, 4),
    ] {
        w.buffer(
            i,
            name,
            element,
            [Term::rows(), Term::constant(columns), one],
        )?;
    }

    // Verifier::pre retains a distinct Expert quantizer and image after shared.
    for (op, segment, operands) in [
        (
            "native_hc",
            segment::ROUTE,
            &[
                c(1),
                c(1),
                Operand::live(V::NATIVE_RESIDUAL),
                b(LOW),
                b(SCALES),
                b(INJECTION),
                b(MIXED),
                b(SCRATCH),
                Operand::live(V::NATIVE_BLOCK_OUTPUT),
                Operand::live(V::NATIVE_INJECTION),
            ] as &[_],
        ),
        (
            "native_mmvf",
            segment::ROUTE,
            &[b(MIXED), b(LOGITS), c(27), c(0)],
        ),
        (
            "native_router",
            segment::ROUTE,
            &[b(LOGITS), b(IDS), b(WEIGHTS)],
        ),
        (
            "route_readback",
            segment::ROUTE,
            &[b(IDS), Operand::live(V::ROUTE_READBACK)],
        ),
        (
            modelos_core::model::join::OPERATION,
            segment::JOIN,
            &[
                c(EXPERT_GROUP),
                Operand::live(V::ROUTE_READBACK),
                Operand::live(V::JOIN_STRATEGY),
                Operand::live(V::JOIN_TABLE),
                c(g.top_k),
                c(g.experts),
            ],
        ),
        (
            "expert_input_readback",
            segment::INPUT,
            &[b(MIXED), Operand::live(V::EXPERT_INPUT)],
        ),
        (
            "join_rows",
            segment::JOIN_ROWS,
            &[
                b(IDS),
                Operand::live(V::JOIN_SEED),
                Operand::live(V::JOIN_WORKSPACE),
                Operand::live(V::JOIN_DEVICE_COUNTS),
                Operand::live(V::JOIN_DEVICE_SLOTS),
                Operand::live(V::JOIN_DEVICE_SOURCE),
                Operand::live(V::JOIN_DEVICE_BOUNDS),
                Operand::live(V::JOIN_COUNTS),
                Operand::live(V::JOIN_SLOTS),
                Operand::live(V::JOIN_SOURCE),
                Operand::live(V::JOIN_BOUNDS),
                Operand::live(V::JOIN_ORDER),
                Operand::live(V::JOIN_TABLE),
            ],
        ),
        ("native_expert_input", segment::SHARED, &[b(MIXED)]),
        (
            "native_quantize",
            segment::SHARED,
            &[b(MIXED), b(SHARED_Q81), c(g.n)],
        ),
        (
            "native_mmvq",
            segment::SHARED,
            &[b(SHARED_Q81), c(0), b(GATE), c(29), c(0)],
        ),
        (
            "native_mmvq",
            segment::SHARED,
            &[b(SHARED_Q81), c(0), b(UP), c(30), c(0)],
        ),
        (
            "native_shared_swiglu",
            segment::SHARED,
            &[b(GATE), b(UP), b(HIDDEN_Q81)],
        ),
        (
            "native_mmvq",
            segment::SHARED,
            &[b(HIDDEN_Q81), c(0), b(SHARED), c(31), c(0)],
        ),
        (
            "native_mmvf",
            segment::SHARED,
            &[b(MIXED), b(SCALAR), c(28), c(0)],
        ),
        (
            "native_shared_scale",
            segment::SHARED,
            &[b(SCALAR), b(SHARED)],
        ),
        (
            "native_expert_quantize",
            segment::SHARED,
            &[b(MIXED), b(EXPERT_Q81), c(g.n)],
        ),
        (
            "expert_groups",
            segment::GROUPS,
            &[
                Operand::live(V::GROUP_PLAN),
                Operand::live(V::JOIN_STRATEGY),
                Operand::live(V::JOIN_TABLE),
            ],
        ),
    ] {
        w.stage(op, layer, layer, 0, 0, segment, operands)?;
    }
    let args = [
        Operand::live(V::ROUTED_OUTPUT),
        b(WEIGHTS),
        b(SHARED),
        b(COMBINED),
        c(u32::from(hits)),
        Operand::live(V::NATIVE_HITS),
        Operand::live(V::NATIVE_HIT_DESTINATIONS),
        Operand::live(V::NATIVE_HIT_COUNT),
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
    if layer == 0 || layer + 1 == g.layers {
        w.stage(
            "native_hc_write",
            layer,
            layer,
            0,
            0,
            segment::EXPERTS,
            &[Operand::live(V::NATIVE_RESIDUAL), b(COMBINED), b(INJECTION)],
        )?;
    }
    w.finish(out)
}
