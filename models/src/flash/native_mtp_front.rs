// SPDX-License-Identifier: MIT
//! Native drafter front/cache and its connection to record_rest.
use super::*;
use crate::flash::{mtp::tensor as W, vocabulary as V};
use modelos_core::model::graph::{Graph, Writer};

#[derive(Clone, Copy, Debug)]
pub struct DraftFrontBuffers {
    pub residual: u32,
    pub injection: u32,
    pub quantized: u32,
    pub low: u32,
    pub scales: u32,
    pub mixed: u32,
    pub scratch: u32,
    pub key: u32,
    pub value: u32,
}
#[derive(Clone, Copy, Debug)]
pub struct DraftForwardBuffers {
    pub front: DraftFrontBuffers,
    pub combined: u32,
    /// The owner initializes this counter before its first head reader.
    pub top_scratch: u32,
}

/// One input row's E9 branches, native attention HC, K/V projections and
/// the existing norm/RoPE/rotation/append into the selected MTP bank. The
/// caller supplies E9 next-token/bounds/raw-hidden/fixup ports and resolves
/// WEIGHT roles with draft_tensor, independently of main-layer roles.
/// `units` is the retained original MMQ context's unit count.
pub fn draft_front(
    model: &Model<'_>,
    units: u32,
    out: &mut [u8],
) -> Result<(usize, DraftFrontBuffers)> {
    use draft_buffer as I;
    let weights = model.prompt().weights();
    let g = model.geometry();
    let options = weights.draft_options().ok_or(Error::Invalid)?;
    if (g.n, g.hc, g.lr) != (2560, 4, 320) {
        return Err(Error::Invalid);
    }
    let kv = g.kv_heads.checked_mul(g.head_dim).ok_or(Error::Capacity)?;
    let mut w = Writer::<0, 17, 16, 2048>::new([]);
    let mut raw = [0; GRAPH_BYTES];
    let n = draft_inputs(model, 1, units, options, &mut raw)?;
    // The input-only prefix never reads these old HC/cache suffix buffers.
    let mut unused = [(b(0), c(0)); 9];
    for (slot, index) in unused.iter_mut().zip(I::GATED..=I::VALUE) {
        *slot = (b(index), c(0));
    }
    let mut input = [Operand::default(); 18];
    w.append(&Graph::parse(&raw[..n])?, &unused, &mut input)?;
    let one = Term::constant(1);
    for (i, name, columns, element) in [
        (9, "mtp_front_low", g.lr, 4),
        (10, "mtp_front_scales", g.hc, 4),
        (11, "mtp_front_injection", g.hc, 4),
        (12, "mtp_front_mixed", g.n, 4),
        (13, "mtp_front_partials", g.hc * (2 * (g.lr + g.hc) + 1), 4),
        (14, "mtp_front_q81", g.n / 32, 36),
        (15, "mtp_front_key", kv, 4),
        (16, "mtp_front_value", kv, 4),
    ] {
        w.buffer(
            i,
            name,
            element,
            [Term::rows(), Term::constant(columns), one],
        )?;
    }
    let residual = input[I::RESIDUAL as usize];

    for (op, segment, operands) in [
        (
            "native_mtp_hc",
            segment::MTP,
            &[c(0), c(0), residual, b(9), b(10), b(11), b(12), b(13)] as &[_],
        ),
        ("native_quantize", segment::MTP, &[b(12), b(14), c(g.n)]),
    ] {
        w.stage(op, 0, 0, 0, 0, segment, operands)?;
    }
    for (role, buffer) in [(W::KEY, 15), (W::VALUE, 16)] {
        let global = weights.draft_global(role).map_err(|_| Error::Invalid)?;
        w.stage(
            "native_mmvq",
            0,
            0,
            0,
            0,
            segment::MTP,
            &[b(14), c(0), b(buffer), c(global), c(1)],
        )?;
    }

    for (op, segment, operands) in [
        (
            "mtp_rms",
            segment::MTP,
            &[
                b(15),
                Operand {
                    kind: Operand::WEIGHT,
                    index: W::KEY_NORM,
                },
                c(g.head_dim),
                c(g.kv_heads),
                c(1),
            ] as &[_],
        ),
        (
            "mtp_cache",
            segment::MTP,
            &[b(15), b(16), c(u32::from(options.rotate_cache))],
        ),
    ] {
        w.stage(op, 0, 0, 0, 0, segment, operands)?;
    }
    Ok((
        w.finish(out)?,
        DraftFrontBuffers {
            residual: residual.index,
            injection: 11,
            quantized: 14,
            low: 9,
            scales: 10,
            mixed: 12,
            scratch: 13,
            key: 15,
            value: 16,
        },
    ))
}

/// Complete one-row native forward as one graph. The existing common
/// composer emits it; this function neither initializes data nor advances
/// the Request/Commit. The caller retains selected-bank state, input and
/// native chain/publication ports, and initializes the probability counter.
pub fn draft_forward(
    model: &Model<'_>,
    units: u32,
    capacity: u32,
    draft: u32,
    out: &mut [u8],
) -> Result<(usize, DraftForwardBuffers)> {
    let mut w = Writer::<0, 49, 40, 4096>::new([]);
    let mut raw = [0; GRAPH_BYTES];
    let (n, front) = draft_front(model, units, &mut raw)?;
    let mut f = [Operand::default(); 17];
    w.append(&Graph::parse(&raw[..n])?, &[], &mut f)?;
    let mapped = |index: u32| f[index as usize];
    let front = DraftFrontBuffers {
        residual: mapped(front.residual).index,
        injection: mapped(front.injection).index,
        quantized: mapped(front.quantized).index,
        low: mapped(front.low).index,
        scales: mapped(front.scales).index,
        mixed: mapped(front.mixed).index,
        scratch: mapped(front.scratch).index,
        key: mapped(front.key).index,
        value: mapped(front.value).index,
    };
    let live = |index| Operand {
        kind: Operand::LIVE,
        index,
    };
    use draft_rest_buffer as R;
    let (n, rest) = draft_rest(model, capacity, draft, &mut raw)?;
    let mut r = [Operand::default(); 36];
    w.append(
        &Graph::parse(&raw[..n])?,
        &[
            (live(V::NATIVE_RESIDUAL), b(front.residual)),
            (live(V::NATIVE_INJECTION), b(front.injection)),
            (live(V::NATIVE_MTP_QUANTIZED), b(front.quantized)),
            (b(R::LOW), b(front.low)),
            (b(R::SCALES), b(front.scales)),
            (b(R::MIXED), b(front.mixed)),
            (b(R::HC_SCRATCH), b(front.scratch)),
        ],
        &mut r,
    )?;
    Ok((
        w.finish(out)?,
        DraftForwardBuffers {
            front,
            combined: r[rest.combined as usize].index,
            top_scratch: r[rest.top_scratch as usize].index,
        },
    ))
}

#[cfg(test)]
#[path = "native_mtp_front_tests.rs"]
mod tests;
