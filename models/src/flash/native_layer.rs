// SPDX-License-Identifier: MIT
//! Native layer data assembled by the OS graph writer; no execution walker.
use super::super::vocabulary as V;
use super::*;
use modelos_core::model::graph::{Graph, Writer};

/// Arena buffer ids needed by the existing owner after recording. Recurrent
/// inputs and QSA snapshots remain held through their state Commit.
#[derive(Clone, Copy, Debug)]
pub struct NativeLayerBuffers {
    pub combined: u32,
    pub injection: u32,
    pub expert_q81: u32,
    pub route_ids: u32,
    pub route_weights: u32,
    /// QKV, convolved rows, gate, beta, Z and recurrence value workspace.
    pub gdn_commit: Option<[u32; 6]>,
    pub qsa_commit: Option<[u32; 2]>,
}
/// Connect native attention HC -> GDN/QSA -> FFN using one graph/arena.
/// Layer0 and layer1 read an already-written residual (embedding or PLE);
/// subsequent attention reads fold the preceding FFN's pending write.
pub fn decode_layer(
    model: &Model<'_>,
    layer: u32,
    self_commit: bool,
    hits: bool,
    out: &mut [u8],
) -> Result<(usize, NativeLayerBuffers)> {
    let g = model
        .prompt()
        .weights()
        .geometry()
        .map_err(|_| Error::Invalid)?;
    if layer >= g.layers || g.attention_interval < 2 {
        return Err(Error::Invalid);
    }
    let mut writer = Writer::<0, 48, 40, 2048>::new([]);
    let mut bytes = [0; GRAPH_BYTES];
    let n = attention_read(model, layer, &mut bytes)?;
    let mut hc = [Operand::default(); 5];
    writer.append(&Graph::parse(&bytes[..n])?, &[], &mut hc)?;
    let qsa = layer % g.attention_interval == g.attention_interval - 1;
    let n = if qsa {
        decode_qsa(model, layer, &mut bytes)
    } else {
        decode_gdn(model, layer, self_commit, &mut bytes)
    }?;
    let live = |index| Operand {
        kind: Operand::LIVE,
        index,
    };
    let mut attention = [Operand::default(); 17];
    writer.append(
        &Graph::parse(&bytes[..n])?,
        &[(live(V::GDN_MIXED), hc[3])],
        &mut attention,
    )?;
    let attention_output = attention[if qsa {
        decode_qsa_buffer::OUTPUT
    } else {
        decode_gdn_buffer::OUTPUT
    } as usize];
    let n = decode_ffn(model, layer, hits, &mut bytes)?;
    let mut ffn = [Operand::default(); 16];
    writer.append(
        &Graph::parse(&bytes[..n])?,
        &[
            (live(V::NATIVE_BLOCK_OUTPUT), attention_output),
            (live(V::NATIVE_INJECTION), hc[2]),
        ],
        &mut ffn,
    )?;
    use decode_ffn_buffer as F;
    let buffers = NativeLayerBuffers {
        combined: ffn[F::COMBINED as usize].index,
        injection: ffn[F::INJECTION as usize].index,
        expert_q81: ffn[F::EXPERT_Q81 as usize].index,
        route_ids: ffn[F::IDS as usize].index,
        route_weights: ffn[F::WEIGHTS as usize].index,
        gdn_commit: if qsa {
            None
        } else {
            Some([
                attention[decode_gdn_buffer::QKV as usize].index,
                attention[decode_gdn_buffer::CONVOLVED as usize].index,
                attention[decode_gdn_buffer::GATE as usize].index,
                attention[decode_gdn_buffer::BETA as usize].index,
                attention[decode_gdn_buffer::Z as usize].index,
                attention[decode_gdn_buffer::VALUE as usize].index,
            ])
        },
        qsa_commit: if qsa {
            Some([
                attention[decode_qsa_buffer::INDEX_KEY as usize].index,
                attention[decode_qsa_buffer::SNAPSHOT as usize].index,
            ])
        } else {
            None
        },
    };
    Ok((writer.finish(out)?, buffers))
}
#[cfg(test)]
#[path = "native_layer_tests.rs"]
mod tests;

fn attention_read(model: &Model<'_>, layer: u32, out: &mut [u8]) -> Result<usize> {
    let g = model
        .prompt()
        .weights()
        .geometry()
        .map_err(|_| Error::Invalid)?;
    let scratch =
        g.lr.checked_add(g.hc)
            .and_then(|v| v.checked_mul(2))
            .and_then(|v| v.checked_add(1))
            .and_then(|v| v.checked_mul(g.hc))
            .ok_or(Error::Capacity)?;
    let mut w = Writer::<0, 5, 1, 128>::new([]);
    for (i, name, columns) in [
        (0, "attn_low", g.lr),
        (1, "attn_scales", g.hc),
        (2, "attn_injection", g.hc),
        (3, "attn_mixed", g.n),
        (4, "attn_partials", scratch),
    ] {
        w.buffer(
            i,
            name,
            4,
            [Term::rows(), Term::constant(columns), Term::constant(1)],
        )?;
    }
    let live = |index| Operand {
        kind: Operand::LIVE,
        index,
    };
    let args = [
        c(0),
        c(u32::from(layer > 1)),
        live(V::NATIVE_RESIDUAL),
        b(0),
        b(1),
        b(2),
        b(3),
        b(4),
        live(V::NATIVE_BLOCK_OUTPUT),
        live(V::NATIVE_INJECTION),
    ];
    w.stage(
        "native_hc",
        layer,
        layer,
        0,
        0,
        segment::ATTENTION,
        &args[..if layer > 1 { 10 } else { 8 }],
    )?;
    w.finish(out)
}
