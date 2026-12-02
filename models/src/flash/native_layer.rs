// SPDX-License-Identifier: MIT
//! Native layer data assembled by the OS graph writer; no execution walker.
use super::vocabulary as V;
use super::arch::*;
use modelos_core::Result;
use modelos_core::model::graph::Operand;
use super::Model;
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
    out: &mut [u8],
) -> Result<(usize, NativeLayerBuffers)> {
    let mut writer = Writer::<0, 48, 40, 2048>::new([]);
    let mut bytes = [0; GRAPH_BYTES];
    let n = graph_bytes(model, 7 + model.geometry().layers * 4 + layer, &mut bytes)?;
    let mut hc = [Operand::default(); 5];
    writer.append(&Graph::parse(&bytes[..n])?, &[], &mut hc)?;
    let qsa = model.geometry().is_qsa(layer);
    let n = if qsa {
        decode_qsa(model, layer, &mut bytes)
    } else {
        decode_gdn(model, layer, self_commit, &mut bytes)
    }?;
    let mut attention = [Operand::default(); 17];
    writer.append(
        &Graph::parse(&bytes[..n])?,
        &[(Operand::live(V::GDN_MIXED), hc[3])],
        &mut attention,
    )?;
    let attention_output = attention[if qsa {
        decode_qsa_buffer::OUTPUT
    } else {
        decode_gdn_buffer::OUTPUT
    } as usize];
    let n = graph_bytes(model, 7 + model.geometry().layers * 3 + layer, &mut bytes)?;
    let mut ffn = [Operand::default(); 16];
    writer.append(
        &Graph::parse(&bytes[..n])?,
        &[
            (Operand::live(V::NATIVE_BLOCK_OUTPUT), attention_output),
            (Operand::live(V::NATIVE_INJECTION), hc[2]),
        ],
        &mut ffn,
    )?;
    let buffers = NativeLayerBuffers {
        combined: ffn[15].index,
        injection: ffn[2].index,
        expert_q81: ffn[14].index,
        route_ids: ffn[6].index,
        route_weights: ffn[7].index,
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
