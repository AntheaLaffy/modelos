// SPDX-License-Identifier: MIT
//! Owner ports read from the Image's connected native layer graphs.
use modelos_core::Result;
use modelos_core::model::graph::Graph;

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
impl NativeLayerBuffers {
    /// Buffer ports supplied with the Image's connected layer graph.
    pub(crate) fn parse(graph: &Graph<'_>) -> Result<Self> {
        let (gdn_commit, qsa_commit) = match graph.facts() {
            11 => (Some([graph.fact(5)?, graph.fact(6)?, graph.fact(7)?,
                graph.fact(8)?, graph.fact(9)?, graph.fact(10)?]), None),
            7 => (None, Some([graph.fact(5)?, graph.fact(6)?])),
            _ => return Err(modelos_core::Error::Invalid),
        };
        Ok(Self {
            combined: graph.fact(0)?, injection: graph.fact(1)?,
            expert_q81: graph.fact(2)?, route_ids: graph.fact(3)?, route_weights: graph.fact(4)?,
            gdn_commit, qsa_commit,
        })
    }
}
#[cfg(test)]
#[path = "native_layer_tests.rs"]
mod tests;
