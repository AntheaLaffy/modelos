// SPDX-License-Identifier: MIT
//! Lower graph stages from the same owner that holds their native operands.
use super::{arch, commands::Command, forward::Wave, prompt, prompt_tables::Plan};
use modelos_core::{
    gpu::{Error, Result},
    model::graph::{self, Graph},
};
impl Wave<'_, '_> {
    pub(super) fn graph_mode(
        &self,
        sample: bool,
        prompt: Option<(&Plan, prompt::Tables<'_>)>,
        mut sink: impl FnMut(Command<'_>) -> Result<()>,
    ) -> Result<()> {
        let (logical, requests) = self.shape(prompt)?;
        let mut bytes = [0; arch::GRAPH_BYTES];
        let n = arch::round(self.model, &self.scratch.layout(), sample, &mut bytes)
            .map_err(|_| Error::Bounds)?;
        let graph = Graph::parse(&bytes[..n]).map_err(|_| Error::Invalid)?;
        graph::visit(
            &graph,
            0..self.model.facts().layers,
            1,
            |_| Error::Invalid,
            |op, layer, _| match op {
                "embedding" => self.prelude(logical, &mut sink),
                "input_norm" => self.input_norm(layer, logical, &mut sink),
                "gated_delta" | "attention" => {
                    self.mixing(layer, logical, requests, prompt, &mut sink)
                }
                "feed_forward" => self.feed_forward(layer, logical, prompt.is_some(), &mut sink),
                "final_norm" => self.final_norm(&mut sink),
                "sample" => self.head(prompt, &mut sink),
                _ => Err(Error::Invalid),
            },
        )
        .map(|_| ())
    }
}
