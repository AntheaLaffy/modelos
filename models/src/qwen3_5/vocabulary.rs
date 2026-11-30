// SPDX-License-Identifier: MIT
//! Hybrid graph operations call the existing original native stage builders.
use super::{
    arch::{self, Argument},
    binding::Mixing,
    commands::Command,
    forward::Wave,
    prompt,
    prompt_tables::Plan,
};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::{Error, Result},
    model::graph::{self, Graph, Places, Resolved},
};

type Mode<'p> = Option<(&'p Plan, prompt::Tables<'p>)>;
struct Native<'w, 'm, 'a, 'p> {
    wave: &'w Wave<'m, 'a>,
    prompt: Mode<'p>,
    logical: u32,
    requests: u32,
}
impl Native<'_, '_, '_, '_> {
    fn live_range(&self, role: u32) -> Result<MappedRange<'_>> {
        use arch::live::*;
        let i = self.wave.inputs;
        Ok(match role {
            IDS => i.ids,
            POSITIONS => i.positions,
            GDN_INDICES => i.gdn_indices,
            STORE_INDICES => i.store_indices,
            EXPERT_MASK => i.expert_mask,
            ZEROS => self.wave.scratch.get(super::workspace::Buffer::Zeros)?,
            TOKENS => self.wave.scratch.get(super::workspace::Buffer::Tokens)?,
            KV_INDICES => i.tables.indices,
            PROMPT_INDICES => self.prompt.ok_or(Error::Missing)?.1.indices,
            PROMPT_INITIAL => self.prompt.ok_or(Error::Missing)?.1.has_initial,
            PROMPT_INDPTR => self.prompt.ok_or(Error::Missing)?.1.indptr,
            PROMPT_CHUNKS => self.prompt.ok_or(Error::Missing)?.1.chunk_indices,
            PROMPT_OFFSETS => self.prompt.ok_or(Error::Missing)?.1.chunk_offsets,
            _ => return Err(Error::Invalid),
        })
    }
}
impl Places for Native<'_, '_, '_, '_> {
    fn weight(&self, _: u32, _: u32) -> modelos_core::Result<(u64, u64)> {
        Err(modelos_core::Error::Invalid)
    }
    fn state(&self, group: u32) -> modelos_core::Result<(u64, u64)> {
        if group != 0 {
            return Err(modelos_core::Error::Invalid);
        }
        Ok((self.wave.state.address(), self.wave.state.bytes()))
    }
    fn live(&self, _: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
        let r = self
            .live_range(role)
            .map_err(|_| modelos_core::Error::Invalid)?;
        Ok((r.address(), r.bytes()))
    }
}
impl Native<'_, '_, '_, '_> {
    fn emit(
        &self,
        op: &str,
        layer: u32,
        rows: u32,
        operands: &[Resolved],
        sink: &mut impl FnMut(Command<'_>) -> Result<()>,
    ) -> Result<()> {
        if rows != self.wave.scratch.rows() || !arch::OPERATIONS.contains(&op) {
            return Err(Error::Invalid);
        }
        let args = arch::arguments(op, self.prompt.is_some(), self.wave.state_layout.has_mtp());
        if operands.len() != args.len() {
            return Err(Error::Invalid);
        }
        for (arg, resolved) in args.iter().zip(operands) {
            let r = match *arg {
                Argument::Buffer(b) => self.wave.scratch.get(b)?,
                Argument::State => self.wave.state,
                Argument::Live(role) => self.live_range(role)?,
            };
            if (resolved.value, resolved.bytes) != (r.address(), r.bytes()) {
                return Err(Error::Invalid);
            }
        }
        let wave = self.wave;
        match op {
            "embedding" => wave.prelude(self.logical, sink),
            "input_norm" => wave.input_norm(layer, self.logical, sink),
            "gated_delta" | "attention" => {
                let mixing = &wave.layers.get(layer as usize).ok_or(Error::Bounds)?.mixing;
                if !matches!(
                    (op, mixing),
                    ("gated_delta", Mixing::GatedDelta(_))
                        | ("attention", Mixing::Attention(_))
                ) {
                    return Err(Error::Invalid);
                }
                wave.mixing(layer, self.logical, self.requests, self.prompt, sink)
            }
            "feed_forward" => {
                wave.feed_forward(layer, self.logical, self.prompt.is_some(), sink)
            }
            "final_norm" => wave.final_norm(sink),
            "sample" => wave.head(self.prompt, sink),
            _ => Err(Error::Invalid),
        }
    }
}
impl<'m, 'a> Wave<'m, 'a> {
    pub fn build_graph(
        &self,
        sample: bool,
        sink: impl FnMut(Command<'_>) -> Result<()>,
    ) -> Result<()> {
        self.graph_mode(sample, None, sink)
    }
    pub(super) fn graph_mode(
        &self,
        sample: bool,
        prompt: Mode<'_>,
        mut sink: impl FnMut(Command<'_>) -> Result<()>,
    ) -> Result<()> {
        let (logical, requests) = self.shape(prompt)?;
        let mut bytes = [0; arch::GRAPH_BYTES];
        let n = arch::round(self.model, &self.scratch.layout(), sample, &mut bytes)
            .map_err(|_| Error::Bounds)?;
        let graph = Graph::parse(&bytes[..n]).map_err(|_| Error::Invalid)?;
        arch::validate_rows(&graph, self.scratch.rows()).map_err(|_| Error::Invalid)?;
        let wave = Wave {
            model: self.model,
            layers: self.layers,
            scratch: self.scratch.graph(&graph)?,
            state_layout: self.state_layout,
            state: self.state,
            inputs: self.inputs,
            device: self.device,
            initialize_slots: self.initialize_slots,
        };
        let native = Native {
            wave: &wave,
            prompt,
            logical,
            requests,
        };
        graph::compose(
            &graph,
            &native,
            0..self.model.facts().layers,
            1,
            self.scratch.rows(),
            self.scratch.range().address(),
            |_| Error::Invalid,
            |op, layer, rows, operands| native.emit(op, layer, rows, operands, &mut sink),
        )?;
        Ok(())
    }
}
impl prompt::Wave<'_, '_> {
    pub fn build_graph(
        &self,
        sample: bool,
        sink: impl FnMut(Command<'_>) -> Result<()>,
    ) -> Result<()> {
        self.wave
            .graph_mode(sample, Some((&self.plan, self.tables)), sink)
    }
}
