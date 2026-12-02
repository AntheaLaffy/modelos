// SPDX-License-Identifier: MIT
//! Native decode/prompt waves, expressed as original kernels and ordered copies.
//! The sole owner stages tables from real KV reservations/row leases, retains
//! every operand and publishes the Request Version only after Step completion.
//! Runtime order comes from `arch` through the OS composer.
use modelos_core::gpu::program::Step;
use crate::qwen::binding::{Model, Hybrid};
use super::{
    binding::{Layer, Mixing},
    layers::Scratch,
    plan, prompt, prompt_tables, sampling, state,
    workspace::Buffer as B,
    Op,
};
use modelos_core::gpu::{Error, Result};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::model::graph::{Places, Resolved};
#[derive(Clone, Copy)]
pub struct Tables<'a> {
    pub query_indptr: MappedRange<'a>,
    pub kv_indptr: MappedRange<'a>,
    pub indices: MappedRange<'a>,
    pub last_page: MappedRange<'a>,
    pub requests: MappedRange<'a>,
    pub query_tiles: MappedRange<'a>,
    pub kv_tiles: MappedRange<'a>,
    pub merge_indptr: MappedRange<'a>,
    pub output_indptr: MappedRange<'a>,
    pub valid: MappedRange<'a>,
    pub chunk_size: MappedRange<'a>,
    pub total_rows: MappedRange<'a>,
}
#[derive(Clone, Copy)]
pub struct Inputs<'a> {
    pub ids: MappedRange<'a>,
    pub positions: MappedRange<'a>,
    pub gdn_indices: MappedRange<'a>,
    pub store_indices: MappedRange<'a>,
    pub expert_mask: MappedRange<'a>,
    pub tables: Tables<'a>,
    pub summary: plan::Summary,
    pub verification: Option<Verification<'a>>,
    /// CPU lease identities in the same row order as the query tables.
    pub requests: &'a [Request],
    /// Multi-query target verification and shifted-token MTP priming need
    /// the original causal entry, independently of the matrix scratch shape.
    pub causal: bool,
}
/// CPU Request identities and device tables staged together by metadata.
#[derive(Clone, Copy)]
pub struct Verification<'a> {
    pub state_indices: MappedRange<'a>,
    pub cu_seqlens: MappedRange<'a>,
    pub accepted: MappedRange<'a>,
}
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Request {
    pub slot: u32,
    pub tokens: u32,
    /// Zero after prefill/restore; otherwise the prior accepted input count.
    pub previous: u32,
}
/// What a round adds to the shared wave: nothing for decode, the chunk plan and
/// tables for a prompt, and the shifted ids and hidden rows for an MTP draft.
pub enum Round<'a> {
    Decode,
    Prompt(prompt_tables::Plan, prompt::Tables<'a>),
    Draft { ids: MappedRange<'a>, hidden: MappedRange<'a> },
}
pub struct Wave<'m, 'a> {
    pub model: &'m Model<'a, Hybrid<'a>>,
    pub layers: &'m [Layer<'a>],
    pub scratch: Scratch<'a>,
    pub state_layout: state::Layout,
    pub state: MappedRange<'a>,
    pub inputs: Inputs<'a>,
    pub device: sampling::Device,
    /// Only newly admitted Request slots from this exact retained metadata.
    pub initialize_slots: &'m [u32],
    pub round: Round<'a>,
}
impl Wave<'_, '_> {
    /// Requests in this round: the prompt plan's sequences, the verified
    /// Requests, or one per row.
    fn requests(&self, prompt: Option<&super::prompt_tables::Plan>) -> u32 {
        match (prompt, self.inputs.verification) {
            (Some(plan), _) => plan.shape().sequences,
            (None, Some(_)) => self.inputs.requests.len() as u32,
            (None, None) => self.scratch.rows(),
        }
    }
    fn verify_gdn(&self, i: u32, o: &[Resolved], sink: &mut impl FnMut(Step<'_, (u32, Op)>) -> Result<()>) -> Result<()> {
        let m = self.model;
        let s = &self.scratch;
        let Mixing::GatedDelta(w) = &self.layers[i as usize].mixing else { return Err(Error::Invalid); };
        let v = self.inputs.verification.unwrap();
        let state = self.stage_state(o)?;
        let (conv, recurrent) = self.state_layout.gdn(m.schema(), i, state)?;
        self.recipe_stage(b"gdn_projections", i, s, o, sink)?;
        super::gdn::MtpVerification {
            requests: self.inputs.requests,
            conv: super::gdn::ConvolutionBuffers {
                projected_qkvz: s.at(&o[1])?, projected_ba: s.at(&o[2])?,
                state: conv, weight: w.convolution.range(), indices: modelos_core::memory::state::transfer::MappedRange::new(self.inputs.gdn_indices.mapping(), o[8].value - self.inputs.gdn_indices.mapping().virtual_address(), o[8].bytes),
                qkv: s.at(&o[3])?, z: s.get(B::Z)?, b: s.get(B::B)?, a: s.get(B::A)?,
            },
            histories: self.state_layout.convolution_histories(m.schema(), i, state)?,
            gdn: super::gdn::MtpBuffers {
                mixed_qkv: s.at(&o[3])?, a: s.get(B::A)?, b: s.get(B::B)?,
                a_log: w.a_log.range(), dt_bias: w.dt_bias.range(),
                state_indices: v.state_indices, cu_seqlens: v.cu_seqlens, accepted: v.accepted,
                state: recurrent, gate: s.get(B::Z)?, norm_weight: w.norm.range(), output: s.at(&o[5])?,
            },
        }.build(&m.schema().recipe()?, &mut *sink)?;
        self.recipe_stage(b"gdn_output", i, s, o, sink)?;
        Ok(())
    }
    fn stage_state(&self, o: &[Resolved]) -> Result<MappedRange<'_>> {
        let state = o.iter().find(|r| r.kind == modelos_core::model::graph::Operand::STATE);
        state.map_or(Ok(self.state), |r| self.state.sub(r.value - self.state.address(), r.bytes))
    }
    fn recipe_stage(&self, name: &[u8], layer: u32, scratch: &Scratch<'_>, o: &[Resolved], sink: &mut impl FnMut(Step<'_, (u32, Op)>) -> Result<()>) -> Result<()> {
        let l = &self.layers[layer as usize];
        let state = self.stage_state(o)?;
        let input = |name: &[u8]| -> Result<i64> {
            if let Some(b) = B::ALL.into_iter().find(|b| b.name().as_bytes() == name) {
                return Ok(scratch.get(b)?.address() as i64);
            }
            let name = core::str::from_utf8(name).map_err(|_| Error::Invalid)?;
            if let Some(field) = name.strip_prefix("table.") {
                let t = self.inputs.tables;
                let v = match field {
                    "indices" => t.indices, "kv_indptr" => t.kv_indptr, "last_page" => t.last_page,
                    "query_indptr" => t.query_indptr, "requests" => t.requests, "query_tiles" => t.query_tiles,
                    "kv_tiles" => t.kv_tiles, "merge_indptr" => t.merge_indptr, "output_indptr" => t.output_indptr,
                    "valid" => t.valid, "chunk_size" => t.chunk_size, "total_rows" => t.total_rows, _ => return Err(Error::Invalid),
                };
                return Ok(v.address() as i64);
            }
            if let Some(field) = name.strip_prefix("prompt.") {
                let Round::Prompt(plan, _) = &self.round else { return Err(Error::Invalid); };
                let shape = plan.shape();
                return Ok(match field { "tokens" => shape.tokens.into(), "sequences" => shape.sequences.into(), "chunks" => shape.chunks.into(), "maximum" => shape.maximum.into(), _ => return Err(Error::Invalid) });
            }
            if let Some((group, field)) = name.split_once('.') {
                if group == "mtp" {
                    let w = self.model.mtp()?.ok_or(Error::Missing)?;
                    let v = match field {
                        "fc" => w.fc, "qkv" => w.qkv, "output" => w.output, "gate_up" => w.gate_up, "down" => w.down,
                        "input_norm" => w.input_norm, "output_norm" => w.output_norm, "norm" => w.norm,
                        "embedding_norm" => w.embedding_norm, "hidden_norm" => w.hidden_norm, _ => return Err(Error::Invalid),
                    };
                    return Ok(v.range().address() as i64);
                }
                let v = match group {
                    "gate_up" | "down" | "head" => {
                        let head;
                        let w = match group { "gate_up" => &l.gate_up, "down" => &l.down, _ => { head = self.model.head()?; &head } };
                        match field { "weight" => w.weight, "scale" => w.input_scale_inv, "alpha" => w.alpha, "weight_scale" => w.weight_scale, _ => return Err(Error::Invalid) }
                    }
                    "mix" | "out" => {
                        let (mix, out) = match &l.mixing { Mixing::GatedDelta(w) => (&w.qkvz,&w.output), Mixing::Attention(w) => (&w.qkv,&w.output) };
                        let w = if group == "mix" { mix } else { out };
                        match field { "weight" => w.weight, "scale" => w.input_scale, "alpha" => w.alpha, "weight_scale" => w.weight_scale, _ => return Err(Error::Invalid) }
                    }
                    _ => return Err(Error::Invalid),
                };
                return Ok(v.range().address() as i64);
            }
            Ok(match name {
                "gathered" => i64::from(self.scratch.layout().is_prompt()),
                "first_layer" => i64::from(layer == 0),
                "input_norm" => l.input_norm.range().address() as i64,
                "final_norm" => self.model.tensor(b"model.norm.weight")?.range().address() as i64,
                "ids" => self.inputs.ids.address() as i64,
                "max_threads_per_sm" => self.device.max_threads_per_sm.into(),
                "tokens" => self.inputs.summary.rows.into(),
                "requests" => match &self.round {
                    Round::Draft { .. } if !self.inputs.requests.is_empty() => self.inputs.requests.len() as i64,
                    Round::Prompt(p,_) => self.requests(Some(p)).into(), _ => self.requests(None).into(),
                },
                "partition" => i64::from(self.inputs.summary.partition),
                "blocks" => self.inputs.summary.blocks.into(),
                "cores" => self.device.compute_units.into(),
                "causal" => i64::from(self.inputs.causal),
                "kv_slots" => i64::from(self.state_layout.kv_tokens())+1,
                "positions" => self.inputs.positions.address() as i64,
                "store_indices" => self.inputs.store_indices.address() as i64,
                "key_cache" | "value_cache" => {
                    let (k,v) = if matches!(self.round,Round::Draft {..}) {
                        self.state_layout.mtp_kv(state)?
                    } else { self.state_layout.kv(self.model.schema(), layer, state)? };
                    if name == "key_cache" {k.address() as i64} else {v.address() as i64}
                }
                "query_norm" | "key_norm" | "rotary" | "axis_map" | "key_scale" | "value_scale" => {
                    let v = if matches!(self.round,Round::Draft {..}) {
                        let w = self.model.mtp()?.ok_or(Error::Missing)?;
                        match name { "query_norm" => w.query_norm, "key_norm" => w.key_norm, "rotary" => w.rotary, "key_scale" => w.key_scale, "value_scale" => w.value_scale, _ => return Err(Error::Invalid) }
                    } else {
                        let Mixing::Attention(w) = &l.mixing else { return Err(Error::Invalid); };
                        match name { "query_norm" => w.query_norm, "key_norm" => w.key_norm, "rotary" => w.rotary, "axis_map" => w.axis_map, "key_scale" => w.key_scale, _ => w.value_scale }
                    };
                    v.range().address() as i64
                }
                "output_norm" => l.output_norm.range().address() as i64,
                "expert_mask" => self.inputs.expert_mask.address() as i64,
                "materialized" => i64::from(matches!(self.round, Round::Prompt(..)) || matches!(l.mixing, Mixing::Attention(_))),
                "embedding" => self.model.tensor(b"model.embed_tokens.weight")?.range().address() as i64,
                "draft_ids" | "draft_hidden" => {
                    let Round::Draft {ids,hidden} = self.round else { return Err(Error::Invalid); };
                    if name == "draft_ids" {ids.address() as i64} else {hidden.address() as i64}
                }
                "semaphore_bytes" => scratch.get(B::Semaphores)?.bytes() as i64,
                "zero_bytes" => scratch.get(B::Zeros)?.bytes() as i64,
                "gdn_indices" => self.inputs.gdn_indices.address() as i64,
                "conv_state" | "recurrent_state" => {
                    let (conv, recurrent) = self.state_layout.gdn(self.model.schema(), layer, state)?;
                    if name == "conv_state" { conv.address() as i64 } else { recurrent.address() as i64 }
                }
                "ba" | "conv_weight" | "a_log" | "dt_bias" | "gdn_norm" => {
                    let Mixing::GatedDelta(w) = &l.mixing else { return Err(Error::Invalid); };
                    match name { "ba" => w.ba, "conv_weight" => w.convolution, "a_log" => w.a_log, "dt_bias" => w.dt_bias, _ => w.norm }.range().address() as i64
                }
                _ => return Err(Error::Invalid),
            })
        };
        let mut addresses = [0; modelos_core::model::graph::OPERANDS];
        for (at, r) in addresses.iter_mut().zip(o) { *at = r.value; }
        super::commands::stage(&self.model.schema().recipe()?, name, scratch.rows(), self.device.compute_units, input, &addresses[..o.len()], sink)
    }

    fn final_norm(
        &self,
        o: &[Resolved],
        target: Option<MappedRange<'_>>,
        sink: &mut impl FnMut(Step<'_, (u32, Op)>) -> Result<()>,
    ) -> Result<()> {
        let m = self.model;
        let s = &self.scratch;
        let hidden = s.at(&o[1])?;
        self.recipe_stage(b"final_norm", 0, s, &o[..2], sink)?;
        if let Some(target_rows) = target {
            // vLLM passes the target's final normalized hidden rows to its
            // MTP proposer. Keep every live row before the shared scratch is
            // reused for prompt KV priming and the two draft passes.
            sink(Step::Copy {
                source: hidden.address(),
                destination: target_rows.address(),
                bytes: ((self.inputs.summary.rows * m.schema().facts().hidden) * 2),
            })?;
            let mut row = 0u32;
            for request in self.inputs.requests {
                let lease = request.slot - 1;
                let columns = if self.inputs.verification.is_some() {
                    request.tokens
                } else {
                    1
                };
                for column in 0..columns {
                    let source_row = if self.inputs.verification.is_some() {
                        row + column
                    } else {
                        row + request.tokens - 1
                    };
                    let target = self.state_layout.mtp_hidden(self.state, lease, column)?;
                    sink(Step::Copy {
                        source: target_rows.address()
                            + source_row as u64 * self.state_layout.hidden_row_bytes(),
                        destination: target.address(),
                        bytes: target.bytes() as u32,
                    })?;
                }
                row = row + request.tokens;
            }
        }
        Ok(())
    }
}
impl Wave<'_, '_> {
    /// Lower one composed stage; its buffer operands are the composer's
    /// resolved addresses (operand order: `tools/arch/graph.rs`).
    pub fn lower(
        &self,
        op: &str,
        layer: u32,
        o: &[Resolved],
        sink: &mut impl FnMut(Step<'_, (u32, Op)>) -> Result<()>,
    ) -> Result<()> {
        let s = &self.scratch;
        let v = |i: usize| s.at(o.get(i).ok_or(Error::Invalid)?);
        let prompt = match &self.round {
            Round::Prompt(plan, tables) => Some((plan, *tables)),
            _ => None,
        };
        match op {
            "embedding" => {
                self.state_layout.initialize_rows(self.model.schema(), self.initialize_slots,
                    self.stage_state(o)?, s.get(B::Zeros)?, &mut *sink)?;
                self.recipe_stage(b"embedding", 0, s, o, sink)
            },
            "input_norm" => self.recipe_stage(b"input_norm", layer, s, o, sink),
            "gated_delta" if prompt.is_some() => self.recipe_stage(b"gdn_prompt", layer, s, o, sink),
            "gated_delta" if self.inputs.verification.is_some() => self.verify_gdn(layer, o, sink),
            "gated_delta" | "attention" => self.recipe_stage(op.as_bytes(), layer, s, o, sink),
            "feed_forward" => self.recipe_stage(b"feed_forward", layer, s, o, sink),
            "final_norm" => self.final_norm(o, o.get(2).map(|_| v(2)).transpose()?, sink),
            "draft" => self.recipe_stage(b"draft", 0, s, o, sink),
            "sample" if s.layout().is_prompt() => {
                let sequences = prompt.map_or(1, |(plan, _)| plan.shape().sequences);
                let tails = (0..sequences).map(|i| {
                    prompt.map_or_else(|| self.inputs.summary.rows - 1, |(plan, _)| plan.last_row(i))
                });
                prompt::gather_head(self.model, s, [v(0)?, v(1)?], tails, &mut *sink)?;
                self.recipe_stage(b"sample", 0, &s.sample()?, &o[..8], sink)
            }
            "sample" => self.recipe_stage(b"sample", 0, s, o, sink),
            _ => Err(Error::Invalid),
        }
    }
}
fn place(range: Result<MappedRange<'_>>) -> modelos_core::Result<(u64, u64)> {
    range.map(|r| (r.address(), r.bytes())).map_err(|_| modelos_core::Error::Invalid)
}
/// The hybrid graph's state group 0 and Live ports (`tools/arch/graph.rs`):
/// 0..7 for every round, a prompt's chunk tables as 8..12, a draft's ids and
/// hidden rows as 13 and 14.
impl Places for Wave<'_, '_> {
    fn state(&self, _: u32) -> modelos_core::Result<(u64, u64)> {
        place(Ok(self.state))
    }
    fn live(&self, _: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
        let i = &self.inputs;
        let t = || match &self.round {
            Round::Prompt(_, t) => Ok(*t),
            _ => Err(Error::Invalid),
        };
        place(match role {
            0 => Ok(i.ids),
            1 => Ok(i.positions),
            2 => Ok(i.gdn_indices),
            3 => Ok(i.store_indices),
            4 => Ok(i.expert_mask),
            5 => self.scratch.get(B::Zeros),
            6 => self.scratch.get(B::Tokens),
            7 => Ok(i.tables.indices),
            8 => t().map(|t| t.indices),
            9 => t().map(|t| t.has_initial),
            10 => t().map(|t| t.indptr),
            11 => t().map(|t| t.chunk_indices),
            12 => t().map(|t| t.chunk_offsets),
            13 | 14 => match &self.round {
                Round::Draft { ids, hidden } => Ok(if role == 13 { *ids } else { *hidden }),
                _ => Err(Error::Invalid),
            },
            _ => Err(Error::Invalid),
        })
    }
}
