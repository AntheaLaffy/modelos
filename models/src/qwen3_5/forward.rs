// SPDX-License-Identifier: MIT
//! Native decode/prompt waves, expressed as original kernels and ordered copies.
//! The sole owner stages tables from real KV reservations/row leases, retains
//! every operand and publishes the Request Version only after Step completion.
//! Runtime order comes from `arch` through the OS composer.
use modelos_core::gpu::program::Step;
use crate::qwen::binding::{Model, Hybrid};
use super::{
    binding::{Layer, Mixing},
    commands::emit,
    gate::record,
    layers::{self, Scratch},
    norm, plan, prompt, prompt_tables, sampling, state, tensor,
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
    pub requests: &'a [Request],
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
    pub(super) fn sample_hidden(
        &self,
        s: &Scratch<'_>,
        hidden: MappedRange<'_>,
        sink: &mut impl FnMut(Step<'_, (u32, Op)>) -> Result<()>,
    ) -> Result<()> {
        let m = self.model;
        let f = m.schema().facts();
        let table = m.compiled()?;
        let rows = s.rows();
        layers::fp4(m, s, &m.head()?, hidden, s.get(B::Logits)?, sink)?;
        let spec = table.unique(Op::LogitsFloat32)?;
        let (_, block, shared) = spec.launch_witness();
        let recipe = m.schema().recipe()?;
        let args = [rows, f.vocab, f.vocab, f.vocab, spec.constants()[0], block[0], shared].map(i64::from);
        let addresses = [s.get(B::Logits)?.address(), s.get(B::LogitsFloat)?.address()];
        record(spec.program, Op::LogitsFloat32, &recipe.launch(recipe.entry(b"logits_cast")?, &args, &addresses)?, sink)?;
        sampling::build(
            &m.schema().recipe()?,
            table.unique(Op::ArgMax)?.program,
            rows,
            f.vocab,
            self.device,
            s.get(B::LogitsFloat)?,
            s.get(B::SamplePartial)?,
            s.get(B::Semaphores)?,
            s.get(B::Tokens)?,
            s.get(B::Zeros)?,
            sink,
        )
    }
    /// Requests in this round: the prompt plan's sequences, the verified
    /// Requests, or one per row.
    fn requests(&self, prompt: Option<&super::prompt_tables::Plan>) -> u32 {
        match (prompt, self.inputs.verification) {
            (Some(plan), _) => plan.shape().sequences,
            (None, Some(v)) => v.requests.len() as u32,
            (None, None) => self.scratch.rows(),
        }
    }
    fn prelude(
        &self,
        residual: MappedRange<'_>,
        sink: &mut impl FnMut(Step<'_, (u32, Op)>) -> Result<()>,
    ) -> Result<()> {
        let m = self.model;
        let s = &self.scratch;
        let rows = s.rows();
        let table = m.compiled()?;
        let f = m.schema().facts();
        self.state_layout.initialize_rows(
            m.schema(),
            self.initialize_slots,
            self.state,
            s.get(B::Zeros)?,
            &mut *sink,
        )?;
        let spec = table.unique(Op::Embedding)?;
        let (grid, _, _) = spec.launch_witness();
        tensor::embedding(
            &m.schema().recipe()?,
            spec.program,
            rows,
            f.hidden,
            f.vocab,
            grid[0],
            f.hidden,
            self.inputs.ids,
            m.tensor(b"model.embed_tokens.weight")?.range(),
            residual,
            sink,
        )
    }
    fn input_norm(
        &self,
        i: u32,
        [residual, hidden]: [MappedRange<'_>; 2],
        sink: &mut impl FnMut(Step<'_, (u32, Op)>) -> Result<()>,
    ) -> Result<()> {
        let m = self.model;
        let s = &self.scratch;
        let rows = s.rows();
        let table = m.compiled()?;
        let layer = &self.layers[i as usize];
        let kind = if i == 0 {
            norm::Kind::Rms
        } else {
            norm::Kind::Residual
        };
        let (program, n) = table.norm(kind)?;
        let views = if i == 0 {
            [residual, layer.input_norm.range(), hidden]
        } else {
            [hidden, residual, layer.input_norm.range()]
        };
        emit(program, &n.build(&m.schema().recipe()?, rows, kind, views)?, &mut *sink)?;
        Ok(())
    }
    fn mixing(
        &self,
        i: u32,
        prompt: Option<(&super::prompt_tables::Plan, super::prompt::Tables<'_>)>,
        sink: &mut impl FnMut(Step<'_, (u32, Op)>) -> Result<()>,
    ) -> Result<()> {
        let m = self.model;
        let s = &self.scratch;
        let layer = &self.layers[i as usize];
        match &layer.mixing {
            Mixing::GatedDelta(w) => {
                let (conv, recurrent) = self.state_layout.gdn(m.schema(), i, self.state)?;
                if let Some((plan, tables)) = prompt {
                    super::prompt::Gdn {
                        model: m,
                        scratch: s,
                        weights: w,
                        state: [conv, recurrent],
                        tables,
                        shape: plan.shape(),
                    }
                    .build(&mut *sink)?;
                } else if let Some(v) = self.inputs.verification {
                    self.recipe_stage(b"gdn_projections", i, sink)?;
                    let (programs, convolution) = m.compiled()?.gdn(m.schema())?;
                    let (program, recurrence) = m.schema().mtp()?.ok_or(Error::Missing)?.gdn(m.schema())?;
                    super::gdn::MtpVerification {
                        convolution, recurrence, programs: [programs[0], program], requests: v.requests,
                        conv: super::gdn::ConvolutionBuffers {
                            projected_qkvz: s.get(B::Packed)?, projected_ba: s.get(B::GateBa)?,
                            state: conv, weight: w.convolution.range(), indices: self.inputs.gdn_indices,
                            qkv: s.get(B::Qkv)?, z: s.get(B::Z)?, b: s.get(B::B)?, a: s.get(B::A)?,
                        },
                        histories: self.state_layout.convolution_histories(m.schema(), i, self.state)?,
                        gdn: super::gdn::MtpBuffers {
                            mixed_qkv: s.get(B::Qkv)?, a: s.get(B::A)?, b: s.get(B::B)?,
                            a_log: w.a_log.range(), dt_bias: w.dt_bias.range(),
                            state_indices: v.state_indices, cu_seqlens: v.cu_seqlens, accepted: v.accepted,
                            state: recurrent, gate: s.get(B::Z)?, norm_weight: w.norm.range(), output: s.get(B::Normalized)?,
                        },
                    }.build(&m.schema().recipe()?, &mut *sink)?;
                    self.recipe_stage(b"gdn_output", i, sink)?;
                } else {
                    self.recipe_stage(b"gated_delta", i, sink)?;
                }
            }
            Mixing::Attention(_) => self.recipe_stage(b"attention", i, sink)?,
        }
        Ok(())
    }
    fn recipe_stage(&self, name: &[u8], layer: u32, sink: &mut impl FnMut(Step<'_, (u32, Op)>) -> Result<()>) -> Result<()> {
        let l = &self.layers[layer as usize];
        let input = |name: &[u8]| -> Result<i64> {
            if let Some(b) = B::ALL.into_iter().find(|b| b.name().as_bytes() == name) {
                return Ok(self.scratch.get(b)?.address() as i64);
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
                    "gate_up" | "down" => {
                        let w = if group == "gate_up" { &l.gate_up } else { &l.down };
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
                        self.state_layout.mtp_kv(self.state)?
                    } else { self.state_layout.kv(self.model.schema(), layer, self.state)? };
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
                "semaphore_bytes" => self.scratch.get(B::Semaphores)?.bytes() as i64,
                "zero_bytes" => self.scratch.get(B::Zeros)?.bytes() as i64,
                "gdn_indices" => self.inputs.gdn_indices.address() as i64,
                "conv_state" | "recurrent_state" => {
                    let (conv, recurrent) = self.state_layout.gdn(self.model.schema(), layer, self.state)?;
                    if name == "conv_state" { conv.address() as i64 } else { recurrent.address() as i64 }
                }
                "ba" | "conv_weight" | "a_log" | "dt_bias" | "gdn_norm" => {
                    let Mixing::GatedDelta(w) = &l.mixing else { return Err(Error::Invalid); };
                    match name { "ba" => w.ba, "conv_weight" => w.convolution, "a_log" => w.a_log, "dt_bias" => w.dt_bias, _ => w.norm }.range().address() as i64
                }
                _ => return Err(Error::Invalid),
            })
        };
        super::commands::stage(&self.model.schema().recipe()?, name, self.scratch.rows(), self.device.compute_units, input, sink)
    }

    fn final_norm(
        &self,
        [residual, hidden]: [MappedRange<'_>; 2],
        target: Option<MappedRange<'_>>,
        sink: &mut impl FnMut(Step<'_, (u32, Op)>) -> Result<()>,
    ) -> Result<()> {
        let m = self.model;
        let s = &self.scratch;
        let rows = s.rows();
        let table = m.compiled()?;
        let (program, n) = table.norm(norm::Kind::Residual)?;
        emit(
            program,
            &n.build(
                &m.schema().recipe()?,
                rows,
                norm::Kind::Residual,
                [hidden, residual, m.tensor(b"model.norm.weight")?.range()],
            )?,
            &mut *sink,
        )?;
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
            "embedding" => self.prelude(v(3)?, sink),
            "input_norm" => self.input_norm(layer, [v(0)?, v(1)?], sink),
            "gated_delta" | "attention" => {
                self.mixing(layer, prompt, sink)
            }
            "feed_forward" => self.recipe_stage(b"feed_forward", layer, sink),
            "final_norm" => self.final_norm([v(0)?, v(1)?], o.get(2).map(|_| v(2)).transpose()?, sink),
            "draft" => self.recipe_stage(b"draft", 0, sink),
            "sample" if s.layout().is_prompt() => {
                let sequences = prompt.map_or(1, |(plan, _)| plan.shape().sequences);
                let tails = (0..sequences).map(|i| {
                    prompt.map_or_else(|| self.inputs.requests[0].tokens - 1, |(plan, _)| plan.last_row(i))
                });
                prompt::gather_head(self.model, s, tails, &mut *sink)?;
                self.sample_hidden(&s.sample()?, s.get(B::HeadHidden)?, sink)
            }
            "sample" => self.sample_hidden(s, v(0)?, sink),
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
