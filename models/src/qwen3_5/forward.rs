// SPDX-License-Identifier: MIT
//! Native decode/prompt waves, expressed as original kernels and ordered copies.
//! The sole owner stages tables from real KV reservations/row leases, retains
//! every operand and publishes the Request Version only after Step completion.
//! Runtime order comes from `arch` through the OS composer.
use modelos_core::gpu::program::{CopyOperands, Step};
use core::{mem::MaybeUninit, ops::Range};
use crate::qwen::binding::Model;
use super::{
    binding::Layer,
    image::{Layer as Kind, Schema},
    layers::Scratch,
    plan, prompt, prompt_tables, sampling, state,
    workspace::Buffer as B,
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
    /// Zero after prefill/restore/promotion; otherwise the prior accepted count.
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
    pub model: &'m Model<'a, Schema<'a>>,
    pub layers: &'m [Layer],
    pub scratch: Scratch<'a>,
    pub state_layout: state::Layout,
    pub state: MappedRange<'a>,
    pub inputs: Inputs<'a>,
    pub device: sampling::Device,
    /// Only newly admitted Request slots from this exact retained metadata.
    pub initialize_slots: &'m [u32],
    pub round: Round<'a>,
}
/// The dynamic COPY ports, in the same order as their recorded commands.
pub struct CopyPorts<'a> {
    pub operands: &'a [CopyOperands],
    initialize: Range<usize>,
    histories: Range<usize>,
    hidden: Range<usize>,
    head: Range<usize>,
}
impl CopyPorts<'_> {
    /// Lengths of the hidden-save and head-gather phases, which sit at different graph points.
    pub fn phases(&self) -> [usize; 2] { [self.hidden.len(), self.head.len()] }
    fn emit(&self, range: Range<usize>, sink: &mut impl FnMut(Step<'_>, &mut dyn Iterator<Item = (usize, u16, u64, u64)>, Option<usize>) -> Result<()>) -> Result<()> {
        for port in range {
            let CopyOperands { source, destination, bytes } = self.operands[port];
            sink(Step::Copy { source, destination, bytes }, &mut core::iter::empty(), Some(port))?;
        }
        Ok(())
    }
}
impl Wave<'_, '_> {
    /// Bind operands once. Recording consumes these ports; replay only patches
    /// the retained COPY slots. Only admitted drafts retain the target snapshot.
    pub fn copy_ports<'p>(&self, sample: bool, retain_target: bool, storage: &'p mut [MaybeUninit<CopyOperands>]) -> Result<CopyPorts<'p>> {
        let mut count = 0;
        let mut write = |copy: CopyOperands| -> Result<()> {
            storage[count].write(copy);
            count += 1;
            Ok(())
        };
        self.state_layout.initialize_rows(self.initialize_slots, matches!(self.round, Round::Prompt(..)), self.state,
            self.scratch.get(B::Zeros), &mut write)?;
        let initialize = 0..count;
        if self.inputs.verification.is_some() && !matches!(self.round, Round::Prompt(..)) {
            let cell = self.state_layout.cell_bytes()[0];
            for layer in self.layers {
                if layer.kind != Kind::GatedDelta { continue; }
                let (conv, _) = self.state_layout.gdn(layer.state_rank, self.state);
                let histories = self.state_layout.convolution_histories(layer.state_rank, self.state);
                let addresses = |q: &Request, column: u32| {
                    (conv.address() + u64::from(q.slot) * cell,
                     histories.address() + (u64::from(q.slot) * u64::from(self.state_layout.mtp_columns()) + u64::from(column)) * cell)
                };
                let mut copy = |source, destination| {
                    storage[count].write(CopyOperands { source, destination, bytes: cell as u32 });
                    count += 1;
                };
                for q in self.inputs.requests.iter().filter(|q| q.previous != 0) {
                    let (canonical, history) = addresses(q, q.previous - 1);
                    copy(history, canonical);
                }
                for q in self.inputs.requests { for column in 0..q.tokens {
                    let (canonical, history) = addresses(q, column);
                    copy(canonical, history);
                } }
            }
        }
        let histories = initialize.end..count;
        let mut write = |copy: CopyOperands| -> Result<()> {
            storage[count].write(copy);
            count += 1;
            Ok(())
        };
        if self.state_layout.has_mtp() && !matches!(self.round, Round::Draft { .. }) {
            let hidden = self.scratch.get(B::Hidden);
            let bytes = self.state_layout.hidden_row_bytes();
            if retain_target {
                write(CopyOperands { source: hidden.address(), destination: self.scratch.get(B::MtpTarget).address(),
                    bytes: (u64::from(self.inputs.summary.rows) * bytes) as u32 })?;
            }
            let mut row = 0;
            let hidden_start = count;
            for q in self.inputs.requests {
                let verifying = self.inputs.verification.is_some();
                let index = row + if verifying { 0 } else { q.tokens - 1 };
                let copy = CopyOperands { source: hidden.address() + u64::from(index) * bytes,
                    destination: self.state_layout.mtp_hidden(self.state, q.slot - 1, 0).address(), bytes: (u64::from(if verifying { q.tokens } else { 1 }) * bytes) as u32 };
                // Adjacent rows with adjacent destination slots share one COPY and its acquire.
                if count > hidden_start && { let p = unsafe { storage[count - 1].assume_init_ref() };
                    p.source + u64::from(p.bytes) == copy.source && p.destination + u64::from(p.bytes) == copy.destination } {
                    unsafe { storage[count - 1].assume_init_mut() }.bytes += copy.bytes;
                } else {
                    storage[count].write(copy);
                    count += 1;
                }
                row += q.tokens;
            }
        }
        let hidden = histories.end..count;
        if let (true, Round::Prompt(prompt, _)) = (sample, &self.round) {
            let sequences = prompt.shape().sequences;
            let mut row = 0;
            prompt::gather_head(self.model,
                [self.scratch.get(B::Hidden), self.scratch.get(B::HeadHidden)],
                (0..sequences).map(|i| {
                    row += prompt.requests[i as usize].tokens;
                    row - 1
                }),
                &mut |copy| {
                    storage[count].write(copy); count += 1; Ok(())
                })?;
        }
        let head = hidden.end..count;
        Ok(CopyPorts { operands: unsafe { storage[..count].assume_init_ref() }, initialize, histories, hidden, head })
    }
    fn recipe_stage(&self, name: &[u8], layer: u32, o: &[Resolved], bindings: &[(u16, u64)], sink: &mut impl FnMut(Step<'_>, &mut dyn Iterator<Item = (usize, u16, u64, u64)>) -> Result<()>) -> Result<()> {
        let l = &self.layers[layer as usize];
        let requests = match &self.round {
            Round::Prompt(plan, _) => plan.shape().sequences,
            Round::Draft { .. } if !self.inputs.requests.is_empty() => self.inputs.requests.len() as u32,
            _ if self.inputs.verification.is_some() => self.inputs.requests.len() as u32,
            _ => self.scratch.layout.rows(),
        };
        let input = |name: &[u8]| -> Result<i64> {
            let name = core::str::from_utf8(name).map_err(|_| Error::Invalid)?;
            if let Some(field) = name.strip_prefix("prompt.") {
                let Round::Prompt(plan, _) = &self.round else { return Err(Error::Invalid); };
                let shape = plan.shape();
                return Ok(match field { "tokens" => shape.tokens.into(), "sequences" => shape.sequences.into(), "chunks" => shape.chunks.into(), "maximum" => shape.maximum.into(), _ => return Err(Error::Invalid) });
            }
            Ok(match name {
                "gathered" => i64::from(self.scratch.layout.is_prompt()),
                "first_layer" => i64::from(layer == 0),
                "max_threads_per_sm" => self.device.max_threads_per_sm.into(),
                "tokens" => self.inputs.summary.rows.into(),
                "requests" => requests.into(),
                "partition" => i64::from(self.inputs.summary.partition),
                "blocks" => self.inputs.summary.blocks.into(),
                "cores" => self.device.compute_units.into(),
                "causal" => i64::from(self.inputs.causal),
                "kv_slots" => i64::from(self.state_layout.kv_tokens())+1,
                "materialized" => i64::from(matches!(self.round, Round::Prompt(..)) || l.kind == Kind::Attention),
                "semaphore_bytes" => self.scratch.get(B::Semaphores).bytes() as i64,
                "zero_bytes" => self.scratch.get(B::Zeros).bytes() as i64,
                _ => return Err(Error::Invalid),
            })
        };
        let mut addresses = [0; modelos_core::model::graph::OPERANDS];
        for (at, r) in addresses.iter_mut().zip(o) { *at = r.value; }
        let rows = if name == b"sample" { self.scratch.layout.sample_rows() } else { self.scratch.layout.rows() };
        let mut key = [0; 64];
        key[..name.len()].copy_from_slice(name);
        key[name.len()..name.len()+4].copy_from_slice(&rows.to_le_bytes());
        self.model.schema().recipe.stage(&key[..name.len()+4], self.device.compute_units, input, &addresses[..o.len()], (&|_| (0, 0), bindings), sink)
    }
    /// Lower one composed stage; its buffer operands are the composer's
    /// resolved addresses (operand order: `tools/arch/graph.rs`).
    pub fn lower(
        &self,
        op: &str,
        layer: u32,
        o: &[Resolved],
        bindings: &[(u16, u64)],
        ports: &mut CopyPorts<'_>,
        sink: &mut impl FnMut(Step<'_>, &mut dyn Iterator<Item = (usize, u16, u64, u64)>, Option<usize>) -> Result<()>,
    ) -> Result<()> {
        let save_hidden = op == "final_norm" && o.last().is_some_and(|r| r.kind == modelos_core::model::graph::Operand::STATE);
        let name: &[u8] = match op {
            "embedding" => { ports.emit(ports.initialize.clone(), sink)?; b"embedding" }
            "gated_delta" if matches!(self.round, Round::Prompt(..)) => b"gdn_prompt",
            "gated_delta" if self.inputs.verification.is_some() => {
                let s = &self.scratch;
                let weight = |suffix: &[u8]| {
                    let at = o.iter().position(|r| r.kind == modelos_core::model::graph::Operand::WEIGHT && self.model.binding.directory().tensor(r.index).name.ends_with(suffix)).unwrap();
                    Ok::<_, Error>((self.model.binding.mapped(self.model.binding.directory().tensor(o[at].index)).map_err(|_| Error::Invalid)?, bindings[at]))
                };
                let v = self.inputs.verification.unwrap();
                let state = o.iter().find(|r| r.kind == modelos_core::model::graph::Operand::STATE);
                let state = state.map_or(self.state, |r| self.state.sub(r.value - self.state.address(), r.bytes));
                let (conv, recurrent) = self.state_layout.gdn(self.layers[layer as usize].state_rank, state);
                let workspace = bindings[o.iter().position(|r| r.kind == modelos_core::model::graph::Operand::BUFFER).unwrap()];
                let metadata = bindings[8];
                let state_port = bindings[o.iter().position(|r| r.kind == modelos_core::model::graph::Operand::STATE).unwrap()];
                self.recipe_stage(b"gdn_projections", layer, o, bindings, &mut |c, pointers| sink(c, pointers, None))?;
                let mut port = ports.histories.start;
                ports.histories.start += self.inputs.requests.iter().map(|q| q.tokens as usize + usize::from(q.previous != 0)).sum::<usize>();
                super::gdn::verify(&self.model.schema().recipe, self.inputs.requests, &ports.operands[port..ports.histories.start], &[
                        (b"projected_qkvz".as_slice(), (s.at(&o[1]), workspace)), (b"projected_ba".as_slice(), (s.at(&o[2]), workspace)),
                        (b"conv_state".as_slice(), (conv, state_port)), (b"conv_weight".as_slice(), weight(b"linear_attn.attn.conv_weights")?),
                        (b"indices".as_slice(), (MappedRange::new(self.inputs.gdn_indices.mapping(), o[8].value - self.inputs.gdn_indices.mapping().virtual_address(), o[8].bytes), metadata)),
                        (b"conv.qkv".as_slice(), (s.at(&o[3]), workspace)), (b"conv.z".as_slice(), (s.get(B::Z), workspace)), (b"conv.b".as_slice(), (s.get(B::B), workspace)), (b"conv.a".as_slice(), (s.get(B::A), workspace)),
                        (b"qkv".as_slice(), (s.at(&o[3]), workspace)), (b"a".as_slice(), (s.get(B::A), workspace)), (b"b".as_slice(), (s.get(B::B), workspace)),
                        (b"a_log".as_slice(), weight(b"linear_attn.attn.A_log")?), (b"dt_bias".as_slice(), weight(b"linear_attn.attn.dt_bias")?),
                        (b"state_indices".as_slice(), (v.state_indices, metadata)), (b"cu_seqlens".as_slice(), (v.cu_seqlens, metadata)), (b"accepted".as_slice(), (v.accepted, metadata)),
                        (b"recurrent_state".as_slice(), (recurrent, state_port)), (b"z".as_slice(), (s.get(B::Z), workspace)), (b"norm_weight".as_slice(), weight(b"linear_attn.norm.weight")?), (b"normalized".as_slice(), (s.at(&o[5]), workspace)),
                    ].map(|(name, (range, port))| (name, range, port)), &mut |command: Step<'_>, pointers: &mut dyn Iterator<Item = (usize, u16, u64, u64)>| {
                    let copy = if matches!(command, Step::Copy { .. }) { let index = port; port += 1; Some(index) } else { None };
                    sink(command, pointers, copy)
                })?;
                return self.recipe_stage(b"gdn_output", layer, o, bindings, &mut |c, pointers| sink(c, pointers, None));
            }
            "sample" => { if self.scratch.layout.is_prompt() { ports.emit(ports.head.clone(), sink)?; } b"sample" }
            "input_norm" | "gated_delta" | "attention" | "feed_forward" | "final_norm" | "draft" => op.as_bytes(),
            _ => return Err(Error::Invalid),
        };
        self.recipe_stage(name, if matches!(op, "embedding" | "final_norm" | "draft" | "sample") { 0 } else { layer },
            if save_hidden { &o[..o.len()-2] } else { o }, bindings, &mut |c, pointers| sink(c, pointers, None))?;
        if save_hidden { ports.emit(ports.hidden.clone(), sink)?; }
        Ok(())
    }
}
/// The hybrid graph's state group 0 and Live ports (`tools/arch/graph.rs`):
/// 0..7 for every round, a prompt's chunk tables as 8..12, a draft's ids and
/// hidden rows as 13 and 14.
impl Places for Wave<'_, '_> {
    fn weight(&self, _: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
        let binding = &self.model.binding;
        let range = binding.mapped(binding.directory().tensor(role))?;
        Ok((range.address(), range.bytes()))
    }
    fn state(&self, _: u32) -> modelos_core::Result<(u64, u64)> {
        Ok((self.state.address(), self.state.bytes()))
    }
    fn live(&self, layer: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
        let i = &self.inputs;
        let t = || match &self.round {
            Round::Prompt(_, t) => Ok(*t),
            _ => return Err(modelos_core::Error::Invalid),
        };
        let range = match role {
            0 => i.ids,
            1 => i.positions,
            2 => i.gdn_indices,
            3 => i.store_indices,
            4 => i.expert_mask,
            5 => self.scratch.get(B::Zeros),
            6 => self.scratch.get(B::Tokens),
            7 => i.tables.indices,
            8 => t()?.indices,
            9 => t()?.has_initial,
            10 => t()?.indptr,
            11 => t()?.chunk_indices,
            12 => t()?.chunk_offsets,
            13 | 14 => match &self.round {
                Round::Draft { ids, hidden } => if role == 13 { *ids } else { *hidden },
                _ => return Err(modelos_core::Error::Invalid),
            },
            15 => i.tables.kv_indptr, 16 => i.tables.last_page, 17 => i.tables.query_indptr,
            18 => i.tables.requests, 19 => i.tables.query_tiles, 20 => i.tables.kv_tiles,
            21 => i.tables.merge_indptr, 22 => i.tables.output_indptr, 23 => i.tables.valid,
            24 => i.tables.chunk_size, 25 => i.tables.total_rows,
            26 | 27 => {
                let (k, v) = if matches!(self.round, Round::Draft { .. }) { self.state_layout.mtp_kv(self.state) }
                    else { self.state_layout.kv(self.layers[layer as usize].state_rank, self.state) };
                if role == 26 { k } else { v }
            }
            28 | 29 => {
                let (conv, recurrent) = self.state_layout.gdn(self.layers[layer as usize].state_rank, self.state);
                if role == 28 { conv } else { recurrent }
            }
            _ => return Err(modelos_core::Error::Invalid),
        };
        Ok((range.address(), range.bytes()))
    }
}
