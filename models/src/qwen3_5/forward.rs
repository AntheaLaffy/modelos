// SPDX-License-Identifier: MIT
//! Native decode/prompt waves, expressed as original kernels and ordered copies.
//! The sole owner stages tables from real KV reservations/row leases, retains
//! every operand and publishes the Request Version only after Step completion.
//! Runtime order comes from `arch` through the OS composer.
use super::{
    arch, attention,
    binding::{FullAttention, Layer, Mixing},
    commands::{emit, Command},
    gate::record,
    layers::{self, Scratch},
    norm, plan, prompt, prompt_tables, sampling, state, tensor, transform,
    workspace::Buffer as B,
    Model, Op,
};
use modelos_core::gpu::{program::{compose_program, Sequence}, Error, Result};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::model::graph::{Graph, Places, Resolved};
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
pub struct Wave<'m, 'a> {
    pub model: &'m Model<'a>,
    pub layers: &'m [Layer<'a>],
    pub scratch: Scratch<'a>,
    pub state_layout: state::Layout,
    pub state: MappedRange<'a>,
    pub inputs: Inputs<'a>,
    pub device: sampling::Device,
    /// Only newly admitted Request slots from this exact retained metadata.
    pub initialize_slots: &'m [u32],
}
fn double(words: &[u32]) -> f64 {
    f64::from_bits(words[0] as u64 | ((words[1] as u64) << 32))
}
impl Wave<'_, '_> {
    fn attention(
        &self,
        layer: u32,
        requests: u32,
        w: &FullAttention<'_>,
        sink: &mut impl FnMut(Command<'_>) -> Result<()>,
    ) -> Result<()> {
        let m = self.model;
        let f = m.facts();
        let s = &self.scratch;
        let rows = s.rows();
        let h = f.head_dim;
        let q = f.query_heads * h;
        let k = f.kv_heads * h;
        let packed = 2 * q + 2 * k;
        let table = m.compiled()?;
        layers::fp8(m, s, &w.qkv, s.get(B::Hidden)?, s.get(B::Packed)?, sink)?;
        let (program, qk) = table.qk_rope()?;
        let packed_view = s.get(B::Packed)?;
        let key = packed_view.sub(
            2 * q as u64 * 2,
            ((rows - 1) as u64 * packed as u64 + k as u64) * 2,
        )?;
        let value = packed_view.sub(
            (2 * q + k) as u64 * 2,
            ((rows - 1) as u64 * packed as u64 + k as u64) * 2,
        )?;
        emit(
            program,
            &qk.build(
                &m.schema().recipe()?,
                rows,
                transform::QkStrides {
                    query_gate: packed,
                    key: packed,
                    query_output: q,
                    key_output: k,
                    gate: q,
                    cos_sin: m.schema().rotary_geometry()?[0],
                    position_axis: rows,
                },
                transform::QkBuffers {
                    query_gate: packed_view,
                    key,
                    query_output: s.get(B::Query)?,
                    key_output: s.get(B::Key)?,
                    gate: s.get(B::Gate)?,
                    query_weight: w.query_norm.range(),
                    key_weight: w.key_norm.range(),
                    cos_sin: w.rotary.range(),
                    positions: self.inputs.positions,
                    axis_map: w.axis_map.range(),
                },
            )?,
            sink,
        )?;
        let (key_cache, value_cache) = self.state_layout.kv(m.schema(), layer, self.state)?;
        self.attend(
            requests,
            value,
            packed,
            [w.key_scale.range(), w.value_scale.range()],
            [key_cache, value_cache],
            sink,
        )?;
        layers::fp8(
            m,
            s,
            &w.output,
            s.get(B::Normalized)?,
            s.get(B::Hidden)?,
            sink,
        )
    }
    /// Shared original FP8-KV attention tail. MTP lends its own cache pair;
    /// this function has no state-row, publication or scheduling authority.
    pub(super) fn attend(
        &self,
        requests: u32,
        value: MappedRange<'_>,
        value_stride: u32,
        scales: [MappedRange<'_>; 2],
        cache: [MappedRange<'_>; 2],
        sink: &mut impl FnMut(Command<'_>) -> Result<()>,
    ) -> Result<()> {
        let m = self.model;
        let f = m.facts();
        let s = &self.scratch;
        let h = f.head_dim;
        let q = f.query_heads * h;
        let k = f.kv_heads * h;
        let table = m.compiled()?;
        let t = self.inputs.tables;
        let summary = self.inputs.summary;
        let rows = summary.rows;
        let recipe = m.schema().recipe()?;
        let launch = |entry: &[u8], args: &[i64], addresses: &[u64]| recipe.launch(recipe.entry(entry)?, args, addresses);
        let division = table.unique(Op::KvDivide)?.program;
        let conversion = table.unique(Op::KvFloat8)?;
        let c = conversion.constants();
        for (input, stride, scale, divided, fp8) in [
            (s.get(B::Key)?, k, scales[0], B::KeyDiv, B::KeyFp8),
            (value, value_stride, scales[1], B::ValueDiv, B::ValueFp8),
        ] {
            let (divided, fp8) = (s.get(divided)?.address(), s.get(fp8)?.address());
            let l = launch(b"kv_divide", &[rows, k, stride, k].map(i64::from), &[divided, input.address(), scale.address()])?;
            record(division, Op::KvDivide, &l, sink)?;
            let l = launch(b"float8", &[rows * k, c[1], c[2]].map(i64::from), &[fp8, divided])?;
            record(conversion.program, Op::KvFloat8, &l, sink)?;
        }
        let [key_cache, value_cache] = cache;
        let store = table.unique(Op::KvStore)?;
        let (_, block, _) = store.launch_witness();
        // Strides key, value, key cache, value cache and indices; rows; slots;
        // no reserved slot; the entry's threads and the CTA's warps.
        let w = i64::from(k);
        let args = [w, w, w, w, 1, rows.into(), self.state_layout.kv_tokens() as i64 + 1, 0, store.constants()[2].into(), block[1].into()];
        let addresses = [s.get(B::KeyFp8)?, s.get(B::ValueFp8)?, key_cache, value_cache, self.inputs.store_indices].map(|v| v.address());
        record(store.program, Op::KvStore, &launch(b"kv_store_fp8", &args, &addresses)?, sink)?;
        let (spec, _) = table.attention(self.inputs.causal)?;
        let c = spec.constants();
        let (_, block, shared) = spec.launch_witness();
        let partial = if summary.partition {
            B::AttentionPartial
        } else {
            B::Attention
        };
        let a = attention::Attention {
            rows,
            requests,
            heads: f.query_heads,
            query_strides: [q, h],
            query_dim: c[0],
            output_dim: c[1],
            same_kv_strides: true,
            cache: attention::CacheShape {
                pages: self.state_layout.kv_tokens() + 1,
                page_size: 1,
                heads: f.kv_heads,
                indices: summary.indices,
                key_strides: [k, k, h],
                value_strides: [k, k, h],
            },
            plan: attention::PlanShape {
                blocks: summary.blocks,
                partial_rows: summary.partial_rows,
                partition: summary.partition,
            },
            launch: attention::Launch {
                grid: [summary.blocks, 1, f.kv_heads],
                block,
                shared,
            },
            sm_scale: double(&c[2..4]),
            rope_rcp_scale: double(&c[4..6]),
            rope_rcp_theta: double(&c[6..8]),
            window_left: c[8] as i32,
        };
        let mut call = a.build(&m.schema().recipe()?, attention::Buffers {
            query: s.get(B::Query)?,
            cache: attention::CacheBuffers {
                key: key_cache,
                value: value_cache,
                indices: t.indices,
                indptr: t.kv_indptr,
                last_page: t.last_page,
                rope_offsets: None,
            },
            query_indptr: t.query_indptr,
            output: s.get(partial)?,
            lse: if summary.partition {
                Some(s.get(B::AttentionLse)?)
            } else {
                None
            },
            plan: attention::PlanBuffers {
                requests: t.requests,
                query_tiles: t.query_tiles,
                kv_tiles: t.kv_tiles,
                merge_indptr: t.merge_indptr,
                output_indptr: t.output_indptr,
                valid_mask: Some(t.valid),
                chunk_size: t.chunk_size,
                total_rows: Some(t.total_rows),
            },
        })?;
        call.op = spec.op;
        emit(spec.program, &call, sink)?;
        if summary.partition {
            let spec = table.unique(Op::AttentionMerge)?;
            let (_, block, shared) = spec.launch_witness();
            emit(
                spec.program,
                &attention::Merge {
                    rows,
                    partial_rows: summary.partial_rows,
                    heads: f.query_heads,
                    head_dim: h,
                    launch: attention::Launch {
                        grid: [self.device.compute_units, 1, 1],
                        block,
                        shared,
                    },
                }
                .build(&m.schema().recipe()?, attention::MergeBuffers {
                    partial: s.get(B::AttentionPartial)?,
                    lse: s.get(B::AttentionLse)?,
                    indptr: t.merge_indptr,
                    output: s.get(B::Attention)?,
                    output_lse: None,
                    total_rows: Some(t.total_rows),
                })?,
                sink,
            )?;
        }
        let (program, gate) = table.sigmoid_gate()?;
        emit(
            program,
            &gate.build(
                &m.schema().recipe()?,
                rows,
                q,
                q,
                s.get(B::Attention)?,
                s.get(B::Gate)?,
                s.get(B::Normalized)?,
            )?,
            sink,
        )?;
        if rows < s.rows() {
            super::prompt::clear(
                s.get(B::Normalized)?.address() + rows as u64 * q as u64 * 2,
                (s.rows() - rows) as u64 * q as u64 * 2,
                s.get(B::Zeros)?,
                sink,
            )?;
        }
        Ok(())
    }
    pub(super) fn sample_hidden(
        &self,
        s: &Scratch<'_>,
        hidden: MappedRange<'_>,
        sink: &mut impl FnMut(Command<'_>) -> Result<()>,
    ) -> Result<()> {
        let m = self.model;
        let f = m.facts();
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
        sink: &mut impl FnMut(Command<'_>) -> Result<()>,
    ) -> Result<()> {
        let m = self.model;
        let s = &self.scratch;
        let rows = s.rows();
        let table = m.compiled()?;
        let f = m.facts();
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
            self.inputs.ids,
            m.embedding()?.range(),
            residual,
            sink,
        )
    }
    fn input_norm(
        &self,
        i: u32,
        [residual, hidden]: [MappedRange<'_>; 2],
        sink: &mut impl FnMut(Command<'_>) -> Result<()>,
    ) -> Result<()> {
        let m = self.model;
        let s = &self.scratch;
        let rows = s.rows();
        let table = m.compiled()?;
        let layer = self.layers.get(i as usize).ok_or(Error::Bounds)?;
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
        requests: u32,
        prompt: Option<(&super::prompt_tables::Plan, super::prompt::Tables<'_>)>,
        sink: &mut impl FnMut(Command<'_>) -> Result<()>,
    ) -> Result<()> {
        let m = self.model;
        let s = &self.scratch;
        let layer = self.layers.get(i as usize).ok_or(Error::Bounds)?;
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
                    let mut requests = [super::gdn::MtpRequest {
                        slot: 0,
                        tokens: 0,
                        previous: None,
                    }; 16];
                    for (r, input) in requests.iter_mut().zip(v.requests) {
                        *r = super::gdn::MtpRequest {
                            slot: input.slot,
                            tokens: input.tokens,
                            previous: if input.previous == 0 {
                                None
                            } else {
                                Some(input.previous)
                            },
                        };
                    }
                    layers::gated_delta_verification(
                        m,
                        s,
                        w,
                        [conv, recurrent],
                        self.inputs.gdn_indices,
                        v,
                        &requests[..v.requests.len()],
                        self.state_layout
                            .convolution_histories(m.schema(), i, self.state)?,
                        self.state_layout.recurrent_slots(),
                        &mut *sink,
                    )?;
                } else {
                    layers::gated_delta(
                        m,
                        s,
                        &w,
                        [conv, recurrent],
                        self.inputs.gdn_indices,
                        &mut *sink,
                    )?;
                }
            }
            Mixing::Attention(w) => self.attention(i, requests, &w, &mut *sink)?,
        }
        Ok(())
    }
    fn feed_forward(
        &self,
        i: u32,
        [residual, hidden]: [MappedRange<'_>; 2],
        prompt: bool,
        sink: &mut impl FnMut(Command<'_>) -> Result<()>,
    ) -> Result<()> {
        let m = self.model;
        let s = &self.scratch;
        let rows = s.rows();
        let table = m.compiled()?;
        let layer = self.layers.get(i as usize).ok_or(Error::Bounds)?;
        // Use original dense SiLU and the witnessed shape quantizer for prompt rows;
        // the decode fused masked quantizer keeps its witnessed policy.
        let activation = if prompt {
            layers::Activation::MaterializedBf16
        } else {
            match &layer.mixing {
                Mixing::GatedDelta(_) => layers::Activation::FusedQuant,
                Mixing::Attention(_) => layers::Activation::MaterializedBf16,
            }
        };
        let (program, n) = table.norm(norm::Kind::Residual)?;
        emit(
            program,
            &n.build(
                &m.schema().recipe()?,
                rows,
                norm::Kind::Residual,
                [hidden, residual, layer.output_norm.range()],
            )?,
            &mut *sink,
        )?;
        layers::mlp(
            m,
            s,
            &layer.gate_up,
            &layer.down,
            activation,
            self.inputs.expert_mask,
            &mut *sink,
        )?;
        Ok(())
    }
    fn final_norm(
        &self,
        [residual, hidden]: [MappedRange<'_>; 2],
        target: Option<MappedRange<'_>>,
        sink: &mut impl FnMut(Command<'_>) -> Result<()>,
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
                [hidden, residual, m.final_norm()?.range()],
            )?,
            &mut *sink,
        )?;
        if let Some(target_rows) = target {
            // vLLM passes the target's final normalized hidden rows to its
            // MTP proposer. Keep every live row before the shared scratch is
            // reused for prompt KV priming and the two draft passes.
            sink(Command::Copy {
                source: hidden.address(),
                destination: target_rows.address(),
                bytes: ((self.inputs.summary.rows * m.facts().hidden) * 2),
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
                    let target = self.state_layout.mtp_row(
                        m.schema(),
                        self.state,
                        lease,
                        column,
                        state::MtpField::TargetHidden,
                    )?;
                    sink(Command::Copy {
                        source: target_rows.address()
                            + source_row as u64 * self.state_layout.hidden_row_bytes(),
                        destination: target.address(),
                        bytes: u32::try_from(target.bytes()).map_err(|_| Error::Bounds)?,
                    })?;
                }
                row = row + request.tokens;
            }
        }
        Ok(())
    }
}
impl Wave<'_, '_> {
    /// Record the round through the OS composer: the Image's graph with this
    /// round's facts and segments, over the scratch arena laid out as the graph.
    pub(crate) fn compose<'s>(
        &self,
        places: &dyn Places,
        sequence: &mut Sequence<'s>,
        sample: bool,
        prompt: Option<(&prompt_tables::Plan, prompt::Tables<'_>)>,
        record: &mut impl FnMut(&mut Sequence<'s>, Command<'_>) -> Result<()>,
    ) -> Result<()> {
        let layout = self.scratch.layout();
        let facts = arch::facts(&layout).map_err(|_| Error::Bounds)?;
        let graph = Graph::parse(self.model.architecture()?)
            .and_then(|graph| graph.with_facts(&facts))
            .map_err(|_| Error::Invalid)?;
        let mtp = self.model.schema().mtp()?.is_some();
        let mask = arch::mask(layout.is_prompt(), mtp, sample);
        let layers = 0..self.model.facts().layers;
        compose_program(sequence, &graph, places, layers, mask, layout.rows(), self.scratch.arena(), |sequence, op, layer, _, o| {
            self.lower(op, layer, o, prompt, &mut |command| record(sequence, command))
        })
        .map(|_| ())
    }
    /// Lower one composed stage; its buffer operands are the composer's
    /// resolved addresses (operand order: `tools/arch/graph.rs`).
    pub fn lower(
        &self,
        op: &str,
        layer: u32,
        o: &[Resolved],
        prompt: Option<(&prompt_tables::Plan, prompt::Tables<'_>)>,
        sink: &mut impl FnMut(Command<'_>) -> Result<()>,
    ) -> Result<()> {
        let s = &self.scratch;
        let v = |i: usize| s.at(o.get(i).ok_or(Error::Invalid)?);
        match op {
            "embedding" => self.prelude(v(3)?, sink),
            "input_norm" => self.input_norm(layer, [v(0)?, v(1)?], sink),
            "gated_delta" | "attention" => {
                let requests = self.requests(prompt.map(|(plan, _)| plan));
                self.mixing(layer, requests, prompt, sink)
            }
            "feed_forward" => self.feed_forward(layer, [v(0)?, v(1)?], prompt.is_some(), sink),
            "final_norm" => self.final_norm([v(0)?, v(1)?], o.get(2).map(|_| v(2)).transpose()?, sink),
            "sample" => match prompt {
                Some((plan, _)) => {
                    prompt::gather_head(self.model, s, plan, &mut *sink)?;
                    self.sample_hidden(&s.sample()?, v(1)?, sink)
                }
                None => self.sample_hidden(s, v(0)?, sink),
            },
            _ => Err(Error::Invalid),
        }
    }
}
fn place(range: Result<MappedRange<'_>>) -> modelos_core::Result<(u64, u64)> {
    range.map(|r| (r.address(), r.bytes())).map_err(|_| modelos_core::Error::Invalid)
}
/// The hybrid graph's state group 0 and Live ports 0..7 (`tools/arch/graph.rs`).
impl Places for Wave<'_, '_> {
    fn state(&self, _: u32) -> modelos_core::Result<(u64, u64)> {
        place(Ok(self.state))
    }
    fn live(&self, _: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
        let i = &self.inputs;
        place(match role {
            0 => Ok(i.ids),
            1 => Ok(i.positions),
            2 => Ok(i.gdn_indices),
            3 => Ok(i.store_indices),
            4 => Ok(i.expert_mask),
            5 => self.scratch.get(B::Zeros),
            6 => self.scratch.get(B::Tokens),
            7 => Ok(i.tables.indices),
            _ => Err(Error::Invalid),
        })
    }
}
/// A prompt round adds its chunk tables as Live ports 8..12.
impl Places for prompt::Wave<'_, '_> {
    fn state(&self, group: u32) -> modelos_core::Result<(u64, u64)> {
        self.wave.state(group)
    }
    fn live(&self, layer: u32, role: u32) -> modelos_core::Result<(u64, u64)> {
        let t = &self.tables;
        place(Ok(match role {
            8 => t.indices,
            9 => t.has_initial,
            10 => t.indptr,
            11 => t.chunk_indices,
            12 => t.chunk_offsets,
            _ => return self.wave.live(layer, role),
        }))
    }
}
