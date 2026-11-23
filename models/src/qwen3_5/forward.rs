// SPDX-License-Identifier: MIT
//! Native decode/prompt waves, expressed as original kernels and ordered copies.
//! The sole owner stages tables from real KV reservations/row leases, retains
//! every operand and publishes the Request Version only after Step completion.
//! Runtime order comes from `arch` through the OS composer; the former walk
//! remains a host-only command reference.
use super::{
    attention,
    binding::{FullAttention, Layer, Mixing},
    commands::{emit, Command},
    kv_store,
    layers::{self, Scratch},
    norm, plan, pointwise, sampling, state, tensor, transform,
    workspace::Buffer as B,
    Model, Op,
};
use modelos_core::gpu::{Error, Result};
use modelos_core::memory::state::transfer::MappedRange;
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
fn slice<'a>(v: MappedRange<'a>, offset: u64, bytes: u64) -> Result<MappedRange<'a>> {
    if offset > v.bytes() || bytes > v.bytes() - offset {
        return Err(Error::Bounds);
    }
    let base = v.address() - v.mapping().virtual_address();
    MappedRange::new(
        v.mapping(),
        base.checked_add(offset).ok_or(Error::Bounds)?,
        bytes,
    )
}
fn double(words: &[u32]) -> f64 {
    f64::from_bits(words[0] as u64 | ((words[1] as u64) << 32))
}
impl Wave<'_, '_> {
    #[cfg(modelos_observe_stages)]
    fn observed_row(&self) -> u32 {
        // Candidate suffixes may be rejected. Compare the mandatory first
        // query with ordinary decode at the same consumed position.
        if self.inputs.verification.is_some() {
            0
        } else {
            self.inputs.summary.rows - 1
        }
    }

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
        let q = f.query_heads.checked_mul(h).ok_or(Error::Bounds)?;
        let k = f.kv_heads.checked_mul(h).ok_or(Error::Bounds)?;
        let packed = 2 * q + 2 * k;
        let table = m.compiled()?;
        let _t = self.inputs.tables;
        let _summary = self.inputs.summary;
        layers::fp8(m, s, &w.qkv, s.get(B::Hidden)?, s.get(B::Packed)?, sink)?;
        #[cfg(modelos_observe_stages)]
        if layer == 3 {
            super::observation::copy(
                s,
                m.schema(),
                super::observation::Geometry::of(m.schema())?.attention_start() + 1,
                B::Packed,
                self.observed_row(),
                sink,
            )?;
        }
        let (program, qk) = table.qk_rope()?;
        let packed_view = s.get(B::Packed)?;
        let key = slice(
            packed_view,
            2 * q as u64 * 2,
            ((rows - 1) as u64 * packed as u64 + k as u64) * 2,
        )?;
        let value = slice(
            packed_view,
            (2 * q + k) as u64 * 2,
            ((rows - 1) as u64 * packed as u64 + k as u64) * 2,
        )?;
        let [_, positions] = m.schema().rotary_geometry()?;
        emit(
            program,
            &qk.build(
                rows,
                positions,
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
        #[cfg(modelos_observe_stages)]
        if layer == 3 {
            super::observation::copy(
                s,
                m.schema(),
                super::observation::Geometry::of(m.schema())?.attention_start() + 2,
                B::Query,
                self.observed_row(),
                sink,
            )?;
        }
        let (key_cache, value_cache) = self.state_layout.kv(m.schema(), layer, self.state)?;
        self.attend(
            requests,
            value,
            packed,
            [w.key_scale.range(), w.value_scale.range()],
            [key_cache, value_cache],
            Some(layer),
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
        _observed_layer: Option<u32>,
        sink: &mut impl FnMut(Command<'_>) -> Result<()>,
    ) -> Result<()> {
        let m = self.model;
        let f = m.facts();
        let s = &self.scratch;
        let h = f.head_dim;
        let q = f.query_heads.checked_mul(h).ok_or(Error::Bounds)?;
        let k = f.kv_heads.checked_mul(h).ok_or(Error::Bounds)?;
        let table = m.compiled()?;
        let t = self.inputs.tables;
        let summary = self.inputs.summary;
        let rows = summary.rows;
        let division = table.unique(Op::KvDivide)?.program;
        let conversion = table.unique(Op::KvFloat8)?;
        let c = conversion.constants();
        for (input, stride, scale, divided, fp8) in [
            (s.get(B::Key)?, k, scales[0], B::KeyDiv, B::KeyFp8),
            (value, value_stride, scales[1], B::ValueDiv, B::ValueFp8),
        ] {
            emit(
                division,
                &pointwise::Divide {
                    columns: k,
                    input_stride: stride,
                    output_stride: k,
                }
                .build(rows, input, scale, s.get(divided)?)?,
                sink,
            )?;
            emit(
                conversion.program,
                &pointwise::Float8 {
                    threads: c[1],
                    items_per_thread: c[2],
                }
                .build(
                    rows.checked_mul(k).ok_or(Error::Bounds)?,
                    s.get(divided)?,
                    s.get(fp8)?,
                )?,
                sink,
            )?;
        }
        let [key_cache, value_cache] = cache;
        let store = table.unique(Op::KvStore)?;
        let c = store.constants();
        let (_, block, _) = store.launch_witness();
        if c[3] != 1 || c[4] != 8 {
            return Err(Error::Unsupported);
        }
        emit(
            store.program,
            &kv_store::Store {
                key_bytes: c[0],
                value_bytes: c[1],
                threads: c[2],
                block_warps: block[1],
                index: kv_store::Index::I64,
            }
            .build(
                rows,
                self.state_layout.kv_tokens() as u64 + 1,
                0,
                kv_store::Strides {
                    key: k as u64,
                    value: k as u64,
                    key_cache: k as u64,
                    value_cache: k as u64,
                    indices: 1,
                },
                kv_store::Buffers {
                    key: s.get(B::KeyFp8)?,
                    value: s.get(B::ValueFp8)?,
                    key_cache,
                    value_cache,
                    indices: self.inputs.store_indices,
                },
            )?,
            sink,
        )?;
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
        let mut call = a.build(attention::Buffers {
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
                .build(attention::MergeBuffers {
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
        #[cfg(modelos_observe_stages)]
        if _observed_layer == Some(3) {
            super::observation::copy(
                s,
                m.schema(),
                super::observation::Geometry::of(m.schema())?.attention_start() + 3,
                B::Attention,
                self.observed_row(),
                sink,
            )?;
        }
        let (program, gate) = table.sigmoid_gate()?;
        emit(
            program,
            &gate.build(
                rows,
                q,
                q,
                s.get(B::Attention)?,
                s.get(B::Gate)?,
                s.get(B::Normalized)?,
            )?,
            sink,
        )?;
        #[cfg(modelos_observe_stages)]
        if _observed_layer == Some(3) {
            super::observation::copy(
                s,
                m.schema(),
                super::observation::Geometry::of(m.schema())?.attention_start() + 4,
                B::Normalized,
                self.observed_row(),
                sink,
            )?;
        }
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
        sink: &mut impl FnMut(Command<'_>) -> Result<()>,
    ) -> Result<()> {
        let m = self.model;
        let f = m.facts();
        let table = m.compiled()?;
        let rows = s.rows();
        layers::fp4(m, s, &m.head()?, s.get(B::Hidden)?, s.get(B::Logits)?, sink)?;
        let spec = table.unique(Op::LogitsFloat32)?;
        let c = spec.constants();
        let (_, block, shared) = spec.launch_witness();
        if c[1..3] != [1, 0] {
            return Err(Error::Unsupported);
        }
        emit(
            spec.program,
            &pointwise::Logits {
                columns: f.vocab,
                tile: c[0],
                threads: block[0],
                shared,
            }
            .build(
                rows,
                f.vocab,
                f.vocab,
                s.get(B::Logits)?,
                s.get(B::LogitsFloat)?,
            )?,
            sink,
        )?;
        let sample = sampling::build(
            rows,
            f.vocab,
            self.device,
            s.get(B::LogitsFloat)?,
            s.get(B::SamplePartial)?,
            s.get(B::Semaphores)?,
            s.get(B::Tokens)?,
            s.get(B::Zeros)?,
        )?;
        if let Some((source, destination, bytes)) = sample.reset {
            sink(Command::Copy {
                source,
                destination,
                bytes,
            })?;
        }
        emit(table.unique(Op::ArgMax)?.program, &sample.call, sink)
    }
    /// One token per live row. Inputs/tables must be CPU-staged from the exact
    /// retained Request reservation; GDN row indices are exclusive row leases.
    /// The owner initialized Zeros and every newly reserved state cell through
    /// real data fences. A later build refusal discards this whole staged DAG.
    /// There is no second prefix-cache row here. SGLang's explicitly identified
    /// ReferenceCacheTrack copies only to that separate policy cache; native
    /// checkpoint/move copies use the same Memory Version and state projector.
    pub fn build(&self, mut sink: impl FnMut(Command<'_>) -> Result<()>) -> Result<()> {
        self.graph_mode(true, None, &mut sink)
    }
    /// A prefill continuation consumes state/hidden only; no sampled output
    /// is invented or read back before the actual prompt tail.
    pub fn build_hidden(&self, mut sink: impl FnMut(Command<'_>) -> Result<()>) -> Result<()> {
        self.graph_mode(false, None, &mut sink)
    }
    pub(super) fn build_prompt(
        &self,
        plan: &super::prompt_tables::Plan,
        tables: super::prompt::Tables<'_>,
        sample: bool,
        sink: &mut impl FnMut(Command<'_>) -> Result<()>,
    ) -> Result<()> {
        self.graph_mode(sample, Some((plan, tables)), sink)
    }
    pub(super) fn shape(
        &self,
        prompt: Option<(&super::prompt_tables::Plan, super::prompt::Tables<'_>)>,
    ) -> Result<(u32, u32)> {
        let m = self.model;
        let f = m.facts();
        let s = &self.scratch;
        let rows = s.rows();
        let table = m.compiled()?;
        s.validate(m)?;
        let (logical, requests) = if let Some((plan, _)) = prompt {
            let shape = plan.shape();
            let layout = s.layout();
            let spec = table.prefill(m.schema())?.1;
            if !layout.is_prompt()
                || shape.tokens > rows
                || shape.sequences != layout.requests()
                || shape.chunks != layout.chunks()
                || self.inputs.summary.partition
            {
                return Err(Error::Invalid);
            }
            if plan.chunk() != spec.chunk {
                return Err(Error::Invalid);
            }
            for i in 0..shape.sequences {
                if plan.request(i)?.slot >= spec.state_slots {
                    return Err(Error::Bounds);
                }
            }
            (shape.tokens, shape.sequences)
        } else if let Some(v) = self.inputs.verification {
            if s.layout().is_prompt()
                || v.requests.is_empty()
                || v.requests.len() > f.batch as usize
            {
                return Err(Error::Invalid);
            }
            (
                v.requests
                    .iter()
                    .try_fold(0u32, |n, r| n.checked_add(r.tokens).ok_or(Error::Bounds))?,
                v.requests.len() as u32,
            )
        } else {
            if s.layout().is_prompt() {
                return Err(Error::Invalid);
            }
            (rows, rows)
        };
        let partial_capacity = if prompt.is_some() {
            rows
        } else {
            rows.checked_mul(f.attention_maximum).ok_or(Error::Bounds)?
        };
        if self.layers.len() != f.layers as usize
            || logical > rows
            || self.inputs.summary.rows != logical
            || self.inputs.summary.partial_rows > partial_capacity
            || self.device.compute_units == 0
            || self.state.bytes() < self.state_layout.bytes()
        {
            return Err(Error::Bounds);
        }
        Ok((logical, requests))
    }
    pub(super) fn prelude(
        &self,
        _logical: u32,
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
        emit(
            spec.program,
            &tensor::embedding(
                rows,
                f.hidden,
                f.vocab,
                grid[0],
                self.inputs.ids,
                m.embedding()?.range(),
                s.get(B::Residual)?,
            )?,
            &mut *sink,
        )?;
        #[cfg(modelos_observe_stages)]
        super::observation::copy(s, m.schema(), 0, B::Residual, self.observed_row(), sink)?;
        Ok(())
    }
    pub(super) fn input_norm(
        &self,
        i: u32,
        _logical: u32,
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
            [
                s.get(B::Residual)?,
                layer.input_norm.range(),
                s.get(B::Hidden)?,
            ]
        } else {
            [
                s.get(B::Hidden)?,
                s.get(B::Residual)?,
                layer.input_norm.range(),
            ]
        };
        emit(program, &n.build(rows, kind, views)?, &mut *sink)?;
        #[cfg(modelos_observe_stages)]
        if i == 0 {
            super::observation::copy(s, m.schema(), 1, B::Hidden, self.observed_row(), sink)?;
        }
        #[cfg(modelos_observe_stages)]
        if i == 3 {
            super::observation::copy(
                s,
                m.schema(),
                super::observation::Geometry::of(m.schema())?.attention_start(),
                B::Hidden,
                self.observed_row(),
                sink,
            )?;
        }
        Ok(())
    }
    pub(super) fn mixing(
        &self,
        i: u32,
        _logical: u32,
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
                    .build_observed(if i == 0 { Some(plan) } else { None }, &mut *sink)?;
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
        #[cfg(modelos_observe_stages)]
        if i == 0 {
            super::observation::copy(s, m.schema(), 2, B::Hidden, self.observed_row(), sink)?;
        }
        #[cfg(modelos_observe_stages)]
        if i == 3 {
            super::observation::copy(
                s,
                m.schema(),
                super::observation::Geometry::of(m.schema())?.attention_start() + 5,
                B::Hidden,
                self.observed_row(),
                sink,
            )?;
        }
        Ok(())
    }
    pub(super) fn feed_forward(
        &self,
        i: u32,
        _logical: u32,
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
                rows,
                norm::Kind::Residual,
                [
                    s.get(B::Hidden)?,
                    s.get(B::Residual)?,
                    layer.output_norm.range(),
                ],
            )?,
            &mut *sink,
        )?;
        #[cfg(modelos_observe_stages)]
        if i == 0 {
            super::observation::copy(s, m.schema(), 3, B::Hidden, self.observed_row(), sink)?;
        }
        #[cfg(modelos_observe_stages)]
        if i == 3 {
            super::observation::copy(
                s,
                m.schema(),
                super::observation::Geometry::of(m.schema())?.attention_start() + 6,
                B::Hidden,
                self.observed_row(),
                sink,
            )?;
        }
        layers::mlp(
            m,
            s,
            &layer.gate_up,
            &layer.down,
            activation,
            self.inputs.expert_mask,
            &mut *sink,
        )?;
        #[cfg(modelos_observe_stages)]
        {
            if i == 0 {
                for (index, buffer) in [
                    (4, B::Packed),
                    (5, B::GateBa),
                    (6, B::Value),
                    (7, B::Normalized),
                    (8, B::GateUp),
                ] {
                    super::observation::copy(
                        s,
                        m.schema(),
                        index,
                        buffer,
                        self.observed_row(),
                        sink,
                    )?;
                }
            }
            if i == 3 {
                let first = super::observation::Geometry::of(m.schema())?.attention_start();
                super::observation::copy(
                    s,
                    m.schema(),
                    first + 7,
                    B::GateUp,
                    self.observed_row(),
                    sink,
                )?;
                super::observation::copy(
                    s,
                    m.schema(),
                    first + 8,
                    B::Activation,
                    self.observed_row(),
                    sink,
                )?;
            }
            for (n, buffer) in [(0, B::Hidden), (1, B::Residual)] {
                super::observation::copy(
                    s,
                    m.schema(),
                    super::observation::FIRST + i as usize * 2 + n,
                    buffer,
                    self.observed_row(),
                    sink,
                )?;
            }
        }
        Ok(())
    }
    pub(super) fn final_norm(
        &self,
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
                rows,
                norm::Kind::Residual,
                [
                    s.get(B::Hidden)?,
                    s.get(B::Residual)?,
                    m.final_norm()?.range(),
                ],
            )?,
            &mut *sink,
        )?;
        if self.state_layout.has_mtp() {
            // vLLM passes the target's final normalized hidden rows to its
            // MTP proposer. Keep every live row before the shared scratch is
            // reused for prompt KV priming and the two draft passes.
            sink(Command::Copy {
                source: s.get(B::Hidden)?.address(),
                destination: s.get(B::MtpTarget)?.address(),
                bytes: self
                    .inputs
                    .summary
                    .rows
                    .checked_mul(m.facts().hidden)
                    .and_then(|n| n.checked_mul(2))
                    .ok_or(Error::Bounds)?,
            })?;
            let mut row = 0u32;
            for request in self.inputs.requests {
                let lease = request.slot.checked_sub(1).ok_or(Error::Bounds)?;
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
                        source: s.get(B::MtpTarget)?.address()
                            + source_row as u64 * self.state_layout.hidden_row_bytes(),
                        destination: target.address(),
                        bytes: u32::try_from(target.bytes()).map_err(|_| Error::Bounds)?,
                    })?;
                }
                row = row.checked_add(request.tokens).ok_or(Error::Bounds)?;
            }
        }
        Ok(())
    }
    pub(super) fn head(
        &self,
        prompt: Option<(&super::prompt_tables::Plan, super::prompt::Tables<'_>)>,
        sink: &mut impl FnMut(Command<'_>) -> Result<()>,
    ) -> Result<()> {
        let m = self.model;
        let s = &self.scratch;
        let head = if let Some((plan, _)) = prompt {
            super::prompt::gather_head(m, s, plan, &mut *sink)?;
            Some(s.sample()?)
        } else {
            None
        };
        let s = head.as_ref().unwrap_or(s);
        self.sample_hidden(s, sink)
    }
    #[cfg(not(target_os = "none"))]
    pub(super) fn tail(
        &self,
        sample: bool,
        prompt: Option<(&super::prompt_tables::Plan, super::prompt::Tables<'_>)>,
        sink: &mut impl FnMut(Command<'_>) -> Result<()>,
    ) -> Result<()> {
        self.final_norm(sink)?;
        if sample {
            self.head(prompt, sink)
        } else {
            Ok(())
        }
    }
    /// Host comparison only: keep the former walk out of the runtime image.
    #[cfg(not(target_os = "none"))]
    pub fn build_reference(
        &self,
        sample: bool,
        mut sink: impl FnMut(Command<'_>) -> Result<()>,
    ) -> Result<()> {
        self.build_reference_mode(sample, None, &mut sink)
    }
    #[cfg(not(target_os = "none"))]
    pub(super) fn build_reference_mode(
        &self,
        sample: bool,
        prompt: Option<(&super::prompt_tables::Plan, super::prompt::Tables<'_>)>,
        sink: &mut impl FnMut(Command<'_>) -> Result<()>,
    ) -> Result<()> {
        let (logical, requests) = self.shape(prompt)?;
        self.prelude(logical, sink)?;
        for i in 0..self.layers.len() as u32 {
            self.input_norm(i, logical, sink)?;
            self.mixing(i, logical, requests, prompt, sink)?;
            self.feed_forward(i, logical, prompt.is_some(), sink)?;
        }
        self.tail(sample, prompt, sink)
    }
}
