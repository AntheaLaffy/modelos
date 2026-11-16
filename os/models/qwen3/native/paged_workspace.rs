// SPDX-License-Identifier: MIT
//! Image-sized serial temporary lifetimes and distinct residual versions for
//! the unchanged paged Qwen forward and output recipe.
//! All addresses belong to caller-retained scratch/KV/input mappings. No
//! allocation, serialization, device work, state publication or owner loop.
use super::{
    dimensions,
    embedding_norm::EmbeddingRms,
    greedy::{Greedy, Selection},
    paged_attention::{Attention, Buffers, Shape},
    paged_ops as forward, Error, Result,
};
use crate::models::qwen3::Model;

/// The original split planner caps its eligible split count at 128.
/// Scratch reserves that ABI bound, without changing the chosen split recipe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub bytes: u64,
    rows: u32,
    batch: u32,
    layers: u32,
    raw: u64,
    normalized: u64,
    layer_base: u64,
    qkv: u64,
    query: u64,
    key: u64,
    attention: u64,
    projected: u64,
    mlp_normalized: u64,
    gate_up: u64,
    activated: u64,
    down: u64,
    next_normalized: u64,
    next_residual: u64,
    lse: u64,
    partial_output: u64,
    partial_lse: u64,
    logits_bf16: u64,
    logits_f32: u64,
    reduction: u64,
    counters: u64,
}
fn take(at: &mut u64, count: u64, width: u64) -> Result<u64> {
    let start = at.checked_add(255).map(|n| n & !255).ok_or(Error::Bounds)?;
    *at = count
        .checked_mul(width)
        .and_then(|n| start.checked_add(n))
        .ok_or(Error::Bounds)?;
    Ok(start)
}
impl Layout {
    /// Charge the selected Image envelope; do not reserve a Request or KV.
    pub fn for_model(model: &Model<'_>) -> Result<Self> {
        let f = model.facts();
        let d = dimensions(model)?;
        if f.family != 1 || f.rows == 0 || f.rows > 2048 || f.batch == 0 || f.batch > 16 {
            return Err(Error::Unsupported);
        }
        let (r, b, h, q, k, m, v) = (
            u64::from(f.rows),
            u64::from(f.batch),
            u64::from(d.hidden),
            u64::from(d.query),
            u64::from(d.kv),
            u64::from(d.intermediate),
            u64::from(d.vocabulary),
        );
        let mut at = 0;
        let qkv = take(&mut at, r, (q + 2 * k) * 2)?;
        let query = take(&mut at, r, q * 2)?;
        let key = take(&mut at, r, k * 2)?;
        let attention = take(&mut at, r, q * 2)?;
        let projected = take(&mut at, r, h * 2)?;
        let mlp_normalized = take(&mut at, r, h * 2)?;
        let gate_up = take(&mut at, r, m * 4)?;
        let activated = take(&mut at, r, m * 2)?;
        let down = take(&mut at, r, h * 2)?;
        let lse = take(&mut at, r, u64::from(f.query_heads) * 4)?;
        let partial_output = take(
            &mut at,
            b,
            q * u64::from(super::paged_attention::MAX_SPLITS) * 4,
        )?;
        let partial_lse = take(
            &mut at,
            b,
            u64::from(f.query_heads) * u64::from(super::paged_attention::MAX_SPLITS) * 4,
        )?;
        let temporary_bytes = take(&mut at, 0, 1)?;
        at = 0;
        // The linked Program completes each block's consumers before the
        // following block may overwrite its temporary tensors. Retain two
        // separate residual/normalized versions, because a residual kernel
        // cannot overwrite the input version it is still reading. KV remains
        // distinct for every layer and is not part of this temporary lifetime.
        let raw = take(&mut at, r, h * 2)?;
        let normalized = take(&mut at, r, h * 2)?;
        let next_residual = take(&mut at, r, h * 2)?;
        let next_normalized = take(&mut at, r, h * 2)?;
        let layer_base = take(&mut at, 1, temporary_bytes)?;
        let logits_bf16 = take(&mut at, b, v * 2)?;
        let logits_f32 = take(&mut at, b, v * 4)?;
        // Original ArgMax split upper bound ceil(ceil(vocab/512)/16).
        let reduction = take(&mut at, b, 16 * v.div_ceil(512).div_ceil(16))?;
        let counters = take(&mut at, b, 8)?;
        let bytes = take(&mut at, 0, 1)?;
        Ok(Self {
            bytes,
            rows: f.rows,
            batch: f.batch,
            layers: f.layers,
            raw,
            normalized,
            layer_base,
            qkv,
            query,
            key,
            attention,
            projected,
            mlp_normalized,
            gate_up,
            activated,
            down,
            next_normalized,
            next_residual,
            lse,
            partial_output,
            partial_lse,
            logits_bf16,
            logits_f32,
            reduction,
            counters,
        })
    }
    /// Construct a single-Request plan from current Work on actual mappings.
    /// Batch16's existing explicit producer remains available; automatic native
    /// composition for additional cohorts must be added without changing kernels.
    /// # Safety
    /// `layers` is fresh private CPU argument storage retained and exclusively
    /// writable by the idle owner until this complete round drains. All supplied
    /// device extents refer to initialized/fenced, retained original Objects.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward<'a>(
        &self,
        model: &Model<'_>,
        layers: *mut forward::Layer,
        shape: Shape,
        scratch: u64,
        cache: u64,
        cache_bytes: u64,
        cache_blocks: u32,
        metadata: u64,
        scales: (u64, u64),
        counter_zero: u64,
        tokens: u64,
        compute_units: u32,
    ) -> Result<(forward::Forward<'a>, Greedy)> {
        if *self != Self::for_model(model)?
            || scratch == 0
            || scratch & 255 != 0
            || scratch.checked_add(self.bytes).is_none_or(|n| n > 1 << 57)
            || layers.is_null()
            || cache == 0
            || cache & 255 != 0
            || cache_blocks == 0
        {
            return Err(Error::Invalid);
        }
        let rows = match shape {
            Shape::Decode { sequences: 1 } => 1,
            Shape::Prefill { tokens } | Shape::ChunkedPrefill { tokens } => tokens,
            _ => return Err(Error::Unsupported),
        };
        if rows == 0 || rows > self.rows {
            return Err(Error::Bounds);
        }
        let plan = shape.plan(compute_units)?;
        let d = dimensions(model)?;
        let expected = u64::from(cache_blocks)
            .checked_mul(16)
            .and_then(|n| n.checked_mul(u64::from(d.kv)))
            .and_then(|n| n.checked_mul(4))
            .ok_or(Error::Bounds)?;
        if cache_bytes != expected
            || metadata == 0
            || metadata & 15 != 0
            || cache
                .checked_add(
                    cache_bytes
                        .checked_mul(u64::from(self.layers))
                        .ok_or(Error::Bounds)?,
                )
                .is_none_or(|n| n > 1 << 57)
        {
            return Err(Error::Invalid);
        }
        let wire = super::paged_metadata::Layout::for_shape(shape)?;
        for i in 0..self.layers {
            let w = model.layer(i).map_err(|_| Error::Invalid)?;
            let base = scratch + self.layer_base;
            let destination = if i + 1 == self.layers {
                forward::Destination::Final
            } else {
                forward::Destination::Next(forward::State {
                    normalized: scratch
                        + if i & 1 == 0 {
                            self.next_normalized
                        } else {
                            self.normalized
                        },
                    residual: scratch
                        + if i & 1 == 0 {
                            self.next_residual
                        } else {
                            self.raw
                        },
                })
            };
            layers.add(i as usize).write(forward::Layer {
                weights: forward::Weights {
                    input_norm: w.input_norm.address,
                    qkv: w.qkv.address,
                    q_norm: w.query_norm.address,
                    k_norm: w.key_norm.address,
                    output: w.output.address,
                    post_norm: w.output_norm.address,
                    gate_up: w.gate_up.address,
                    down: w.down.address,
                },
                workspace: forward::Workspace {
                    qkv: base + self.qkv,
                    query: base + self.query,
                    key: base + self.key,
                    attention: base + self.attention,
                    projected: base + self.projected,
                    mlp_normalized: base + self.mlp_normalized,
                    gate_up: base + self.gate_up,
                    activated: base + self.activated,
                    down: base + self.down,
                },
                destination,
                slots: metadata + u64::from(wire.slots),
                k_scale: scales.0,
                v_scale: scales.1,
                attention: Attention {
                    shape,
                    device_sms: compute_units,
                    buffers: Buffers {
                        query: base + self.query,
                        cache: cache + u64::from(i) * cache_bytes,
                        cache_blocks,
                        output: base + self.attention,
                        lse: base + self.lse,
                        partial_output: if plan.splits > 1 {
                            base + self.partial_output
                        } else {
                            0
                        },
                        partial_lse: if plan.splits > 1 {
                            base + self.partial_lse
                        } else {
                            0
                        },
                        query_cu_lengths: if matches!(shape, Shape::Decode { .. }) {
                            0
                        } else {
                            metadata + u64::from(wire.query_cu)
                        },
                        key_cu_lengths: metadata + u64::from(wire.key_cu),
                        used_key_lengths: metadata + u64::from(wire.used_key),
                        block_table: metadata + u64::from(wire.block_table),
                    },
                },
            });
        }
        let layers = core::slice::from_raw_parts(layers, self.layers as usize);
        let hidden = layers.last().ok_or(Error::Invalid)?.workspace.down;
        let forward = forward::Forward {
            dimensions: d,
            layer_count: self.layers,
            embedding: EmbeddingRms {
                hidden: d.hidden,
                vocabulary: d.vocabulary,
                rows,
                token_ids_i32: metadata + u64::from(wire.ids),
                embedding_weight: model.embedding().map_err(|_| Error::Invalid)?.address,
                norm_weight: layers[0].weights.input_norm,
                raw_embedding: scratch + self.raw,
                normalized: scratch + self.normalized,
            },
            layers,
            positions_i64: metadata + u64::from(wire.positions),
            cos_sin: model.rotary().map_err(|_| Error::Invalid)?.address,
            final_norm: model.final_norm().map_err(|_| Error::Invalid)?.address,
        };
        let greedy = Greedy {
            dimensions: d,
            device_sms: compute_units,
            selection: Selection {
                hidden,
                hidden_rows: rows,
                first_row: rows - 1,
                outputs: 1,
            },
            head_weight: model.head().map_err(|_| Error::Invalid)?.address,
            logits_bf16: scratch + self.logits_bf16,
            logits_f32: scratch + self.logits_f32,
            tokens_i64: tokens,
            reduction_workspace: scratch + self.reduction,
            counters: scratch + self.counters,
            counter_zero,
        };
        // Validate the complete unchanged recipe before returning any live view.
        forward.build(|_| Ok(()))?;
        greedy.build(|_| Ok(()))?;
        Ok((forward, greedy))
    }
}
