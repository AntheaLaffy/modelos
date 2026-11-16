// SPDX-License-Identifier: MIT
//! Paged parameter factories lowering the one Qwen forward Op order.
//! CPU Program construction only: no GPU code, launch, allocation or activation.
use crate::models::qwen3::native::{
    embedding_norm::{self, EmbeddingRms},
    linear::{Dimensions, Linear, Stage as LinearStage},
    paged_attention::{Attention, Shape},
    paged_attention_stage::{Call, Stage},
    paged_kernels::{self, FlashKvCache, RmsNorm0, SiluMul},
    qk_rope::{self, QkRope},
    residual_norm::{self, Inputs, Outputs, ResidualRms, Variant},
    Error, Result,
};

/// Normalized input and UNNORMALIZED residual are distinct state versions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct State {
    pub normalized: u64,
    pub residual: u64,
}
#[derive(Clone, Copy)]
pub struct Weights {
    pub input_norm: u64,
    pub qkv: u64,
    pub q_norm: u64,
    pub k_norm: u64,
    pub output: u64,
    pub post_norm: u64,
    pub gate_up: u64,
    pub down: u64,
}
/// Owner supplies complete fresh, correctly aliased objects, and retains their
/// leases/versions through the final Program fence. Names express live uses;
/// arbitrary overlapping arenas are not qualified by raw pointer arithmetic.
#[derive(Clone, Copy)]
pub struct Workspace {
    pub qkv: u64,
    pub query: u64,
    pub key: u64,
    pub attention: u64,
    pub projected: u64,
    pub mlp_normalized: u64,
    pub gate_up: u64,
    pub activated: u64,
    pub down: u64,
}
#[derive(Clone, Copy)]
pub enum Destination {
    Next(State),
    Final,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Product {
    Next(State),
    Final { normalized: u64 },
}
#[derive(Clone, Copy)]
pub struct Layer {
    pub weights: Weights,
    pub workspace: Workspace,
    pub destination: Destination,
    pub attention: Attention,
    pub slots: u64,
    pub k_scale: u64,
    pub v_scale: u64,
}
impl Layer {
    pub fn rows(&self) -> u32 {
        match self.attention.shape {
            Shape::Decode { sequences } => sequences,
            Shape::Prefill { tokens } | Shape::ChunkedPrefill { tokens } => tokens,
            Shape::PackedPrefill {
                tokens_per_sequence,
            } => tokens_per_sequence * 16,
        }
    }
    /// Receives the actual preceding state; callers do not independently bind
    /// the residual inputs of each Op. next_norm is the FOLLOWING input norm,
    /// or the model's final norm for the last block.
    fn prepare(
        &self,
        dimensions: Dimensions,
        input: State,
        positions_i64: u64,
        cos_sin: u64,
        next_norm: u64,
    ) -> Result<Prepared> {
        let rows = self.rows();
        let w = &self.weights;
        let b = &self.workspace;
        let linear = |stage, input, weight, output| {
            Linear {
                dimensions,
                stage,
                rows,
                input,
                weight,
                output,
            }
            .build()
        };
        let qkv = linear(LinearStage::Qkv, input.normalized, w.qkv, b.qkv)?;
        let qk = QkRope {
            rows,
            qkv: b.qkv,
            q_weight: w.q_norm,
            k_weight: w.k_norm,
            positions_i64,
            cos_sin,
            query: b.query,
            key: b.key,
        }
        .build()?;
        let stage = Stage {
            cache_write: FlashKvCache {
                rows,
                kv_heads: 8,
                head_dim: 128,
                block_size: 16,
                key: b.key,
                value: qk.value,
                cache: self.attention.buffers.cache,
                slots: self.slots,
                key_stride: 1024,
                value_stride: qk.value_stride,
                k_scale: self.k_scale,
                v_scale: self.v_scale,
            },
            attention: Attention {
                shape: self.attention.shape,
                device_sms: self.attention.device_sms,
                buffers: self.attention.buffers,
            },
            canonical_query: b.query,
            canonical_output: b.attention,
        };
        stage.build(|_| Ok(()))?; // validate copies, layouts, KV and all metadata
        let projected = linear(LinearStage::Output, b.attention, w.output, b.projected)?;
        // The original RMS0 reads both residual terms; neither is overwritten.
        let rms = RmsNorm0 {
            rows,
            operands: [b.projected, input.residual, w.post_norm, b.mlp_normalized],
        }
        .build()?;
        let gate = linear(LinearStage::GateUp, b.mlp_normalized, w.gate_up, b.gate_up)?;
        let silu = SiluMul {
            rows,
            gate_up: b.gate_up,
            output: b.activated,
        }
        .build()?;
        let down = linear(LinearStage::Down, b.activated, w.down, b.down)?;
        let (outputs, variant, product) = match self.destination {
            Destination::Next(state) => (
                Outputs::Separate {
                    residual: state.residual,
                    normalized: state.normalized,
                },
                Variant::Separate256,
                Product::Next(state),
            ),
            Destination::Final => (
                Outputs::Final,
                Variant::Final256,
                Product::Final { normalized: b.down },
            ),
        };
        let residual = ResidualRms {
            inputs: Inputs {
                rows,
                mlp_down: b.down,
                attention_out: b.projected,
                residual: input.residual,
                weight: next_norm,
            },
            outputs,
        }
        .build(variant)?;
        Ok(Prepared {
            qkv,
            qk,
            stage,
            projected,
            rms,
            gate,
            silu,
            down,
            residual,
            variant,
            product,
        })
    }
    /// Lower a block through the same Op sequence as a complete forward.
    /// Every original argument constructor succeeds before exposing any call.
    pub fn build(
        &self,
        dimensions: Dimensions,
        input: State,
        positions_i64: u64,
        cos_sin: u64,
        next_norm: u64,
        mut sink: impl FnMut(Call<'_>) -> Result<()>,
    ) -> Result<Product> {
        let prepared = self.prepare(dimensions, input, positions_i64, cos_sin, next_norm)?;
        crate::models::qwen3::forward::layer(|op| prepared.emit(op, &mut sink))?;
        Ok(prepared.product)
    }
}
// Private current-block Params, not stored Steps or a second owner. The sink
// copies every borrowed argument before this stack value is reused.
struct Prepared {
    qkv: super::linear::Launch,
    qk: super::qk_rope::QkRopeLaunch,
    stage: Stage,
    projected: super::linear::Launch,
    rms: super::paged_kernels::TritonLaunch,
    gate: super::linear::Launch,
    silu: super::paged_kernels::TritonLaunch,
    down: super::linear::Launch,
    residual: super::residual_norm::ResidualLaunch,
    variant: Variant,
    product: Product,
}
impl Prepared {
    fn emit(
        &self,
        op: crate::models::qwen3::forward::Op,
        sink: &mut impl FnMut(Call<'_>) -> Result<()>,
    ) -> Result<()> {
        use crate::models::qwen3::forward::Op;
        match op {
            Op::InputNorm => Ok(()), // embedding or previous fused residual produced it
            Op::Qkv => emit_linear(sink, &self.qkv),
            Op::Attention => {
                sink(Call {
                    module_origin: qk_rope::CUBIN_ORIGIN,
                    entry: qk_rope::ENTRY,
                    parameters: &self.qk.parameters,
                    grid: self.qk.grid,
                    block: self.qk.block,
                    dynamic_shared: self.qk.dynamic_shared,
                })?;
                self.stage.build(sink)
            }
            Op::Output => emit_linear(sink, &self.projected),
            Op::PostNorm => sink(Call {
                module_origin: paged_kernels::RMS0_CUBIN_ORIGIN,
                entry: paged_kernels::RMS0_ENTRY,
                parameters: &self.rms.parameters[..56],
                grid: self.rms.grid,
                block: self.rms.block,
                dynamic_shared: self.rms.dynamic_shared,
            }),
            Op::GateUp => emit_linear(sink, &self.gate),
            Op::Activation => sink(Call {
                module_origin: paged_kernels::SILU_CUBIN_ORIGIN,
                entry: paged_kernels::SILU_ENTRY,
                parameters: &self.silu.parameters[..40],
                grid: self.silu.grid,
                block: self.silu.block,
                dynamic_shared: self.silu.dynamic_shared,
            }),
            Op::Down => emit_linear(sink, &self.down),
            Op::Residual => sink(Call {
                module_origin: self.variant.origin(),
                entry: residual_norm::ENTRY,
                parameters: &self.residual.parameters[..self.residual.parameter_bytes],
                grid: self.residual.grid,
                block: self.residual.block,
                dynamic_shared: self.residual.dynamic_shared,
            }),
            _ => Err(Error::Invalid),
        }
    }
}

fn emit_linear(
    sink: &mut impl FnMut(Call<'_>) -> Result<()>,
    l: &crate::models::qwen3::native::linear::Launch,
) -> Result<()> {
    let (module_origin, entry) = l.entry.identity();
    sink(Call {
        module_origin,
        entry,
        parameters: l.parameters(),
        grid: l.grid,
        block: l.block,
        dynamic_shared: l.dynamic_shared,
    })
}

/// Produces final normalized hidden rows, NOT logits/samples or a ready server.
/// Owner supplies layers in checkpoint order. No old helper kernel is selected.
pub struct Forward<'a> {
    pub dimensions: Dimensions,
    pub layer_count: u32,
    pub embedding: EmbeddingRms,
    pub layers: &'a [Layer],
    pub positions_i64: u64,
    pub cos_sin: u64,
    pub final_norm: u64,
}
impl Forward<'_> {
    fn lower(&self, sink: &mut impl FnMut(Call<'_>) -> Result<()>) -> Result<u64> {
        use crate::models::qwen3::forward::{self, Op};
        let mut state = State {
            normalized: self.embedding.normalized,
            residual: self.embedding.raw_embedding,
        };
        let mut current = None;
        let mut final_hidden = None;
        forward::compose(self.layers.len(), |op, index| {
            match op {
                Op::Embedding => {
                    let e = self.embedding.build()?;
                    sink(Call {
                        module_origin: embedding_norm::CUBIN_ORIGIN,
                        entry: embedding_norm::ENTRY,
                        parameters: &e.parameters,
                        grid: e.grid,
                        block: e.block,
                        dynamic_shared: e.dynamic_shared,
                    })
                }
                Op::InputNorm => {
                    let norm = if index + 1 == self.layers.len() {
                        self.final_norm
                    } else {
                        self.layers[index + 1].weights.input_norm
                    };
                    current = Some(self.layers[index].prepare(
                        self.dimensions,
                        state,
                        self.positions_i64,
                        self.cos_sin,
                        norm,
                    )?);
                    Ok(())
                }
                Op::Qkv
                | Op::Attention
                | Op::Output
                | Op::PostNorm
                | Op::GateUp
                | Op::Activation
                | Op::Down
                | Op::Residual => {
                    let prepared = current.as_ref().ok_or(Error::Invalid)?;
                    prepared.emit(op, sink)?;
                    if op == Op::Residual {
                        match prepared.product {
                            Product::Next(next) => state = next,
                            Product::Final { normalized } => final_hidden = Some(normalized),
                        }
                    }
                    Ok(())
                }
                // Paged entries fuse normalization at embedding/residual.
                // This builder returns hidden rows; the admitted greedy tail
                // selects rows and samples on the caller's same Program.
                Op::Metadata | Op::FinalNorm | Op::Select | Op::Head | Op::Sample => Ok(()),
            }
        })?;
        final_hidden.ok_or(Error::Invalid)
    }
    /// Validate the WHOLE graph first, so an invalid final block exposes zero
    /// calls. Then build the same immutable plan into the owner's private sink.
    /// Sink failure aborts construction; the owner discards its partial Program.
    /// Publishing/reclaiming anything before its final fence is not permitted.
    pub fn build(&self, mut sink: impl FnMut(Call<'_>) -> Result<()>) -> Result<u64> {
        self.dimensions.validate()?;
        if self.embedding.hidden != self.dimensions.hidden
            || self.embedding.vocabulary != self.dimensions.vocabulary
            || self.layer_count == 0
            || self.layers.len() != self.layer_count as usize
            || self.embedding.norm_weight != self.layers[0].weights.input_norm
        {
            return Err(Error::Invalid);
        }
        for (i, layer) in self.layers.iter().enumerate() {
            if layer.rows() != self.embedding.rows
                || matches!(layer.destination, Destination::Final) != (i + 1 == self.layers.len())
            {
                return Err(Error::Invalid);
            }
        }
        self.lower(&mut |_| Ok(()))?;
        self.lower(&mut sink)
    }
}
