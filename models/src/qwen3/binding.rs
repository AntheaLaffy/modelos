// SPDX-License-Identifier: MIT
//! Dense Qwen tensor semantics over the shared Image binding.
use crate::qwen::binding::{layer_name, Model};
use modelos_core::image::{BoundTensor, Error, NativeBinding, Result};
const INVALID: Error = Error::Invalid;
pub struct Layer<'a> {
    pub input_norm: BoundTensor<'a>,
    pub output_norm: BoundTensor<'a>,
    pub query_norm: BoundTensor<'a>,
    pub key_norm: BoundTensor<'a>,
    pub output: BoundTensor<'a>,
    pub down: BoundTensor<'a>,
    pub qkv: BoundTensor<'a>,
    pub gate_up: BoundTensor<'a>,
}
impl<'a> Model<'a> {
    pub fn bind_dense(binding: NativeBinding<'a>) -> Result<Self> {
        Self::new(binding, ()).map_err(|_| INVALID)
    }
    /// The Image's kernel launch recipes for the BF16 matrix family.
    pub fn recipe(&self) -> Result<modelos_core::gpu::program::Recipe<'a>> {
        let bytes = self
            .binding
            .directory()
            .tensor_inline_named(b"modelos.recipe")?
            .ok_or(INVALID)?;
        modelos_core::gpu::program::Recipe::parse(bytes).map_err(|_| INVALID)
    }

    pub fn layer(&self, index: u32) -> Result<Layer<'a>> {
        use core::fmt::Write;
        let mut name = layer_name(index).map_err(|_| INVALID)?;
        let prefix = name.len();
        let mut tensor = |suffix: &str| -> Result<BoundTensor<'a>> {
            name.truncate(prefix);
            name.write_str(suffix).map_err(|_| INVALID)?;
            self.binding.tensor_named(name.as_bytes())
        };
        Ok(Layer {
            input_norm: tensor("input_layernorm.weight")?,
            output_norm: tensor("post_attention_layernorm.weight")?,
            query_norm: tensor("self_attn.q_norm.weight")?,
            key_norm: tensor("self_attn.k_norm.weight")?,
            output: tensor("self_attn.o_proj.weight")?,
            down: tensor("mlp.down_proj.weight")?,
            qkv: tensor("self_attn.qkv_proj.weight")?,
            gate_up: tensor("mlp.gate_up_proj.weight")?,
        })
    }
}
