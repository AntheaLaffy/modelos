// SPDX-License-Identifier: MIT
//! Qwen3 tensor semantics over a checked Image directory; no device work.
use modelos_core::image::{BoundTensor, Error, NativeBinding, Result};
const INVALID: Error = Error::Invalid;
/// A checkpoint tensor name built in place: `model.layers.N.` plus a suffix.
pub(crate) struct Name {
    pub(crate) data: [u8; 96],
    pub(crate) used: usize,
}
impl Name {
    pub(crate) fn layer(layer: u32) -> core::result::Result<Self, core::fmt::Error> {
        use core::fmt::Write;
        let mut name = Name {
            data: [0; 96],
            used: 0,
        };
        write!(&mut name, "model.layers.{layer}.")?;
        Ok(name)
    }
}
impl core::fmt::Write for Name {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let end = self.used.checked_add(s.len()).ok_or(core::fmt::Error)?;
        self.data
            .get_mut(self.used..end)
            .ok_or(core::fmt::Error)?
            .copy_from_slice(s.as_bytes());
        self.used = end;
        Ok(())
    }
}
/// A model contains architecture semantics only. The checked Image supplies
/// its dimensions, selected original Programs and per-Instance tensor VAs.
pub struct Model<'a> {
    pub binding: NativeBinding<'a>,
    graph: modelos_core::model::graph::Graph<'a>,
}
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
    pub fn bind(binding: NativeBinding<'a>) -> Result<Self> {
        let graph = binding
            .directory()
            .tensor_inline_named(b"modelos.arch")?
            .ok_or(INVALID)
            .and_then(|bytes| {
                modelos_core::model::graph::Graph::parse(bytes).map_err(|_| INVALID)
            })?;
        Ok(Self { binding, graph })
    }
    /// A graph Image binds this model while parsing its directory; the owner
    /// attaches the mapped banks once residency fenced them.
    pub unsafe fn attach(&self, parts: &'a [modelos_core::image::MappedPart<'a>]) {
        self.binding.attach(parts);
    }
    /// The Image's dense graph record, parsed once at bind: stages, operands
    /// and ports, not sizes.
    pub fn architecture(&self) -> modelos_core::model::graph::Graph<'a> {
        self.graph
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
        let mut name = Name::layer(index).map_err(|_| INVALID)?;
        let prefix = name.used;
        let mut tensor = |suffix: &str| -> Result<BoundTensor<'a>> {
            name.used = prefix;
            name.write_str(suffix).map_err(|_| INVALID)?;
            self.binding.tensor_named(&name.data[..name.used])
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
