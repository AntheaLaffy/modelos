// SPDX-License-Identifier: MIT
//! Hybrid tensor semantics over the one Image and its retained mappings.
//! No allocation, upload, state ownership or device submission lives here.
use super::image::{Layer as Kind, Schema, Template, View};
use crate::qwen3::binding::Name;
use core::fmt::Write;
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::{Error, Result},
    image::{NativeBinding, Program},
};

fn prefix(layer: u32) -> Result<Name> {
    Name::layer(layer).map_err(|_| Error::Bounds)
}
/// A borrowed, checked tensor. Its GPU address is derived by the common
/// NativeBinding from an actual Mapping, never from a nominal bank address.
#[derive(Clone, Copy)]
pub struct Tensor<'a> {
    view: View,
    range: MappedRange<'a>,
}
impl<'a> Tensor<'a> {
    pub fn view(&self) -> View {
        self.view
    }
    pub fn range(&self) -> MappedRange<'a> {
        self.range
    }
}
pub struct Fp8<'a> {
    pub weight: Tensor<'a>,
    pub input_scale: Tensor<'a>,
    pub weight_scale: Tensor<'a>,
    pub alpha: Tensor<'a>,
}
pub struct Nvfp4<'a> {
    pub weight: Tensor<'a>,
    pub weight_scale: Tensor<'a>,
    pub alpha: Tensor<'a>,
    pub input_scale_inv: Tensor<'a>,
}
pub struct GatedDelta<'a> {
    pub qkvz: Fp8<'a>,
    pub ba: Tensor<'a>,
    pub output: Fp8<'a>,
    pub convolution: Tensor<'a>,
    pub a_log: Tensor<'a>,
    pub dt_bias: Tensor<'a>,
    pub norm: Tensor<'a>,
}
pub struct FullAttention<'a> {
    pub qkv: Fp8<'a>,
    pub output: Fp8<'a>,
    pub query_norm: Tensor<'a>,
    pub key_norm: Tensor<'a>,
    pub rotary: Tensor<'a>,
    pub axis_map: Tensor<'a>,
    pub key_scale: Tensor<'a>,
    pub value_scale: Tensor<'a>,
}
pub enum Mixing<'a> {
    GatedDelta(GatedDelta<'a>),
    Attention(FullAttention<'a>),
}
pub struct Layer<'a> {
    /// These original CuTe Gemma entries apply +1 internally and consume raw weights.
    pub input_norm: Tensor<'a>,
    pub output_norm: Tensor<'a>,
    pub gate_up: Nvfp4<'a>,
    pub down: Nvfp4<'a>,
    pub mixing: Mixing<'a>,
}
pub struct Model<'a> {
    schema: Schema<'a>,
    binding: NativeBinding<'a>,
    compiled: Option<super::specialization::Table<'a>>,
    graph: modelos_core::model::graph::Graph<'a>,
}

fn suffix(base: &str, end: &str) -> Result<Name> {
    let mut n = Name {
        data: [0; 96],
        used: 0,
    };
    n.write_str(base)
        .and_then(|_| n.write_str(end))
        .map_err(|_| Error::Bounds)?;
    Ok(n)
}
impl<'a> Model<'a> {
    /// Activation needs no CPU alias to a GPU tensor bank. The same Image
    /// directory retains this explicit model-owned opaque metadata input.
    /// The Image's hybrid graph record, parsed once at bind: structure and
    /// ports, not sizes.
    pub fn architecture(&self) -> modelos_core::model::graph::Graph<'a> {
        self.graph
    }
    pub fn bind_inline(binding: NativeBinding<'a>) -> Result<Self> {
        let metadata = binding
            .directory()
            .tensor_inline_named(b"modelos.qwen3_5")
            .map_err(|_| Error::Invalid)?
            .ok_or(Error::Missing)?;
        Self::bind(binding, metadata)
    }
    pub fn bind(binding: NativeBinding<'a>, metadata: &'a [u8]) -> Result<Self> {
        let schema = Schema::parse(metadata, *binding.directory())?;
        let compiled = match schema.compiled() {
            Ok(t) => Some(t),
            Err(Error::Unsupported) => None,
            Err(e) => return Err(e),
        };
        let graph = binding
            .directory()
            .tensor_inline_named(b"modelos.arch")
            .map_err(|_| Error::Invalid)?
            .ok_or(Error::Missing)
            .and_then(|bytes| {
                modelos_core::model::graph::Graph::parse(bytes).map_err(|_| Error::Invalid)
            })?;
        Ok(Self {
            schema,
            binding,
            compiled,
            graph,
        })
    }
    pub fn schema(&self) -> &Schema<'a> {
        &self.schema
    }
    pub fn compiled(&self) -> Result<&super::specialization::Table<'a>> {
        self.compiled.as_ref().ok_or(Error::Unsupported)
    }
    pub fn facts(&self) -> modelos_core::image::Header {
        self.schema.facts()
    }
    pub fn envelope(&self) -> modelos_core::image::Envelope {
        self.binding.directory().envelope()
    }
    pub fn name(&self) -> modelos_core::image::Result<&'a [u8]> {
        self.binding.directory().name()
    }

    pub(crate) fn directory(&self) -> modelos_core::image::NativeDirectory<'a> {
        *self.binding.directory()
    }
    pub fn programs(&self) -> impl Iterator<Item = modelos_core::image::Result<Program<'a>>> + '_ {
        self.binding.directory().programs()
    }
    pub fn tensor(&self, name: &[u8]) -> Result<Tensor<'a>> {
        let view = self.schema.named(name)?;
        let range = self.schema.mapped(view.ordinal, &self.binding)?;
        Ok(Tensor { view, range })
    }
    pub fn embedding(&self) -> Result<Tensor<'a>> {
        self.tensor(b"model.embed_tokens.weight")
    }
    pub fn final_norm(&self) -> Result<Tensor<'a>> {
        self.tensor(b"model.norm.weight")
    }
    fn fp4(&self, base: &str) -> Result<Nvfp4<'a>> {
        self.fp4_with(&mut |n| self.tensor(n.as_bytes()), base)
    }
    fn fp4_with(
        &self,
        get: &mut impl FnMut(&str) -> Result<Tensor<'a>>,
        base: &str,
    ) -> Result<Nvfp4<'a>> {
        let mut t = |end| {
            let n = suffix(base, end)?;
            get(core::str::from_utf8(&n.data[..n.used]).map_err(|_| Error::Invalid)?)
        };
        Ok(Nvfp4 {
            weight: t(".weight")?,
            weight_scale: t(".weight_scale_interleaved")?,
            alpha: t(".alpha")?,
            input_scale_inv: t(".input_scale_inv")?,
        })
    }
    fn fp8_with(
        &self,
        get: &mut impl FnMut(&str) -> Result<Tensor<'a>>,
        base: &str,
    ) -> Result<Fp8<'a>> {
        let mut t = |end| {
            let n = suffix(base, end)?;
            get(core::str::from_utf8(&n.data[..n.used]).map_err(|_| Error::Invalid)?)
        };
        Ok(Fp8 {
            weight: t(".weight")?,
            input_scale: t(".input_scale")?,
            weight_scale: t(".weight_scale")?,
            alpha: t(".sm120_fp8_alpha")?,
        })
    }
    pub fn head(&self) -> Result<Nvfp4<'a>> {
        self.fp4("lm_head")
    }
    pub fn layer(&self, index: u32) -> Result<Layer<'a>> {
        let kind = self.schema.layer(index)?;
        let mut n = prefix(index)?;
        let start = n.used;
        let mut get = |suffix: &str| {
            n.used = start;
            n.write_str(suffix).map_err(|_| Error::Bounds)?;
            self.tensor(&n.data[..n.used])
        };
        let input_norm = get("input_layernorm.weight")?;
        let output_norm = get("post_attention_layernorm.weight")?;
        let gate_up = self.fp4_with(&mut get, "mlp.gate_up_proj")?;
        let down = self.fp4_with(&mut get, "mlp.down_proj")?;
        let mixing = match kind {
            Kind::GatedDelta => Mixing::GatedDelta(GatedDelta {
                qkvz: self.fp8_with(&mut get, "linear_attn.in_proj_qkvz")?,
                ba: get("linear_attn.in_proj_ba.weight")?,
                output: self.fp8_with(&mut get, "linear_attn.out_proj")?,
                convolution: get("linear_attn.attn.conv_weights")?,
                a_log: get("linear_attn.attn.A_log")?,
                dt_bias: get("linear_attn.attn.dt_bias")?,
                norm: get("linear_attn.norm.weight")?,
            }),
            Kind::Attention => Mixing::Attention(FullAttention {
                qkv: self.fp8_with(&mut get, "qkv_proj")?,
                output: self.fp8_with(&mut get, "o_proj")?,
                query_norm: get("q_norm.weight")?,
                key_norm: get("k_norm.weight")?,
                rotary: get("rotary_emb.cos_sin_cache")?,
                axis_map: get("rotary_emb.axis_map")?,
                key_scale: get("attn.k_scale")?,
                value_scale: get("attn.v_scale")?,
            }),
        };
        Ok(Layer {
            input_norm,
            output_norm,
            gate_up,
            down,
            mixing,
        })
    }
    /// Exact original shape selection; callers choose their admitted row count.
    /// Padding, workspace and any sink rows remain the one owner's obligation.
    pub fn matrix(
        &self,
        fp4: bool,
        rows: u32,
        columns: u32,
        inner: u32,
    ) -> Result<(u32, Template<'a>)> {
        for i in 0..self.schema.templates()? {
            let (program, t) = self.schema.template(i)?;
            let matches = match &t {
                Template::Fp4(t) => {
                    let s = t.shape();
                    fp4 && [s.rows, s.columns, s.inner] == [rows, columns, inner]
                }
                Template::Fp8(t) => {
                    let s = t.shape();
                    !fp4 && [s.rows, s.columns, s.inner] == [rows, columns, inner]
                }
                Template::Nvjet(t) => {
                    !fp4 && [t.rows, t.columns, t.inner] == [rows, columns, inner]
                }
                Template::Fp4QuantTma(_) => false,
            };
            if matches {
                return Ok((program, t));
            }
        }
        Err(Error::Unsupported)
    }
    /// Original exact-shape quantizers are optional in older native Images.
    pub fn fp4_tma(
        &self,
        rows: u32,
        columns: u32,
    ) -> Result<Option<(u32, super::quantization::TmaTemplate<'a>)>> {
        let mut selected = None;
        for i in 0..self.schema.templates()? {
            if let (program, Template::Fp4QuantTma(t)) = self.schema.template(i)? {
                if (t.rows, t.columns, t.padded_columns) == (rows, columns, columns) {
                    if selected.is_some() {
                        return Err(Error::Invalid);
                    }
                    selected = Some((program, t));
                }
            }
        }
        Ok(selected)
    }
}
