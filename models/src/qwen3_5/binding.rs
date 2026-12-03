// SPDX-License-Identifier: MIT
//! Hybrid tensor semantics over the one Image and its retained mappings.
//! No allocation, upload, state ownership or device submission lives here.
use super::image::{Layer as Kind, Schema, View};
use crate::qwen::binding::{layer_name, Hybrid, Model};
use core::fmt::Write;
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::{Error, Result},
    image::NativeBinding,
};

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
    /// Ordinal among layers with this same state geometry.
    pub state_rank: u32,
    /// These original CuTe Gemma entries apply +1 internally and consume raw weights.
    pub input_norm: Tensor<'a>,
    pub output_norm: Tensor<'a>,
    pub gate_up: Nvfp4<'a>,
    pub down: Nvfp4<'a>,
    pub mixing: Mixing<'a>,
}

fn part<'a>(
    get: &mut impl FnMut(&str) -> Result<Tensor<'a>>,
    base: &str,
    end: &str,
) -> Result<Tensor<'a>> {
    let mut n = heapless::String::<96>::new();
    n.write_str(base)
        .and_then(|_| n.write_str(end))
        .map_err(|_| Error::Bounds)?;
    get(n.as_str())
}
impl<'a> Model<'a, Hybrid<'a>> {
    pub fn bind_hybrid_inline(binding: NativeBinding<'a>) -> Result<Self> {
        let metadata = binding
            .directory()
            .tensor_inline_named(b"modelos.qwen3_5")
            .map_err(|_| Error::Invalid)?
            .ok_or(Error::Missing)?;
        Self::bind_hybrid(binding, metadata)
    }
    pub fn bind_hybrid(binding: NativeBinding<'a>, metadata: &'a [u8]) -> Result<Self> {
        let schema = Schema::parse(metadata, *binding.directory())?;
        Self::new(binding, Hybrid { schema }).map_err(|e| match e {
            modelos_core::image::Error::Missing => Error::Missing,
            _ => Error::Invalid,
        })
    }
    pub fn schema(&self) -> &Schema<'a> {
        &self.family.schema
    }
    pub fn compiled(&self) -> &super::specialization::Table<'a> {
        self.family.schema.compiled()
    }
    pub fn tensor(&self, name: &[u8]) -> Result<Tensor<'a>> {
        let view = self.family.schema.named(name)?;
        let range = self.binding.directory().tensor(view.ordinal)
            .and_then(|tensor| self.binding.mapped(tensor)).map_err(|_| Error::Invalid)?;
        Ok(Tensor { view, range })
    }
    fn fp4_with(
        &self,
        get: &mut impl FnMut(&str) -> Result<Tensor<'a>>,
        base: &str,
    ) -> Result<Nvfp4<'a>> {
        let mut t = |end| part(get, base, end);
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
        let mut t = |end| part(get, base, end);
        Ok(Fp8 {
            weight: t(".weight")?,
            input_scale: t(".input_scale")?,
            weight_scale: t(".weight_scale")?,
            alpha: t(".sm120_fp8_alpha")?,
        })
    }
    pub fn head(&self) -> Result<Nvfp4<'a>> {
        self.fp4_with(&mut |n| self.tensor(n.as_bytes()), "lm_head")
    }
    pub fn layers(&self) -> impl Iterator<Item = Result<Layer<'a>>> + '_ {
        let mut ranks = [0, 0];
        (0..self.schema().facts().layers).map(move |index| {
            let kind = self.family.schema.layer(index)?;
            let rank = &mut ranks[usize::from(kind == Kind::Attention)];
            let state_rank = *rank;
            *rank += 1;
            let mut n = layer_name(index).map_err(|_| Error::Bounds)?;
            let start = n.len();
            let mut get = |suffix: &str| {
                n.truncate(start);
                n.write_str(suffix).map_err(|_| Error::Bounds)?;
                self.tensor(n.as_bytes())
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
                state_rank,
                input_norm,
                output_norm,
                gate_up,
                down,
                mixing,
            })
        })
    }
}
