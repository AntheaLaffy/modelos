// SPDX-License-Identifier: MIT
//! Qwen3 tensor semantics over a checked Image directory; no device work.
use modelos_core::image::{BoundTensor, Error, NativeBinding, NativeDirectory, Result};
const INVALID: Error = Error::Invalid;
fn require(
    directory: &NativeDirectory<'_>,
    name: &[u8],
    rows: u64,
    columns: u64,
    dtype: u32,
) -> Result<()> {
    let tensor = directory.tensor_named(name)?;
    if u64::from(tensor.rows) == rows
        && u64::from(tensor.columns) == columns
        && tensor.dtype == dtype
    {
        Ok(())
    } else {
        Err(INVALID)
    }
}
pub fn validate(directory: &NativeDirectory<'_>) -> Result<()> {
    let h = directory.metadata();
    directory.tensor_inline_named(b"modelos.arch")?.ok_or(INVALID)?;
    directory.tensor_inline_named(b"modelos.recipe")?.ok_or(INVALID)?;
    require(
        directory,
        b"model.embed_tokens.weight",
        h.vocab as u64,
        h.hidden as u64,
        0,
    )?;
    require(
        directory,
        b"lm_head.weight",
        h.vocab as u64,
        h.hidden as u64,
        0,
    )?;
    require(directory, b"model.norm.weight", 1, h.hidden as u64, 0)?;
    for layer in 0..h.layers {
        use core::fmt::Write;
        let mut name = Name::layer(layer).map_err(|_| INVALID)?;
        let prefix = name.used;
        let shapes = [
            ("input_layernorm.weight", 1, h.hidden as u64),
            ("post_attention_layernorm.weight", 1, h.hidden as u64),
            ("self_attn.q_norm.weight", 1, h.head_dim as u64),
            ("self_attn.k_norm.weight", 1, h.head_dim as u64),
            (
                "self_attn.o_proj.weight",
                h.hidden as u64,
                u64::from(h.query_heads) * u64::from(h.head_dim),
            ),
            (
                "mlp.down_proj.weight",
                h.hidden as u64,
                h.intermediate as u64,
            ),
            (
                "self_attn.qkv_proj.weight",
                (u64::from(h.query_heads) + 2 * u64::from(h.kv_heads)) * u64::from(h.head_dim),
                h.hidden as u64,
            ),
            (
                "mlp.gate_up_proj.weight",
                2 * u64::from(h.intermediate),
                h.hidden as u64,
            ),
        ];
        for (suffix, rows, columns) in shapes {
            name.used = prefix;
            name.write_str(suffix).map_err(|_| INVALID)?;
            require(directory, &name.data[..name.used], rows, columns, 0)?;
        }
    }
    let t = directory.tensor_named(b"rotary.cos_sin")?;
    if t.rows >= h.sequence && t.columns == h.head_dim && t.dtype == u32::from(h.family == 0) {
        Ok(())
    } else {
        Err(INVALID)
    }
}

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
    binding: NativeBinding<'a>,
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
        validate(binding.directory())?;
        Ok(Self { binding })
    }
    pub fn facts(&self) -> modelos_core::image::Header {
        self.binding.directory().metadata()
    }
    /// The Image's dense graph record: stages, operands and ports, not sizes.
    pub fn architecture(&self) -> Result<&'a [u8]> {
        self.binding
            .directory()
            .tensor_inline_named(b"modelos.arch")?
            .ok_or(INVALID)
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
    pub fn envelope(&self) -> Result<modelos_core::image::Envelope> {
        self.binding.directory().envelope()
    }
    pub fn name(&self) -> Result<&'a [u8]> {
        self.binding.directory().name()
    }


    pub fn embedding(&self) -> Result<BoundTensor<'a>> {
        self.binding.tensor_named(b"model.embed_tokens.weight")
    }
    pub fn head(&self) -> Result<BoundTensor<'a>> {
        self.binding.tensor_named(b"lm_head.weight")
    }
    pub fn final_norm(&self) -> Result<BoundTensor<'a>> {
        self.binding.tensor_named(b"model.norm.weight")
    }
    pub fn rotary(&self) -> Result<BoundTensor<'a>> {
        self.binding.tensor_named(b"rotary.cos_sin")
    }
    /// Borrow the selected Image's complete Program directory, including
    /// callable-only dependencies. No compiled-in module or model table.
    pub fn programs(&self) -> impl Iterator<Item = Result<modelos_core::image::Program<'a>>> + '_ {
        self.binding.directory().programs()
    }
    pub fn program(&self, role: &[u8]) -> Result<modelos_core::image::Program<'a>> {
        self.binding.directory().program_named(role)
    }
    pub fn layer(&self, index: u32) -> Result<Layer<'a>> {
        if index >= self.facts().layers {
            return Err(INVALID);
        }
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
