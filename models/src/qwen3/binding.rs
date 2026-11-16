// SPDX-License-Identifier: MIT
//! Qwen3 tensor semantics over a checked Image directory; no device work.
use modelos_core::image::{NativeDirectory, NativeBinding, BoundTensor};
type Result<T> = core::result::Result<T, i32>;
const INVALID: i32 = -22;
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
    if u64::from(h.tensor_count) != u64::from(h.layers) * 8 + 4 {
        return Err(INVALID);
    }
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
        let mut name = Name {
            data: [0; 96],
            used: 0,
        };
        write!(&mut name, "model.layers.{layer}.").map_err(|_| INVALID)?;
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

struct Name {
    data: [u8; 96],
    used: usize,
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
pub struct Model<'a> { binding: NativeBinding<'a> }
pub struct Layer<'a> {
    pub input_norm: BoundTensor<'a>, pub output_norm: BoundTensor<'a>,
    pub query_norm: BoundTensor<'a>, pub key_norm: BoundTensor<'a>,
    pub output: BoundTensor<'a>, pub down: BoundTensor<'a>,
    pub qkv: BoundTensor<'a>, pub gate_up: BoundTensor<'a>,
}
impl<'a> Model<'a> {
    pub fn bind(binding: NativeBinding<'a>) -> Result<Self> {
        validate(binding.directory())?;
        Ok(Self { binding })
    }
    pub fn facts(&self) -> modelos_core::image::Header { self.binding.directory().metadata() }
    pub fn envelope(&self)->Result<modelos_core::image::Envelope> {self.binding.directory().envelope()}
    pub fn name(&self)->Result<&'a [u8]> {self.binding.directory().name()}
    pub(crate) fn mappings(&self)->impl Iterator<Item=&'a modelos_core::gpu::page_tables::Mapping>+'_ {self.binding.mappings()}

    /// Construct the selected original paged-attention metadata from this
    /// Image's facts. Matching Program/layout admission still belongs to the
    /// owner; this borrows input metadata and submits no work.
    pub fn paged_metadata<'b>(&self,shape:super::native::paged_attention::Shape,
        cache_blocks:u32,sequences:&'b[super::native::paged_metadata::Sequence<'b>],
        prefill_tokens:&'b[u32])->super::native::paged_metadata::Metadata<'b,'b>{
        let facts=self.facts();super::native::paged_metadata::Metadata{
            vocabulary:facts.vocab,context:facts.sequence,shape,cache_blocks,sequences,prefill_tokens}
    }

    pub fn embedding(&self) -> Result<BoundTensor<'a>> { self.binding.tensor_named(b"model.embed_tokens.weight") }
    pub fn head(&self) -> Result<BoundTensor<'a>> { self.binding.tensor_named(b"lm_head.weight") }
    pub fn final_norm(&self) -> Result<BoundTensor<'a>> { self.binding.tensor_named(b"model.norm.weight") }
    pub fn rotary(&self) -> Result<BoundTensor<'a>> { self.binding.tensor_named(b"rotary.cos_sin") }
    /// Borrow the selected Image's complete Program directory, including
    /// callable-only dependencies. No compiled-in module or model table.
    pub fn programs(&self)->impl Iterator<Item=Result<modelos_core::image::Program<'a>>>+'_ {
        self.binding.directory().programs()
    }
    pub fn program(&self, role: &[u8]) -> Result<modelos_core::image::Program<'a>> {
        self.binding.directory().program_named(role)
    }
    pub fn layer(&self, index: u32) -> Result<Layer<'a>> {
        if index >= self.facts().layers { return Err(INVALID); }
        use core::fmt::Write;
        let mut name = Name { data: [0; 96], used: 0 };
        write!(&mut name, "model.layers.{index}.").map_err(|_| INVALID)?;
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

