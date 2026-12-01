// SPDX-License-Identifier: MIT
//! Model-owned dtype/strides/aliases, layer kinds and original shape templates.
//! The common Image owns byte ranges and the one owner retains every Mapping.
use super::{blockscaled, fp8_matrix, nvjet, quantization};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::{Error, Result},
    image::{NativeBinding, NativeDirectory, RAW_BYTES},
};
const HEADER: usize = 88;
const VIEW: usize = 96;
pub(super) fn word(p: &[u8], at: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(
        p.get(at..at.checked_add(4).ok_or(Error::Bounds)?)
            .ok_or(Error::Bounds)?
            .try_into()
            .map_err(|_| Error::Bounds)?,
    ))
}
pub(super) fn wide(p: &[u8], at: usize) -> Result<u64> {
    Ok(u64::from_le_bytes(
        p.get(at..at.checked_add(8).ok_or(Error::Bounds)?)
            .ok_or(Error::Bounds)?
            .try_into()
            .map_err(|_| Error::Bounds)?,
    ))
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layer {
    GatedDelta,
    Attention,
}
#[derive(Clone, Copy, Debug)]
pub struct View {
    pub ordinal: u32,
    pub dtype: u32,
    pub rank: u32,
    pub physical: u32,
    pub offset: u64,
    pub bytes: u64,
    pub shape: [u64; 4],
    pub stride: [u64; 4],
}
pub enum Template<'a> {
    Fp4(blockscaled::Template<'a>),
    Fp8(fp8_matrix::Template<'a>),
    Nvjet(nvjet::Template<'a>),
    Fp4QuantTma(quantization::TmaTemplate<'a>),
}
pub struct Schema<'a> {
    data: &'a [u8],
    directory: NativeDirectory<'a>,
}
impl<'a> Schema<'a> {
    pub fn parse(data: &'a [u8], directory: NativeDirectory<'a>) -> Result<Self> {
        if data.get(..8) != Some(&b"MOSHYB01"[..])
            || ![1, 2, 3].contains(&word(data, 8)?)
            || word(data, 12)? as usize != HEADER
            || wide(data, 16)? != data.len() as u64
        {
            return Err(Error::Invalid);
        }
        let s = Self { data, directory };
        let views = s.count()? as u64;
        let layers = s.layers()? as u64;
        let extents = s.field(12)? as u64;
        let templates = s.templates()? as u64;
        let view_at = HEADER as u64;
        let layer_at = view_at + views * VIEW as u64;
        let extent_at = layer_at + layers * 4;
        let template_at = extent_at + extents * 16;
        if views == 0
            || extents == 0
            || layers != s.directory.metadata().layers as u64
            || views + 1 > s.directory.metadata().tensor_count as u64
            || s.field(1)? as u64 != view_at
            || s.field(3)? as u64 != layer_at
            || s.field(13)? as u64 != extent_at
            || s.field(15)? as u64 != template_at
            || template_at + templates * 28 > data.len() as u64
        {
            return Err(Error::Bounds);
        }
        for index in 4..12 {
            if s.field(index)? == 0 {
                return Err(Error::Bounds);
            }
        }
        for i in 0..s.layers()? {
            s.layer(i)?;
        }
        for i in 0..s.count()? {
            let v = s.view(i)?;
            let t = s.directory.tensor(i).map_err(|_| Error::Invalid)?;
            if v.ordinal != i
                || t.dtype != RAW_BYTES
                || t.offset != v.offset
                || t.bytes != v.bytes
                || v.rank > 4
                || v.physical >= s.field(12)?
            {
                return Err(Error::Invalid);
            }
            let width = match v.dtype {
                0 => 2u64,
                1 => 4,
                2 | 3 => 1,
                4 => 8,
                _ => return Err(Error::Unsupported),
            };
            let mut elements = 1u64;
            for d in 0..4 {
                if d < v.rank as usize {
                    if v.shape[d] == 0 {
                        return Err(Error::Bounds);
                    }
                    elements = elements
                        .checked_add(
                            (v.shape[d] - 1)
                                .checked_mul(v.stride[d])
                                .ok_or(Error::Bounds)?,
                        )
                        .ok_or(Error::Bounds)?;
                } else if v.shape[d] != 0 || v.stride[d] != 0 {
                    return Err(Error::Invalid);
                }
            }
            if elements.checked_mul(width) != Some(v.bytes) {
                return Err(Error::Bounds);
            }
            let at = s.field(13)? as usize + v.physical as usize * 16;
            let base = wide(data, at)?;
            let bytes = wide(data, at + 8)?;
            if v.offset < base || v.offset - base > bytes || v.bytes > bytes - (v.offset - base) {
                return Err(Error::Bounds);
            }
        }
        let meta = s.directory.tensor(s.count()?).map_err(|_| Error::Invalid)?;
        if meta.name != b"modelos.qwen3_5"
            || meta.dtype != RAW_BYTES
            || meta.bytes != data.len() as u64
        {
            return Err(Error::Invalid);
        }
        for i in 0..s.templates()? {
            s.template(i)?;
        }
        if word(data, 8)? >= 2 {
            s.compiled()?;
        }
        if word(data, 8)? == 3 {
            s.mtp()?.ok_or(Error::Missing)?;
        }
        Ok(s)
    }
    fn field(&self, index: usize) -> Result<u32> {
        word(self.data, 24 + index * 4)
    }
    pub fn facts(&self) -> modelos_core::image::Header {
        self.directory.metadata()
    }
    /// The Image's BF16 matrix launch recipes.
    pub fn recipe(&self) -> Result<modelos_core::gpu::program::Recipe<'a>> {
        let bytes = self
            .directory
            .tensor_inline_named(b"modelos.recipe")
            .map_err(|_| Error::Invalid)?
            .ok_or(Error::Missing)?;
        modelos_core::gpu::program::Recipe::parse(bytes)
    }
    pub fn count(&self) -> Result<u32> {
        self.field(0)
    }
    pub fn layers(&self) -> Result<u32> {
        self.field(2)
    }
    pub fn state_slots(&self) -> Result<u32> {
        self.field(9)
    }
    pub fn linear_geometry(&self) -> Result<[u32; 5]> {
        Ok([
            self.field(4)?,
            self.field(5)?,
            self.field(6)?,
            self.field(7)?,
            self.field(8)?,
        ])
    }
    pub fn rotary_geometry(&self) -> Result<[u32; 2]> {
        Ok([self.field(10)?, self.field(11)?])
    }
    /// Names and ordinals belong to this same checked directory. Keep the
    /// original dtype/strides even though the common directory owns raw spans.
    pub fn named(&self, name: &[u8]) -> Result<View> {
        for i in 0..self.count()? {
            if self.directory.tensor(i).map_err(|_| Error::Invalid)?.name == name {
                return self.view(i);
            }
        }
        Err(Error::Invalid)
    }
    pub fn layer(&self, index: u32) -> Result<Layer> {
        if index >= self.layers()? {
            return Err(Error::Bounds);
        }
        match word(self.data, self.field(3)? as usize + index as usize * 4)? {
            0 => Ok(Layer::GatedDelta),
            1 => Ok(Layer::Attention),
            _ => Err(Error::Unsupported),
        }
    }
    pub fn view(&self, index: u32) -> Result<View> {
        if index >= self.count()? {
            return Err(Error::Bounds);
        }
        let p = self
            .data
            .get(HEADER + index as usize * VIEW..HEADER + (index as usize + 1) * VIEW)
            .ok_or(Error::Bounds)?;
        let mut shape = [0; 4];
        let mut stride = [0; 4];
        for i in 0..4 {
            shape[i] = wide(p, 32 + i * 8)?;
            stride[i] = wide(p, 64 + i * 8)?;
        }
        Ok(View {
            ordinal: word(p, 0)?,
            dtype: word(p, 4)?,
            rank: word(p, 8)?,
            physical: word(p, 12)?,
            offset: wide(p, 16)?,
            bytes: wide(p, 24)?,
            shape,
            stride,
        })
    }
    pub fn templates(&self) -> Result<u32> {
        self.field(14)
    }
    /// Version two appends only address-free compiled facts after the original
    /// shape frames. Version one inputs stay readable as metadata previews.
    pub fn compiled(&self) -> Result<super::specialization::Table<'a>> {
        Ok(self.compiled_parts()?.0)
    }
    fn compiled_parts(&self) -> Result<(super::specialization::Table<'a>, usize)> {
        let version = word(self.data, 8)?;
        if version != 2 && version != 3 {
            return Err(Error::Unsupported);
        }
        let mut end = self.field(15)? as usize + self.templates()? as usize * 28;
        for i in 0..self.templates()? {
            let at = self.field(15)? as usize + i as usize * 28;
            end = end.max(
                (word(self.data, at + 20)? as usize)
                    .checked_add(word(self.data, at + 24)? as usize)
                    .ok_or(Error::Bounds)?,
            );
        }
        let count = word(self.data, end.checked_add(12).ok_or(Error::Bounds)?)? as usize;
        let bytes = count
            .checked_mul(72)
            .and_then(|n| n.checked_add(16))
            .ok_or(Error::Bounds)?;
        let last = end.checked_add(bytes).ok_or(Error::Bounds)?;
        if version == 2 && last != self.data.len() {
            return Err(Error::Bounds);
        }
        Ok((
            super::specialization::Table::parse(
                self.data.get(end..last).ok_or(Error::Bounds)?,
                self.directory,
            )?,
            last,
        ))
    }
    /// Version three appends the original MTP's address-free Program recipes.
    /// The same checked directory retains every head tensor and container.
    pub fn mtp(&self) -> Result<Option<super::mtp::Descriptor<'a>>> {
        if word(self.data, 8)? != 3 {
            return Ok(None);
        }
        let end = self.compiled_parts()?.1;
        super::mtp::Descriptor::parse(self.data.get(end..).ok_or(Error::Bounds)?, self).map(Some)
    }
    pub fn template(&self, index: u32) -> Result<(u32, Template<'a>)> {
        if index >= self.templates()? {
            return Err(Error::Bounds);
        }
        let at = self.field(15)? as usize + index as usize * 28;
        let program = word(self.data, at + 4)?;
        if program >= self.directory.metadata().program_count {
            return Err(Error::Bounds);
        }
        let shape = [
            word(self.data, at + 8)?,
            word(self.data, at + 12)?,
            word(self.data, at + 16)?,
        ];
        let offset = word(self.data, at + 20)? as usize;
        let bytes = word(self.data, at + 24)? as usize;
        if offset < self.field(15)? as usize + self.templates()? as usize * 28 {
            return Err(Error::Bounds);
        }
        let frame = self
            .data
            .get(offset..offset.checked_add(bytes).ok_or(Error::Bounds)?)
            .ok_or(Error::Bounds)?;
        let template = match word(self.data, at)? {
            1 => {
                let t = blockscaled::Template::parse(frame)?;
                let s = t.shape();
                if [s.rows, s.columns, s.inner] != shape {
                    return Err(Error::Invalid);
                }
                Template::Fp4(t)
            }
            2 => {
                let t = fp8_matrix::Template::parse(frame)?;
                let s = t.shape();
                if [s.rows, s.columns, s.inner] != shape {
                    return Err(Error::Invalid);
                }
                Template::Fp8(t)
            }
            3 => {
                let t = nvjet::Template::parse(frame)?;
                if [t.rows, t.columns, t.inner] != shape {
                    return Err(Error::Invalid);
                }
                Template::Nvjet(t)
            }
            4 => {
                let t = quantization::TmaTemplate::parse(frame)?;
                if [t.rows, t.columns, t.padded_columns] != shape {
                    return Err(Error::Invalid);
                }
                Template::Fp4QuantTma(t)
            }
            _ => return Err(Error::Unsupported),
        };
        Ok((program, template))
    }
    /// Exact Image tensor over the existing non-Copy Mapping owner. Nothing
    /// allocates, changes placement, reads device memory or publishes a Version.
    pub fn mapped(&self, index: u32, binding: &NativeBinding<'a>) -> Result<MappedRange<'a>> {
        let view = self.view(index)?;
        let t = self.directory.tensor(index).map_err(|_| Error::Invalid)?;
        if binding.directory().metadata().key != self.directory.metadata().key {
            return Err(Error::Invalid);
        }
        let bound = binding.tensor_named(t.name).map_err(|_| Error::Invalid)?;
        if bound.source.offset != view.offset || bound.source.bytes != view.bytes {
            return Err(Error::Invalid);
        }
        binding.mapped_named(t.name).map_err(|_| Error::Bounds)
    }
}
