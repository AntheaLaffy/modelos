// SPDX-License-Identifier: MIT
//! Model-owned dtype/strides/aliases, layer kinds and original shape templates.
//! The common Image owns byte ranges and the one owner retains every Mapping.
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::{
    gpu::{Error, Result},
    image::{NativeBinding, NativeDirectory},
};
const HEADER: usize = 88;
const VIEW: usize = 96;
fn le<const N: usize>(p: &[u8], at: usize) -> Result<[u8; N]> {
    p.get(at..at.checked_add(N).ok_or(Error::Bounds)?)
        .ok_or(Error::Bounds)?
        .try_into()
        .map_err(|_| Error::Bounds)
}
pub(super) fn word(p: &[u8], at: usize) -> Result<u32> {
    le(p, at).map(u32::from_le_bytes)
}
pub(super) fn wide(p: &[u8], at: usize) -> Result<u64> {
    le(p, at).map(u64::from_le_bytes)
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
pub struct Schema<'a> {
    data: &'a [u8],
    directory: NativeDirectory<'a>,
    compiled: super::specialization::Table<'a>,
    mtp: super::mtp::Descriptor<'a>,
    pub(super) workspace: u64,
}
impl<'a> Schema<'a> {
    pub fn parse(data: &'a [u8], directory: NativeDirectory<'a>) -> Result<Self> {
        if data.get(..8) != Some(&b"MOSHYB01"[..])
            || word(data, 8)? != 3
            || word(data, 12)? as usize != HEADER
            || wide(data, 16)? != data.len() as u64
        {
            return Err(Error::Invalid);
        }
        let (views, layers, extents, templates) =
            (word(data, 24)? as u64, word(data, 32)? as u64,
             word(data, 72)? as u64, word(data, 80)? as u64);
        let layer_at = HEADER as u64 + views * VIEW as u64;
        let extent_at = layer_at + layers * 4;
        let template_at = extent_at + extents * 16;
        if template_at + templates * 28 > data.len() as u64 {
            return Err(Error::Bounds);
        }
        let at = word(data, 84)? as usize;
        let mut end = at + templates as usize * 28;
        let mut workspace = 0;
        for i in 0..templates as usize {
            let at = at + i * 28;
            let first = word(data, at + 20)? as usize;
            let last = first.checked_add(word(data, at + 24)? as usize).ok_or(Error::Bounds)?;
            let frame = data.get(first..last).ok_or(Error::Bounds)?;
            if word(data, at)? == 2 { workspace = workspace.max(wide(frame, 76)?); }
            end = end.max(last);
        }
        let count = word(data, end.checked_add(12).ok_or(Error::Bounds)?)? as usize;
        let bytes = count.checked_mul(72).and_then(|n| n.checked_add(16)).ok_or(Error::Bounds)?;
        let last = end.checked_add(bytes).ok_or(Error::Bounds)?;
        let compiled = super::specialization::Table::parse(data.get(end..last).ok_or(Error::Bounds)?)?;
        let mtp = super::mtp::Descriptor::parse(data.get(last..).ok_or(Error::Bounds)?)?;
        Ok(Self { data, directory, compiled, mtp, workspace })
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
        match word(self.data, self.field(3)? as usize + index as usize * 4)? {
            0 => Ok(Layer::GatedDelta),
            1 => Ok(Layer::Attention),
            _ => Err(Error::Unsupported),
        }
    }
    pub fn view(&self, index: u32) -> Result<View> {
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
    /// Address-free compiled facts follow the original shape frames.
    pub fn compiled(&self) -> Result<&super::specialization::Table<'a>> {
        Ok(&self.compiled)
    }
    /// Version three appends the original MTP's address-free Program recipes.
    /// The same checked directory retains every head tensor and container.
    pub fn mtp(&self) -> Result<Option<super::mtp::Descriptor<'a>>> {
        Ok(Some(self.mtp))
    }
    /// Original address-free template record, also consumed by the Image publisher.
    pub fn template_record(&self, index: u32) -> Result<(u32, u32, &'a [u8])> {
        if index >= self.templates()? {
            return Err(Error::Bounds);
        }
        let at = self.field(15)? as usize + index as usize * 28;
        let program = word(self.data, at + 4)?;
        let offset = word(self.data, at + 20)? as usize;
        let bytes = word(self.data, at + 24)? as usize;
        let frame = self
            .data
            .get(offset..offset.checked_add(bytes).ok_or(Error::Bounds)?)
            .ok_or(Error::Bounds)?;
        Ok((program, word(self.data, at)?, frame))
    }
    /// Exact Image tensor over the existing non-Copy Mapping owner. Nothing
    /// allocates, changes placement, reads device memory or publishes a Version.
    pub fn mapped(&self, index: u32, binding: &NativeBinding<'a>) -> Result<MappedRange<'a>> {
        let t = self.directory.tensor(index).map_err(|_| Error::Invalid)?;
        binding.mapped_named(t.name).map_err(|_| Error::Bounds)
    }
}
