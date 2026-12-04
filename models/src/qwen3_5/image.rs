// SPDX-License-Identifier: MIT
//! Model-owned dtype/strides/aliases, layer kinds and MTP descriptions.
//! The common Image owns byte ranges and the one owner retains every Mapping.
use modelos_core::{
    gpu::{Error, Result},
    image::NativeDirectory,
};
const HEADER: usize = 88;
const VIEW: usize = 96;
pub(super) fn word(p: &[u8], at: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(p.get(at..at.checked_add(4).ok_or(Error::Bounds)?).ok_or(Error::Bounds)?.try_into().unwrap()))
}
pub(super) fn wide(p: &[u8], at: usize) -> Result<u64> {
    Ok(u64::from_le_bytes(p.get(at..at.checked_add(8).ok_or(Error::Bounds)?).ok_or(Error::Bounds)?.try_into().unwrap()))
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
    pub offset: u64,
    pub bytes: u64,
    pub shape: [u64; 4],
    pub stride: [u64; 4],
}
pub struct Schema<'a> {
    data: &'a [u8],
    header: [u32; 16],
    pub directory: NativeDirectory<'a>,
    mtp: super::mtp::Descriptor<'a>,
    pub recipe: modelos_core::gpu::program::Recipe<'a>,
    pub program: modelos_core::model::graph::Graph<'a>,
}
impl<'a> Schema<'a> {
    pub fn parse(data: &'a [u8], directory: NativeDirectory<'a>) -> Result<Self> {
        if data.get(..8) != Some(&b"MOSHYB01"[..])
            || word(data, 8)? != 4
            || word(data, 12)? as usize != HEADER
            || wide(data, 16)? != data.len() as u64
        {
            return Err(Error::Invalid);
        }
        let mut header = [0; 16];
        for (i, value) in header.iter_mut().enumerate() { *value = word(data, 24 + i * 4)?; }
        let end = HEADER + header[0] as usize * VIEW + header[2] as usize * 4;
        data.get(HEADER..end).ok_or(Error::Bounds)?;
        let mtp = super::mtp::Descriptor::parse(data.get(header[12] as usize..).ok_or(Error::Bounds)?)?;
        let bytes = directory.tensor_inline_named(b"modelos.recipe")
            .map_err(|_| Error::Invalid)?.ok_or(Error::Missing)?;
        let recipe = modelos_core::gpu::program::Recipe::parse(bytes)?;
        let program = modelos_core::model::graph::Graph::parse(directory.tensor_inline_named(b"modelos.program")
            .map_err(|_| Error::Invalid)?.ok_or(Error::Invalid)?)?;
        Ok(Self { data, header, directory, mtp, recipe, program })
    }
    pub fn facts(&self) -> modelos_core::image::Header {
        self.directory.metadata()
    }
    pub fn count(&self) -> u32 {
        self.header[0]
    }
    pub fn state_slots(&self) -> u32 {
        self.header[9]
    }
    pub fn linear_geometry(&self) -> [u32; 5] {
        [self.header[4], self.header[5], self.header[6], self.header[7], self.header[8]]
    }
    pub fn rotary_geometry(&self) -> [u32; 2] {
        [self.header[10], self.header[11]]
    }
    /// Names and ordinals belong to this same checked directory. Keep the
    /// original dtype/strides even though the common directory owns raw spans.
    pub fn named(&self, name: &[u8]) -> Result<View> {
        let i = (0..self.count()).find(|&i| self.directory.tensor(i).name == name).ok_or(Error::Invalid)?;
        self.view(i)
    }
    pub fn layer(&self, index: u32) -> Result<Layer> {
        match word(self.data, self.header[3] as usize + index as usize * 4)? {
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
        Ok(View {
            ordinal: u32::from_le_bytes(p[0..4].try_into().unwrap()),
            dtype: u32::from_le_bytes(p[4..8].try_into().unwrap()),
            offset: u64::from_le_bytes(p[16..24].try_into().unwrap()),
            bytes: u64::from_le_bytes(p[24..32].try_into().unwrap()),
            shape: core::array::from_fn(|i| wide(p, 32 + i * 8).unwrap()),
            stride: core::array::from_fn(|i| wide(p, 64 + i * 8).unwrap()),
        })
    }
    pub fn mtp(&self) -> super::mtp::Descriptor<'a> {
        self.mtp
    }
}
