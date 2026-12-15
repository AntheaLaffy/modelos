// SPDX-License-Identifier: MIT
//! Flash weight roles and GGUF facts admitted from the selected Image.
use modelos_core::image::record as read;
use core::{cell::Cell, mem::size_of, ptr};
use modelos_core::{Error, Result};
#[repr(C)]
#[derive(Clone, Copy)]
struct Header {
    magic: [u8; 8],
    version: u32,
    header: u32,
    bytes: u64,
    layers: u32,
    roles: u32,
    globals: u32,
    sources: u32,
    blocks: u32,
    flags: u32,
    geometry: u32,
    tensor_at: u32,
    global_at: u32,
    source_at: u32,
    block_at: u32,
    state: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Geometry {
    pub layers: u32,
    pub n: u32,
    pub hc: u32,
    pub lr: u32,
    pub s: u32,
    pub hk: u32,
    pub hv: u32,
    pub zv: u32,
    pub conv: u32,
    pub experts: u32,
    pub top_k: u32,
    pub ff: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub idx_heads: u32,
    pub idx_dim: u32,
    pub idx_top_k: u32,
    pub attention_interval: u32,
    pub rope_dims: u32,
    pub eps: f32,
    pub rope_base: f32,
    pub ple_scale: u32,
    pub attn_scale: u32,
}
impl Geometry {
    /// A GDN layer's mixed channels: two key planes and the values.
    pub fn channels(&self) -> Option<u32> {
        self.hk.checked_mul(self.s)?.checked_mul(2)?.checked_add(self.zv)
    }
    /// The QSA index's selection capacity: its top-k and three extra ids.
    pub fn index_capacity(&self) -> Option<u32> {
        self.idx_top_k.checked_add(3)
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Weight {
    pub data: u64,
    pub native: u64,
    pub ne0: u32,
    pub ne1: u32,
    pub kind: u32,
    reserved: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct WeightSource {
    pub layer: u32,
    pub role: u32,
    pub key: [u8; 16],
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Block {
    pub kind: u32,
    pub elements: u32,
    pub bytes: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Rotary {
    pub theta_scale: u32,
    pub freq_scale: u32,
    pub corr_low: u32,
    pub corr_high: u32,
    pub ext_factor: u32,
    pub attn_factor: u32,
    pub max_pos: u32,
    _reserved: u32,
    pub mrope: u64,
    pub cos: u64,
    pub sin: u64,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct StateOperands {
    pub rotary: Rotary,
    pub gdn_conv_offset: u64,
    pub ple_conv: u64,
}
pub struct Weights<'a> {
    tensors: &'a [[u8; size_of::<Weight>()]],
    globals: &'a [[u8; size_of::<Weight>()]],
    sources: &'a [[u8; size_of::<WeightSource>()]],
    blocks: &'a [[u8; size_of::<Block>()]],
    rotary: Option<&'a [u8]>,
    state: StateOperands,
    tags: [u16; 4],
    ple: super::ple::Table,
    header: Header,
    geometry: Geometry,
    // Slice of the residency owner's retained Mapping references. Erasure
    // preserves the Image borrow's covariance; bind/retire orders all users.
    mappings: Cell<(*const (), usize)>,
}
fn records<const N: usize>(data: &[u8], at: u32, count: u64) -> Result<&[[u8; N]]> {
    let bytes = count.checked_mul(N as u64).ok_or(Error::Invalid)?;
    let end = u64::from(at).checked_add(bytes).ok_or(Error::Invalid)?;
    Ok(data.get(at as usize..usize::try_from(end).map_err(|_| Error::Invalid)?)
        .ok_or(Error::Invalid)?.as_chunks().0)
}
pub(super) fn parse(data: &[u8]) -> Result<Weights<'_>> {
    let h: Header = unsafe { read(data, 0) }?;
    if h.magic != *b"MOSWGT01"
        || !matches!(h.version, 6 | 7)
        || h.header as usize != size_of::<Header>()
        || h.bytes != data.len() as u64
    {
        return Err(Error::Invalid);
    }
    let g: Geometry = unsafe { read(data, u64::from(h.geometry)) }?;
    if g.attention_interval == 0 || g.hk == 0 || g.layers == 0 {
        return Err(Error::Invalid);
    }
    // Version 7 follows the geometry with the PLE head vocabularies; version 6
    // Images carry the original Flash-Next table.
    let ple = if h.version == 7 {
        let vocab: [u64; super::ple::HEADS] =
            unsafe { read(data, u64::from(h.geometry) + size_of::<Geometry>() as u64) }?;
        let dim = g.n as usize / super::ple::HEADS;
        if g.n as usize % super::ple::HEADS != 0 || dim % 32 != 0 || dim > super::ple::HEAD_DIM || vocab.contains(&0) {
            return Err(Error::Invalid);
        }
        super::ple::Table::new(dim, vocab)
    } else {
        super::ple::Table::FLASH_NEXT
    };
    let end = data.len() - 8;
    let state = unsafe { read(&data[..end], u64::from(h.state)) }?;
    Ok(Weights {
        tensors: records(data, h.tensor_at, u64::from(h.layers) * u64::from(h.roles))?,
        globals: records(data, h.global_at, u64::from(h.globals))?,
        sources: records(data, h.source_at, u64::from(h.sources))?,
        blocks: records(data, h.block_at, u64::from(h.blocks))?,
        state,
        tags: unsafe { read(data, end as u64) }?,
        rotary: (h.flags & 8 != 0).then(|| &data[h.state as usize + size_of::<StateOperands>()..end]),
        ple,
        header: h,
        geometry: g,
        mappings: Cell::new((core::ptr::null(), 0)),
    })
}
impl Weights<'_> {
    /// Deployment facts recorded in the Image.
    pub fn draft_options(&self) -> Option<super::mtp::Options> {
        (self.header.flags & 4 != 0)
            .then_some(super::mtp::Options {
                hidden_per_stream: self.header.flags & 1 != 0,
                rotate_cache: self.header.flags & 2 != 0,
            })
    }
    /// Keep E-9 globals 4..14 and heads 14..17 fixed. The remaining
    /// drafter tensors follow them.
    pub fn draft_global(&self, role: u32) -> Result<u32> {
        use super::mtp::tensor::{COUNT, FRONT_COUNT};
        let index = role.wrapping_add(if role < FRONT_COUNT { 4 } else { 7 });
        (self.draft_options().is_some() && role < COUNT && index < self.globals())
            .then_some(index).ok_or(Error::Invalid)
    }
    /// MtpDrafter tensors, independent of main-layer role numbers.
    pub fn draft_tensor(&self, role: u32) -> Result<Weight> {
        self.global(self.draft_global(role)?)
    }
    pub fn geometry(&self) -> Geometry {
        self.geometry
    }
    pub fn ple(&self) -> super::ple::Table {
        self.ple
    }
    pub fn tensor(&self, layer: u32, role: u32) -> Result<Weight> {
        self.weight(unsafe {
            ptr::read_unaligned(self.tensors[layer as usize * self.header.roles as usize + role as usize].as_ptr().cast())
        })
    }
    pub fn global(&self, role: u32) -> Result<Weight> {
        self.weight(unsafe { ptr::read_unaligned(self.globals[role as usize].as_ptr().cast()) })
    }
    pub fn globals(&self) -> u32 {
        self.globals.len() as u32
    }
    pub fn sources(&self) -> u32 {
        self.sources.len() as u32
    }
    pub fn source(&self, index: u32) -> WeightSource {
        unsafe { ptr::read_unaligned(self.sources[index as usize].as_ptr().cast()) }
    }
    pub fn blocks(&self) -> u32 {
        self.blocks.len() as u32
    }
    pub fn block(&self, index: u32) -> Block {
        unsafe { ptr::read_unaligned(self.blocks[index as usize].as_ptr().cast()) }
    }
    /// Native Image-owned cos then sin F32 tables; no nominal device addresses.
    pub fn rotary_table(&self) -> Option<&[u8]> {
        self.rotary
    }
    pub fn state(&self) -> Result<StateOperands> {
        let mut s = self.state;
        s.rotary.mrope = self.address(self.tags[0], s.rotary.mrope)?;
        s.rotary.cos = self.address(self.tags[1], s.rotary.cos)?;
        s.rotary.sin = self.address(self.tags[2], s.rotary.sin)?;
        s.ple_conv = self.address(self.tags[3], s.ple_conv)?;
        Ok(s)
    }
    fn weight(&self, mut w: Weight) -> Result<Weight> {
        w.data = self.address(w.reserved as u16, w.data)?;
        w.native = self.address((w.reserved >> 16) as u16, w.native)?;
        Ok(w)
    }
    fn address(&self, tag: u16, offset: u64) -> Result<u64> {
        let (mappings, count) = self.mappings.get();
        if tag == 0 || mappings.is_null() {
            return Ok(0);
        }
        let maps = unsafe {
            core::slice::from_raw_parts(mappings.cast::<&modelos_core::gpu::page_tables::Mapping>(), count)
        };
        let map = maps.get(tag as usize - 1).ok_or(Error::Invalid)?;
        Ok(modelos_core::memory::state::transfer::MappedRange::new(map, offset, 1).address())
    }
    /// Bind declaration references to the original class's actual mappings.
    /// # Safety
    /// Retain the reference slice and mappings through every accepted reader;
    /// serialize binding, and release only after Steps drain before unmapping.
    pub unsafe fn bind(&self, mappings: &[&modelos_core::gpu::page_tables::Mapping]) {
        self.mappings.set((mappings.as_ptr().cast(), mappings.len()));
    }
    /// # Safety
    /// All users drained; clear before the source Mapping owners retire.
    pub unsafe fn release(&self) {
        self.mappings.set((core::ptr::null(), 0));
    }
}
impl super::Model<'_> {
    /// Resolve an original drafter tensor only while recording its consumers.
    pub(crate) fn draft_tensor<'a>(
        &self,
        role: u32,
        operands: &'a [&'a modelos_core::gpu::page_tables::Mapping],
    ) -> Result<modelos_core::memory::state::transfer::MappedRange<'a>> {
        let weights = self.prompt().weights();
        let w = weights.draft_tensor(role)?;
        let count = u64::from(w.ne0) * u64::from(w.ne1);
        let (address, bytes) = match w.kind {
            0 => (w.data, count * 4),
            30 => (w.data, count * 2),
            8 => {
                let b = (0..weights.blocks())
                    .map(|i| weights.block(i))
                    .find(|b| b.kind == 8)
                    .ok_or(Error::Invalid)?;
                (w.native, count / u64::from(b.elements) * u64::from(b.bytes))
            }
            _ => return Err(Error::Invalid),
        };
        modelos_core::image::retained_range(operands, address, bytes).map_err(|_| Error::Invalid)
    }
}
#[cfg(test)]
#[path = "weights_tests.rs"]
mod tests;
