// SPDX-License-Identifier: MIT
//! Flash weight roles and GGUF facts admitted from the selected Image.
use modelos_core::image::record as read;
use core::{cell::Cell, mem::size_of};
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
impl Weight {
    pub fn has_data(&self) -> bool {
        self.data != 0 || self.reserved & 0xffff != 0
    }
    pub fn has_native(&self) -> bool {
        self.native != 0 || self.reserved >> 16 != 0
    }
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
    data: &'a [u8],
    header: Header,
    geometry: Geometry,
    // Slice of the residency owner's retained Mapping references. Erasure
    // preserves the Image borrow's covariance; bind/retire orders all users.
    mappings: Cell<(*const (), usize)>,
}
pub(super) fn parse(data: &[u8]) -> Result<Weights<'_>> {
    let h: Header = unsafe { read(data, 0) }?;
    if h.magic != *b"MOSWGT01"
        || h.version != 6
        || h.header as usize != size_of::<Header>()
        || h.bytes != data.len() as u64
    {
        return Err(Error::Invalid);
    }
    let g: Geometry = unsafe { read(data, u64::from(h.geometry)) }?;
    if g.attention_interval == 0 || g.hk == 0 || g.layers == 0 {
        return Err(Error::Invalid);
    }
    Ok(Weights {
        data,
        header: h,
        geometry: g,
        mappings: Cell::new((core::ptr::null(), 0)),
    })
}
impl Weights<'_> {
    /// Preserve the four globals and, when present, ten E-9 roles.
    pub fn head_global(&self, tensor: super::native_head::Tensor) -> Result<u32> {
        let first = 4 + super::mtp::tensor::FRONT_COUNT * u32::from(self.draft_options().is_some());
        (self.globals() >= first + 3).then_some(first + tensor as u32).ok_or(Error::Invalid)
    }

    /// The native full/subset matrices and original int32 subset-to-token
    /// map. Kernel support and actual mapping admission remain with callers.
    pub fn head_tensor(&self, tensor: super::native_head::Tensor) -> Result<Weight> {
        let w = self.global(self.head_global(tensor)?)?;
        (w.ne0 != 0 && w.ne1 != 0).then_some(w).ok_or(Error::Invalid)
    }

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
        use super::mtp::tensor::*;
        let w = self.global(self.draft_global(role)?)?;
        let g = self.geometry();
        let wide = g.n.checked_mul(g.hc).ok_or(Error::Invalid)?;
        let kv = g.kv_heads.checked_mul(g.head_dim).ok_or(Error::Invalid)?;
        let query = g.heads.checked_mul(g.head_dim).ok_or(Error::Invalid)?;
        let shape = match role {
            EMBEDDING_NORM => (g.n, 1, 0),
            EMBEDDING | HIDDEN => (g.n, g.n, 8),
            HIDDEN_NORM | HC_NORM | MIXER_NORM | FFN_NORM => (wide, 1, 0),
            HC_DOWN | MIXER_DOWN | FFN_DOWN => (wide, g.lr, 30),
            HC_UP | MIXER_UP | FFN_UP => (g.lr, wide, 30),
            KEY | VALUE => (g.n, kv, 8),
            KEY_NORM | QUERY_NORM => (g.head_dim, 1, 0),
            ATTENTION_INJECT | FFN_INJECT => (wide, g.hc, 30),
            ROUTER => (g.n, g.experts, 30),
            SHARED_DOWN => (g.ff, g.n, 8),
            SHARED_GATE | SHARED_UP => (g.n, g.ff, 8),
            SHARED_SCALAR => (g.n, 1, 30),
            INDEX_QK => (g.n, g.idx_heads.checked_add(1).and_then(|n| n.checked_mul(g.idx_dim)).ok_or(Error::Invalid)?, 8),
            INDEX_KEY_NORM | INDEX_QUERY_NORM => (g.idx_dim, 1, 0),
            OUTPUT => (query, g.n, 8),
            QUERY => (g.n, query.checked_mul(2).ok_or(Error::Invalid)?, 8),
            _ => return Err(Error::Invalid),
        };
        ((w.ne0, w.ne1, w.kind) == shape && if w.kind == 8 { w.has_native() } else { w.has_data() })
            .then_some(w).ok_or(Error::Invalid)
    }
    /// Opaque I8 byte view of MTP's resident CPU-planar expert blobs.
    /// Only the original moe_group_resident/moe_grouped_s2 ABI interprets
    /// this asset. It is not a GGUF matrix for the main expert lowerer.
    pub fn draft_experts(&self) -> Result<Weight> {
        let w = self.global(4 + 3 + super::mtp::tensor::COUNT)?;
        (self.draft_options().is_some() && w.has_data() && w.ne0 != 0 && w.ne1 == 1 && w.kind == 24 && !w.has_native())
            .then_some(w).ok_or(Error::Invalid)
    }
    pub fn geometry(&self) -> Geometry {
        self.geometry
    }
    pub fn tensor(&self, layer: u32, role: u32) -> Result<Weight> {
        if layer >= self.header.layers || role >= self.header.roles {
            return Err(Error::Invalid);
        }
        self.weight(
            u64::from(self.header.tensor_at)
                + (u64::from(layer) * u64::from(self.header.roles) + u64::from(role))
                    * size_of::<Weight>() as u64,
        )
    }
    pub fn global(&self, role: u32) -> Result<Weight> {
        if role >= self.header.globals {
            return Err(Error::Invalid);
        }
        self.weight(u64::from(self.header.global_at) + u64::from(role) * size_of::<Weight>() as u64)
    }
    pub fn roles(&self) -> u32 {
        self.header.roles
    }
    pub fn globals(&self) -> u32 {
        self.header.globals
    }
    pub fn sources(&self) -> u32 {
        self.header.sources
    }
    pub fn source(&self, index: u32) -> Result<WeightSource> {
        if index >= self.sources() {
            return Err(Error::Invalid);
        }
        unsafe { read(
            self.data,
            u64::from(self.header.source_at) + u64::from(index) * size_of::<WeightSource>() as u64,
        ) }.map_err(Into::into)
    }
    pub fn blocks(&self) -> u32 {
        self.header.blocks
    }
    pub fn block(&self, index: u32) -> Result<Block> {
        if index >= self.blocks() {
            return Err(Error::Invalid);
        }
        unsafe { read(
            self.data,
            u64::from(self.header.block_at) + u64::from(index) * size_of::<Block>() as u64,
        ) }.map_err(Into::into)
    }
    /// Native Image-owned cos then sin F32 tables; no nominal device addresses.
    pub fn rotary_table(&self) -> Option<&[u8]> {
        (self.header.flags & 8 != 0).then(|| {
            &self.data[self.header.state as usize + size_of::<StateOperands>()..self.data.len() - 8]
        })
    }
    pub fn state(&self) -> Result<StateOperands> {
        let mut s: StateOperands = unsafe { read(&self.data[..self.data.len() - 8], u64::from(self.header.state)) }?;
        let tags: [u16; 4] = unsafe { read(self.data, self.data.len() as u64 - 8) }?;
        s.rotary.mrope = self.address(tags[0], s.rotary.mrope)?;
        s.rotary.cos = self.address(tags[1], s.rotary.cos)?;
        s.rotary.sin = self.address(tags[2], s.rotary.sin)?;
        s.ple_conv = self.address(tags[3], s.ple_conv)?;
        Ok(s)
    }
    fn weight(&self, at: u64) -> Result<Weight> {
        let mut w: Weight = unsafe { read(self.data, at) }?;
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
    pub unsafe fn bind(&self, mappings: &[&modelos_core::gpu::page_tables::Mapping]) -> Result<()> {
        if !self.mappings.get().0.is_null() {
            return Err(Error::State);
        }
        self.mappings.set((mappings.as_ptr().cast(), mappings.len()));
        Ok(())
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
                    .find_map(|b| b.ok().filter(|b| b.kind == 8))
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
