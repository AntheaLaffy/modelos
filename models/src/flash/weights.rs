// SPDX-License-Identifier: MIT
//! Flash weight roles and GGUF facts admitted from the selected Image.
use super::record as read;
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
    /// The last layer of every attention interval is QSA; the rest are GDN.
    pub fn is_qsa(&self, layer: u32) -> bool {
        layer % self.attention_interval == self.attention_interval - 1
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
    reserved: u32,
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
    // Slice of the residency owner's retained Mapping references. Erasure
    // preserves the Image borrow's covariance; bind/retire orders all users.
    mappings: Cell<*const ()>,
    mapping_count: Cell<usize>,
}
pub(super) fn parse(data: &[u8]) -> Result<Weights<'_>> {
    let h: Header = read(data, 0)?;
    if h.magic != *b"MOSWGT01"
        || !matches!(h.version, 3 | 4 | 5 | 6)
        || h.header as usize != size_of::<Header>()
        || h.bytes != data.len() as u64
        || h.layers == 0
        || h.roles == 0
        || h.globals == 0
        || h.blocks == 0
        || (h.version == 3 && h.flags != 0)
        || (h.version == 4 && (h.flags & !3 != 0 || h.globals < 14))
        || (h.version == 6 && (h.flags & !15 != 0 || (h.flags & 4 == 0 && h.flags & 3 != 0)))
        || (h.version == 5
            && (h.flags & !7 != 0
                || (h.flags & 4 != 0 && h.globals < 14)
                || (h.flags & 4 == 0 && h.flags != 0)))
    {
        return Err(Error::Invalid);
    }
    let mut cursor = size_of::<Header>() as u64;
    for (at, count, stride) in [
        (h.geometry, 1u64, size_of::<Geometry>() as u64),
        (
            h.tensor_at,
            u64::from(h.layers) * u64::from(h.roles),
            size_of::<Weight>() as u64,
        ),
        (
            h.global_at,
            u64::from(h.globals),
            size_of::<Weight>() as u64,
        ),
        (
            h.source_at,
            u64::from(h.sources),
            size_of::<WeightSource>() as u64,
        ),
        (h.block_at, u64::from(h.blocks), size_of::<Block>() as u64),
    ] {
        if u64::from(at) != cursor {
            return Err(Error::Invalid);
        }
        cursor = cursor
            .checked_add(count.checked_mul(stride).ok_or(Error::Invalid)?)
            .ok_or(Error::Invalid)?;
        if cursor > h.bytes {
            return Err(Error::Invalid);
        }
    }
    let state_at = cursor.checked_add(7).ok_or(Error::Invalid)? & !7;
    if u64::from(h.state) != state_at
        || state_at
            .checked_add(size_of::<StateOperands>() as u64)
            .ok_or(Error::Invalid)?
            > h.bytes
        || data[cursor as usize..state_at as usize]
            .iter()
            .any(|&b| b != 0)
    {
        return Err(Error::Invalid);
    }
    let state: StateOperands = read(data, state_at)?;
    if state.rotary.reserved != 0
        || state.rotary.max_pos == 0
        || state.gdn_conv_offset == 0
        || state.gdn_conv_offset & 3 != 0
        || (h.version != 6 && state.ple_conv == 0)
        || state.ple_conv & 3 != 0
    {
        return Err(Error::Invalid);
    }
    if h.version == 6 {
        let tags: [u16; 4] = read(data, data.len() as u64 - 8)?;
        if tags[3] == 0
            || tags
                .into_iter()
                .zip([
                    state.rotary.mrope,
                    state.rotary.cos,
                    state.rotary.sin,
                    state.ple_conv,
                ])
                .any(|(tag, offset)| tag == 0 && offset != 0)
        {
            return Err(Error::Invalid);
        }
    }
    let g: Geometry = read(data, u64::from(h.geometry))?;
    let has_tables = h.version == 5 || (h.version == 6 && h.flags & 8 != 0);
    let tables = if has_tables {
        if state.rotary.cos != 0 || state.rotary.sin != 0 || state.rotary.mrope != 0 {
            return Err(Error::Invalid);
        }
        u64::from(state.rotary.max_pos)
            .checked_mul(u64::from(g.rope_dims / 2))
            .and_then(|n| n.checked_mul(8))
            .ok_or(Error::Capacity)?
    } else {
        0
    };
    if state_at
        .checked_add(size_of::<StateOperands>() as u64)
        .and_then(|n| n.checked_add(tables))
        .and_then(|n| n.checked_add(if h.version == 6 { 8 } else { 0 }))
        != Some(h.bytes)
    {
        return Err(Error::Invalid);
    }
    if g.layers != h.layers
        || g.layers == 0
        || g.n == 0
        || g.hc == 0
        || g.lr == 0
        || g.s == 0
        || g.hk == 0
        || g.hv == 0
        || g.zv == 0
        || g.conv == 0
        || g.experts == 0
        || g.top_k == 0
        || g.ff == 0
        || g.heads == 0
        || g.kv_heads == 0
        || g.head_dim == 0
        || g.idx_heads == 0
        || g.idx_dim == 0
        || g.idx_top_k == 0
        || g.attention_interval == 0
        || g.rope_dims == 0
        || (has_tables && g.rope_dims % 2 != 0)
        || g.top_k > g.experts
        || g.rope_dims > g.head_dim
        || g.attention_interval > g.layers
    {
        return Err(Error::Invalid);
    }
    // Scalar admission uses integer bit patterns, so it needs no kernel FPU.
    for value in [
        g.eps.to_bits(),
        g.rope_base.to_bits(),
        g.ple_scale,
        g.attn_scale,
    ] {
        if value == 0 || value >= 0x7f800000 {
            return Err(Error::Invalid);
        }
    }
    for (at, count) in [
        (h.tensor_at, u64::from(h.layers) * u64::from(h.roles)),
        (h.global_at, u64::from(h.globals)),
    ] {
        for n in 0..count {
            let w: Weight = read(data, u64::from(at) + n * size_of::<Weight>() as u64)?;
            if (h.version != 6 && w.reserved != 0)
                || (h.version == 6
                    && ((w.reserved & 0xffff == 0 && w.data != 0)
                        || (w.reserved >> 16 == 0 && w.native != 0)))
                || (w.ne0 == 0
                    && (w.data != 0
                        || w.native != 0
                        || w.ne1 != 0
                        || w.kind != 0
                        || w.reserved != 0))
            {
                return Err(Error::Invalid);
            }
        }
    }
    for n in 0..h.sources {
        let s: WeightSource = read(
            data,
            u64::from(h.source_at) + u64::from(n) * size_of::<WeightSource>() as u64,
        )?;
        if s.layer > h.layers
            || s.role
                >= if s.layer == h.layers {
                    h.globals
                } else {
                    h.roles
                }
        {
            return Err(Error::Invalid);
        }
    }
    for n in 0..h.blocks {
        let b: Block = read(
            data,
            u64::from(h.block_at) + u64::from(n) * size_of::<Block>() as u64,
        )?;
        if b.elements == 0 || b.bytes == 0 {
            return Err(Error::Invalid);
        }
        for previous in 0..n {
            let p: Block = read(
                data,
                u64::from(h.block_at) + u64::from(previous) * size_of::<Block>() as u64,
            )?;
            if p.kind == b.kind {
                return Err(Error::Invalid);
            }
        }
    }
    let weights = Weights {
        data,
        header: h,
        mappings: Cell::new(core::ptr::null()),
        mapping_count: Cell::new(0),
    };
    if weights.draft_options().is_some() {
        for role in 0..super::mtp::tensor::FRONT_COUNT {
            weights.draft_tensor(role)?;
        }
    }
    Ok(weights)
}
impl Weights<'_> {
    /// Preserve the four globals and, when present, ten E-9 roles. Old
    /// Images without the optional three-view suffix retain their reader.
    pub fn head_global(&self, tensor: super::native_head::Tensor) -> Result<u32> {
        let first = if self.draft_options().is_some() {
            14
        } else {
            4
        };
        if self.header.globals < first + 3 {
            return Err(Error::Invalid);
        }
        Ok(first + tensor as u32)
    }

    /// The native full/subset matrices and original int32 subset-to-token
    /// map. Kernel support and actual mapping admission remain with callers.
    pub fn head_tensor(&self, tensor: super::native_head::Tensor) -> Result<Weight> {
        use super::native_head::Tensor;
        let w = self.global(self.head_global(tensor)?)?;
        match tensor {
            Tensor::Full | Tensor::Draft => {
                if w.ne0 != self.geometry()?.n || w.ne1 == 0 || !w.has_native() {
                    return Err(Error::Invalid);
                }
                if tensor == Tensor::Full && w.ne1 != self.global(0)?.ne1 {
                    return Err(Error::Invalid);
                }
                if tensor == Tensor::Draft && w.kind != self.head_tensor(Tensor::Full)?.kind {
                    return Err(Error::Invalid);
                }
            }
            Tensor::Vocabulary => {
                // Original ggml.h: GGML_TYPE_I32 = 26.
                if w.kind != 26
                    || !w.has_data()
                    || w.ne1.max(1) != 1
                    || w.ne0 != self.head_tensor(Tensor::Draft)?.ne1
                {
                    return Err(Error::Invalid);
                }
            }
        }
        Ok(w)
    }

    /// Deployment facts recorded in the Image. Older Images have no E-9 table.
    pub fn draft_options(&self) -> Option<super::mtp::Options> {
        (self.header.version == 4 || (self.header.version >= 5 && self.header.flags & 4 != 0))
            .then_some(super::mtp::Options {
                hidden_per_stream: self.header.flags & 1 != 0,
                rotate_cache: self.header.flags & 2 != 0,
            })
    }
    /// Keep E-9 globals 4..14 and heads 14..17 fixed. The remaining
    /// drafter tensors follow them; older Images need no optional suffix.
    pub fn draft_global(&self, role: u32) -> Result<u32> {
        use super::mtp::tensor::{COUNT, FRONT_COUNT};
        if self.draft_options().is_none() || role >= COUNT {
            return Err(Error::Invalid);
        }
        let index = 4 + role + if role < FRONT_COUNT { 0 } else { 3 };
        if index >= self.globals() {
            return Err(Error::Invalid);
        }
        Ok(index)
    }
    /// MtpDrafter tensors, independent of main-layer role numbers.
    pub fn draft_tensor(&self, role: u32) -> Result<Weight> {
        use super::mtp::tensor::*;
        let g = self.geometry()?;
        let wide = g.n.checked_mul(g.hc).ok_or(Error::Invalid)?;
        let kv = g.kv_heads.checked_mul(g.head_dim).ok_or(Error::Invalid)?;
        let query = g.heads.checked_mul(g.head_dim).ok_or(Error::Invalid)?;
        let (ne0, ne1, kind) = match role {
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
            INDEX_QK => (
                g.n,
                g.idx_heads
                    .checked_add(1)
                    .and_then(|v| v.checked_mul(g.idx_dim))
                    .ok_or(Error::Invalid)?,
                8,
            ),
            INDEX_KEY_NORM | INDEX_QUERY_NORM => (g.idx_dim, 1, 0),
            OUTPUT => (query, g.n, 8),
            QUERY => (g.n, query.checked_mul(2).ok_or(Error::Invalid)?, 8),
            _ => return Err(Error::Invalid),
        };
        let w = self.global(self.draft_global(role)?)?;
        if (w.ne0, w.ne1, w.kind) != (ne0, ne1, kind)
            || !(if kind == 8 {
                w.has_native()
            } else {
                w.has_data()
            })
        {
            return Err(Error::Invalid);
        }
        Ok(w)
    }
    /// Opaque I8 byte view of MTP's resident CPU-planar expert blobs.
    /// Only the original moe_group_resident/moe_grouped_s2 ABI interprets
    /// this asset. It is not a GGUF matrix for the main expert lowerer.
    pub fn draft_experts(&self) -> Result<Weight> {
        if self.draft_options().is_none() {
            return Err(Error::Invalid);
        }
        let w = self.global(4 + 3 + super::mtp::tensor::COUNT)?;
        if !w.has_data() || w.ne0 == 0 || w.ne1 != 1 || w.kind != 24 || w.has_native() {
            return Err(Error::Invalid);
        }
        Ok(w)
    }
    pub fn geometry(&self) -> Result<Geometry> {
        read(self.data, u64::from(self.header.geometry))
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
        read(
            self.data,
            u64::from(self.header.source_at) + u64::from(index) * size_of::<WeightSource>() as u64,
        )
    }
    pub fn blocks(&self) -> u32 {
        self.header.blocks
    }
    pub fn block(&self, index: u32) -> Result<Block> {
        if index >= self.blocks() {
            return Err(Error::Invalid);
        }
        read(
            self.data,
            u64::from(self.header.block_at) + u64::from(index) * size_of::<Block>() as u64,
        )
    }
    /// Native Image-owned cos then sin F32 tables; no nominal device addresses.
    pub fn rotary_table(&self) -> Option<&[u8]> {
        (self.header.version == 5 || (self.header.version == 6 && self.header.flags & 8 != 0)).then(
            || {
                &self.data[self.header.state as usize + size_of::<StateOperands>()
                    ..self.data.len() - if self.header.version == 6 { 8 } else { 0 }]
            },
        )
    }
    pub fn state(&self) -> Result<StateOperands> {
        let mut s: StateOperands = read(self.data, u64::from(self.header.state))?;
        if self.is_relative() {
            let tags: [u16; 4] = read(self.data, self.data.len() as u64 - 8)?;
            s.rotary.mrope = self.address(tags[0], s.rotary.mrope)?;
            s.rotary.cos = self.address(tags[1], s.rotary.cos)?;
            s.rotary.sin = self.address(tags[2], s.rotary.sin)?;
            s.ple_conv = self.address(tags[3], s.ple_conv)?;
        }
        Ok(s)
    }
    pub fn is_relative(&self) -> bool {
        self.header.version == 6
    }
    fn weight(&self, at: u64) -> Result<Weight> {
        let mut w: Weight = read(self.data, at)?;
        if self.is_relative() {
            w.data = self.address(w.reserved as u16, w.data)?;
            w.native = self.address((w.reserved >> 16) as u16, w.native)?;
        }
        Ok(w)
    }
    fn address(&self, tag: u16, offset: u64) -> Result<u64> {
        if tag == 0 || self.mappings.get().is_null() {
            return Ok(0);
        }
        let maps = unsafe {
            core::slice::from_raw_parts(
                self.mappings
                    .get()
                    .cast::<&modelos_core::gpu::page_tables::Mapping>(),
                self.mapping_count.get(),
            )
        };
        let map = maps.get(tag as usize - 1).ok_or(Error::Invalid)?;
        let view = modelos_core::memory::state::transfer::MappedRange::new(map, offset, 1)
            .map_err(|_| Error::Invalid)?;
        Ok(view.address())
    }
    /// Bind declaration references to the original class's actual mappings.
    /// # Safety
    /// Retain the reference slice and mappings through every accepted reader;
    /// serialize binding, and release only after Steps drain before unmapping.
    pub unsafe fn bind(&self, binding: modelos_core::image::TensorBinding<'_>) -> Result<()> {
        if !self.is_relative() {
            return Ok(());
        }
        if !self.mappings.get().is_null() {
            return Err(Error::State);
        }
        for (at, count) in [
            (
                self.header.tensor_at,
                self.header.layers as u64 * self.header.roles as u64,
            ),
            (self.header.global_at, self.header.globals as u64),
        ] {
            for i in 0..count {
                let w: Weight = read(self.data, u64::from(at) + i * size_of::<Weight>() as u64)?;
                for (tag, offset) in [
                    (w.reserved as u16, w.data),
                    ((w.reserved >> 16) as u16, w.native),
                ] {
                    if tag != 0 {
                        binding.range(tag as u32 - 1, offset, 1)?;
                    }
                }
            }
        }
        let s: StateOperands = read(self.data, u64::from(self.header.state))?;
        let tags: [u16; 4] = read(self.data, self.data.len() as u64 - 8)?;
        for (tag, offset) in
            tags.into_iter()
                .zip([s.rotary.mrope, s.rotary.cos, s.rotary.sin, s.ple_conv])
        {
            if tag != 0 {
                binding.range(tag as u32 - 1, offset, 1)?;
            }
        }
        self.mapping_count.set(binding.mappings().len());
        self.mappings.set(binding.mappings().as_ptr().cast());
        Ok(())
    }
    /// # Safety
    /// All users drained; clear before the source Mapping owners retire.
    pub unsafe fn release(&self) {
        self.mappings.set(core::ptr::null());
        self.mapping_count.set(0);
    }
}
