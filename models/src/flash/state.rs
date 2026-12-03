// SPDX-License-Identifier: MIT
//! Owner-held Flash checkpoint geometry. No allocation, transport or device code.
//! Descriptors and page maps remain immutable through planning; output is
//! published only after whole validation. A plan is not a Commit/cache receipt.
use core::{
    mem::{align_of, size_of},
    ptr,
};
pub use modelos_core::memory::{Region, SchemaWorkspace};
/// Configured state views in the common activation's existing Objects.
pub mod allocation;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qsa {
    pub tail: u64,
    pub dead: u64,
    pub block_position: u64,
    pub pooled: u64,
    pub max_cells: u32,
    pub pooled_rows: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
/// Geometry retained by the Image model or constructed in its StateFrame.
pub struct Shape<'a> {
    pub gdn: u64,
    pub gdn_layer_bytes: u64,
    pub ple: u64,
    pub ple_bytes: u64,
    pub gdn_layers: u32,
    pub qsa_layers: u32,
    pub index_width: u32,
    pub index_block: u32,
    qsa: &'a [Qsa],
    context: u64,
    positional: &'a [WireQ8],
    pub(crate) raw: &'a [u8],
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q8 {
    pub key: u64,
    pub value: u64,
    pub key_scale: u64,
    pub value_scale: u64,
    pub pooled: u64,
    pub page_table: *const i32,
    pub logical_pages: u32,
    pub physical_slots: u32,
    pub page_size: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub index_width: u32,
    pub index_block: u32,
    pub pooled_rows: u32,
    pub layer: u32,
    pub page_table_va: u64,
}
use modelos_core::{Error, Result};
pub(crate) fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b).ok_or(Error::Invalid)
}
pub(crate) fn mul(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b).ok_or(Error::Invalid)
}
pub(crate) fn storage<T>(p: *const T, n: u64) -> Result<()> {
    let address = p as usize as u64;
    let bytes = mul(n, size_of::<T>() as u64)?;
    if n != 0
        && (address == 0
            || address % align_of::<T>() as u64 != 0
            || address.checked_add(bytes).is_none()
            || bytes > isize::MAX as u64)
    {
        return Err(Error::Invalid);
    }
    Ok(())
}
fn running_region(s: &Shape, tokens: u64, n: u32) -> Region {
    if n == 0 {
        return Region {
            address: s.gdn,
            bytes: s.gdn_layer_bytes * s.gdn_layers as u64,
            ..Region::default()
        };
    }
    if n == 1 {
        return Region {
            address: s.ple,
            bytes: s.ple_bytes,
            role: 1,
            ..Region::default()
        };
    }
    let layer = (n - 2) / 3;
    let q = s.qsa[layer as usize];
    let row = s.index_width as u64 * 4;
    match (n - 2) % 3 {
        0 => Region {
            address: q.tail,
            bytes: (s.index_block as u64 - 1) * row,
            role: 2,
            layer,
            ..Region::default()
        },
        1 => Region {
            address: q.dead,
            bytes: row,
            mirror: q.pooled + (tokens / s.index_block as u64) * row,
            role: 3,
            layer,
            ..Region::default()
        },
        _ => Region {
            address: q.block_position,
            bytes: 4,
            role: 4,
            layer,
            ..Region::default()
        },
    }
}
fn running_count(s: &Shape<'_>) -> u32 {
    s.qsa_layers * 3 + 2
}
fn positional_span(q: &Q8, tokens: u64, part: usize) -> (u64, u64) {
    let page = q.page_size as u64 * q.kv_heads as u64 * q.head_dim as u64;
    match part {
        0 => (q.key, page * q.physical_slots as u64),
        1 => (q.value, page * q.physical_slots as u64),
        2 => (q.key_scale, (page / 32) * q.physical_slots as u64),
        3 => (q.value_scale, (page / 32) * q.physical_slots as u64),
        _ => (
            q.pooled,
            if q.pooled != 0 {
                (tokens / q.index_block as u64) * q.index_width as u64 * 4
            } else {
                0
            },
        ),
    }
}
/// Immutable Image state schema. QSA records retain their existing C layout;
/// Q8 page maps use relative offsets in their retained declarations.
#[repr(C)]
#[derive(Clone, Copy)]
struct Schema {
    magic: [u8; 8],
    version: u32,
    header_bytes: u32,
    context: u64,
    gdn: u64,
    gdn_layer_bytes: u64,
    ple: u64,
    ple_bytes: u64,
    gdn_layers: u32,
    qsa_count: u32,
    index_width: u32,
    index_block: u32,
    qsa_offset: u32,
    positional_count: u32,
    positional_offset: u32,
    page_map_bytes: u32,
    page_map_offset: u32,
    bytes: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct WireQ8 {
    key: u64,
    value: u64,
    key_scale: u64,
    value_scale: u64,
    pooled: u64,
    page_map_offset: u32,
    logical_pages: u32,
    physical_slots: u32,
    page_size: u32,
    kv_heads: u32,
    head_dim: u32,
    index_width: u32,
    index_block: u32,
    pooled_rows: u32,
    layer: u32,
    page_table_va: u64,
}
impl<'a> Shape<'a> {
    /// Parse external Image records once, before retaining their state geometry.
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        let raw = bytes.as_ptr();
        let bytes = bytes.len() as u64;
        unsafe {
            storage(raw, bytes)?;
            if raw.is_null() || raw as usize % 8 != 0 || bytes < size_of::<Schema>() as u64 {
                return Err(Error::Invalid);
            }
            let h = ptr::read(raw.cast::<Schema>());
            if &h.magic != b"MOSCKPT1"
                || h.version != 2
                || h.header_bytes as usize != size_of::<Schema>()
                || h.index_block < 2
                || h.bytes < h.header_bytes
                || h.bytes as u64 > bytes
            {
                return Err(Error::Invalid);
            }
            let qbytes = mul(h.qsa_count as u64, size_of::<Qsa>() as u64)?;
            let pbytes = mul(h.positional_count as u64, size_of::<WireQ8>() as u64)?;
            let section = |offset: u32, n: u64, alignment: u32| -> Result<()> {
                if offset < h.header_bytes
                    || offset % alignment != 0
                    || offset as u64 > h.bytes as u64
                    || n > h.bytes as u64 - offset as u64
                {
                    Err(Error::Invalid)
                } else {
                    Ok(())
                }
            };
            section(h.qsa_offset, qbytes, 8)?;
            if h.positional_count != 0 {
                section(h.positional_offset, pbytes, 8)?;
                section(h.page_map_offset, h.page_map_bytes as u64, 4)?;
            }
            let shape = Shape {
                gdn: h.gdn,
                gdn_layer_bytes: h.gdn_layer_bytes,
                ple: h.ple,
                ple_bytes: h.ple_bytes,
                gdn_layers: h.gdn_layers,
                qsa_layers: h.qsa_count,
                index_width: h.index_width,
                index_block: h.index_block,
                qsa: core::slice::from_raw_parts(
                    raw.add(h.qsa_offset as usize).cast::<Qsa>(), h.qsa_count as usize,
                ),
                context: h.context,
                positional: if h.positional_count == 0 { &[] } else {
                    core::slice::from_raw_parts(
                        raw.add(h.positional_offset as usize).cast::<WireQ8>(), h.positional_count as usize,
                    )
                },
                raw: core::slice::from_raw_parts(raw, h.bytes as usize),
            };
            let map_end = add(h.page_map_offset as u64, h.page_map_bytes as u64)?;
            for w in shape.positional {
                let map_bytes = mul(w.logical_pages as u64, 4)?;
                if w.page_size == 0 || w.page_map_offset < h.page_map_offset
                    || w.page_map_offset as u64 > map_end
                    || map_bytes > map_end - w.page_map_offset as u64
                {
                    return Err(Error::Invalid);
                }
            }
            Ok(shape)
        }
    }
    pub(crate) fn positional_record(&self, i: u32) -> Q8 {
        let w = self.positional[i as usize];
        Q8 {
            key: w.key,
            value: w.value,
            key_scale: w.key_scale,
            value_scale: w.value_scale,
            pooled: w.pooled,
            page_table: unsafe { self.raw.as_ptr().add(w.page_map_offset as usize).cast::<i32>() },
            logical_pages: w.logical_pages,
            physical_slots: w.physical_slots,
            page_size: w.page_size,
            kv_heads: w.kv_heads,
            head_dim: w.head_dim,
            index_width: w.index_width,
            index_block: w.index_block,
            pooled_rows: w.pooled_rows,
            layer: w.layer,
            page_table_va: w.page_table_va,
        }
    }
}
/// Borrowed immutable Image operands, not a live-map/checkpoint receipt.
pub struct QsaSchema {
    pub running: Qsa,
    pub pool: Q8,
    pub context: u64,
    pub index_width: u32,
    pub index_block: u32,
}
impl Shape<'_> {
    pub fn qsa_layer(&self, layer: u32) -> QsaSchema {
        QsaSchema {
            running: self.qsa[layer as usize],
            pool: self.positional_record(layer),
            context: self.context,
            index_width: self.index_width,
            index_block: self.index_block,
        }
    }
    /// Index geometry is also present in captures without positional checkpoints.
    pub(crate) fn index_shape(&self, layer: u32) -> (u32, u32, u32) {
        (self.index_block, self.index_width, self.qsa[layer as usize].pooled_rows)
    }
    /// The drafter's positional pool follows the main QSA layers.
    pub fn draft_pool(&self) -> Q8 {
        self.positional_record(self.qsa_layers)
    }
    pub fn ple_history(&self) -> (u64, u64) {
        (self.ple, self.ple_bytes)
    }
    pub fn gdn_layer(&self, layer: u32) -> (u64, u64) {
        (self.gdn + u64::from(layer) * self.gdn_layer_bytes, self.gdn_layer_bytes)
    }
    /// Stable declaration index for a caller-charged counter row. This is the
    /// same geometry walk as the counter rows, with no second state decoder.
    pub fn access_region_index(
        &self,
        address: u64,
        bytes: u64,
    ) -> Result<Option<(usize, Region)>> {
        let mut selected = None;
        self.visit_access_regions(|index, region| {
            if address >= region.address
                && address - region.address < region.bytes
                && bytes <= region.bytes - (address - region.address)
            {
                selected = Some((index, region));
            }
            Ok(())
        })?;
        Ok(selected)
    }
    pub fn access_region_count(&self) -> Result<usize> {
        self.visit_access_regions(|_, _| Ok(()))
    }
    /// Visit the declared physical state views in counter order. Identity-bank
    /// owners use these same extents for initialization and retained mappings.
    pub fn visit_access_regions(
        &self,
        mut visit: impl FnMut(usize, Region) -> Result<()>,
    ) -> Result<usize> {
        let shape = self;
        let mut count = 0usize;
        let mut consider = |region: Region| -> Result<()> {
            if region.bytes != 0 {
                visit(count, region)?;
                count += 1;
            }
            Ok(())
        };
        for layer in 0..shape.gdn_layers {
            consider(Region {
                address: shape.gdn + u64::from(layer) * shape.gdn_layer_bytes,
                bytes: shape.gdn_layer_bytes,
                layer,
                ..Region::default()
            })?;
        }
        let running = running_count(shape);
        for n in 1..running {
            let mut region = running_region(shape, 0, n);
            region.mirror = 0;
            consider(region)?;
        }
        for layer in 0..self.positional.len() as u32 {
            let q = self.positional_record(layer);
            for part in 0..5 {
                let (address, mut bytes) = positional_span(&q, 0, part);
                if part == 4 && address != 0 {
                    bytes = q.pooled_rows as u64 * q.index_width as u64 * 4;
                }
                consider(Region {
                    address,
                    bytes,
                    role: 5 + part as u32,
                    layer,
                    ..Region::default()
                })?;
            }
            consider(Region {
                address: q.page_table_va,
                bytes: q.logical_pages as u64 * 4,
                role: 10,
                layer,
                ..Region::default()
            })?;
        }
        Ok(count)
    }
    /// The frozen root lives in the Snapshot's own Object. SAVE copies each
    /// committed positional page once, alongside running state; RESTORE copies
    /// into the writer's disjoint bank. Append Steps never copy this root.
    /// Image-declared page tables stay fixed between reset and retirement.
    pub fn checkpoint_regions(&self, tokens: u64, out: &mut [Region]) -> Result<(u32, u64)> {
        let shape = self;
        let mut count = 0usize;
        let mut bytes = 0;
        let mut emit = |mut region: Region| -> Result<()> {
            region.offset = bytes;
            bytes += region.bytes;
            if !out.is_empty() {
                *out.get_mut(count).ok_or(Error::Capacity)? = region;
            }
            count += 1;
            Ok(())
        };
        let running = running_count(shape);
        for n in 0..running {
            emit(running_region(shape, tokens, n))?;
        }
        for layer in 0..self.positional.len() as u32 {
            let q = self.positional_record(layer);
            let page_bytes = u64::from(q.page_size) * u64::from(q.kv_heads) * u64::from(q.head_dim);
            let pages = unsafe { core::slice::from_raw_parts(q.page_table, q.logical_pages as usize) };
            let mut pages = pages.iter().take(tokens.div_ceil(u64::from(q.page_size)) as usize).peekable();
            while let Some(&slot) = pages.next() {
                let slot = slot as u64;
                let mut end = slot + 1;
                while pages.peek().is_some_and(|&&next| next as u64 == end) {
                    pages.next();
                    end += 1;
                }
                for (part, base) in [q.key, q.value, q.key_scale, q.value_scale].into_iter().enumerate() {
                    let n = if part < 2 { page_bytes } else { page_bytes / 32 };
                    emit(Region { address: base + slot * n, bytes: (end - slot) * n,
                        role: 5 + part as u32, layer, ..Region::default() })?;
                }
            }
            if q.pooled != 0 {
                emit(Region { address: q.pooled,
                    bytes: tokens / u64::from(q.index_block) * u64::from(q.index_width) * 4,
                    role: 9, layer, ..Region::default() })?;
            }
            // Future appends need the complete initialized map as well as the
            // prefix's data. The table and every copied page share the root owner.
            emit(Region { address: q.page_table_va, bytes: u64::from(q.logical_pages) * 4,
                role: 10, layer, ..Region::default() })?;
        }
        Ok((u32::try_from(count)?, bytes))
    }
}
#[cfg(test)]
#[path = "state_tests.rs"]
mod tests;
