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
pub struct Shape {
    pub gdn: u64,
    pub gdn_layer_bytes: u64,
    pub ple: u64,
    pub ple_bytes: u64,
    pub gdn_layers: u32,
    pub qsa_layers: u32,
    pub index_width: u32,
    pub index_block: u32,
    pub qsa: *const Qsa,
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
pub(crate) fn extent(a: u64, n: u64, limit: u64) -> Result<()> {
    if a == 0 || n == 0 || (a | n) & 3 != 0 || a >= limit || n > limit - a {
        return Err(Error::Invalid);
    }
    Ok(())
}
unsafe fn qsa(s: &Shape, n: u32) -> Qsa {
    ptr::read(s.qsa.add(n as usize))
}
unsafe fn running_region(s: &Shape, tokens: u64, n: u32) -> Region {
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
    let q = qsa(s, layer);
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
unsafe fn running_meta(s: &Shape, tokens: u64) -> Result<(u32, u64)> {
    if s.gdn_layers == 0 || s.gdn_layer_bytes == 0 || s.index_block < 2 || s.index_width == 0 {
        return Err(Error::Invalid);
    }
    let count = s
        .qsa_layers
        .checked_mul(3)
        .and_then(|x| x.checked_add(2))
        .ok_or(Error::Invalid)?;
    mul(s.gdn_layer_bytes, s.gdn_layers as u64)?;
    let row = s.index_width as u64 * 4;
    mul(row, s.index_block as u64 - 1)?;
    storage(s.qsa, s.qsa_layers as u64)?;
    for n in 0..s.qsa_layers {
        let q = qsa(s, n);
        if q.pooled_rows == 0
            || tokens > q.max_cells as u64
            || tokens / s.index_block as u64 >= q.pooled_rows as u64
        {
            return Err(Error::Invalid);
        }
        extent(q.pooled, mul(row, q.pooled_rows as u64)?, u64::MAX)?;
    }
    let mut bytes = 0;
    for n in 0..count {
        bytes = add(bytes, running_region(s, tokens, n).bytes)?;
    }
    Ok((count, bytes))
}
unsafe fn emit_running(s: &Shape, tokens: u64, out: &mut [Region]) {
    let mut offset = 0;
    for (n, slot) in out.iter_mut().enumerate().take(s.qsa_layers as usize * 3 + 2) {
        *slot = running_region(s, tokens, n as u32);
        slot.offset = offset;
        offset += slot.bytes;
    }
}
unsafe fn positional_span(q: &Q8, tokens: u64, part: usize) -> (u64, u64) {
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
/// Q8 page maps use relative offsets on disk and owner-held decoded records.
/// A bound layout borrows the Image bytes AND the supplied private scratch.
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
unsafe fn schema(raw: *const u8, bytes: u64) -> Result<(Schema, Shape)> {
    storage(raw, bytes)?;
    if raw.is_null() || raw as usize % 8 != 0 || bytes < size_of::<Schema>() as u64 {
        return Err(Error::Invalid);
    }
    let h = ptr::read(raw.cast::<Schema>());
    if &h.magic != b"MOSCKPT1"
        || h.version != 2
        || h.header_bytes as usize != size_of::<Schema>()
        || h.context == 0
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
    if h.positional_count == 0 {
        if h.positional_offset != 0 || h.page_map_bytes != 0 || h.page_map_offset != 0 {
            return Err(Error::Invalid);
        }
    } else {
        if (h.positional_count != h.qsa_count
            && Some(h.positional_count) != h.qsa_count.checked_add(1))
            || h.page_map_bytes % 4 != 0
        {
            return Err(Error::Invalid);
        }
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
        qsa: raw.add(h.qsa_offset as usize).cast::<Qsa>(),
    };
    running_meta(&shape, 0)?;
    for i in 0..shape.qsa_layers {
        if (qsa(&shape, i).max_cells as u64) < h.context {
            return Err(Error::Invalid);
        }
    }
    Ok((h, shape))
}
/// One canonical wire-to-positional decoder, shared by the owner scratch
/// binding and safe borrowed architecture view. Page maps here are INITIAL.
unsafe fn positional_record(raw: *const u8, h: &Schema, i: u32) -> Result<Q8> {
    if i >= h.positional_count {
        return Err(Error::Invalid);
    }
    let w = ptr::read(
        raw.add(h.positional_offset as usize + i as usize * size_of::<WireQ8>())
            .cast::<WireQ8>(),
    );
    let map_bytes = mul(w.logical_pages as u64, 4)?;
    let map_end = add(h.page_map_offset as u64, h.page_map_bytes as u64)?;
    if w.page_map_offset % 4 != 0
        || w.page_map_offset < h.page_map_offset
        || w.page_map_offset as u64 > map_end
        || map_bytes > map_end - w.page_map_offset as u64
        || h.context > mul(w.logical_pages as u64, w.page_size as u64)?
    {
        return Err(Error::Invalid);
    }
    extent(w.page_table_va, map_bytes, 1 << 57)?;
    let q = Q8 {
        key: w.key,
        value: w.value,
        key_scale: w.key_scale,
        value_scale: w.value_scale,
        pooled: w.pooled,
        page_table: raw.add(w.page_map_offset as usize).cast::<i32>(),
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
    };
    for p in 0..q.logical_pages {
        let value = ptr::read(q.page_table.add(p as usize));
        if value < 0 || value as u32 >= q.physical_slots {
            return Err(Error::Invalid);
        }
    }
    Ok(q)
}
/// Borrowed immutable Image operands, not a live-map/checkpoint receipt.
pub struct QsaSchema {
    pub running: Qsa,
    pub pool: Q8,
    pub context: u64,
    pub index_width: u32,
    pub index_block: u32,
}
pub fn qsa_layer(raw: &[u8], layer: u32) -> Result<QsaSchema> {
    let (h, shape) = unsafe { schema(raw.as_ptr(), raw.len() as u64) }?;
    if layer >= shape.qsa_layers {
        return Err(Error::Invalid);
    }
    let pool = unsafe { positional_record(raw.as_ptr(), &h, layer) }?;
    if pool.layer != layer {
        return Err(Error::Invalid);
    }
    Ok(QsaSchema {
        running: unsafe { qsa(&shape, layer) },
        pool,
        context: h.context,
        index_width: shape.index_width,
        index_block: shape.index_block,
    })
}
/// The drafter's own positional pool follows the main QSA layers in the
/// canonical checkpoint schema. Initial page maps are metadata, not live KV.
pub fn draft_pool(raw: &[u8]) -> Result<Q8> {
    let (h, shape) = unsafe { schema(raw.as_ptr(), raw.len() as u64) }?;
    let pool = unsafe { positional_record(raw.as_ptr(), &h, shape.qsa_layers) }?;
    if pool.layer != shape.qsa_layers {
        return Err(Error::Invalid);
    }
    Ok(pool)
}
/// Canonical PLE history from the SAME immutable schema decoder. Metadata
/// only: actual selected-bank leases/mappings and data fences are still needed.
pub fn ple_history(raw: &[u8]) -> Result<(u64, u64)> {
    let (_, shape) = unsafe { schema(raw.as_ptr(), raw.len() as u64) }?;
    if shape.ple == 0 || shape.ple_bytes == 0 {
        return Err(Error::Invalid);
    }
    Ok((shape.ple, shape.ple_bytes))
}
/// Exact canonical GDN layer extent from the SAME immutable schema decoder.
/// This returns metadata only; a selected bank must still bind actual owners.
pub fn gdn_layer(raw: &[u8], layer: u32) -> Result<(u64, u64)> {
    let (_, shape) = unsafe { schema(raw.as_ptr(), raw.len() as u64) }?;
    if layer >= shape.gdn_layers {
        return Err(Error::Invalid);
    }
    Ok((
        add(shape.gdn, mul(u64::from(layer), shape.gdn_layer_bytes)?)?,
        shape.gdn_layer_bytes,
    ))
}
/// Identify one complete sampled span inside a declared physical state view.
/// Uses capacity geometry, never initial page-map values as live ownership.
/// The caller still binds the selected bank's actual Mapping and sampling
/// lifetime. A granule that straddles views/padding has no attribution.
pub fn access_region(raw: &[u8], address: u64, bytes: u64) -> Result<Option<Region>> {
    Ok(access_region_index(raw, address, bytes)?.map(|(_, region)| region))
}
/// Stable declaration index for a caller-charged counter row. This is the
/// same geometry walk as access_region, with no second state decoder.
pub fn access_region_index(
    raw: &[u8],
    address: u64,
    bytes: u64,
) -> Result<Option<(usize, Region)>> {
    extent(address, bytes, 1 << 57)?;
    let mut selected = None;
    visit_access_regions(raw, |index, region| {
        if address >= region.address
            && address - region.address < region.bytes
            && bytes <= region.bytes - (address - region.address)
        {
            if selected.is_some() {
                return Err(Error::Invalid);
            }
            selected = Some((index, region));
        }
        Ok(())
    })?;
    Ok(selected)
}
pub fn access_region_count(raw: &[u8]) -> Result<usize> {
    visit_access_regions(raw, |_, _| Ok(()))
}
/// Visit the declared physical state views in counter order. Identity-bank
/// owners use these same extents for initialization and retained mappings.
pub fn visit_access_regions(
    raw: &[u8],
    mut visit: impl FnMut(usize, Region) -> Result<()>,
) -> Result<usize> {
    let (h, shape) = unsafe { schema(raw.as_ptr(), raw.len() as u64) }?;
    let mut count = 0usize;
    let mut consider = |region: Region| -> Result<()> {
        if region.bytes != 0 {
            visit(count, region)?;
            count = count.checked_add(1).ok_or(Error::Capacity)?;
        }
        Ok(())
    };
    for layer in 0..shape.gdn_layers {
        consider(Region {
            address: add(shape.gdn, mul(u64::from(layer), shape.gdn_layer_bytes)?)?,
            bytes: shape.gdn_layer_bytes,
            layer,
            ..Region::default()
        })?;
    }
    let (running, _) = unsafe { running_meta(&shape, 0) }?;
    for n in 1..running {
        let mut region = unsafe { running_region(&shape, 0, n) };
        region.mirror = 0;
        consider(region)?;
    }
    for layer in 0..h.positional_count {
        let q = unsafe { positional_record(raw.as_ptr(), &h, layer) }?;
        if q.layer != layer {
            return Err(Error::Invalid);
        }
        for part in 0..5 {
            let (address, mut bytes) = unsafe { positional_span(&q, 0, part) };
            if part == 4 && address != 0 {
                bytes = mul(mul(q.pooled_rows as u64, q.index_width as u64)?, 4)?;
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
            bytes: mul(q.logical_pages as u64, 4)?,
            role: 10,
            layer,
            ..Region::default()
        })?;
    }
    Ok(count)
}
/// Size the model-declared metadata and payload without allocating or copying.
/// The returned workspace is opaque to Memory; only Flash decodes these bytes.
pub fn schema_workspace(raw: &[u8], prefix: u64, tokens: u64) -> Result<SchemaWorkspace> {
    let (h, shape) = unsafe { schema(raw.as_ptr(), raw.len() as u64) }?;
    if tokens > h.context || (tokens != 0 && h.positional_count == 0) {
        return Err(Error::Invalid);
    }
    let (mut count, mut payload) = unsafe { running_meta(&shape, tokens) }?;
    if tokens != 0 {
        for i in 0..h.positional_count {
            let w = unsafe {
                ptr::read(
                    raw.as_ptr()
                        .add(h.positional_offset as usize)
                        .cast::<WireQ8>()
                        .add(i as usize),
                )
            };
            let pages = (tokens - 1) / w.page_size as u64 + 1;
            let data = mul(
                mul(w.page_size as u64, w.kv_heads as u64)?,
                w.head_dim as u64,
            )?;
            let pooled = if w.pooled == 0 {
                0
            } else {
                mul(mul(tokens / w.index_block as u64, w.index_width as u64)?, 4)?
            };
            // Each physical page may form its own run in all four planes.
            let extra = add(mul(pages, 4)?, u64::from(pooled != 0))?;
            count = u32::try_from(add(count as u64, extra)?).map_err(|_| Error::Invalid)?;
            payload = add(
                payload,
                add(mul(pages, add(mul(data, 2)?, mul(data / 32, 2)?)?)?, pooled)?,
            )?;
        }
    }
    let q8 = add(prefix, 7)? & !7;
    let regions = add(q8, mul(h.positional_count as u64, size_of::<Q8>() as u64)?)?;
    Ok(SchemaWorkspace {
        records: q8,
        regions,
        bytes: add(regions, mul(count as u64, size_of::<Region>() as u64)?)?,
        region_capacity: count,
        map_capacity: h.positional_count,
        map_bytes: if tokens == 0 {
            0
        } else {
            h.page_map_bytes as u64
        },
        payload_bytes: payload,
    })
}

/// Strata conversation snapshots contain only running state, while the
/// selected bank retains positional K/V. Empty output queries requirements.
pub fn running_regions(raw: &[u8], tokens: u64, regions: &mut [Region]) -> Result<(u32, u64)> {
    let (h, shape) = unsafe { schema(raw.as_ptr(), raw.len() as u64) }?;
    if tokens > h.context {
        return Err(Error::Invalid);
    }
    let (count, bytes) = unsafe { running_meta(&shape, tokens) }?;
    if !regions.is_empty() {
        if regions.len() < count as usize {
            return Err(Error::Capacity);
        }
        unsafe { emit_running(&shape, tokens, regions) };
    }
    Ok((count, bytes))
}
