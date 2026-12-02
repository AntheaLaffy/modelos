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
    let count = s
        .qsa_layers
        .checked_mul(3)
        .and_then(|x| x.checked_add(2))
        .ok_or(Error::Invalid)?;
    mul(s.gdn_layer_bytes, s.gdn_layers as u64)?;
    let row = s.index_width as u64 * 4;
    mul(row, s.index_block as u64 - 1)?;
    let mut bytes = 0;
    for n in 0..count {
        bytes = add(bytes, running_region(s, tokens, n).bytes)?;
    }
    Ok((count, bytes))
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
        qsa: raw.add(h.qsa_offset as usize).cast::<Qsa>(),
    };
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
    if w.page_map_offset < h.page_map_offset
        || w.page_map_offset as u64 > map_end
        || map_bytes > map_end - w.page_map_offset as u64
    {
        return Err(Error::Invalid);
    }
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
    let pool = unsafe { positional_record(raw.as_ptr(), &h, layer) }?;
    Ok(QsaSchema {
        running: unsafe { qsa(&shape, layer) },
        pool,
        context: h.context,
        index_width: shape.index_width,
        index_block: shape.index_block,
    })
}
/// Index geometry is also present in captures without positional checkpoints.
pub(crate) fn index_shape(raw: &[u8], layer: u32) -> Result<(u32, u32, u32)> {
    let (_, shape) = unsafe { schema(raw.as_ptr(), raw.len() as u64) }?;
    Ok((shape.index_block, shape.index_width, unsafe { qsa(&shape, layer) }.pooled_rows))
}
/// The drafter's own positional pool follows the main QSA layers in the
/// canonical checkpoint schema. Initial page maps are metadata, not live KV.
pub fn draft_pool(raw: &[u8]) -> Result<Q8> {
    let (h, shape) = unsafe { schema(raw.as_ptr(), raw.len() as u64) }?;
    unsafe { positional_record(raw.as_ptr(), &h, shape.qsa_layers) }
}
/// Canonical PLE history from the SAME immutable schema decoder. Metadata
/// only: actual selected-bank leases/mappings and data fences are still needed.
pub fn ple_history(raw: &[u8]) -> Result<(u64, u64)> {
    let (_, shape) = unsafe { schema(raw.as_ptr(), raw.len() as u64) }?;
    Ok((shape.ple, shape.ple_bytes))
}
/// Exact canonical GDN layer extent from the SAME immutable schema decoder.
/// This returns metadata only; a selected bank must still bind actual owners.
pub fn gdn_layer(raw: &[u8], layer: u32) -> Result<(u64, u64)> {
    let (_, shape) = unsafe { schema(raw.as_ptr(), raw.len() as u64) }?;
    Ok((
        add(shape.gdn, mul(u64::from(layer), shape.gdn_layer_bytes)?)?,
        shape.gdn_layer_bytes,
    ))
}
/// Stable declaration index for a caller-charged counter row. This is the
/// same geometry walk as the counter rows, with no second state decoder.
pub fn access_region_index(
    raw: &[u8],
    address: u64,
    bytes: u64,
) -> Result<Option<(usize, Region)>> {
    let mut selected = None;
    visit_access_regions(raw, |index, region| {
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
/// The frozen root lives in the Snapshot's own Object. SAVE copies each
/// committed positional page once, alongside running state; RESTORE copies
/// into the writer's disjoint bank. Append Steps never copy this root.
/// Image-declared page tables stay fixed between reset and retirement.
pub fn checkpoint_regions(raw: &[u8], tokens: u64, out: &mut [Region]) -> Result<(u32, u64)> {
    let (h, shape) = unsafe { schema(raw.as_ptr(), raw.len() as u64) }?;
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
    let (running, _) = unsafe { running_meta(&shape, tokens) }?;
    for n in 0..running {
        emit(unsafe { running_region(&shape, tokens, n) })?;
    }
    for layer in 0..h.positional_count {
        let q = unsafe { positional_record(raw.as_ptr(), &h, layer) }?;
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
#[cfg(test)]
#[path = "state_tests.rs"]
mod tests;
