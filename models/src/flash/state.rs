// SPDX-License-Identifier: MIT
//! Owner-held Flash checkpoint geometry. No allocation, transport or device code.
//! Descriptors and page maps remain immutable through planning; output is
//! published only after whole validation. A plan is not a Commit/cache receipt.
pub use modelos_core::memory::state::{Region, SchemaWorkspace};
use core::{
    mem::{align_of, size_of},
    ptr,
};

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
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Layout {
    pub running: Shape,
    pub positional: *const Q8,
    pub positional_count: u32,
}
type Result<T> = core::result::Result<T, i32>;
const INVALID: i32 = -22;
const SPACE: i32 = -28;
pub(crate) fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b).ok_or(INVALID)
}
pub(crate) fn mul(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b).ok_or(INVALID)
}
pub(crate) fn overlap(a: u64, n: u64, b: u64, m: u64) -> bool {
    n != 0 && m != 0 && (a as u128) < b as u128 + m as u128 && (b as u128) < a as u128 + n as u128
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
        return Err(INVALID);
    }
    Ok(())
}
pub(crate) fn extent(a: u64, n: u64, limit: u64) -> Result<()> {
    if a == 0 || n == 0 || (a | n) & 3 != 0 || a >= limit || n > limit - a {
        return Err(INVALID);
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
        return Err(INVALID);
    }
    let count = s
        .qsa_layers
        .checked_mul(3)
        .and_then(|x| x.checked_add(2))
        .ok_or(INVALID)?;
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
            return Err(INVALID);
        }
        extent(q.pooled, mul(row, q.pooled_rows as u64)?, u64::MAX)?;
    }
    let mut bytes = 0;
    for n in 0..count {
        let r = running_region(s, tokens, n);
        extent(r.address, r.bytes, u64::MAX)?;
        if r.mirror != 0 {
            extent(r.mirror, r.bytes, u64::MAX)?;
            if overlap(r.address, r.bytes, r.mirror, r.bytes) {
                return Err(INVALID);
            }
        }
        for k in 0..n {
            let p = running_region(s, tokens, k);
            if overlap(r.address, r.bytes, p.address, p.bytes)
                || overlap(
                    r.mirror,
                    if r.mirror != 0 { r.bytes } else { 0 },
                    p.address,
                    p.bytes,
                )
                || overlap(
                    p.mirror,
                    if p.mirror != 0 { p.bytes } else { 0 },
                    r.address,
                    r.bytes,
                )
                || overlap(
                    r.mirror,
                    if r.mirror != 0 { r.bytes } else { 0 },
                    p.mirror,
                    if p.mirror != 0 { p.bytes } else { 0 },
                )
            {
                return Err(INVALID);
            }
        }
        bytes = add(bytes, r.bytes)?;
    }
    Ok((count, bytes))
}
#[derive(Clone, Copy)]
struct Positional {
    pages: u32,
    count: u32,
    bytes: u64,
    page: [u64; 4],
    pool: u64,
}
unsafe fn slot(q: &Q8, n: u32) -> i32 {
    ptr::read(q.page_table.add(n as usize))
}
unsafe fn positional_meta(q: &Q8, tokens: u64) -> Result<Positional> {
    if tokens == 0
        || q.page_size == 0
        || q.kv_heads == 0
        || q.head_dim == 0
        || q.head_dim % 64 != 0
        || q.logical_pages == 0
        || q.physical_slots == 0
        || tokens > mul(q.logical_pages as u64, q.page_size as u64)?
    {
        return Err(INVALID);
    }
    let data = mul(
        mul(q.page_size as u64, q.kv_heads as u64)?,
        q.head_dim as u64,
    )?;
    let scale = data / 32;
    if data == 0 || scale == 0 || (data | scale) & 3 != 0 {
        return Err(INVALID);
    }
    let pages = u32::try_from((tokens - 1) / q.page_size as u64 + 1).map_err(|_| INVALID)?;
    storage(q.page_table, pages as u64)?;
    let mut runs = 0u32;
    for n in 0..pages {
        let v = slot(q, n);
        if v < 0 || v as u32 >= q.physical_slots {
            return Err(INVALID);
        }
        for k in 0..n {
            if slot(q, k) == v {
                return Err(INVALID);
            }
        }
        if n == 0 || slot(q, n - 1) as u64 + 1 != v as u64 {
            runs = runs.checked_add(1).ok_or(INVALID)?
        }
    }
    let pool = if q.pooled != 0 {
        if q.index_width == 0
            || q.index_block < 2
            || q.pooled_rows == 0
            || tokens / q.index_block as u64 > q.pooled_rows as u64
        {
            return Err(INVALID);
        }
        mul(mul(tokens / q.index_block as u64, q.index_width as u64)?, 4)?
    } else {
        if q.index_width != 0 || q.index_block != 0 || q.pooled_rows != 0 {
            return Err(INVALID);
        }
        0
    };
    let base = [q.key, q.value, q.key_scale, q.value_scale, q.pooled];
    let full = [
        mul(data, q.physical_slots as u64)?,
        mul(data, q.physical_slots as u64)?,
        mul(scale, q.physical_slots as u64)?,
        mul(scale, q.physical_slots as u64)?,
        mul(mul(q.pooled_rows as u64, q.index_width as u64)?, 4)?,
    ];
    let page = [data, data, scale, scale];
    let mut bytes = pool;
    for i in 0..5 {
        if full[i] != 0 {
            extent(base[i], full[i], 1 << 57)?
        }
        for k in 0..i {
            if overlap(base[i], full[i], base[k], full[k]) {
                return Err(INVALID);
            }
        }
        if i < 4 {
            bytes = add(bytes, mul(page[i], pages as u64)?)?
        }
    }
    let count = runs
        .checked_mul(4)
        .and_then(|x| x.checked_add(u32::from(pool != 0)))
        .ok_or(INVALID)?;
    Ok(Positional {
        pages,
        count,
        bytes,
        page,
        pool,
    })
}
fn input_overlap<T>(out: u64, bytes: u64, input: *const T, count: u64) -> bool {
    overlap(
        out,
        bytes,
        input as usize as u64,
        count.saturating_mul(size_of::<T>() as u64),
    )
}
unsafe fn running_input(s: &Shape, out: u64, bytes: u64) -> bool {
    input_overlap(out, bytes, s.qsa, s.qsa_layers as u64)
}
unsafe fn positional_input(q: &Q8, tokens: u64, out: u64, bytes: u64) -> bool {
    input_overlap(
        out,
        bytes,
        q.page_table,
        (tokens - 1) / q.page_size as u64 + 1,
    )
}
fn outputs(
    regions: *mut Region,
    capacity: u32,
    count: *mut u32,
    bytes: *mut u64,
    n: u32,
) -> Result<[(u64, u64); 3]> {
    if regions.is_null() && capacity != 0 {
        return Err(INVALID);
    }
    storage(count, 1)?;
    storage(bytes, 1)?;
    if !regions.is_null() {
        if capacity < n {
            return Err(SPACE);
        }
        storage(regions, n as u64)?;
    }
    let out = [
        (
            regions as usize as u64,
            if regions.is_null() {
                0
            } else {
                n as u64 * size_of::<Region>() as u64
            },
        ),
        (count as usize as u64, size_of::<u32>() as u64),
        (bytes as usize as u64, size_of::<u64>() as u64),
    ];
    for i in 0..3 {
        for k in 0..i {
            if overlap(out[i].0, out[i].1, out[k].0, out[k].1) {
                return Err(INVALID);
            }
        }
    }
    Ok(out)
}
unsafe fn emit_running(s: &Shape, tokens: u64, out: *mut Region, count: u32) -> u64 {
    let mut offset = 0;
    for n in 0..count {
        let mut r = running_region(s, tokens, n);
        r.offset = offset;
        offset += r.bytes;
        ptr::write(out.add(n as usize), r);
    }
    offset
}
unsafe fn emit_positional(q: &Q8, m: Positional, out: *mut Region, mut offset: u64) -> u32 {
    let base = [q.key, q.value, q.key_scale, q.value_scale];
    let mut at = 0;
    for part in 0..4 {
        let mut first = 0;
        while first < m.pages {
            let mut end = first + 1;
            while end < m.pages && slot(q, end - 1) as u64 + 1 == slot(q, end) as u64 {
                end += 1
            }
            let bytes = (end - first) as u64 * m.page[part];
            ptr::write(
                out.add(at as usize),
                Region {
                    address: base[part] + slot(q, first) as u64 * m.page[part],
                    bytes,
                    offset,
                    mirror: 0,
                    role: 5 + part as u32,
                    layer: q.layer,
                },
            );
            offset += bytes;
            at += 1;
            first = end;
        }
    }
    if m.pool != 0 {
        ptr::write(
            out.add(at as usize),
            Region {
                address: q.pooled,
                bytes: m.pool,
                offset,
                mirror: 0,
                role: 9,
                layer: q.layer,
            },
        );
        at += 1;
    }
    at
}
/// # Safety
/// The single owner supplies live immutable descriptors/maps and disjoint
/// writable output storage. No address in the described GPU state is followed.
pub unsafe fn running_plan(
    shape: *const Shape,
    tokens: u64,
    regions: *mut Region,
    capacity: u32,
    count: *mut u32,
    bytes: *mut u64,
) -> i32 {
    let result = (|| {
        storage(shape, 1)?;
        let s = ptr::read(shape);
        let (n, size) = running_meta(&s, tokens)?;
        for (out, len) in outputs(regions, capacity, count, bytes, n)? {
            if input_overlap(out, len, shape, 1) || running_input(&s, out, len) {
                return Err(INVALID);
            }
        }
        if !regions.is_null() {
            emit_running(&s, tokens, regions, n);
        }
        ptr::write(count, n);
        ptr::write(bytes, size);
        Ok(())
    })();
    result.err().unwrap_or(0)
}
/// # Safety
/// Same ownership contract as running_plan. page_table is the
/// actual resident owner-held map, not a presumed identity mapping.
pub unsafe fn q8_plan(
    descriptor: *const Q8,
    tokens: u64,
    regions: *mut Region,
    capacity: u32,
    count: *mut u32,
    bytes: *mut u64,
) -> i32 {
    let result = (|| {
        storage(descriptor, 1)?;
        let q = ptr::read(descriptor);
        let m = positional_meta(&q, tokens)?;
        for (out, len) in outputs(regions, capacity, count, bytes, m.count)? {
            if input_overlap(out, len, descriptor, 1) || positional_input(&q, tokens, out, len) {
                return Err(INVALID);
            }
        }
        if !regions.is_null() {
            emit_positional(&q, m, regions, 0);
        }
        ptr::write(count, m.count);
        ptr::write(bytes, m.bytes);
        Ok(())
    })();
    result.err().unwrap_or(0)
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
/// # Safety
/// Same owner contract. Nonzero versions include every main pool and the draft
/// pool. Descriptors/maps remain unchanged between validation and emission.
pub unsafe fn state_plan(
    descriptor: *const Layout,
    tokens: u64,
    regions: *mut Region,
    capacity: u32,
    count: *mut u32,
    bytes: *mut u64,
) -> i32 {
    let result = (|| {
        storage(descriptor, 1)?;
        let l = ptr::read(descriptor);
        let s = &l.running;
        let (running_count, mut total) = running_meta(s, tokens)?;
        if (tokens == 0 && l.positional_count != 0)
            || (tokens != 0 && Some(l.positional_count) != s.qsa_layers.checked_add(1))
        {
            return Err(INVALID);
        }
        storage(l.positional, l.positional_count as u64)?;
        let mut n = running_count;
        for i in 0..l.positional_count {
            let q = ptr::read(l.positional.add(i as usize));
            if q.layer != i {
                return Err(INVALID);
            }
            if i < s.qsa_layers {
                let r = qsa(s, i);
                if q.pooled != r.pooled
                    || q.index_width != s.index_width
                    || q.index_block != s.index_block
                    || q.pooled_rows != r.pooled_rows
                {
                    return Err(INVALID);
                }
            } else if q.pooled != 0
                || q.index_width != 0
                || q.index_block != 0
                || q.pooled_rows != 0
            {
                return Err(INVALID);
            }
            let m = positional_meta(&q, tokens)?;
            n = n.checked_add(m.count).ok_or(INVALID)?;
            total = add(total, m.bytes)?;
            for part in 0..5 {
                let (a, an) = positional_span(&q, tokens, part);
                for k in 0..running_count {
                    let r = running_region(s, tokens, k);
                    if overlap(a, an, r.address, r.bytes)
                        || overlap(a, an, r.mirror, if r.mirror != 0 { r.bytes } else { 0 })
                    {
                        return Err(INVALID);
                    }
                }
                for j in 0..i {
                    let p = ptr::read(l.positional.add(j as usize));
                    for part in 0..5 {
                        let (b, bn) = positional_span(&p, tokens, part);
                        if overlap(a, an, b, bn) {
                            return Err(INVALID);
                        }
                    }
                }
            }
        }
        for (out, len) in outputs(regions, capacity, count, bytes, n)? {
            if input_overlap(out, len, descriptor, 1)
                || running_input(s, out, len)
                || input_overlap(out, len, l.positional, l.positional_count as u64)
            {
                return Err(INVALID);
            }
            for i in 0..l.positional_count {
                let q = ptr::read(l.positional.add(i as usize));
                if positional_input(&q, tokens, out, len) {
                    return Err(INVALID);
                }
            }
        }
        if !regions.is_null() {
            let mut offset = emit_running(s, tokens, regions, running_count);
            let mut at = running_count;
            for i in 0..l.positional_count {
                let q = ptr::read(l.positional.add(i as usize));
                let m = positional_meta(&q, tokens)?;
                at += emit_positional(&q, m, regions.add(at as usize), offset);
                offset += m.bytes;
            }
        }
        ptr::write(count, n);
        ptr::write(bytes, total);
        Ok(())
    })();
    result.err().unwrap_or(0)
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
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct SchemaInfo {
    pub context: u64,
    pub bytes: u32,
    pub qsa_count: u32,
    pub positional_count: u32,
    pub reserved: u32,
}
unsafe fn schema(raw: *const u8, bytes: u64) -> Result<(Schema, Shape)> {
    storage(raw, bytes)?;
    if raw.is_null() || raw as usize % 8 != 0 || bytes < size_of::<Schema>() as u64 {
        return Err(INVALID);
    }
    let h = ptr::read(raw.cast::<Schema>());
    if &h.magic != b"MOSCKPT1"
        || h.version != 2
        || h.header_bytes as usize != size_of::<Schema>()
        || h.context == 0
        || h.bytes < h.header_bytes
        || h.bytes as u64 > bytes
    {
        return Err(INVALID);
    }
    let qbytes = mul(h.qsa_count as u64, size_of::<Qsa>() as u64)?;
    let pbytes = mul(h.positional_count as u64, size_of::<WireQ8>() as u64)?;
    let section = |offset: u32, n: u64, alignment: u32| -> Result<()> {
        if offset < h.header_bytes
            || offset % alignment != 0
            || offset as u64 > h.bytes as u64
            || n > h.bytes as u64 - offset as u64
        {
            Err(INVALID)
        } else {
            Ok(())
        }
    };
    section(h.qsa_offset, qbytes, 8)?;
    if h.positional_count == 0 {
        if h.positional_offset != 0 || h.page_map_bytes != 0 || h.page_map_offset != 0 {
            return Err(INVALID);
        }
    } else {
        if Some(h.positional_count) != h.qsa_count.checked_add(1) || h.page_map_bytes % 4 != 0 {
            return Err(INVALID);
        }
        section(h.positional_offset, pbytes, 8)?;
        section(h.page_map_offset, h.page_map_bytes as u64, 4)?;
        if overlap(
            h.qsa_offset as u64,
            qbytes,
            h.positional_offset as u64,
            pbytes,
        ) || overlap(
            h.qsa_offset as u64,
            qbytes,
            h.page_map_offset as u64,
            h.page_map_bytes as u64,
        ) || overlap(
            h.positional_offset as u64,
            pbytes,
            h.page_map_offset as u64,
            h.page_map_bytes as u64,
        ) {
            return Err(INVALID);
        }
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
            return Err(INVALID);
        }
    }
    Ok((h, shape))
}
/// One canonical wire-to-positional decoder, shared by the owner scratch
/// binding and safe borrowed architecture view. Page maps here are INITIAL.
unsafe fn positional_record(raw: *const u8, h: &Schema, i: u32) -> Result<Q8> {
    if i >= h.positional_count {
        return Err(INVALID);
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
        return Err(INVALID);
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
            return Err(INVALID);
        }
    }
    Ok(q)
}
/// Borrowed immutable Image operands, not a live-map/checkpoint receipt.
pub struct QsaSchema<'a> {
    pub running: Qsa,
    pub pool: Q8,
    pub context: u64,
    pub index_width: u32,
    pub index_block: u32,
    initial: &'a [i32],
}
impl QsaSchema<'_> {
    /// Initializer bytes only. A serving or snapshot operation must use its
    /// selected bank's actual GPU page table (and readback at the proper fence).
    pub fn initial_page_map(&self) -> &[i32] {
        self.initial
    }
}
pub fn qsa_layer(raw: &[u8], layer: u32) -> Result<QsaSchema<'_>> {
    let (h, shape) = unsafe { schema(raw.as_ptr(), raw.len() as u64) }?;
    if layer >= shape.qsa_layers {
        return Err(INVALID);
    }
    let pool = unsafe { positional_record(raw.as_ptr(), &h, layer) }?;
    unsafe { positional_meta(&pool, 1) }?;
    if pool.layer != layer {
        return Err(INVALID);
    }
    Ok(QsaSchema {
        running: unsafe { qsa(&shape, layer) },
        pool,
        context: h.context,
        index_width: shape.index_width,
        index_block: shape.index_block,
        initial: unsafe {
            core::slice::from_raw_parts(pool.page_table, pool.logical_pages as usize)
        },
    })
}
/// Canonical PLE history from the SAME immutable schema decoder. Metadata
/// only: actual selected-bank leases/mappings and data fences are still needed.
pub fn ple_history(raw:&[u8])->Result<(u64,u64)> {
    let (_,shape)=unsafe{schema(raw.as_ptr(),raw.len() as u64)}?;
    if shape.ple==0 || shape.ple_bytes==0 {return Err(INVALID);}
    Ok((shape.ple,shape.ple_bytes))
}
/// One running layer's state extent and the total of all of them at
/// `tokens` positions, from the SAME immutable schema decoder that plans
/// them. The pair is `(layer_bytes, total_bytes)`. Metadata only.
pub fn running_extents(raw: &[u8], tokens: u64) -> Result<(u64, u64)> {
    let (_, shape) = unsafe { schema(raw.as_ptr(), raw.len() as u64) }?;
    if tokens == 0 {
        return Err(INVALID);
    }
    let (_, bytes) = unsafe { running_meta(&shape, tokens) }?;
    Ok((shape.gdn_layer_bytes, bytes))
}
/// Total bytes of every running state region at `tokens` positions, from the
/// SAME immutable schema decoder that plans them. Metadata only: a selected
/// bank must still bind actual owners.
pub fn running_bytes(raw: &[u8], tokens: u64) -> Result<u64> {
    let (_, shape) = unsafe { schema(raw.as_ptr(), raw.len() as u64) }?;
    if tokens == 0 {
        return Err(INVALID);
    }
    let (_, bytes) = unsafe { running_meta(&shape, tokens) }?;
    Ok(bytes)
}
/// Exact canonical GDN layer extent from the SAME immutable schema decoder.
/// This returns metadata only; a selected bank must still bind actual owners.
pub fn gdn_layer(raw: &[u8], layer: u32) -> Result<(u64, u64)> {
    let (_, shape) = unsafe { schema(raw.as_ptr(), raw.len() as u64) }?;
    if layer >= shape.gdn_layers {
        return Err(INVALID);
    }
    Ok((
        add(shape.gdn, mul(u64::from(layer), shape.gdn_layer_bytes)?)?,
        shape.gdn_layer_bytes,
    ))
}
/// # Safety
/// Readable immutable Image storage; output is exclusive and disjoint.
pub unsafe fn schema_info(
    raw: *const u8,
    bytes: u64,
    out: *mut SchemaInfo,
) -> i32 {
    let result = (|| {
        let (h, _) = schema(raw, bytes)?;
        storage(out, 1)?;
        if out.is_null()
            || overlap(
                raw as usize as u64,
                bytes,
                out as usize as u64,
                size_of::<SchemaInfo>() as u64,
            )
        {
            return Err(INVALID);
        }
        ptr::write(
            out,
            SchemaInfo {
                context: h.context,
                bytes: h.bytes,
                qsa_count: h.qsa_count,
                positional_count: h.positional_count,
                reserved: 0,
            },
        );
        Ok(())
    })();
    result.map_or_else(|e| e, |_| 0)
}
/// # Safety
/// Raw Image bytes and scratch remain live through every use of the returned
/// layout. Scratch is private staging and MAY change on failure; out is only
/// published after complete validation. No allocation, transfer or Commit.
pub unsafe fn schema_bind(
    raw: *const u8,
    bytes: u64,
    scratch: *mut Q8,
    capacity: u32,
    out: *mut Layout,
) -> i32 {
    let result = (|| {
        let (h, shape) = schema(raw, bytes)?;
        if capacity < h.positional_count {
            return Err(SPACE);
        }
        storage(scratch, h.positional_count as u64)?;
        storage(out, 1)?;
        let n = mul(h.positional_count as u64, size_of::<Q8>() as u64)?;
        if out.is_null()
            || overlap(
                raw as usize as u64,
                bytes,
                out as usize as u64,
                size_of::<Layout>() as u64,
            )
            || overlap(scratch as usize as u64, n, raw as usize as u64, bytes)
            || overlap(
                scratch as usize as u64,
                n,
                out as usize as u64,
                size_of::<Layout>() as u64,
            )
        {
            return Err(INVALID);
        }
        for i in 0..h.positional_count {
            let q = positional_record(raw, &h, i)?;
            ptr::write(scratch.add(i as usize), q);
        }
        let layout = Layout {
            running: shape,
            positional: scratch,
            positional_count: h.positional_count,
        };
        if h.positional_count != 0 {
            let mut count = 0;
            let mut payload = 0;
            let rc =
                state_plan(&layout, 1, ptr::null_mut(), 0, &mut count, &mut payload);
            if rc != 0 {
                return Err(rc);
            }
        }
        ptr::write(out, layout);
        Ok(())
    })();
    result.map_or_else(|e| e, |_| 0)
}

/// Charged metadata for one consumed position, including worst-case physical
/// fragmentation of its logical prefix. Payload size does not depend on maps.
/// # Safety
/// Immutable readable schema; disjoint exclusive output. The prefix describes
/// existing owner storage. This only sizes metadata, never allocates or binds.
pub unsafe fn schema_workspace_into(
    raw: *const u8,
    bytes: u64,
    prefix: u64,
    tokens: u64,
    out: *mut SchemaWorkspace,
) -> i32 {
    let result = (|| {
        let (h, shape) = schema(raw, bytes)?;
        storage(out, 1)?;
        if out.is_null()
            || overlap(
                raw as usize as u64,
                bytes,
                out as usize as u64,
                size_of::<SchemaWorkspace>() as u64,
            )
        {
            return Err(INVALID);
        }
        if tokens > h.context || (tokens != 0 && h.positional_count == 0) {
            return Err(INVALID);
        }
        let (mut count, mut payload) = running_meta(&shape, tokens)?;
        if tokens != 0 {
            for i in 0..h.positional_count {
                let w = ptr::read(
                    raw.add(h.positional_offset as usize)
                        .cast::<WireQ8>()
                        .add(i as usize),
                );
                if w.page_size == 0
                    || w.kv_heads == 0
                    || w.head_dim == 0
                    || w.head_dim % 64 != 0
                    || (w.pooled != 0
                        && (w.index_block < 2 || w.index_width == 0 || w.pooled_rows == 0))
                {
                    return Err(INVALID);
                }
                let pages = (tokens - 1) / w.page_size as u64 + 1;
                if pages > w.logical_pages as u64 {
                    return Err(INVALID);
                }
                let data = mul(
                    mul(w.page_size as u64, w.kv_heads as u64)?,
                    w.head_dim as u64,
                )?;
                if (data | (data / 32)) & 3 != 0 {
                    return Err(INVALID);
                }
                let pooled = if w.pooled == 0 {
                    0
                } else {
                    mul(mul(tokens / w.index_block as u64, w.index_width as u64)?, 4)?
                };
                // Each physical page may form its own run in all four planes.
                let extra = add(mul(pages, 4)?, u64::from(pooled != 0))?;
                count = u32::try_from(add(count as u64, extra)?).map_err(|_| INVALID)?;
                payload = add(
                    payload,
                    add(mul(pages, add(mul(data, 2)?, mul(data / 32, 2)?)?)?, pooled)?,
                )?;
            }
        }
        let q8 = add(prefix, 7)? & !7;
        let regions = add(q8, mul(h.positional_count as u64, size_of::<Q8>() as u64)?)?;
        let end = add(regions, mul(count as u64, size_of::<Region>() as u64)?)?;
        if end > isize::MAX as u64 {
            return Err(INVALID);
        }
        ptr::write(
            out,
            SchemaWorkspace {
                records: q8,
                regions,
                bytes: end,
                region_capacity: count,
                map_capacity: h.positional_count,
                map_bytes: if tokens == 0 {
                    0
                } else {
                    h.page_map_bytes as u64
                },
                payload_bytes: payload,
            },
        );
        Ok(())
    })();
    result.map_or_else(|e| e, |_| 0)
}

/// Authoritative owner-held CPU view after the current page-map read/mapping
/// fence. A schema's immutable initialization bytes are not such a view.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct LiveMap {
    pub pages: *const i32,
    pub count: u32,
    pub reserved: u32,
}
/// Plan a provider version with explicit current maps. This owns no fence:
/// the bank writer and current CPU views remain leased through the copy Op.
/// Scratch is private staging; count/bytes/regions publish only on success.
/// # Safety
/// Readable schema/live maps, exclusive disjoint scratch and outputs. A map
/// view must describe the same admitted pool, after its real mapping fence.
pub unsafe fn schema_plan(
    raw: *const u8,
    bytes: u64,
    scratch: *mut Q8,
    capacity: u32,
    maps: *const LiveMap,
    map_count: u32,
    tokens: u64,
    regions: *mut Region,
    region_capacity: u32,
    count: *mut u32,
    payload: *mut u64,
) -> i32 {
    let result = (|| {
        let (h, _) = schema(raw, bytes)?;
        if tokens > h.context
            || (tokens == 0 && map_count != 0)
            || (tokens != 0 && (h.positional_count == 0 || map_count != h.positional_count))
        {
            return Err(INVALID);
        }
        storage(scratch, capacity as u64)?;
        storage(maps, map_count as u64)?;
        let private = mul(capacity as u64, size_of::<Q8>() as u64)?;
        let views = mul(map_count as u64, size_of::<LiveMap>() as u64)?;
        if overlap(
            scratch as usize as u64,
            private,
            maps as usize as u64,
            views,
        ) {
            return Err(INVALID);
        }
        let outs = outputs(regions, region_capacity, count, payload, region_capacity)?;
        for &(out, len) in &outs {
            if overlap(out, len, raw as usize as u64, bytes)
                || overlap(out, len, scratch as usize as u64, private)
                || overlap(out, len, maps as usize as u64, views)
            {
                return Err(INVALID);
            }
        }
        // Preflight every input before schema_bind writes its private scratch.
        for i in 0..map_count {
            let m = ptr::read(maps.add(i as usize));
            if m.reserved != 0 {
                return Err(INVALID);
            }
            storage(m.pages, m.count as u64)?;
            let n = mul(m.count as u64, 4)?;
            if overlap(m.pages as usize as u64, n, raw as usize as u64, bytes)
                || overlap(m.pages as usize as u64, n, scratch as usize as u64, private)
            {
                return Err(INVALID);
            }
            for &(out, len) in &outs {
                if overlap(out, len, m.pages as usize as u64, n) {
                    return Err(INVALID);
                }
            }
        }
        let mut bound = core::mem::MaybeUninit::<Layout>::uninit();
        let rc = schema_bind(raw, bytes, scratch, capacity, bound.as_mut_ptr());
        if rc != 0 {
            return Err(rc);
        }
        let mut l = bound.assume_init();
        if tokens == 0 {
            l.positional = ptr::null();
            l.positional_count = 0;
        } else {
            for i in 0..map_count {
                let m = ptr::read(maps.add(i as usize));
                let q = &mut *scratch.add(i as usize);
                if m.count != q.logical_pages {
                    return Err(INVALID);
                }
                q.page_table = m.pages;
            }
        }
        let rc = state_plan(&l, tokens, regions, region_capacity, count, payload);
        if rc != 0 {
            return Err(rc);
        }
        Ok(())
    })();
    result.err().unwrap_or(0)
}

/// Source page tables for one admitted layout. Reading these regions through
/// the existing CE save Op produces independent CPU LiveMap backing. This is
/// a readback plan, not a consumed-position or mapping-fence receipt.
/// # Safety
/// Stable admitted layout/descriptors; disjoint exclusive output storage.
/// CPU page_table pointers are deliberately not read: their current contents
/// are exactly what this readback must obtain.
pub unsafe fn map_plan(
    descriptor: *const Layout,
    regions: *mut Region,
    capacity: u32,
    count: *mut u32,
    bytes: *mut u64,
) -> i32 {
    let result = (|| {
        storage(descriptor, 1)?;
        let l = ptr::read(descriptor);
        if l.positional_count != 0
            && Some(l.positional_count) != l.running.qsa_layers.checked_add(1)
        {
            return Err(INVALID);
        }
        storage(l.positional, l.positional_count as u64)?;
        let mut total = 0;
        for i in 0..l.positional_count {
            let q = ptr::read(l.positional.add(i as usize));
            if q.layer != i {
                return Err(INVALID);
            }
            let n = mul(q.logical_pages as u64, 4)?;
            extent(q.page_table_va, n, 1 << 57)?;
            total = add(total, n)?;
        }
        for (out, n) in outputs(regions, capacity, count, bytes, l.positional_count)? {
            if input_overlap(out, n, descriptor, 1)
                || input_overlap(out, n, l.positional, l.positional_count as u64)
                || input_overlap(out, n, l.running.qsa, l.running.qsa_layers as u64)
            {
                return Err(INVALID);
            }
        }
        if !regions.is_null() {
            let mut offset = 0;
            for i in 0..l.positional_count {
                let q = ptr::read(l.positional.add(i as usize));
                let n = q.logical_pages as u64 * 4;
                ptr::write(
                    regions.add(i as usize),
                    Region {
                        address: q.page_table_va,
                        bytes: n,
                        offset,
                        mirror: 0,
                        role: 10,
                        layer: i,
                    },
                );
                offset += n;
            }
        }
        ptr::write(count, l.positional_count);
        ptr::write(bytes, total);
        Ok(())
    })();
    result.err().unwrap_or(0)
}

/// Project an actual completed table readback into private Q8 records.
/// This is metadata only: the caller has already joined the read/mapping
/// fence and holds the source bank, RAM backing and descriptors.
/// # Safety
/// Stable admitted source, readable aligned RAM and exclusive output/scratch.
/// Exact in-place Q8/Layout rebinding is allowed; partial aliasing is not.
pub unsafe fn maps_bind(
    descriptor: *const Layout,
    ram: *const u8,
    ram_bytes: u64,
    scratch: *mut Q8,
    capacity: u32,
    out: *mut Layout,
) -> i32 {
    let result = (|| {
        storage(descriptor, 1)?;
        let l = ptr::read(descriptor);
        let mut n = 0;
        let mut bytes = 0;
        let rc = map_plan(descriptor, ptr::null_mut(), 0, &mut n, &mut bytes);
        if rc != 0 {
            return Err(rc);
        }
        if capacity < n {
            return Err(SPACE);
        }
        storage(ram, ram_bytes)?;
        storage(scratch, n as u64)?;
        storage(out, 1)?;
        if bytes > ram_bytes || (bytes != 0 && ram as usize % 4 != 0) {
            return Err(INVALID);
        }
        let qbytes = mul(n as u64, size_of::<Q8>() as u64)?;
        let output = out as usize as u64;
        let target = scratch as usize as u64;
        let source = l.positional as usize as u64;
        let layout_bytes = size_of::<Layout>() as u64;
        if overlap(target, qbytes, ram as usize as u64, ram_bytes)
            || (target != source && overlap(target, qbytes, source, qbytes))
            || input_overlap(target, qbytes, descriptor, 1)
            || input_overlap(target, qbytes, l.running.qsa, l.running.qsa_layers as u64)
            || overlap(output, layout_bytes, target, qbytes)
            || overlap(output, layout_bytes, source, qbytes)
            || overlap(output, layout_bytes, ram as usize as u64, ram_bytes)
            || input_overlap(
                output,
                layout_bytes,
                l.running.qsa,
                l.running.qsa_layers as u64,
            )
            || (out != descriptor.cast_mut() && input_overlap(output, layout_bytes, descriptor, 1))
        {
            return Err(INVALID);
        }
        let mut offset = 0;
        for i in 0..n {
            let mut q = ptr::read(l.positional.add(i as usize));
            q.page_table = ram.add(offset as usize).cast::<i32>();
            offset += q.logical_pages as u64 * 4;
            ptr::write(scratch.add(i as usize), q);
        }
        ptr::write(
            out,
            Layout {
                running: l.running,
                positional: if n == 0 { ptr::null() } else { scratch },
                positional_count: n,
            },
        );
        Ok(())
    })();
    result.err().unwrap_or(0)
}

/// Initialized version only: a model's table bytes have no producer between
/// Image initialization and this readback. Check the actual copy against the
/// immutable initial CPU maps before exposing views. Later versions use
/// maps_bind and their current mapping/Commit lineage instead.
/// # Safety
/// Same live/disjoint storage contract as maps_bind. Expected initial maps
/// are immutable and distinct from readback RAM and every output.
pub unsafe fn initial_maps_bind(
    descriptor: *const Layout,
    ram: *const u8,
    ram_bytes: u64,
    scratch: *mut Q8,
    capacity: u32,
    out: *mut Layout,
) -> i32 {
    let result = (|| {
        storage(descriptor, 1)?;
        let l = ptr::read(descriptor);
        let mut count = 0;
        let mut bytes = 0;
        let rc = map_plan(descriptor, ptr::null_mut(), 0, &mut count, &mut bytes);
        if rc != 0 {
            return Err(rc);
        }
        storage(ram, ram_bytes)?;
        storage(out, 1)?;
        storage(scratch, count as u64)?;
        if capacity < count {
            return Err(SPACE);
        }
        if bytes > ram_bytes || (bytes != 0 && ram as usize % 4 != 0) {
            return Err(INVALID);
        }
        let mut offset = 0;
        for i in 0..count {
            let q = ptr::read(l.positional.add(i as usize));
            storage(q.page_table, q.logical_pages as u64)?;
            let n = q.logical_pages as u64 * 4;
            let expected = q.page_table as usize as u64;
            if overlap(expected, n, ram as usize as u64, ram_bytes)
                || input_overlap(expected, n, out, 1)
                || input_overlap(expected, n, scratch, count as u64)
            {
                return Err(INVALID);
            }
            let copied = ram.add(offset as usize).cast::<i32>();
            for j in 0..q.logical_pages as usize {
                if ptr::read(q.page_table.add(j)) != ptr::read(copied.add(j)) {
                    return Err(-5);
                }
            }
            offset += n;
        }
        let rc = maps_bind(descriptor, ram, ram_bytes, scratch, capacity, out);
        if rc != 0 {
            return Err(rc);
        }
        Ok(())
    })();
    result.err().unwrap_or(0)
}

/// Size the model-declared metadata and payload without allocating or copying.
/// The returned workspace is opaque to Memory; only Flash decodes these bytes.
pub fn schema_workspace(raw: &[u8], prefix: u64, tokens: u64) -> Result<SchemaWorkspace> {
    let mut out = SchemaWorkspace::default();
    let rc = unsafe { schema_workspace_into(raw.as_ptr(), raw.len() as u64, prefix, tokens, &mut out) };
    if rc == 0 { Ok(out) } else { Err(rc) }
}
