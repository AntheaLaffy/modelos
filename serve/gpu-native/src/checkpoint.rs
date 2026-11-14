// SPDX-License-Identifier: MIT
//! Owner-held Flash checkpoint geometry. No allocation, transport or device code.
//! Descriptors and page maps remain immutable through planning; output is
//! published only after whole validation. A plan is not a Commit/cache receipt.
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
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Region {
    pub address: u64,
    pub bytes: u64,
    pub offset: u64,
    pub mirror: u64,
    pub role: u32,
    pub layer: u32,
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
pub(super) fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b).ok_or(INVALID)
}
pub(super) fn mul(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b).ok_or(INVALID)
}
pub(super) fn overlap(a: u64, n: u64, b: u64, m: u64) -> bool {
    n != 0 && m != 0 && (a as u128) < b as u128 + m as u128 && (b as u128) < a as u128 + n as u128
}
pub(super) fn storage<T>(p: *const T, n: u64) -> Result<()> {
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
pub(super) fn extent(a: u64, n: u64, limit: u64) -> Result<()> {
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
#[no_mangle]
pub unsafe extern "C" fn mos_checkpoint_running_plan(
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
/// Same ownership contract as mos_checkpoint_running_plan. page_table is the
/// actual resident owner-held map, not a presumed identity mapping.
#[no_mangle]
pub unsafe extern "C" fn mos_checkpoint_q8_plan(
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
#[no_mangle]
pub unsafe extern "C" fn mos_checkpoint_state_plan(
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
