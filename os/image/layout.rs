// SPDX-License-Identifier: MIT
//! Derive private storage from admitted model geometry, before allocating it.
//! Limits describe the owner's actual descriptor arrays, not a checkpoint.
use core::ptr;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Geometry {
    family: u32,
    rows: u32,
    sequence: u32,
    batch: u32,
    slots: u32,
    layers: u32,
    hidden: u32,
    intermediate: u32,
    query_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    vocab: u32,
    attention_maximum: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Limits {
    requests: u32,
    frames: u32,
    kernels: u32,
    slots: u32,
    cell_bytes: u32,
    chunk_bytes: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Layout {
    valid: bool,
    rows: u32,
    sequence: u32,
    batch: u32,
    kv_slots: u32,
    cell_bytes: u32,
    chunk_tokens: u32,
    frames: u32,
    vllm_metadata: u32,
    kv_region: u64,
    index_capacity: u64,
    metadata_bytes: u64,
    attn_bytes: u64,
    attn_indices: u64,
    attn_splits: u64,
    attn_uneven: u64,
    input_ids: u64,
    input_positions: u64,
    input_slots: u64,
    input_lengths: u64,
    input_qo: u64,
    hidden_bytes: u64,
    query_bytes: u64,
    qkv_bytes: u64,
    gate_bytes: u64,
    activation_bytes: u64,
    scratch_bytes: u64,
}
const UNSUPPORTED: i32 = -95;
fn align(bytes: u64, granule: u64) -> Option<u64> {
    if !granule.is_power_of_two() {
        return None;
    }
    bytes.checked_add(granule - 1).map(|n| n & !(granule - 1))
}
impl Geometry {
    fn layout(self, limits: Limits) -> Result<Layout, i32> {
        let g = self;
        let cap = limits;
        if cap.kernels == 0
            || !cap.chunk_bytes.is_power_of_two()
            || cap.requests == 0
            || g.family > 1
            || g.rows == 0
            || g.rows > 8192
            || g.sequence < 2
            || g.sequence > 8192
            || g.batch == 0
            || g.batch > cap.requests
            || g.rows < g.batch
            || g.slots < 17
            || g.slots > cap.slots
            || (g.slots - 1) % 16 != 0
            || g.layers == 0
            || g.layers >= cap.frames / cap.kernels
            || g.hidden == 0
            || g.hidden > u32::MAX / 2
            || g.intermediate == 0
            || g.intermediate > u32::MAX / 4
            || g.query_heads == 0
            || g.kv_heads == 0
            || g.query_heads % g.kv_heads != 0
            || g.head_dim == 0
            || g.vocab == 0
        {
            return Err(UNSUPPORTED);
        }
        let query = u64::from(g.query_heads) * u64::from(g.head_dim);
        let kv = u64::from(g.kv_heads) * u64::from(g.head_dim);
        if query > u32::MAX as u64 / 2
            || kv > u64::from(cap.cell_bytes) / 2
            || (query + 2 * kv) * 2 > u32::MAX as u64
            || u64::from(cap.chunk_bytes) % (kv * 2) != 0
        {
            return Err(UNSUPPORTED);
        }
        // These are the current provider descriptor capacities. Tensor geometry
        // belongs to the Image; the provider admits its original Program ABI.
        if g.family != 0
            && (g.rows > 2048
                || g.attention_maximum != 32
                || g.batch > 16)
        {
            return Err(UNSUPPORTED);
        }
        let mut l = Layout {
            valid: true,
            rows: g.rows,
            sequence: g.sequence,
            batch: g.batch,
            kv_slots: g.slots,
            cell_bytes: (kv * 2) as u32,
            chunk_tokens: (u64::from(cap.chunk_bytes) / (kv * 2)) as u32,
            frames: if g.family != 0 {
                cap.frames
            } else {
                (g.layers + 1) * cap.kernels
            },
            vllm_metadata: if g.family != 0 { 16 * 65536 } else { 0 },
            ..Layout::default()
        };
        l.kv_region = align(
            u64::from(g.slots) * u64::from(l.cell_bytes),
            cap.chunk_bytes as u64,
        )
        .ok_or(UNSUPPORTED)?;
        l.index_capacity = u64::from(cap.requests) * u64::from(g.sequence);
        l.metadata_bytes =
            l.index_capacity * 8 + u64::from(g.rows) * 128 + 65536 + u64::from(l.vllm_metadata);
        l.attn_indices = 4096;
        l.attn_splits = l.attn_indices + l.index_capacity * 8;
        l.attn_uneven = l.attn_splits + 4096;
        l.input_ids = l.attn_uneven + 4096;
        l.input_positions = l.input_ids + u64::from(g.rows) * 8;
        l.input_slots = l.input_positions + u64::from(g.rows) * 8;
        l.input_lengths = l.input_slots + u64::from(g.rows) * 8;
        l.input_qo = l.input_lengths + u64::from(g.rows) * 4;
        l.attn_bytes = l.input_qo + 4096;
        l.hidden_bytes = u64::from(g.hidden) * 2;
        l.query_bytes = query * 2;
        l.qkv_bytes = (query + 2 * kv) * 2;
        l.gate_bytes = u64::from(g.intermediate) * 4;
        l.activation_bytes = u64::from(g.intermediate) * 2;
        let extra = if g.family != 0 {
            u64::from(g.rows) * (4 * l.hidden_bytes + l.query_bytes + u64::from(l.cell_bytes))
                + (16 << 20)
        } else {
            0
        };
        let row = u64::from(g.rows)
            * (2 * l.hidden_bytes
                + l.qkv_bytes
                + l.query_bytes
                + l.gate_bytes
                + l.activation_bytes
                + u64::from(g.hidden) * 16);
        // Capacity limits arrive through the old owner ABI. Use checked sums
        // for them even though admitted production limits are much smaller.
        let owners = u64::from(cap.requests)
            .checked_mul(
                query * 32
                    + u64::from(g.query_heads) * 32
                    + l.hidden_bytes
                    + u64::from(g.vocab) * 6,
            )
            .ok_or(UNSUPPORTED)?;
        let bytes = row
            .checked_add(owners)
            .and_then(|n| n.checked_add(l.attn_bytes))
            .and_then(|n| n.checked_add(65536))
            .and_then(|n| n.checked_add(extra))
            .ok_or(UNSUPPORTED)?;
        l.scratch_bytes = align(bytes, cap.chunk_bytes as u64).ok_or(UNSUPPORTED)?;
        Ok(l)
    }
}
/// # Safety
/// Inputs name valid aligned ABI records, out is writable and disjoint.
/// Failed admission leaves out unchanged; no backing is allocated here.
#[no_mangle]
pub unsafe extern "C" fn mos_native_layout_derive(
    geometry: *const Geometry,
    limits: *const Limits,
    out: *mut Layout,
) -> i32 {
    if geometry.is_null() || limits.is_null() || out.is_null() {
        return -22;
    }
    match geometry.read().layout(limits.read()) {
        Ok(layout) => {
            ptr::write(out, layout);
            0
        }
        Err(e) => e,
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn limits() -> Limits {
        Limits {
            requests: 128,
            frames: 8192,
            kernels: 28,
            slots: 147457,
            cell_bytes: 8192,
            chunk_bytes: 2 << 20,
        }
    }
    fn small() -> Geometry {
        Geometry {
            family: 0,
            rows: 8192,
            sequence: 8192,
            batch: 128,
            slots: 147457,
            layers: 28,
            hidden: 1024,
            intermediate: 3072,
            query_heads: 16,
            kv_heads: 8,
            head_dim: 128,
            vocab: 151936,
            attention_maximum: 32,
        }
    }
    #[test]
    fn provider_layout_uses_image_dimensions_without_a_model_shape() {
        let image=Geometry{family:1,rows:128,batch:4,layers:24,hidden:2048,
            intermediate:6144,query_heads:16,kv_heads:4,vocab:100352,..small()};
        let layout=image.layout(limits()).unwrap();
        assert_eq!((layout.hidden_bytes,layout.query_bytes,layout.cell_bytes),(128*2048*2,128*16*128*2,1024));
    }
    #[test]
    fn independent_model_geometry_has_private_metadata_and_storage() {
        let a = small().layout(limits()).unwrap();
        let b = Geometry {
            family: 1,
            rows: 2048,
            batch: 16,
            layers: 36,
            hidden: 4096,
            intermediate: 12288,
            query_heads: 32,
            ..small()
        }
        .layout(limits())
        .unwrap();
        assert_eq!((a.rows, a.frames, a.cell_bytes), (8192, 812, 2048));
        assert_eq!((b.rows, b.frames, b.vllm_metadata), (2048, 8192, 1048576));
        assert_ne!(a.scratch_bytes, b.scratch_bytes);
        assert_eq!(a.index_capacity, 128 * 8192);
        assert_eq!(a.kv_region % (2 << 20), 0);
    }
    #[test]
    fn invalid_geometry_does_not_publish_a_layout() {
        let geometry = Geometry {
            kv_heads: 0,
            ..small()
        };
        let mut out = Layout::default();
        out.rows = 123;
        assert_eq!(
            unsafe { mos_native_layout_derive(&geometry, &limits(), &mut out) },
            -95
        );
        assert_eq!(out.rows, 123);
        assert!(Geometry {
            head_dim: u32::MAX,
            ..small()
        }
        .layout(limits())
        .is_err());
    }
}
