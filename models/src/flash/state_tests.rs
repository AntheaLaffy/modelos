// SPDX-License-Identifier: MIT
//! The checkpoint schema is checked once where the Image bytes enter; the
//! readers and region walks then agree on one geometry.
extern crate std;
use super::*;
use std::vec::Vec;

const GDN_LAYERS: u32 = 2;
const QSA_LAYERS: u32 = 2;
const INDEX_WIDTH: u32 = 4;
const INDEX_BLOCK: u32 = 8;
const LOGICAL_PAGES: u32 = 3;

struct Built {
    words: Vec<u64>,
    len: usize,
}

impl Built {
    fn bytes(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.words.as_ptr().cast(), self.len) }
    }
    fn bytes_mut(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.words.as_mut_ptr().cast(), self.len) }
    }
    fn header(&mut self) -> &mut Schema {
        unsafe { &mut *self.words.as_mut_ptr().cast::<Schema>() }
    }
}

fn put<T: Copy>(image: &mut Built, offset: usize, value: T) {
    unsafe { ptr::write(image.bytes_mut().as_mut_ptr().add(offset).cast::<T>(), value) };
}

fn wire(layer: u32, page_map_offset: u32) -> WireQ8 {
    let base = 0x1000_0000 * (layer as u64 + 1);
    WireQ8 {
        key: base,
        value: base + 0x1_0000,
        key_scale: base + 0x2_0000,
        value_scale: base + 0x3_0000,
        pooled: base + 0x4_0000,
        page_map_offset,
        logical_pages: LOGICAL_PAGES,
        physical_slots: 2,
        page_size: 64,
        kv_heads: 2,
        head_dim: 32,
        index_width: INDEX_WIDTH,
        index_block: INDEX_BLOCK,
        pooled_rows: 5,
        layer,
        page_table_va: base + 0x5_0000,
    }
}

/// Two GDN layers, two QSA layers and three positional pools (the last is the
/// drafter's), all declared inside one Image.
fn image() -> Built {
    let header = size_of::<Schema>();
    let qsa_offset = header;
    let positional_offset = qsa_offset + QSA_LAYERS as usize * size_of::<Qsa>();
    let page_map_offset = positional_offset + 3 * size_of::<WireQ8>();
    let page_map_bytes = 3 * LOGICAL_PAGES as usize * 4;
    let total = page_map_offset + page_map_bytes;
    let mut image = Built { words: std::vec![0u64; total.div_ceil(8)], len: total };
    *image.header() = Schema {
        magic: *b"MOSCKPT1",
        version: 2,
        header_bytes: header as u32,
        context: 8192,
        gdn: 0x9000_0000,
        gdn_layer_bytes: 0x100,
        ple: 0xa000_0000,
        ple_bytes: 0x40,
        gdn_layers: GDN_LAYERS,
        qsa_count: QSA_LAYERS,
        index_width: INDEX_WIDTH,
        index_block: INDEX_BLOCK,
        qsa_offset: qsa_offset as u32,
        positional_count: 3,
        positional_offset: positional_offset as u32,
        page_map_bytes: page_map_bytes as u32,
        page_map_offset: page_map_offset as u32,
        bytes: total as u32,
    };
    for layer in 0..QSA_LAYERS {
        let base = 0xb000_0000 + layer as u64 * 0x1000;
        put(
            &mut image,
            qsa_offset + layer as usize * size_of::<Qsa>(),
            Qsa {
                tail: base,
                dead: base + 0x100,
                block_position: base + 0x200,
                pooled: base + 0x300,
                max_cells: 16,
                pooled_rows: 5,
            },
        );
    }
    for layer in 0..3u32 {
        let map = page_map_offset as u32 + layer * LOGICAL_PAGES * 4;
        put(&mut image, positional_offset + layer as usize * size_of::<WireQ8>(), wire(layer, map));
    }
    image
}

#[test]
fn header_damage_is_rejected_at_the_boundary() {
    let good = image();
    assert!(ple_history(good.bytes()).is_ok());
    for damage in [
        |h: &mut Schema| h.magic[0] = b'X',
        |h: &mut Schema| h.version = 3,
        |h: &mut Schema| h.header_bytes += 8,
        |h: &mut Schema| h.bytes = h.header_bytes - 1,
        |h: &mut Schema| h.bytes += 8,
        |h: &mut Schema| h.qsa_offset = h.header_bytes - 8,
        |h: &mut Schema| h.qsa_offset += 4,
        |h: &mut Schema| h.qsa_count = u32::MAX,
        |h: &mut Schema| h.positional_offset = h.bytes,
        |h: &mut Schema| h.page_map_bytes = h.bytes,
        |h: &mut Schema| h.page_map_offset += 2,
    ] {
        let mut image = image();
        damage(image.header());
        assert!(matches!(ple_history(image.bytes()), Err(Error::Invalid)));
    }
    let short = &good.bytes()[..size_of::<Schema>() - 1];
    assert!(matches!(ple_history(short), Err(Error::Invalid)));
}

#[test]
fn gdn_and_ple_extents_come_from_the_header() {
    let image = image();
    assert_eq!(ple_history(image.bytes()).unwrap(), (0xa000_0000, 0x40));
    assert_eq!(gdn_layer(image.bytes(), 0).unwrap(), (0x9000_0000, 0x100));
    assert_eq!(gdn_layer(image.bytes(), 1).unwrap(), (0x9000_0100, 0x100));
    let mut huge = image;
    huge.header().gdn = u64::MAX;
    assert!(matches!(gdn_layer(huge.bytes(), 1), Err(Error::Invalid)));
}

#[test]
fn qsa_layer_and_draft_pool_read_their_own_records() {
    let image = image();
    for layer in 0..QSA_LAYERS {
        let q = qsa_layer(image.bytes(), layer).unwrap();
        assert_eq!(q.running.tail, 0xb000_0000 + layer as u64 * 0x1000);
        assert_eq!(q.pool.layer, layer);
        assert_eq!(q.pool.key, 0x1000_0000 * (layer as u64 + 1));
        assert_eq!(q.pool.logical_pages, LOGICAL_PAGES);
        assert_eq!((q.context, q.index_width, q.index_block), (8192, INDEX_WIDTH, INDEX_BLOCK));
        let offset = size_of::<Schema>()
            + QSA_LAYERS as usize * size_of::<Qsa>()
            + 3 * size_of::<WireQ8>()
            + layer as usize * LOGICAL_PAGES as usize * 4;
        assert_eq!(q.pool.page_table as usize - image.bytes().as_ptr() as usize, offset);
    }
    assert_eq!(draft_pool(image.bytes()).unwrap().layer, QSA_LAYERS);
    assert!(matches!(qsa_layer(image.bytes(), 3), Err(Error::Invalid)));
}

#[test]
fn a_page_map_outside_the_declared_area_is_rejected() {
    let mut image = image();
    let record = size_of::<Schema>() + QSA_LAYERS as usize * size_of::<Qsa>();
    let map = image.header().page_map_offset;
    // Starts before the area, then runs past its end.
    put(&mut image, record, wire(0, map - 4));
    assert!(matches!(qsa_layer(image.bytes(), 0), Err(Error::Invalid)));
    let end = map + image.header().page_map_bytes;
    put(&mut image, record, wire(0, end - 4));
    assert!(matches!(qsa_layer(image.bytes(), 0), Err(Error::Invalid)));
    put(&mut image, record, wire(0, map));
    assert!(qsa_layer(image.bytes(), 0).is_ok());
    // Other records are unaffected by the damaged one.
    assert!(qsa_layer(image.bytes(), 1).is_ok());
}

#[test]
fn running_regions_pack_back_to_back_and_query_without_output() {
    let image = image();
    let (count, bytes) = running_regions(image.bytes(), 0, &mut []).unwrap();
    assert_eq!(count, QSA_LAYERS * 3 + 2);
    let row = INDEX_WIDTH as u64 * 4;
    let per_layer = (INDEX_BLOCK as u64 - 1) * row + row + 4;
    assert_eq!(bytes, 0x100 * GDN_LAYERS as u64 + 0x40 + per_layer * QSA_LAYERS as u64);
    let mut regions = std::vec![Region::default(); count as usize];
    assert_eq!(running_regions(image.bytes(), 64, &mut regions).unwrap(), (count, bytes));
    let mut offset = 0;
    for region in &regions {
        assert_eq!(region.offset, offset);
        offset += region.bytes;
    }
    assert_eq!(offset, bytes);
    assert_eq!((regions[0].address, regions[0].role), (0x9000_0000, 0));
    assert_eq!((regions[1].address, regions[1].role), (0xa000_0000, 1));
    assert_eq!((regions[2].role, regions[3].role, regions[4].role), (2, 3, 4));
    // The dead row mirrors the pooled row for the token's block.
    assert_eq!(regions[3].mirror, 0xb000_0300 + (64 / INDEX_BLOCK as u64) * row);
    assert_eq!(regions[5].layer, 1);
    assert!(matches!(
        running_regions(image.bytes(), 0, &mut regions[..count as usize - 1]),
        Err(Error::Capacity)
    ));
}

#[test]
fn access_regions_are_counted_visited_and_found_by_range() {
    let image = image();
    let count = access_region_count(image.bytes()).unwrap();
    let mut seen = Vec::new();
    assert_eq!(
        visit_access_regions(image.bytes(), |i, r| {
            seen.push((i, r));
            Ok(())
        })
        .unwrap(),
        count
    );
    assert_eq!(seen.len(), count);
    assert!(seen.iter().enumerate().all(|(n, (i, r))| *i == n && r.bytes != 0));
    // 2 GDN + (PLE + 3 per QSA layer) + 6 per positional pool.
    assert_eq!(count, 2 + 1 + 3 * QSA_LAYERS as usize + 6 * 3);
    assert!(seen.iter().take(2).enumerate().all(|(n, (_, r))| r.layer == n as u32));
    assert!(seen[2..9].iter().all(|(_, r)| r.mirror == 0));
    assert_eq!(seen[9].1.role, 5);
    assert_eq!(seen[9].1.bytes, 64 * 2 * 32 * 2);

    let (index, region) = access_region_index(image.bytes(), 0x9000_0100 + 0x10, 0x20).unwrap().unwrap();
    assert_eq!((index, region.layer), (1, 1));
    assert!(access_region_index(image.bytes(), 0x9000_0100 + 0xf0, 0x20).unwrap().is_none());
    assert!(access_region_index(image.bytes(), 0x10, 4).unwrap().is_none());
}

#[test]
fn a_visitor_error_stops_the_walk() {
    let image = image();
    let mut calls = 0;
    let result = visit_access_regions(image.bytes(), |_, _| {
        calls += 1;
        if calls == 3 {
            Err(Error::Capacity)
        } else {
            Ok(())
        }
    });
    assert!(matches!(result, Err(Error::Capacity)));
    assert_eq!(calls, 3);
}

#[test]
fn unaligned_or_missing_storage_is_rejected() {
    let image = image();
    assert!(storage(core::ptr::null::<u64>(), 0).is_ok());
    assert!(storage(core::ptr::null::<u64>(), 1).is_err());
    assert!(storage(image.bytes().as_ptr().wrapping_add(1).cast::<u64>(), 1).is_err());
    assert!(storage(image.bytes().as_ptr().cast::<u64>(), u64::MAX).is_err());
    assert!(add(u64::MAX, 1).is_err() && mul(u64::MAX, 2).is_err());
    // An Image that starts off 8-byte alignment is refused as a whole.
    let mut shifted = std::vec![0u8; image.len + 8];
    let start = (8 - shifted.as_ptr() as usize % 8) % 8 + 1;
    shifted[start..start + image.len].copy_from_slice(image.bytes());
    assert!(matches!(ple_history(&shifted[start..start + image.len]), Err(Error::Invalid)));
}
