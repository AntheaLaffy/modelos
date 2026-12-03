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
    assert!(Shape::parse(good.bytes()).is_ok());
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
        assert!(matches!(Shape::parse(image.bytes()), Err(Error::Invalid)));
    }
    let short = &good.bytes()[..size_of::<Schema>() - 1];
    assert!(matches!(Shape::parse(short), Err(Error::Invalid)));
}

#[test]
fn gdn_and_ple_extents_come_from_the_header() {
    let image = image();
    let shape = Shape::parse(image.bytes()).unwrap();
    assert_eq!(shape.ple_history(), (0xa000_0000, 0x40));
    assert_eq!(shape.gdn_layer(0), (0x9000_0000, 0x100));
    assert_eq!(shape.gdn_layer(1), (0x9000_0100, 0x100));
}

#[test]
fn qsa_layer_and_draft_pool_read_their_own_records() {
    let image = image();
    let shape = Shape::parse(image.bytes()).unwrap();
    for layer in 0..QSA_LAYERS {
        let q = shape.qsa_layer(layer);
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
    assert_eq!(shape.draft_pool().layer, QSA_LAYERS);
}

#[test]
fn each_page_map_is_checked_against_the_file() {
    let mut image = image();
    let record = size_of::<Schema>() + QSA_LAYERS as usize * size_of::<Qsa>();
    let map = image.header().page_map_offset;
    // An aligned record may start before the header's page-map area.
    put(&mut image, record, wire(0, map - 4));
    assert!(Shape::parse(image.bytes()).is_ok());
    let end = map + image.header().page_map_bytes;
    put(&mut image, record, wire(0, end - 4));
    assert!(matches!(Shape::parse(image.bytes()), Err(Error::Invalid)));
    for offset in [map + 2, image.header().header_bytes - 4, end] {
        put(&mut image, record, wire(0, offset));
        assert!(matches!(Shape::parse(image.bytes()), Err(Error::Invalid)));
    }
}

#[test]
fn checkpoint_regions_pack_running_state_before_positional_pages() {
    let image = image();
    let shape = Shape::parse(image.bytes()).unwrap();
    let running_count = QSA_LAYERS * 3 + 2;
    let (count, bytes) = shape.checkpoint_regions(0, &mut []).unwrap();
    assert_eq!(count, running_count + 6);
    let row = INDEX_WIDTH as u64 * 4;
    let per_layer = (INDEX_BLOCK as u64 - 1) * row + row + 4;
    let running_bytes = 0x100 * GDN_LAYERS as u64 + 0x40 + per_layer * QSA_LAYERS as u64;
    assert_eq!(bytes, running_bytes + 3 * LOGICAL_PAGES as u64 * 4);
    let (count, bytes) = shape.checkpoint_regions(64, &mut []).unwrap();
    let mut regions = std::vec![Region::default(); count as usize];
    assert_eq!(shape.checkpoint_regions(64, &mut regions).unwrap(), (count, bytes));
    let mut offset = 0;
    for region in &regions {
        assert_eq!(region.offset, offset);
        offset += region.bytes;
    }
    assert_eq!(offset, bytes);
    assert_eq!(regions[running_count as usize].offset, running_bytes);
    assert_eq!((regions[0].address, regions[0].role), (0x9000_0000, 0));
    assert_eq!((regions[1].address, regions[1].role), (0xa000_0000, 1));
    assert_eq!((regions[2].role, regions[3].role, regions[4].role), (2, 3, 4));
    assert_eq!(regions[3].mirror, 0xb000_0300 + (64 / INDEX_BLOCK as u64) * row);
    assert_eq!(regions[5].layer, 1);
    assert!(matches!(
        shape.checkpoint_regions(64, &mut regions[..count as usize - 1]),
        Err(Error::Capacity)
    ));
}

#[test]
fn access_regions_are_counted_visited_and_found_by_range() {
    let image = image();
    let shape = Shape::parse(image.bytes()).unwrap();
    let count = shape.access_region_count().unwrap();
    let mut seen = Vec::new();
    assert_eq!(shape.visit_access_regions(|i, r| {
        seen.push((i, r));
        Ok(())
    }).unwrap(), count);
    assert!(seen.iter().enumerate().all(|(n, (i, r))| *i == n && r.bytes != 0));
    // 2 GDN + (PLE + 3 per QSA layer) + 6 per positional pool.
    assert_eq!(count, 2 + 1 + 3 * QSA_LAYERS as usize + 6 * 3);
    assert!(seen.iter().take(2).enumerate().all(|(n, (_, r))| r.layer == n as u32));
    assert!(seen[2..9].iter().all(|(_, r)| r.mirror == 0));
    assert_eq!(seen[9].1.role, 5);
    assert_eq!(seen[9].1.bytes, 64 * 2 * 32 * 2);

    let (index, region) = shape.access_region_index(0x9000_0100 + 0x10, 0x20, count).unwrap();
    assert_eq!((index, region.layer), (1, 1));
    assert!(shape.access_region_index(0x9000_0100 + 0xf0, 0x20, count).is_none());
    assert!(shape.access_region_index(0x10, 4, count).is_none());
    let mut calls = 0;
    let result = shape.visit_access_regions(|_, _| {
        calls += 1;
        if calls == 3 { Err(Error::Capacity) } else { Ok(()) }
    });
    assert!(matches!(result, Err(Error::Capacity)));
    assert_eq!(calls, 3);
    let mut shape = shape;
    shape.ple = 0x9000_0100;
    assert_eq!(shape.access_region_index(shape.ple, 4, count).unwrap().0, 2);
    shape.gdn_layer_bytes = 0;
    shape.ple_bytes = 0;
    shape.index_width = 0;
    let positional = [WireQ8 { physical_slots: 0, pooled: 0, logical_pages: 0, ..shape.positional[0] }];
    shape.positional = &positional;
    let count = shape.access_region_count().unwrap();
    assert_eq!(shape.visit_access_regions(|index, region| {
        assert_eq!(shape.access_region_index(region.address, region.bytes, count).unwrap().0, index);
        Ok(())
    }).unwrap(), count);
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
    assert!(matches!(Shape::parse(&shifted[start..start + image.len]), Err(Error::Invalid)));
}

#[test]
fn frozen_positional_root_restores_disjoint_writers_after_source_bank_reuse() {
    use std::collections::BTreeMap;
    let mut image = image();
    let h = unsafe { ptr::read(image.bytes().as_ptr().cast::<Schema>()) };
    let slots = [2i32, 0, 1];
    let position = 9;
    for layer in 0..h.positional_count {
        let map = h.page_map_offset + layer * LOGICAL_PAGES * 4;
        let mut w = wire(layer, map);
        w.page_size = 8;
        w.physical_slots = 3;
        put(&mut image, h.positional_offset as usize + layer as usize * size_of::<WireQ8>(), w);
        for (page, &slot) in slots.iter().enumerate() {
            put(&mut image, map as usize + page * 4, slot);
        }
    }
    let (count, bytes) = Shape::parse(image.bytes()).unwrap().checkpoint_regions(position, &mut []).unwrap();
    let mut regions = std::vec![Region::default(); count as usize];
    assert_eq!(Shape::parse(image.bytes()).unwrap().checkpoint_regions(position, &mut regions).unwrap(), (count, bytes));
    let running = QSA_LAYERS * 3 + 2;
    assert_eq!(count, running + 3 * (2 * 4 + 2));
    let full = Shape::parse(image.bytes()).unwrap().checkpoint_regions(17, &mut []).unwrap();
    assert_eq!(full.0, count, "the adjacent physical pages 0/1 form one run after page 2");
    assert!(full.1 > bytes);
    let mut memory = BTreeMap::new();
    let pattern = |address: u64| ((address >> 4) ^ address ^ (address >> 28)) as u8;
    let mut end = 0;
    for r in &regions {
        assert_eq!(r.offset, end);
        end += r.bytes;
        for n in 0..r.bytes { memory.insert(r.address + n, pattern(r.address + n)); }
    }
    assert_eq!(end, bytes);
    for layer in 0..h.positional_count {
        let q = Shape::parse(image.bytes()).unwrap().positional_record(layer);
        let rows = u64::from(q.page_size) * u64::from(q.kv_heads) * u64::from(q.head_dim);
        for (part, base) in [q.key, q.value, q.key_scale, q.value_scale].into_iter().enumerate() {
            let n = if part < 2 { rows } else { rows / 32 };
            let selected: Vec<_> = regions.iter().filter(|r| r.layer == layer && r.role == 5 + part as u32).collect();
            assert_eq!(selected.len(), 2);
            assert_eq!((selected[0].address, selected[1].address), (base + 2 * n, base));
            assert!(selected.iter().all(|r| r.bytes == n));
        }
        let table = regions.iter().find(|r| r.layer == layer && r.role == 10).unwrap();
        assert_eq!((table.address, table.bytes), (q.page_table_va, 12));
        for (page, slot) in slots.into_iter().enumerate() {
            for (i, byte) in slot.to_ne_bytes().into_iter().enumerate() {
                memory.insert(table.address + (page * 4 + i) as u64, byte);
            }
        }
    }
    // This is the existing Store payload packing. Neither source bank nor its
    // activation is needed once SAVE has fenced the frozen Snapshot Object.
    let mut saved = std::vec![0u8; bytes as usize];
    for r in &regions {
        for n in 0..r.bytes { saved[(r.offset + n) as usize] = memory[&(r.address + n)]; }
    }
    let frozen = saved.clone();
    for byte in memory.values_mut() { *byte = 0xcc; }
    const BANK: u64 = 1 << 36;
    for target in [BANK, 2 * BANK] {
        for r in &regions {
            for n in 0..r.bytes {
                let byte = saved[(r.offset + n) as usize];
                memory.insert(r.address + target + n, byte);
                if r.mirror != 0 { memory.insert(r.mirror + target + n, byte); }
            }
        }
        for r in &regions {
            for n in 0..r.bytes {
                assert_eq!(memory[&(r.address + target + n)], saved[(r.offset + n) as usize]);
            }
        }
    }
    // The private writer changes the partially committed page without touching
    // the Snapshot or the other restored writer's committed bytes.
    let q = Shape::parse(image.bytes()).unwrap().qsa_layer(0).pool;
    let next = q.key + BANK + (position % u64::from(q.page_size)) * u64::from(q.kv_heads * q.head_dim);
    let other = next + BANK;
    let before = memory[&other];
    memory.insert(next, before.wrapping_add(1));
    assert_eq!(memory[&other], before);
    assert_eq!(saved, frozen);
    assert_eq!(memory[&(next - BANK)], 0xcc);
}
