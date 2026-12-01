// SPDX-License-Identifier: MIT
//! The weights part is parsed once at its boundary; its indexed readers stay
//! inside the tables the header declares.
extern crate std;
use super::*;
use std::vec::Vec;

const LAYERS: u32 = 2;
const ROLES: u32 = 3;
const GLOBALS: u32 = 5;

fn bytes_of<T: Copy>(value: &T) -> &[u8] {
    unsafe { core::slice::from_raw_parts((value as *const T).cast(), size_of::<T>()) }
}

fn geometry() -> Geometry {
    let mut g: Geometry = unsafe { core::mem::zeroed() };
    g.layers = LAYERS;
    g.n = 64;
    g.hk = 4;
    g.s = 8;
    g.zv = 16;
    g.idx_top_k = 5;
    g.attention_interval = 4;
    g
}

fn weight(data: u64, native: u64, ne0: u32) -> Weight {
    Weight { data, native, ne0, ne1: 1, kind: 24, reserved: 0 }
}

/// A whole weights part of the given version and flags with a distinct
/// value in every record, so a reader that lands on the wrong one shows.
fn part(version: u32, flags: u32) -> Vec<u8> {
    let mut body = Vec::new();
    let base = size_of::<Header>() as u32;
    let geometry_at = base;
    body.extend_from_slice(bytes_of(&geometry()));
    let tensor_at = base + body.len() as u32;
    for i in 0..LAYERS * ROLES {
        body.extend_from_slice(bytes_of(&weight(0x100 + u64::from(i), 0, 10 + i)));
    }
    let global_at = base + body.len() as u32;
    for i in 0..GLOBALS {
        body.extend_from_slice(bytes_of(&weight(0x200 + u64::from(i), 0x300, 20 + i)));
    }
    let source_at = base + body.len() as u32;
    body.extend_from_slice(bytes_of(&WeightSource { layer: 1, role: 2, key: [7; 16] }));
    let block_at = base + body.len() as u32;
    for i in 0..2 {
        body.extend_from_slice(bytes_of(&Block { kind: 8, elements: 32, bytes: 34 + i }));
    }
    let state = base + body.len() as u32;
    body.extend_from_slice(&[0; size_of::<StateOperands>()]);
    body.extend_from_slice(&[0xab; 16]);
    if version == 6 {
        body.extend_from_slice(&[0; 8]);
    }
    let header = Header {
        magic: *b"MOSWGT01",
        version,
        header: base,
        bytes: u64::from(base) + body.len() as u64,
        layers: LAYERS,
        roles: ROLES,
        globals: GLOBALS,
        sources: 1,
        blocks: 2,
        flags,
        geometry: geometry_at,
        tensor_at,
        global_at,
        source_at,
        block_at,
        state,
    };
    let mut data = bytes_of(&header).to_vec();
    data.extend_from_slice(&body);
    data
}

#[test]
fn a_damaged_header_or_geometry_is_refused_at_the_boundary() {
    let good = part(3, 0);
    assert!(parse(&good).is_ok());
    assert!(matches!(parse(&good[..size_of::<Header>() - 1]), Err(Error::Invalid)));
    assert!(matches!(parse(&good[..good.len() - 1]), Err(Error::Invalid)));
    let mut bad = good.clone();
    bad[0] ^= 1;
    assert!(matches!(parse(&bad), Err(Error::Invalid)));
    for version in [0, 2, 7] {
        assert!(matches!(parse(&part(version, 0)), Err(Error::Invalid)));
    }
    let mut bad = good.clone();
    bad[12] ^= 1; // header size
    assert!(matches!(parse(&bad), Err(Error::Invalid)));
    let geometry_at = size_of::<Header>();
    for field in [0, 4 * 5, 4 * 18] {
        // layers, hk and attention_interval
        let mut bad = good.clone();
        bad[geometry_at + field..geometry_at + field + 4].fill(0);
        assert!(matches!(parse(&bad), Err(Error::Invalid)), "field at {field}");
    }
}

#[test]
fn tables_read_back_by_layer_and_role_and_stop_at_their_declared_counts() {
    let data = part(3, 0);
    let w = parse(&data).unwrap();
    assert_eq!((w.roles(), w.globals(), w.sources(), w.blocks()), (ROLES, GLOBALS, 1, 2));
    // Layer-major: layer 1 role 2 is the sixth record.
    assert_eq!(w.tensor(1, 2).unwrap().data, 0x105);
    assert_eq!(w.tensor(0, 1).unwrap().ne0, 11);
    assert!(matches!(w.tensor(LAYERS, 0), Err(Error::Invalid)));
    assert!(matches!(w.tensor(0, ROLES), Err(Error::Invalid)));
    assert_eq!(w.global(4).unwrap().data, 0x204);
    assert!(w.global(4).unwrap().has_native());
    assert!(matches!(w.global(GLOBALS), Err(Error::Invalid)));
    let source = w.source(0).unwrap();
    assert_eq!((source.layer, source.role, source.key), (1, 2, [7; 16]));
    assert!(matches!(w.source(1), Err(Error::Invalid)));
    assert_eq!(w.block(1).unwrap().bytes, 35);
    assert!(matches!(w.block(2), Err(Error::Invalid)));
    assert_eq!(w.geometry().unwrap().n, 64);
}

#[test]
fn a_table_that_runs_past_the_part_is_refused_when_read() {
    let mut data = part(3, 0);
    let at = 52; // tensor_at in the header
    let past = (data.len() as u32 - 8).to_le_bytes();
    data[at..at + 4].copy_from_slice(&past);
    let w = parse(&data).unwrap();
    assert!(matches!(w.tensor(1, 2), Err(Error::Invalid)));
}

#[test]
fn geometry_derives_its_channels_selection_capacity_and_attention_layers() {
    let g = geometry();
    assert_eq!(g.channels(), Some(4 * 8 * 2 + 16));
    assert_eq!(g.index_capacity(), Some(8));
    let qsa: Vec<u32> = (0..8).filter(|&layer| g.is_qsa(layer)).collect();
    assert_eq!(qsa, [3, 7]);
    let mut wide = g;
    wide.hk = u32::MAX;
    assert_eq!(wide.channels(), None);
    wide.idx_top_k = u32::MAX;
    assert_eq!(wide.index_capacity(), None);
}

#[test]
fn drafter_options_and_the_rotary_table_follow_the_version_and_flags() {
    assert!(parse(&part(3, 7)).unwrap().draft_options().is_none());
    assert!(parse(&part(3, 0)).unwrap().rotary_table().is_none());
    let v4_data = part(4, 1);
    let v4 = parse(&v4_data).unwrap();
    let options = v4.draft_options().unwrap();
    assert!(options.hidden_per_stream && !options.rotate_cache);
    assert!(v4.rotary_table().is_none());
    assert!(parse(&part(5, 0)).unwrap().draft_options().is_none());
    let v5_data = part(5, 6);
    let v5 = parse(&v5_data).unwrap();
    assert!(!v5.draft_options().unwrap().hidden_per_stream);
    assert!(v5.draft_options().unwrap().rotate_cache);
    assert_eq!(v5.rotary_table().unwrap(), &[0xab; 16]);
    assert!(!v5.is_relative());
    let v6_data = part(6, 8);
    let v6 = parse(&v6_data).unwrap();
    assert!(v6.is_relative());
    assert_eq!(v6.rotary_table().unwrap(), &[0xab; 16]);
    assert!(parse(&part(6, 0)).unwrap().rotary_table().is_none());
}

#[test]
fn the_head_globals_sit_after_the_four_main_ones_or_after_the_drafter_block() {
    use crate::flash::native_head::Tensor;
    let plain = part(3, 0);
    // Five globals cannot hold the three head views after four main ones.
    assert!(matches!(parse(&plain).unwrap().head_global(Tensor::Full), Err(Error::Invalid)));
    let drafter = part(4, 0);
    assert!(matches!(parse(&drafter).unwrap().head_global(Tensor::Full), Err(Error::Invalid)));
    // Only the first drafter global fits among five.
    assert_eq!(parse(&drafter).unwrap().draft_global(0).unwrap(), 4);
    assert!(matches!(parse(&drafter).unwrap().draft_global(1), Err(Error::Invalid)));
    assert!(matches!(parse(&drafter).unwrap().draft_global(29), Err(Error::Invalid)));
    assert!(matches!(parse(&plain).unwrap().draft_global(0), Err(Error::Invalid)));
    assert!(matches!(parse(&plain).unwrap().draft_experts(), Err(Error::Invalid)));
}

#[test]
fn a_relative_weight_without_a_bound_mapping_has_no_address() {
    let mut data = part(6, 0);
    let w = parse(&data).unwrap();
    let at = w.header.tensor_at as usize + 28; // reserved of tensor 0
    data[at..at + 4].copy_from_slice(&0x0001_0001u32.to_le_bytes());
    let w = parse(&data).unwrap();
    let t = w.tensor(0, 0).unwrap();
    assert_eq!((t.data, t.native), (0, 0));
    assert!(t.has_data() && t.has_native());
}
