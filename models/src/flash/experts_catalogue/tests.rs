// SPDX-License-Identifier: MIT
//! Profile ordering and actual activation cache metadata, with no device math.
use super::*;
extern crate std;
#[path = "../../../../tests/support/gpu_program.rs"]
mod support;
#[test]
fn native_cache_factory_binds_profile_sources_and_actual_chunk_addresses() {
    std::thread::Builder::new()
        .stack_size(8 << 20)
        .spawn(move || {
            use modelos_core::{image, model::Factory};
            let mut input =
                crate::flash::runtime::tests::physical_parts().expect("Workspace Flash parts");
            let source = super::super::Model::parse(&input).unwrap();
            let data = source.image().part(image::Part::Experts).unwrap().unwrap();
            let at = data.as_ptr() as usize - input.as_ptr() as usize;
            let mut header: Header = unsafe { record(data, 0) }.unwrap();
            let ranked = std::vec![header.layers * header.experts - 1, 1, header.experts];
            let mut ranks = std::vec![0; (header.layers * header.experts) as usize];
            for (rank, &entry) in ranked.iter().enumerate() {
                ranks[entry as usize] = rank as u32 + 1;
            }
            drop(source);
            // Only the in-memory host fixture changes. Preserve every actual
            // format/source key; remove captured backing and supply three ranks.
            header.version = 2;
            unsafe {
                input
                    .as_mut_ptr()
                    .add(at)
                    .cast::<Header>()
                    .write_unaligned(header);
            }
            for entry in 0..header.layers * header.experts {
                let offset = at + header.initial as usize + entry as usize * size_of::<Initial>();
                let original: Initial = unsafe { record(&input, offset as u64) }.unwrap();
                let mut initial: Initial = unsafe { core::mem::zeroed() };
                initial.bytes = original.bytes;
                initial.slot = -1;
                initial.preferred = ranks[entry as usize];
                unsafe {
                    input
                        .as_mut_ptr()
                        .add(offset)
                        .cast::<Initial>()
                        .write_unaligned(initial);
                }
            }
            let model = super::super::Model::parse(&input).unwrap();
            let factory = &crate::activation::FACTORY;
            let layout = factory.graph_layout(model.image()).unwrap();
            let mut context = std::boxed::Box::<crate::activation::FlashContext<'_>>::new_uninit();
            let bound = unsafe {
                factory.bind_graph(
                    model.image(),
                    core::slice::from_raw_parts_mut(context.as_mut_ptr().cast(), layout.size()),
                )
            }
            .unwrap();
            let cold = bound.cache().unwrap();
            assert_eq!((cold.va, cold.slots),
                (0, ranked.len().min(crate::activation::MAX_CACHE_SLOTS) as u32));
            assert!(!bound.cache_ram());
            let mut mappings = std::vec::Vec::new();
            let mut chunks = std::vec::Vec::new();
            let mut owner = support::Owner::new();
            while let Some(mut chunk) = bound.cache_chunk(chunks.len()).unwrap() {
                let mapping = owner.map(
                    0xee00000000 + (chunks.len() as u64) * (1 << 30),
                    chunk.bytes,
                );
                chunk.offset = mapping.virtual_address() - 0xee00000000;
                chunks.push(chunk);
                mappings.push(mapping);
            }
            for (slot, entry) in ranked.into_iter().take(3).enumerate() {
                let layer = entry / header.experts;
                let f = model.experts().format(layer).unwrap();
                let keys: [[u8; 16]; 3] = unsafe { record(model.experts().data,
                    u64::from(header.keys) + u64::from(layer) * 48) }.unwrap();
                let expected = core::array::from_fn(|i| {
                    let object = model.sources().find(&keys[i]).unwrap().unwrap();
                    let bytes = if i < 2 { f.up } else { f.bytes - f.down };
                    CachePart { logical: object.logical + u64::from(entry % header.experts) * bytes,
                        bytes, destination: if i < 2 { i as u64 * f.up } else { f.down } }
                });
                let mut parts = [modelos_core::model::CachePart::default(); 3];
                assert_eq!(bound.cache_parts(slot as u32, &mut parts).unwrap(), 3);
                assert_eq!(parts, expected);
                assert_eq!(model.expert_parts(layer, entry % header.experts).unwrap(), expected);
            }
            bound.bind_cache(0xee00000000, &chunks).unwrap();
            assert_eq!(bound.cache().unwrap().va, mappings[0].virtual_address());
            for (i, chunk) in chunks.iter().enumerate() {
                assert_eq!(bound.cache_chunk(i).unwrap(), Some(*chunk));
                let mut end = chunk.offset;
                for slot in chunk.first..chunk.first + chunk.slots {
                    let offset = bound.cache_slot_offset(slot).unwrap();
                    let mut parts = [modelos_core::model::CachePart::default(); 3];
                    bound.cache_parts(slot, &mut parts).unwrap();
                    let bytes = parts.iter().map(|p| p.destination + p.bytes).max().unwrap();
                    assert!(offset >= end + 512 && offset + bytes + 512 <= chunk.offset + chunk.bytes);
                    end = offset + bytes;
                    assert_eq!(
                        bound.cache().unwrap().va + chunk.offset,
                        mappings[i].virtual_address()
                    );
                }
            }
            drop(unsafe { context.assume_init() });
            for mapping in mappings {
                owner.retire(mapping);
            }
            drop(model);
            input[at + header.keys as usize..at + header.keys as usize + 16].fill(0xff);
            assert!(super::super::Model::parse(&input).is_err());
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn native_cache_candidates_follow_original_ranks_without_claiming_residency() {
    let data = ranked_bytes(&[0, 2, 0, 3, 0, 1]);
    let experts = ranked_catalogue(&data, 2, 3);
    assert!(experts.disk_initialization());
    let mut slots = [9; 6];
    assert_eq!(experts.cache_slots(&mut slots).unwrap(), 3);
    assert_eq!(slots, [5, 1, 3, u32::MAX, u32::MAX, u32::MAX]);
    assert_eq!(experts.cache_slots(&mut slots[..2]).unwrap(), 2);
    assert_eq!(slots[..2], [5, 1]);
    for layer in 0..2 {
        for expert in 0..3 {
            let initial = experts.initial(layer, expert).unwrap();
            assert_eq!((initial.slot, initial.flags, initial.gpu_va), (-1, 0, 0));
        }
    }
    let empty = std::vec![0u8; data.len()];
    let unprofiled = Experts {
        data: &empty,
        header: experts.header,
        layers: Vec::new(),
    };
    assert_eq!(unprofiled.cache_slots(&mut slots).unwrap(), 0);
    assert_eq!(slots, [u32::MAX; 6]);
    let mut captured = ranked_bytes(&[0, 2, 0, 3, 0, 1]);
    for (index, slot) in [-1, 0, -1, 2, -1, 1].into_iter().enumerate() {
        let at = index * size_of::<Initial>();
        captured[at..at + 4].copy_from_slice(&(if slot < 0 { 1u32 } else { 2u32 }).to_le_bytes());
        captured[at + 12..at + 16].copy_from_slice(&i32::to_le_bytes(slot));
    }
    let captured = ranked_catalogue(&captured, 2, 3);
    assert!(!captured.disk_initialization());
    assert_eq!(captured.cache_slots(&mut slots).unwrap(), 3);
    assert_eq!(slots, [1, 5, 3, u32::MAX, u32::MAX, u32::MAX]);
}

fn ranked_bytes(ranks: &[u32]) -> std::vec::Vec<u8> {
    let mut data = std::vec![0u8; ranks.len() * size_of::<Initial>()];
    for (index, &rank) in ranks.iter().enumerate() {
        let mut initial: Initial = unsafe { core::mem::zeroed() };
        initial.slot = -1;
        initial.preferred = rank;
        unsafe {
            data.as_mut_ptr()
                .add(index * size_of::<Initial>())
                .cast::<Initial>()
                .write_unaligned(initial);
        }
    }
    data
}

fn ranked_catalogue(data: &[u8], layers: u32, experts: u32) -> Experts<'_> {
    Experts {
        data,
        layers: Vec::new(),
        header: Header {
            magic: *b"MOSEXPR1",
            version: 2,
            header: 0,
            bytes: data.len() as u64,
            layers,
            experts,
            formats: 0,
            pcie: 0,
            initial: 0,
            keys: 0,
            ple: [0; 16],
        },
    }
}

#[test]
fn ram_complement_preserves_rank_and_excludes_only_filled_keys() {
    let data = ranked_bytes(&[6, 4, 2, 5, 1, 3]);
    let experts = ranked_catalogue(&data, 2, 3);
    let mut out = [99; 9];
    // Initial records remain disk-only. Actual fills, not candidate slots,
    // remove keys; duplicates and unused sentinels name no extra expert.
    assert_eq!(
        experts.profile_complement(&[4, 4, 2, u32::MAX], &mut out),
        Ok(4)
    );
    assert_eq!(
        out,
        [5, 1, 3, 0, u32::MAX, u32::MAX, u32::MAX, u32::MAX, u32::MAX]
    );
    assert_eq!(experts.profile_complement(&[], &mut out), Ok(6));
    assert_eq!(&out[..6], &[4, 2, 5, 1, 3, 0]);
    assert_eq!(
        experts.profile_complement(&[0, 1, 2, 3, 4, 5], &mut out),
        Ok(0)
    );
    assert!(out.iter().all(|&key| key == u32::MAX));
    let sparse = ranked_bytes(&[0, 2, 0, 4, 1, 0]);
    assert_eq!(ranked_catalogue(&sparse, 2, 3)
        .profile_complement(&[0, 3, 4, 4, 6, u32::MAX], &mut out), Ok(1));
    assert_eq!(out, [1, u32::MAX, u32::MAX, u32::MAX, u32::MAX, u32::MAX, u32::MAX, u32::MAX, u32::MAX]);
    let mut short = [99; 5];
    assert_eq!(
        experts.profile_complement(&[], &mut short),
        Err(Error::Capacity)
    );
    assert_eq!(
        short, [99; 5],
        "short metadata never truncates the ranked complement"
    );
    let empty = ranked_bytes(&[0; 6]);
    assert_eq!(
        ranked_catalogue(&empty, 2, 3).profile_complement(&[], &mut out),
        Ok(0)
    );
    assert!(out.iter().all(|&key| key == u32::MAX));
}

fn catalogue(bytes: u64) -> std::vec::Vec<u8> {
    let head = size_of::<Header>();
    let pcie = head + size_of::<Format>();
    let initial = (pcie + 4 + 7) & !7;
    let keys = initial + size_of::<Initial>();
    let mut data = std::vec![0u8; keys + 48];
    let header = Header {
        magic: *b"MOSEXPR1",
        version: 2,
        header: head as u32,
        bytes: data.len() as u64,
        layers: 1,
        experts: 1,
        formats: head as u32,
        pcie: pcie as u32,
        initial: initial as u32,
        keys: keys as u32,
        ple: [0; 16],
    };
    let mut format: Format = unsafe { core::mem::zeroed() };
    (format.up, format.down, format.bytes) = (4, 8, bytes);
    unsafe {
        data.as_mut_ptr().cast::<Header>().write_unaligned(header);
        data.as_mut_ptr().add(head).cast::<Format>().write_unaligned(format);
    }
    data
}

#[test]
fn format_fields_do_not_restrict_catalogue_record_parsing() {
    assert!(Experts::parse(&catalogue(12)).is_ok());
    assert!(Experts::parse(&catalogue(8)).is_ok());
    let mut data = catalogue(12);
    let mut h: Header = unsafe { record(&data, 0) }.unwrap();
    h.pcie = 0;
    h.keys = 0;
    unsafe { data.as_mut_ptr().cast::<Header>().write_unaligned(h); }
    assert!(Experts::parse(&data).is_ok());
}

#[test]
fn ram_complement_includes_ranks_past_the_gpu_candidate_table() {
    let keys = 48 * 512;
    let ranks: std::vec::Vec<_> = (1..=keys).rev().collect();
    let data = ranked_bytes(&ranks);
    let experts = ranked_catalogue(&data, 48, 512);
    let resident: std::vec::Vec<_> = (keys - crate::activation::MAX_CACHE_SLOTS as u32..keys)
        .rev()
        .collect();
    let mut out = std::vec![99; keys as usize];
    let count = experts.profile_complement(&resident, &mut out).unwrap();
    assert_eq!(count, keys as usize - resident.len());
    let expected: std::vec::Vec<_> = (0..count as u32).rev().collect();
    assert_eq!(&out[..count as usize], expected);
    assert!(out[count as usize..].iter().all(|&key| key == u32::MAX));
}

#[test]
fn every_catalogue_record_array_stays_within_the_input() {
    for section in 0..4 {
        let mut data = catalogue(12);
        let mut h: Header = unsafe { record(&data, 0) }.unwrap();
        let offset = data.len() as u32 - 1;
        match section {
            0 => h.formats = offset,
            1 => h.pcie = offset,
            2 => h.initial = offset,
            _ => h.keys = offset,
        }
        unsafe { data.as_mut_ptr().cast::<Header>().write_unaligned(h); }
        assert!(matches!(Experts::parse(&data), Err(Error::Invalid)));
    }
    let mut data = catalogue(12);
    let mut h: Header = unsafe { record(&data, 0) }.unwrap();
    h.layers = u32::MAX;
    h.experts = u32::MAX;
    unsafe { data.as_mut_ptr().cast::<Header>().write_unaligned(h); }
    assert!(matches!(Experts::parse(&data), Err(Error::Invalid)));
}
