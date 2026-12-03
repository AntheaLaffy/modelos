// SPDX-License-Identifier: MIT
//! Original TMA frame and driver-header metadata, never kernel arithmetic.
use modelos_core::memory::state::transfer::MappedRange;
#[path = "support/original_recipe.rs"]
mod original_recipe;
#[path = "support/gpu_program.rs"]
mod support;
#[path = "support/capture_views.rs"]
mod views;
struct Case {
    frame: Vec<u8>,
    views: Vec<(u64, u64)>,
    parameters: Vec<u8>,
}
fn cases() -> Vec<Case> {
    let mut p: &[u8] = include_bytes!("fixtures/qwen35-nvjet.bin");
    assert_eq!(&p[..8], b"MOSNVJB1");
    p = &p[8..];
    fn word(p: &mut &[u8]) -> u32 {
        let v = u32::from_le_bytes(p[..4].try_into().unwrap());
        *p = &p[4..];
        v
    }
    fn wide(p: &mut &[u8]) -> u64 {
        let v = u64::from_le_bytes(p[..8].try_into().unwrap());
        *p = &p[8..];
        v
    }
    let n = word(&mut p);
    let result = (0..n)
        .map(|_| {
            let n = word(&mut p) as usize;
            let frame = p[..n].to_vec();
            p = &p[n..];
            let views = (0..5).map(|_| (wide(&mut p), wide(&mut p))).collect();
            let parameters = p[..640].to_vec();
            p = &p[640..];
            Case {
                frame,
                views,
                parameters,
            }
        })
        .collect();
    assert!(p.is_empty());
    result
}
#[test]
fn five_original_nvjet_projections_rebind_all_live_tensors() {
    let cases = cases();
    assert_eq!(cases.len(), 5);
    let mut owner = support::Owner::new();
    let all: Vec<_> = cases.iter().flat_map(|c| c.views.iter().copied()).collect();
    let maps = views::captured_maps(&mut owner, &all);
    let mut bytes = 0;
    for c in cases {
        let operands = views::capture_views(&maps, &c.views);
        let call = original_recipe::launch(3, &c.frame, &operands.iter().map(|v| v.address()).collect::<Vec<_>>()).unwrap();
        let mut expected = c.parameters;
        expected[512..560].fill(0);
        expected[576..584].fill(0);
        expected[600..].fill(0);
        assert_eq!(&call.parameters[..call.bytes], expected);
        assert_eq!(call.grid, core::array::from_fn(|i| u32::from_le_bytes(c.frame[32+4*i..36+4*i].try_into().unwrap())));
        assert_eq!(call.block, [64, 2, 1]);
        bytes += call.bytes;
    }
    println!("original_nvjet_projections=5 parameter_bytes={bytes} live_ABI_differences=0; dead workspace/padding zeroed, actual Mapping/EMULATED data, no native GPU");
    for m in maps {
        owner.retire(m);
    }
}
#[test]
fn exact_shape_templates_bind_new_views_and_reject_pointer_bearing_prototypes() {
    let c = cases().remove(0);
    let mut owner = support::Owner::new();
    let map = owner.map(0x400000000, 1 << 30);
    let views: [MappedRange<'_>; 5] = core::array::from_fn(|i| {
        MappedRange::new(&map, i as u64 * (128 << 20), 128 << 20)
    });
    let call = original_recipe::launch(3, &c.frame, &views.map(|v| v.address())).unwrap();
    for (role, at) in [
        (0, 72),
        (0, 192),
        (1, 64),
        (1, 128),
        (2, 80),
        (2, 88),
        (3, 584),
        (4, 592),
    ] {
        assert_eq!(
            &call.parameters[at..at + 8],
            views[role].address().to_le_bytes()
        );
    }
    assert_eq!(&call.parameters[512..560], &[0; 48]);
    owner.retire(map);
}
#[test]
#[ignore = "actual original modules, EMULATED upload/data/MMU visibility; no GPU"]
fn original_nvjet_calls_encode_through_the_common_sequence_with_fresh_cb0_bases() {
    use modelos_core::gpu::{
        entry,
        launch::LocalStorage,
        program::{Sequence, StagingLayout},
        Cubin,
    };
    let cases = cases();
    let mut owner = support::Owner::new();
    let all: Vec<_> = cases.iter().flat_map(|c| c.views.iter().copied()).collect();
    let maps = views::captured_maps(&mut owner, &all);
    let programs: Vec<_> = include_str!("fixtures/qwen35-nvjet-programs.txt")
        .lines()
        .map(|l| l.split_once('\t').unwrap())
        .collect();
    assert_eq!(programs.len(), cases.len());
    let blobs: Vec<_> = programs
        .iter()
        .map(|(path, _)| std::fs::read(path).unwrap())
        .collect();
    let mut code = Vec::new();
    let mut originals = Vec::new();
    for (i, blob) in blobs.iter().enumerate() {
        let c = Cubin::parse(blob).unwrap();
        let m = owner.map(
            0x800000000 + i as u64 * (2 << 20),
            c.image_bytes().unwrap() as u64,
        );
        let mut loaded = vec![0; c.image_bytes().unwrap()];
        c.load_with(&mut loaded, m.virtual_address(), |_| None)
            .unwrap();
        code.push(m);
        originals.push(loaded);
    }
    let layout = StagingLayout::for_launches(1536, 5, 5, 0).unwrap();
    let descriptors = owner.map(0xa00000000, layout.descriptors as u64);
    let constants = owner.map(0x900000000, 5 * 2048);
    let local_map = owner.map(0xb00000000, LocalStorage::requirements(16, 512).unwrap().1);
    let local = LocalStorage {
        address: local_map.virtual_address(),
        bytes: local_map.bytes(),
        bytes_per_thread: 16,
        tpc_slots: 512,
    };
    let signal = owner.map(0xc00000000, 4096);
    let windows = entry::DriverWindows {
        shared: 0xd00000000,
        local: 0xe00000000,
    };
    let mut stage = vec![0; layout.descriptors];
    let mut push = vec![0; layout.push_words];
    let mut relocation_slots = vec![core::mem::MaybeUninit::uninit(); layout.relocation_slots()];
    let mut sequence = Sequence::new(
        &mut stage, descriptors.virtual_address(), &mut push,
        &windows, &local, signal.virtual_address(), 91, true,
        modelos_core::gpu::program::RelocationSlot::initialize(&mut relocation_slots), &[],
    );
    for (i, c) in cases.iter().enumerate() {
        let mut bank = vec![0; 1536];
        // Only the fixture's upload, data and MMU visibility are EMULATED.
        // Original CUBIN loading, argument binding and common encoding are real.
        let binding = unsafe {
            let source = modelos_core::image::Program {
                role: programs[i].1.as_bytes(),
                entry: programs[i].1.as_bytes(),
                offset: 0,
                bytes: blobs[i].len() as u64,
                max_sequences: 0,
                dynamic_shared: 0,
                function_only: false,
                origin: None,
            };
            let payload = modelos_core::image::ProgramPayload::new(
                modelos_core::image::FileRange { offset: 0, bytes: source.bytes }, &blobs[i],
            ).unwrap();
            modelos_core::image::modules::Entry::after_module_upload(
                source,
                payload,
                &code[i],
                &mut bank,
                constants.virtual_address() + i as u64 * 2048,
                &windows,
            )
        }
        .unwrap();
        let operands = views::capture_views(&maps, &c.views);
        let call = original_recipe::launch(3, &c.frame, &operands.iter().map(|v| v.address()).collect::<Vec<_>>()).unwrap();
        binding.launch(&mut sequence, &call.parameters[..call.bytes], call.grid, call.block, call.shared, None).unwrap();
    }
    let recording = sequence.finish().unwrap();
    assert_eq!(
        (recording.kernels, recording.roots, recording.copies),
        (5, 1, 0)
    );
    for (i, c) in cases.iter().enumerate() {
        let at = i * 2048;
        let va = descriptors.virtual_address() + at as u64;
        assert_eq!(&stage[at + 0x110..at + 0x118], va.to_le_bytes());
        assert_eq!(&stage[at + 0x400..at + 0x408], c.views[1].0.to_le_bytes());
        assert_eq!(&stage[at + 0x440..at + 0x448], c.views[0].0.to_le_bytes());
    }
    println!("original_nvjet_calls=5 common_sequence_bytes={} push_words={} roots={} CB0_self_relocations=5; original loaded modules/arguments, EMULATED upload/data/fences, no GPU",recording.bytes,recording.words,recording.roots);
    owner.retire(signal);
    owner.retire(local_map);
    owner.retire(constants);
    owner.retire(descriptors);
    for m in code {
        owner.retire(m);
    }
    for m in maps {
        owner.retire(m);
    }
}
