// SPDX-License-Identifier: MIT
//! Actual original prefill entry ABI and MMU views; no GPU/data execution.
use modelos_core::gpu::{Cubin, Error};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_models::qwen3_5::prefill::{Resources, Shape, Specialization, STAGES};
#[path = "support/gpu_program.rs"]
mod support;
#[path = "support/capture_views.rs"]
mod views;
struct Case {
    views: Vec<(u64, u64)>,
    grid: [u32; 3],
    block: [u32; 3],
    shared: u32,
    parameters: Vec<u8>,
}
fn input() -> (Specialization, Shape, Vec<Case>) {
    let mut p: &[u8] = include_bytes!("fixtures/qwen35-prefill.bin");
    assert_eq!(&p[..8], b"MOSGDP01");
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
    let c: [u32; 14] = core::array::from_fn(|_| word(&mut p));
    let shape = Shape {
        tokens: word(&mut p),
        sequences: word(&mut p),
        chunks: word(&mut p),
        maximum: word(&mut p),
    };
    let resources = core::array::from_fn(|_| Resources {
        threads: word(&mut p),
        shared: word(&mut p),
    });
    let spec = Specialization {
        key_heads: c[0],
        value_heads: c[1],
        key_dim: c[2],
        value_dim: c[3],
        conv_width: c[4],
        state_slots: c[5],
        conv_tokens: c[6],
        conv_features: c[7],
        gating_heads: c[8],
        l2_rows: c[9],
        chunk: c[10],
        norm_rows: c[11],
        epsilon_bits: c[12],
        scale_bits: c[13],
        resources,
    };
    let cases = (0..9)
        .map(|_| {
            let n = word(&mut p);
            let views = (0..n).map(|_| (wide(&mut p), wide(&mut p))).collect();
            let grid = core::array::from_fn(|_| word(&mut p));
            let block = core::array::from_fn(|_| word(&mut p));
            let shared = word(&mut p);
            let n = word(&mut p) as usize;
            let parameters = p[..n].to_vec();
            p = &p[n..];
            Case {
                views,
                grid,
                block,
                shared,
                parameters,
            }
        })
        .collect();
    assert!(p.is_empty());
    (spec, shape, cases)
}
#[test]
fn nine_original_parallel_prefill_entries_reconstruct_the_witnessed_abi() {
    let (spec, shape, cases) = input();
    let mut owner = support::Owner::new();
    let all: Vec<_> = cases.iter().flat_map(|c| c.views.iter().copied()).collect();
    let maps = views::captured_maps(&mut owner, &all);
    let mut bytes = 0;
    for (stage, c) in STAGES.into_iter().zip(cases) {
        let operands = views::capture_views(&maps, &c.views);
        let call = spec.build(stage, shape, &operands).unwrap();
        assert_eq!(
            (call.grid, call.block, call.shared),
            (c.grid, c.block, c.shared)
        );
        assert_eq!(call.parameters(), c.parameters);
        bytes += call.parameters().len();
        let mut short = operands.clone();
        short[0] = MappedRange::new(
            short[0].mapping(),
            short[0].address() - short[0].mapping().virtual_address(),
            1,
        )
        .unwrap();
        assert!(spec.build(stage, shape, &short).is_err());
    }
    println!("original_GDN_prefill_entries=9 parameter_bytes={bytes} ABI_differences=0 token_rows=125 sequences=1 chunks=2; actual Mapping/EMULATED visibility/data, no GPU");
    for m in maps {
        owner.retire(m);
    }
}
#[test]
fn sixteen_live_sequences_use_dynamic_shapes_with_the_same_original_kernels() {
    let (spec, _, cases) = input();
    let mut owner = support::Owner::new();
    let map = owner.map(0x400000000, 1 << 30);
    let shape = Shape {
        tokens: 2048,
        sequences: 16,
        chunks: 32,
        maximum: 128,
    };
    for (stage, c) in STAGES.into_iter().zip(cases) {
        let operands: Vec<_> = (0..c.views.len())
            .map(|i| MappedRange::new(&map, i as u64 * (64 << 20), 64 << 20).unwrap())
            .collect();
        let call = spec.build(stage, shape, &operands).unwrap();
        assert!(!call.grid.contains(&0));
        assert_eq!(
            spec.build(stage, Shape { chunks: 1, ..shape }, &operands)
                .err(),
            Some(Error::Invalid)
        );
    }
    owner.retire(map);
}
#[test]
#[ignore = "actual retained original modules; metadata only, no GPU"]
fn original_prefill_cubins_admit_the_same_parameter_extents() {
    let (spec, shape, cases) = input();
    let paths: Vec<_> = include_str!("fixtures/qwen35-prefill-modules.txt")
        .lines()
        .map(|l| l.split_once('\t').unwrap())
        .collect();
    let mut owner = support::Owner::new();
    let all: Vec<_> = cases.iter().flat_map(|c| c.views.iter().copied()).collect();
    let maps = views::captured_maps(&mut owner, &all);
    for ((stage, c), (path, entry)) in STAGES.into_iter().zip(cases).zip(paths) {
        let raw = std::fs::read(path).unwrap();
        let e = modelos_core::gpu::entry::requirements(Cubin::parse(&raw).unwrap(), entry).unwrap();
        let operands = views::capture_views(&maps, &c.views);
        let call = spec.build(stage, shape, &operands).unwrap();
        assert_eq!(e.parameter_bytes as usize, call.parameters().len());
    }
    for m in maps {
        owner.retire(m);
    }
}
