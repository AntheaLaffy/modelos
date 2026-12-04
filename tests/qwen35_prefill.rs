// SPDX-License-Identifier: MIT
//! Actual original prefill entry ABI and MMU views; no GPU/data execution.
#[path = "../tools/native_input.rs"]
pub mod source_input;
use self::source_input::InputHeader;
use modelos_core::gpu::{program::Recipe, Cubin};
use modelos_core::memory::state::transfer::MappedRange;
#[path = "support/hybrid_input.rs"]
mod hybrid_input;
#[allow(dead_code)]
#[path = "../tools/arch/recipe.rs"]
mod recipe;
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
    args: Vec<i64>,
}
impl Case {
    fn launch(&self, recipe: &Recipe<'_>, stage: usize, operands: &[MappedRange<'_>]) -> modelos_core::gpu::program::Launch<128> {
        let names = ["prefill_convolution", "prefill_gating", "prefill_l2", "prefill_cumsum",
            "prefill_kkt", "prefill_recompute", "prefill_state", "prefill_output", "prefill_norm"];
        let addresses: Vec<_> = operands.iter().map(|v| v.address()).collect();
        recipe.launch_frame(recipe.entry(names[stage].as_bytes()).unwrap(), &self.args, &addresses).unwrap()
    }
}
fn input() -> Vec<Case> {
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
    // Specialization constants, witnessed shape, and nine resource pairs.
    p = &p[(14 + 4 + 18) * 4..];
    let cases = (0..9)
        .map(|stage| {
            let n = word(&mut p);
            let views = (0..n).map(|_| (wide(&mut p), wide(&mut p))).collect();
            let grid = core::array::from_fn(|_| word(&mut p));
            let block = core::array::from_fn(|_| word(&mut p));
            let shared = word(&mut p);
            let n = word(&mut p) as usize;
            let parameters = p[..n].to_vec();
            let offsets: &[usize] = match stage {
                0 => &[56], 1 => &[48], 2 => &[16,20], 3 => &[32],
                4 => &[48], 5 => &[72], 6 => &[64,92], 7 => &[64,68],
                8 => &[40,52,60,64], _ => unreachable!(),
            };
            let args = grid.into_iter().chain(block).chain([shared]).map(i64::from)
                .chain(offsets.iter().map(|&at| i64::from(u32::from_le_bytes(parameters[at..at+4].try_into().unwrap())))).collect();
            p = &p[n..];
            Case {
                views,
                grid,
                block,
                shared,
                parameters,
                args,
            }
        })
        .collect();
    assert!(p.is_empty());
    cases
}
#[test]
fn nine_original_parallel_prefill_entries_reconstruct_the_witnessed_abi() {
    let cases = input();
    let matrix = recipe::matrix();
    let recipe = Recipe::parse(&matrix).unwrap();
    let mut owner = support::Owner::new();
    let all: Vec<_> = cases.iter().flat_map(|c| c.views.iter().copied()).collect();
    let maps = views::captured_maps(&mut owner, &all);
    let mut bytes = 0;
    for (stage, c) in cases.into_iter().enumerate() {
        let operands = views::capture_views(&maps, &c.views);
        let call = c.launch(&recipe, stage, &operands);
        assert_eq!(
            (call.grid, call.block, call.shared),
            (c.grid, c.block, c.shared)
        );
        assert_eq!(&call.parameters[..call.bytes], c.parameters);
        bytes += call.bytes;
    }
    println!("original_GDN_prefill_entries=9 parameter_bytes={bytes} ABI_differences=0 token_rows=125 sequences=1 chunks=2; actual Mapping/EMULATED visibility/data, no GPU");
    for m in maps {
        owner.retire(m);
    }
}
#[test]
fn sixteen_live_sequences_use_dynamic_shapes_with_the_same_original_kernels() {
    let (page, directory, schema) = hybrid_input::input();
    let header = source_input::InputHeader::parse(&page, u64::from_le_bytes(page[16..24].try_into().unwrap())).unwrap();
    let schema = modelos_models::qwen3_5::image::Schema::parse(&schema, header.bind(&directory).unwrap()).unwrap();
    let (matrix, ports) = recipe::record(Some((&schema, &recipe::hybrid::specialization::Source::parse(&hybrid_input::source()).unwrap())), None);
    let recipe = Recipe::parse(&matrix).unwrap();
    let mut owner = support::Owner::new();
    let map = owner.map(0x400000000, 1 << 30);
    let operands: Vec<_> = ports.iter().find(|(name, _)| name.starts_with(b"gdn_prompt")).unwrap().1.iter().map(|_| map.virtual_address()).collect();
    let mut name = b"gdn_prompt".to_vec(); name.extend(2048u32.to_le_bytes());
    let mut kernels = 0;
    recipe.stage(&name, 170, |name| Ok(match name {
        b"prompt.tokens" => 2048, b"prompt.sequences" => 16,
        b"prompt.chunks" => 32, b"prompt.maximum" => 128,
        b"zero_bytes" => 4096, _ => map.virtual_address() as i64,
    }), &operands, &mut |step, _| {
        if let modelos_core::gpu::program::Step::Kernel { role, grid, .. } = step {
            assert!(!grid.contains(&0)); kernels += 1;
            let op = u32::from_le_bytes(role[4..].try_into().unwrap());
            if op == modelos_models::qwen3_5::Op::PrefillConvolution as u32 { assert_eq!(grid[0], 16); }
            if op == modelos_models::qwen3_5::Op::PrefillCumsum as u32 { assert_eq!(grid[0], 32); }
        }
        Ok(())
    }).unwrap();
    assert_eq!(kernels, 17);
    owner.retire(map);
}
#[test]
#[ignore = "actual retained original modules; metadata only, no GPU"]
fn original_prefill_cubins_admit_the_same_parameter_extents() {
    let cases = input();
    let paths: Vec<_> = include_str!("fixtures/qwen35-prefill-modules.txt")
        .lines()
        .map(|l| l.split_once('\t').unwrap())
        .collect();
    let matrix = recipe::matrix();
    let recipe = Recipe::parse(&matrix).unwrap();
    let mut owner = support::Owner::new();
    let all: Vec<_> = cases.iter().flat_map(|c| c.views.iter().copied()).collect();
    let maps = views::captured_maps(&mut owner, &all);
    for ((stage, c), (path, entry)) in cases.into_iter().enumerate().zip(paths) {
        let raw = std::fs::read(path).unwrap();
        let e = { let c = Cubin::parse(&raw).unwrap(); modelos_core::gpu::entry::requirements(c, c.kernel(entry).unwrap(), c.image_bytes().unwrap()) }.unwrap();
        let operands = views::capture_views(&maps, &c.views);
        let call = c.launch(&recipe, stage, &operands);
        assert_eq!(e.parameter_bytes as usize, call.bytes);
    }
    for m in maps {
        owner.retire(m);
    }
}
