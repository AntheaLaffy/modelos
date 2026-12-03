// SPDX-License-Identifier: MIT
//! Original materialization ABI witnesses; actual MMU metadata, no GPU math.
use modelos_core::gpu::{program::Recipe, Cubin, Error};
use modelos_core::memory::state::transfer::MappedRange;
#[allow(dead_code)]
#[path = "../tools/arch/recipe.rs"]
mod recipe;
#[path = "support/gpu_program.rs"]
mod support;
#[path = "support/capture_views.rs"]
mod views;
struct Case {
    tokens: u32,
    token_tile: u32,
    heads: u32,
    strides: [u32; 6],
    views: Vec<(u64, u64)>,
    grid: [u32; 3],
    block: [u32; 3],
    shared: u32,
    parameters: Vec<u8>,
}
fn cases() -> Vec<Case> {
    let mut p: &[u8] = include_bytes!("fixtures/qwen35-prefill-qkv.bin");
    assert_eq!(&p[..8], b"MOSQKV01");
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
    let mut result = Vec::new();
    for _ in 0..n {
        let tokens = word(&mut p);
        let key_heads = word(&mut p);
        let value_heads = word(&mut p);
        let _dimension = word(&mut p);
        let token_tile = word(&mut p);
        let _resources = [word(&mut p), word(&mut p)];
        let strides = core::array::from_fn(|_| word(&mut p));
        let views = (0..6).map(|_| (wide(&mut p), wide(&mut p))).collect();
        let grid = core::array::from_fn(|_| word(&mut p));
        let block = core::array::from_fn(|_| word(&mut p));
        let shared = word(&mut p);
        let n = word(&mut p) as usize;
        let parameters = p[..n].to_vec();
        p = &p[n..];
        result.push(Case {
            tokens,
            token_tile,
            heads: key_heads + value_heads,
            strides,
            views,
            grid,
            block,
            shared,
            parameters,
        });
    }
    assert!(p.is_empty());
    result
}
impl Case {
    fn launch(&self, recipe: &Recipe<'_>, tokens: u32, operands: &[MappedRange<'_>]) -> modelos_core::gpu::program::Launch<96> {
        let args: Vec<_> = [tokens.div_ceil(self.token_tile),self.heads,1].into_iter()
            .chain(self.block).chain([self.shared,tokens]).chain(self.strides).map(i64::from).collect();
        let addresses: Vec<_> = operands.iter().map(|v| v.address()).collect();
        recipe.launch_frame(recipe.entry(b"prefill_qkv").unwrap(), &args, &addresses).unwrap()
    }
}
#[test]
fn materialization_reconstructs_both_original_prompt_geometries() {
    let cases = cases();
    let matrix = recipe::matrix();
    let recipe = Recipe::parse(&matrix).unwrap();
    let mut owner = support::Owner::new();
    let all: Vec<_> = cases.iter().flat_map(|c| c.views.iter().copied()).collect();
    let maps = views::captured_maps(&mut owner, &all);
    let mut bytes = 0;
    for c in cases {
        let operands = views::capture_views(&maps, &c.views);
        let call = c.launch(&recipe, c.tokens, &operands);
        assert_eq!(
            (call.grid, call.block, call.shared),
            (c.grid, c.block, c.shared)
        );
        assert_eq!(&call.parameters[..call.bytes], c.parameters);
        bytes += call.bytes;
    }
    println!("original_QKV_prepare_shapes=128,2048 parameter_bytes={bytes} ABI_differences=0; actual Mapping/EMULATED visibility, no native GPU");
    for m in maps {
        owner.retire(m);
    }
}
#[test]
fn relocated_views_replace_every_source_pointer() {
    let c = cases().remove(0);
    let matrix = recipe::matrix();
    let mut owner = support::Owner::new();
    let map = owner.map(0x400000000, 512 << 20);
    let operands: [MappedRange<'_>; 6] =
        core::array::from_fn(|i| MappedRange::new(&map, i as u64 * (64 << 20), 64 << 20));
    let call = c.launch(&Recipe::parse(&matrix).unwrap(), 2048, &operands);
    assert_eq!(call.grid, [128, 64, 1]);
    for (i, v) in operands.iter().enumerate() {
        assert_eq!(
            &call.parameters[..call.bytes][i * 8..i * 8 + 8],
            v.address().to_le_bytes()
        );
    }
    assert_eq!(&call.parameters[..call.bytes][76..], &[0; 20]);
    owner.retire(map);
}
#[test]
#[ignore = "retained original module metadata, no CUDA"]
fn original_materialization_module_passes_the_same_entry_reader() {
    let row = include_str!("fixtures/qwen35-prefill-qkv-module.txt").trim();
    let (path, name) = row.split_once('\t').unwrap();
    let raw = std::fs::read(path).unwrap();
    let r = { let c = Cubin::parse(&raw).unwrap(); modelos_core::gpu::entry::requirements(c, c.kernel(name).unwrap(), c.image_bytes().unwrap()) }.unwrap();
    assert_eq!(r.parameter_bytes, 96);
    assert_eq!(r.local_bytes, 0);
}
#[test]
#[ignore = "retained original nvjet modules; common ELF metadata only"]
fn original_unlinked_global_info_resolves_only_an_unambiguous_symbol_table() {
    use modelos_core::gpu::entry;
    fn word(b: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
    }
    for row in include_str!("fixtures/qwen35-prefill-nvjet-modules.txt").lines() {
        let (path, name) = row.split_once('\t').unwrap();
        let raw = std::fs::read(path).unwrap();
        let cubin = Cubin::parse(&raw).unwrap();
        let original = entry::requirements(cubin, cubin.kernel(name).unwrap(), cubin.image_bytes().unwrap()).unwrap();
        assert_eq!(
            (
                original.registers,
                original.parameter_base,
                original.parameter_bytes
            ),
            (255, 896, 640)
        );
        let mut bank = vec![0; original.constant0_bytes];
        let windows = entry::DriverWindows {
            shared: 0x700000000,
            local: 0x800000000,
        };
        let prepared =
            entry::template(cubin.kernel(name).unwrap(), &original, 0x400000000, 0x500000000, &mut bank, &windows).unwrap();
        assert_eq!(&bank[0x110..0x118], &0x500000000u64.to_le_bytes());
        let args = vec![0; 640];
        let rebound = entry::rebind(&prepared, 0x600000000, &mut bank, &args, &windows);
        assert_eq!(
            &bank[0x110..0x118],
            &rebound.constants[0].address.to_le_bytes()
        );
        assert_eq!(&bank[0x348..0x350], &(0x600000000u64 + 896).to_le_bytes());
        let headers = u64::from_le_bytes(raw[40..48].try_into().unwrap()) as usize;
        let count = u16::from_le_bytes(raw[60..62].try_into().unwrap()) as usize;
        let global = headers + cubin.find(".nv.info").unwrap().index * 64;
        assert_eq!(word(&raw, global + 40), 0);
        let table = (0..count)
            .find(|i| word(&raw, headers + i * 64 + 4) == 2)
            .unwrap();
        let mut linked = raw.clone();
        linked[global + 40..global + 44].copy_from_slice(&(table as u32).to_le_bytes());
        let explicit = { let c = Cubin::parse(&linked).unwrap(); entry::requirements(c, c.kernel(name).unwrap(), c.image_bytes().unwrap()) }.unwrap();
        assert_eq!(
            (
                explicit.registers,
                explicit.local_bytes,
                explicit.parameter_bytes
            ),
            (
                original.registers,
                original.local_bytes,
                original.parameter_bytes
            )
        );
        linked[global + 40..global + 44].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(
            { let c = Cubin::parse(&linked).unwrap(); c.kernel(name).and_then(|k| entry::requirements(c, k, c.image_bytes().unwrap())) }.err(),
            Some(Error::Unsupported)
        );
        // An absent link cannot choose between two index scopes. Duplicate the
        // original header in memory only; no source/module/image copy on disk.
        let mut ambiguous = raw.clone();
        let at = (raw.len() + 7) & !7;
        ambiguous.resize(at, 0);
        ambiguous.extend_from_slice(&raw[headers..headers + count * 64]);
        ambiguous.extend_from_slice(&raw[headers + table * 64..headers + (table + 1) * 64]);
        ambiguous[40..48].copy_from_slice(&(at as u64).to_le_bytes());
        ambiguous[60..62].copy_from_slice(&((count + 1) as u16).to_le_bytes());
        assert_eq!(
            { let c = Cubin::parse(&ambiguous).unwrap(); c.kernel(name).and_then(|k| entry::requirements(c, k, c.image_bytes().unwrap())) }.err(),
            Some(Error::Unsupported)
        );
    }
}
