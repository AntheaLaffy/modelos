// SPDX-License-Identifier: MIT
use modelos_core::gpu::program::Step;
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::gpu::program::Recipe;
#[allow(dead_code)]
#[path = "../tools/arch/recipe.rs"]
mod recipe;
#[path = "support/hybrid_input.rs"]
mod hybrid_input;
fn frames() -> Vec<u8> {
    let (page, directory, _) = hybrid_input::input();
    let h = hybrid_input::source_input::InputHeader::parse(&page, u64::from_le_bytes(page[16..24].try_into().unwrap())).unwrap();
    recipe::hybrid(h.bind(&directory).unwrap(), &recipe::hybrid::specialization::Source::parse(&hybrid_input::source()).unwrap())
}
/// The parameters, grid, block and shared size of the embedding launch.
fn launch(w: &[u32], stride: u32, v: [MappedRange<'_>; 3]) -> (Vec<u8>, [u32; 3], [u32; 3], u32) {
    let bytes = frames();
    let mut out = None;
    let [indices, weight, output] = v;
    Recipe::parse(&bytes).unwrap().stage(b"index_select", 0, |name| Ok(match name {
        b"rows" => w[0], b"columns" => w[1], b"vocab" => w[2],
        b"blocks" => w[3], b"stride" => stride, _ => unreachable!(),
    }.into()), &[output.address(), weight.address(), indices.address()], &mut |c, _| {
        if let Step::Kernel { parameters, grid, block, shared, .. } = c {
            out = Some((parameters.to_vec(), grid, block, shared));
        }
        Ok(())
    })
    .unwrap();
    out.unwrap()
}
#[path = "support/gpu_program.rs"]
mod support;
#[path = "support/capture_views.rs"]
mod views;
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
#[test]
#[ignore = "set MODELOS_TENSOR_BINDINGS to original source bank; run with --include-ignored"]
fn original_embedding_and_silu_match_all_live_fields_and_launches() {
    let data =
        std::fs::read(std::env::var_os("MODELOS_TENSOR_BINDINGS").expect("original tensor bank"))
            .unwrap();
    assert_eq!(&data[..8], b"MOSTNS01");
    let mut p = &data[8..];
    let count = word(&mut p);
    assert!(count > 0);
    let mut bytes = 0;
    for _ in 0..count {
        let kind = word(&mut p);
        let n = word(&mut p);
        let w: Vec<_> = (0..n).map(|_| word(&mut p)).collect();
        let n = word(&mut p);
        let objects: Vec<_> = (0..n).map(|_| (wide(&mut p), wide(&mut p))).collect();
        let mut owner = support::Owner::new();
        let maps = views::captured_maps(&mut owner, &objects);
        let v = views::capture_views(&maps, &objects);
        let (args, grid, block, shared) = if kind == 1 {
            let bytes = recipe::matrix();
            let r = Recipe::parse(&bytes).unwrap();
            let c = r.launch_frame::<96>(r.entry(b"silu").unwrap(), &[w[0].into(), w[1].into()], &[v[0].address(), v[1].address()]).unwrap();
            (c.parameters[..c.bytes].to_vec(), c.grid, c.block, c.shared)
        } else {
            launch(&w, w[1], [v[0], v[1], v[2]])
        };
        let expected_grid = core::array::from_fn(|_| word(&mut p));
        let expected_block = core::array::from_fn(|_| word(&mut p));
        let expected_shared = word(&mut p);
        let n = word(&mut p) as usize;
        assert_eq!(
            (grid, block, shared),
            (expected_grid, expected_block, expected_shared)
        );
        assert_eq!(args, &p[..n]);
        p = &p[n..];
        bytes += n;
    }
    assert!(p.is_empty());
    println!("original embedding/SiLU calls={count} parameter_bytes={bytes} differences=0");
}
#[test]
fn sixteen_rows_charge_both_gate_halves_and_all_embedding_outputs() {
    let objects = [
        (0x400000000, 16 * 17408 * 4),
        (0x500000000, 16 * 17408 * 2),
        (0x600000000, 16 * 8),
        (0x700000000, 248320u64 * 5120 * 2),
        (0x800000000, 16 * 5120 * 2),
    ];
    let mut owner = support::Owner::new();
    let maps = views::captured_maps(&mut owner, &objects);
    let v = views::capture_views(&maps, &objects);
    let bytes = recipe::matrix();
    let r = Recipe::parse(&bytes).unwrap();
    assert_eq!(r.launch_frame::<96>(r.entry(b"silu").unwrap(), &[16, 17408], &[v[0].address(), v[1].address()]).unwrap().grid, [68, 1, 1]);
    let (parameters, grid, _, _) = launch(&[16, 5120, 248320, 40], 5120, [v[2], v[3], v[4]]);
    assert_eq!(grid, [40, 1, 1]);
    assert_eq!(&parameters[440..444], &16u32.to_le_bytes());

}

#[test]
fn original_index_select_row_stride_copies_only_the_int32_sample_word() {
    let mut owner = support::Owner::new();
    let map = owner.map(0x400000000, 4096);
    let indices = MappedRange::new(&map, 0, 24);
    let samples = MappedRange::new(&map, 128, 24);
    let ids = MappedRange::new(&map, 256, 12);
    let (parameters, _, _, _) = launch(&[3, 2, 3, 1], 4, [indices, samples, ids]);
    let word = |at| u32::from_le_bytes(parameters[at..at + 4].try_into().unwrap()) as usize;
    let wide = |at| u64::from_le_bytes(parameters[at..at + 8].try_into().unwrap());
    assert_eq!((wide(0), wide(216), wide(432)), (ids.address(), samples.address(), indices.address()));
    assert_eq!((word(108), word(324), word(440), word(656)), (2, 4, 3, 2));
    let source = [65537u64, 248319, 103];
    let source: Vec<u16> = source.into_iter().flat_map(|v| v.to_le_bytes().chunks_exact(2)
        .map(|b| u16::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>()).collect();
    // Follow the original TensorInfo strides. No CUDA arithmetic is emulated.
    let mut output = [0u16; 6];
    for row in 0..3 {
        for column in 0..word(656) {
            output[row * word(108) + column] = source[row * word(324) + column];
        }
    }
    assert_eq!(output, [1, 1, 0xc9ff, 3, 103, 0]);
    owner.retire(map);
}
