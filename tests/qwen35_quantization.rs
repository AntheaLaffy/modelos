// SPDX-License-Identifier: MIT
//! Source quantizer packets and real Mapping bounds; no device arithmetic.
#[path = "../tools/native_input.rs"]
pub mod source_input;
use self::source_input::InputHeader;
use modelos_core::gpu::{Error, Result};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::gpu::program::{Launch, Recipe};
#[path = "support/hybrid_input.rs"]
mod hybrid_input;
#[allow(dead_code)]
#[path = "../tools/arch/recipe.rs"]
mod recipe;
fn matrix() -> modelos_core::gpu::program::Recipe<'static> {
    static BYTES: std::sync::LazyLock<Vec<u8>> = std::sync::LazyLock::new(recipe::matrix);
    modelos_core::gpu::program::Recipe::parse(&BYTES).unwrap()
}
#[path = "support/gpu_program.rs"]
mod support;
#[path = "support/capture_views.rs"]
mod views;
#[derive(Clone)]
struct Fixture {
    kind: u32,
    b: u32,
    m: u32,
    k: u32,
    pk: u32,
    layout: u32,
    silu: bool,
    experts: u32,
    grid: [u32; 3],
    block: [u32; 3],
    shared: u32,
    views: Vec<(u64, u64)>,
    parameters: Vec<u8>,
}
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
fn fixture(mut p: &[u8]) -> Fixture {
    let kind = word(&mut p);
    let b = word(&mut p);
    let m = word(&mut p);
    let k = word(&mut p);
    let pk = word(&mut p);
    let layout = word(&mut p);
    let silu = word(&mut p) != 0;
    let experts = word(&mut p);
    let grid = core::array::from_fn(|_| word(&mut p));
    let block = core::array::from_fn(|_| word(&mut p));
    let shared = word(&mut p);
    let bytes = word(&mut p) as usize;
    let views = (0..5).map(|_| (wide(&mut p), wide(&mut p))).collect();
    assert_eq!(p.len(), bytes);
    Fixture {
        kind,
        b,
        m,
        k,
        pk,
        layout,
        silu,
        experts,
        grid,
        block,
        shared,
        views,
        parameters: p.to_vec(),
    }
}
fn bank() -> Vec<Fixture> {
    let data = std::fs::read(
        std::env::var_os("MODELOS_FP4_QUANTIZATION").expect("original FP4 quantizer bank"),
    )
    .unwrap();
    assert_eq!(&data[..8], b"MOSFP4Q1");
    let mut p = &data[8..];
    let count = word(&mut p);
    let f = (0..count)
        .map(|_| {
            let n = word(&mut p) as usize;
            let f = fixture(&p[..n]);
            p = &p[n..];
            f
        })
        .collect();
    assert!(p.is_empty());
    f
}
impl Fixture {
    fn build(&self, v: &[MappedRange<'_>]) -> Result<Launch<96>> {
        let mut addresses: Vec<_> = v.iter().map(|v| v.address()).collect();
        if self.views[1].1 == 0 { addresses[1] = 0; }
        let mut args: Vec<_> = self.grid.into_iter().chain(self.block).chain([self.shared]).map(i64::from).collect();
        let name = if self.kind == 0 {
            args.extend([self.b,self.m,self.k,self.pk,self.layout].map(i64::from));
            addresses.truncate(4);
            b"fp4_quant".as_slice()
        } else {
            args.extend([self.m,self.k,u32::from(self.silu),self.experts].map(i64::from));
            b"fp4_silu_quant".as_slice()
        };
        matrix().launch_frame(matrix().entry(name)?, &args, &addresses)
    }
    fn mapped_views(&self) -> Vec<(u64, u64)> {
        // Null source arguments still need no runtime mapping; a harmless
        // fixture-only view lets fixed indices address the present operands.
        self.views
            .iter()
            .enumerate()
            .map(|(i, &(a, n))| {
                if n == 0 {
                    (0x700000000 + i as u64 * 4096, 4)
                } else {
                    (a, n)
                }
            })
            .collect()
    }
}
#[test]
#[ignore = "set MODELOS_FP4_QUANTIZATION to the original source bank; run with --include-ignored"]
fn all_original_quantizers_match_parameter_bytes_and_launch_dimensions() {
    let f = bank();
    assert!(!f.is_empty());
    let mut bytes = 0;
    for f in &f {
        let mut owner = support::Owner::new();
        let rv = f.mapped_views();
        let maps = views::captured_maps(&mut owner, &rv);
        let v = views::capture_views(&maps, &rv);
        let call = f.build(&v).unwrap();
        assert_eq!(&call.parameters[..call.bytes], f.parameters);
        assert_eq!(call.grid, f.grid);
        assert_eq!(call.block, f.block);
        assert_eq!(call.shared, f.shared);
        bytes += call.bytes;
    }
    println!(
        "original FP4 quantizers={} parameter_bytes={bytes} differences=0",
        f.len()
    );
}
#[test]
#[ignore = "set MODELOS_FP4_QUANTIZATION to the original source bank; run with --include-ignored"]
fn sixteen_rows_keep_packed_output_and_padded_scale_arguments() {
    let mut f = bank().into_iter().find(|f| f.kind == 0).unwrap();
    f.m = 16;
    // Force distinct source and padded column extents. Padding-only scale
    // rows stay physical, while packed output has precisely 16 real rows.
    f.pk = f.k + 16;
    let sizes = [
        16 * f.k as u64 * 2,
        4,
        16 * f.pk as u64 / 2,
        128 * ((f.pk as u64 + 63) / 64 * 4),
        4,
    ];
    let rv: Vec<_> = sizes
        .iter()
        .enumerate()
        .map(|(i, &n)| (0x400000000 + i as u64 * (1 << 30), n))
        .collect();
    let mut owner = support::Owner::new();
    let maps = views::captured_maps(&mut owner, &rv);
    let v = views::capture_views(&maps, &rv);
    let call = f.build(&v).unwrap();
    assert_eq!(
        u32::from_le_bytes(call.parameters[4..8].try_into().unwrap()),
        16
    );

}
#[test]
#[ignore = "set MODELOS_FP4_QUANTIZATION to the original source bank; run with --include-ignored"]
fn fused_activation_retains_two_inputs_and_each_experts_mask_and_scale() {
    let mut f = bank().into_iter().find(|f| f.kind == 1).unwrap();
    assert!(f.silu);
    f.m = 32;
    f.experts = 2;
    let sizes = [
        32 * f.k as u64 * 4,
        8,
        32 * f.k as u64 / 2,
        2 * 128 * ((f.k as u64 + 63) / 64 * 4),
        8,
    ];
    let rv: Vec<_> = sizes
        .iter()
        .enumerate()
        .map(|(i, &n)| (0x400000000 + i as u64 * (1 << 30), n))
        .collect();
    let mut owner = support::Owner::new();
    let maps = views::captured_maps(&mut owner, &rv);
    let v = views::capture_views(&maps, &rv);
    assert!(f.build(&v).is_ok());

}

struct TmaCase {
    header: [u32; 16],
    views: Vec<(u64, u64)>,
    parameters: Vec<u8>,
    frame: Vec<u8>,
}
impl TmaCase {
    fn build(&self, v: &[MappedRange<'_>]) -> Result<Launch<256>> {
        let (page, directory, schema) = hybrid_input::input();
        let bytes = u64::from_le_bytes(page[16..24].try_into().unwrap());
        let header = source_input::InputHeader::parse(&page, bytes).unwrap();
        let directory = header.bind(&directory).unwrap();
        let schema = modelos_models::qwen3_5::image::Schema::parse(&schema, directory).unwrap();
        let original = recipe::hybrid::original(4, &self.frame)?;
        let index = (0..schema.templates()).find(|&i| {
            let (_, kind, raw) = schema.template_record(i).unwrap();
            kind == 4 && recipe::hybrid::original(kind, raw).unwrap().shape == original.shape
        }).unwrap();
        let matrix = recipe::hybrid(directory);
        let recipe = Recipe::parse(&matrix)?;
        let args: Vec<_> = original.patches.iter().map(|&(i, addend)| (v[i].address() + addend) as i64).collect();
        recipe.launch_frame(recipe.entry(format!("template/{index}").as_bytes())?, &args, &[])
    }
}
fn tma_cases() -> Vec<TmaCase> {
    let raw = include_bytes!("fixtures/qwen35-tma-quantization.bin");
    assert_eq!(&raw[..8], b"MOSTMQB1");
    let mut p = &raw[8..];
    let count = word(&mut p) as usize;
    let prototypes = include_bytes!("fixtures/qwen35-tma-prototypes.bin");
    assert_eq!(&prototypes[..8], b"MOSTQTB1");
    let mut t = &prototypes[8..];
    assert_eq!(word(&mut t) as usize, count);
    let cases = (0..count)
        .map(|_| {
            let n = word(&mut p) as usize;
            let mut f = &p[..n];
            p = &p[n..];
            let header = core::array::from_fn(|_| word(&mut f));
            let views = (0..4).map(|_| (wide(&mut f), wide(&mut f))).collect();
            let n = word(&mut t) as usize;
            let frame = t[..n].to_vec();
            t = &t[n..];
            TmaCase {
                header,
                views,
                parameters: f.to_vec(),
                frame,
            }
        })
        .collect();
    assert!(p.is_empty() && t.is_empty());
    cases
}
#[test]
fn tma_shape_templates_reproduce_original_quantizer_arguments() {
    let cases = tma_cases();
    assert_eq!(cases.len(), 2);
    let mut owner = support::Owner::new();
    let all: Vec<_> = cases.iter().flat_map(|c| c.views.iter().copied()).collect();
    let maps = views::captured_maps(&mut owner, &all);
    for c in cases {
        let v = views::capture_views(&maps, &c.views);
        let call = c.build(&v).unwrap();
        assert_eq!(&call.parameters[..call.bytes], c.parameters);
        assert_eq!(
            (call.grid, call.block, call.shared),
            ([128, 1, 1], [288, 1, 1], 66560)
        );
        assert_eq!(
            (c.header[12], c.header[13], c.header[14], c.header[15]),
            (256, 180, 128, 128)
        );
    }
    for m in maps {
        owner.retire(m);
    }
}
#[test]
fn tma_templates_relocate_both_input_uses_and_reject_malformed_templates() {
    for c in tma_cases() {
        assert!(matches!(recipe::hybrid::original(4, &c.frame[..319]), Err(Error::Invalid)));
        let mut long = c.frame.clone(); long.push(0);
        assert!(matches!(recipe::hybrid::original(4, &long), Err(Error::Invalid)));
        for at in [7,8] {
            let mut bad = c.frame.clone(); bad[at] ^= 1;
            assert!(matches!(recipe::hybrid::original(4, &bad), Err(Error::Invalid)));
        }
        let mut owner = support::Owner::new();
        let relocated: Vec<_> = c
            .views
            .iter()
            .enumerate()
            .map(|(i, &(_, bytes))| (0x400000000 + i as u64 * (128 << 20), bytes))
            .collect();
        let maps = views::captured_maps(&mut owner, &relocated);
        let v = views::capture_views(&maps, &relocated);
        let args: [MappedRange<'_>; 4] = v.try_into().ok().unwrap();
        let call = c.build(&args).unwrap();
        for (role, at) in [(0, 16), (1, 24), (2, 32), (3, 40), (0, 128)] {
            assert_eq!(
                &call.parameters[..call.bytes][at..at + 8],
                &args[role].address().to_le_bytes()
            );
        }
        assert_eq!(&call.parameters[..call.bytes][52..128], &[0; 76]);
        for m in maps {
            owner.retire(m);
        }
    }
}

#[test]
#[ignore = "original TMA modules; EMULATED upload/MMU/data, source ABI qualification only"]
fn original_tma_quantizer_sparse_parameters_encode_with_fresh_tensor_views() {
    use modelos_core::gpu::{
        entry,
        launch::LocalStorage,
        program::{Sequence, StagingLayout},
        Cubin,
    };
    let cases = tma_cases();
    let count = cases.len();
    assert_eq!(count, 2);
    let programs: Vec<_> = include_str!("fixtures/qwen35-tma-programs.txt")
        .lines()
        .map(|l| l.split_once('\t').unwrap())
        .collect();
    assert_eq!(programs.len(), count);
    let blobs: Vec<_> = programs
        .iter()
        .map(|(path, _)| std::fs::read(path).unwrap())
        .collect();
    let mut owner = support::Owner::new();
    let mut code = Vec::new();
    let mut loaded_modules = Vec::new();
    let mut bank_bytes = 0;
    for (i, blob) in blobs.iter().enumerate() {
        let c = Cubin::parse(blob).unwrap();
        let r = entry::requirements(c, c.kernel(programs[i].1).unwrap(), c.image_bytes().unwrap()).unwrap();
        assert_eq!((r.parameter_base, r.parameter_bytes), (896, 256));
        bank_bytes = bank_bytes.max(r.constant0_bytes);
        let parameter = c
            .kernel(programs[i].1)
            .unwrap()
            .parameters()
            .map(|p| p.unwrap())
            .find(|p| p.ordinal == 9)
            .unwrap();
        assert_eq!((parameter.offset, parameter.bytes), (128, 128));
        let mapping = owner.map(
            0x800000000 + i as u64 * (32 << 20),
            c.image_bytes().unwrap() as u64,
        );
        let mut loaded = vec![0; c.image_bytes().unwrap()];
        c.load_with(&mut loaded, mapping.virtual_address(), |_| None)
            .unwrap();
        loaded_modules.push(loaded);
        code.push(mapping);
    }
    let layout = StagingLayout::for_launches(bank_bytes, 2, 2, 0).unwrap();
    let descriptors = owner.map(0xa00000000, layout.descriptors as u64);
    let constants = owner.map(0x900000000, 8192);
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
        modelos_core::gpu::program::RelocationSlot::initialize(&mut relocation_slots), &[], None, None,
    );
    let mut tensors = Vec::new();
    for (i, c) in cases.iter().enumerate() {
        let mut bank = vec![0; bank_bytes];
        let mut operands = Vec::new();
        let base = tensors.len();
        for (role, (_, bytes)) in c.views.iter().enumerate() {
            let map = owner.map(0x1000000000 + (i * 4 + role) as u64 * (128 << 20), *bytes);
            tensors.push(map);
        }
        for m in &tensors[base..] {
            operands.push(MappedRange::new(m, 0, m.bytes()));
        }
        let call = c.build(&operands).unwrap();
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
            );
            modelos_core::image::modules::Entry::after_module_upload(&support::module_info(source, payload), &code[i], &mut bank, constants.virtual_address() + i as u64 * 4096, &windows)
        }
        .unwrap();
        sequence.kernel(binding.resources(), binding.template(), &call.parameters[..call.bytes], call.grid, call.block, call.shared, None, None).unwrap();
    }
    let result = sequence.finish_template().map(|program| program.recording).unwrap();
    assert_eq!((result.kernels, result.roots, result.copies), (2, 1, 0));
    assert_eq!(&stage[896 + 52..1024], &[0; 76]);
    assert_eq!(&stage[1024..1032], &0x1000000000u64.to_le_bytes());
    println!("original_TMA_quantizers=2 parameter_bytes=512 semantic_bytes=360 alignment_holes=152 common_sequence_bytes={} push_words={} roots={}; original modules/CB0 encoding, EMULATED upload/data/MMU/tails, no native TMA qualification",result.bytes,result.words,result.roots);
    for m in tensors {
        owner.retire(m);
    }
    owner.retire(signal);
    owner.retire(local_map);
    owner.retire(constants);
    owner.retire(descriptors);
    for m in code {
        owner.retire(m);
    }
}
#[test]
fn fp4_frames_place_their_words_and_pointers() {
    let recipe = matrix();
    let word = |p: &[u8], at: usize| u32::from_le_bytes(p[at..at + 4].try_into().unwrap());
    let wide = |p: &[u8], at: usize| u64::from_le_bytes(p[at..at + 8].try_into().unwrap());
    let l = recipe.launch_frame::<{modelos_core::gpu::program::MAX_PARAMETERS}>(recipe.entry(b"fp4_quant").unwrap(), &[32,1,1,256,1,1,0,1,16,5120,5136,2], &[0x1000, 0, 0x3000, 0x4000]).unwrap();
    assert_eq!(l.bytes, 52);
    assert_eq!([0, 4, 8, 12, 48].map(|at| word(&l.parameters, at)), [1, 16, 5120, 5136, 2]);
    assert_eq!([16, 24, 32, 40].map(|at| wide(&l.parameters, at)), [0x1000, 0, 0x3000, 0x4000]);
    let l = recipe.launch_frame::<{modelos_core::gpu::program::MAX_PARAMETERS}>(recipe.entry(b"fp4_silu_quant").unwrap(), &[64,1,1,256,1,1,0,32,17408,1,2], &[0x1000, 0x2000, 0x3000, 0x4000, 0x5000]).unwrap();
    assert_eq!(l.bytes, 56);
    assert_eq!([0, 4, 52].map(|at| word(&l.parameters, at)), [32, 17408, 2]);
    assert_eq!([8, 16, 24, 32, 40].map(|at| wide(&l.parameters, at)), [0x1000, 0x2000, 0x3000, 0x4000, 0x5000]);
    assert_eq!(l.parameters[48], 1);
}
