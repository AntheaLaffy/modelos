// SPDX-License-Identifier: MIT
//! Source ABI, real Mapping views and original metadata; no GPU arithmetic.
use modelos_core::gpu::program::Step;
use modelos_core::gpu::{Cubin, Error};
use modelos_core::memory::state::transfer::MappedRange;
use modelos_core::gpu::program::Recipe;
use modelos_models::qwen3_5::{gdn::Specialization, Op};
#[allow(dead_code)]
#[path = "../tools/arch/recipe.rs"]
mod recipe;
#[path = "support/hybrid_input.rs"]
mod hybrid_input;
#[path = "support/gpu_program.rs"]
mod support;

struct Fixture {
    spec: Specialization,
    rows: u32,
    views: Vec<(u64, u64)>,
    launches: Vec<([u32; 3], [u32; 3], u32, Vec<u8>)>,
}
fn fixture() -> Fixture {
    let mut raw: &[u8] = include_bytes!("fixtures/qwen35-gdn.bin");
    assert_eq!(&raw[..8], b"MOSGDN01");
    raw = &raw[8..];
    fn word(raw: &mut &[u8]) -> u32 {
        let x = u32::from_le_bytes(raw[..4].try_into().unwrap());
        *raw = &raw[4..];
        x
    }
    fn wide(raw: &mut &[u8]) -> u64 {
        let x = u64::from_le_bytes(raw[..8].try_into().unwrap());
        *raw = &raw[8..];
        x
    }
    let spec = Specialization {
        key_heads: word(&mut raw),
        value_heads: word(&mut raw),
        key_dim: word(&mut raw),
        value_dim: word(&mut raw),
        conv_width: word(&mut raw),
        state_slots: word(&mut raw),
        conv_tile: word(&mut raw),
        recurrent_value_tile: word(&mut raw),
        conv_threads: word(&mut raw),
        recurrent_threads: word(&mut raw),
        norm_threads: word(&mut raw),
        recurrent_shared: word(&mut raw),
        scale_bits: word(&mut raw),
        epsilon_bits: word(&mut raw),
    };
    let rows = word(&mut raw);
    let views = (0..17).map(|_| (wide(&mut raw), wide(&mut raw))).collect();
    let launches = (0..3)
        .map(|_| {
            let grid = core::array::from_fn(|_| word(&mut raw));
            let block = core::array::from_fn(|_| word(&mut raw));
            let shared = word(&mut raw);
            let n = word(&mut raw) as usize;
            let data = raw[..n].to_vec();
            raw = &raw[n..];
            (grid, block, shared, data)
        })
        .collect();
    assert!(raw.is_empty());
    Fixture {
        spec,
        rows,
        views,
        launches,
    }
}
#[path = "support/capture_views.rs"]
mod views;
use views::{capture_views, captured_maps};
#[test]
fn original_operand_views_reconstruct_all_three_parameter_banks() {
    let f = fixture();
    let bytes = recipe::matrix();
    let mut owner = support::Owner::new();
    let maps = captured_maps(&mut owner, &f.views);
    let views = capture_views(&maps, &f.views);
    let r = Recipe::parse(&bytes).unwrap();
    let scale = [i64::from(f.spec.scale_bits)];
    let norm = [f.spec.value_dim.into(), (f.rows * f.spec.value_heads).into(), f.spec.epsilon_bits.into()];
    for ((entry, args, slots), (grid, block, shared, parameters)) in [
        (&b"gdn_convolution"[..], &[][..], & [10, 11, 12, 13, 0, 1, 2, 6, 5][..]),
        (b"gdn_recurrence", &scale, &[10, 13, 12, 7, 8, 14, 3, 4, 5]),
        (b"gdn_norm", &norm, &[14, 15, 9, 11, 16]),
    ].into_iter().zip(&f.launches) {
        let args: Vec<_> = grid.iter().chain(block).chain([shared]).map(|v| i64::from(*v)).chain(args.iter().copied()).collect();
        let addresses: Vec<_> = slots.iter().map(|i| views[*i].address()).collect();
        let call = r.launch_frame::<96>(r.entry(entry).unwrap(), &args, &addresses).unwrap();
        assert_eq!((&call.grid, &call.block, call.shared), (grid, block, *shared));
        assert_eq!(&call.parameters[..call.bytes], parameters);
    }
}
#[test]
fn relocated_b16_uses_the_serving_recipe_and_in_place_state() {
    let f = fixture();
    let (page, directory, data) = hybrid_input::input();
    let header = modelos_core::image::NativeHeader::parse(&page, u64::from_le_bytes(page[16..24].try_into().unwrap())).unwrap();
    let schema = modelos_models::qwen3_5::image::Schema::parse(&data, header.bind(&directory).unwrap()).unwrap();
    let r = schema.recipe().unwrap();
    let mut owner = support::Owner::new();
    let map = owner.map(0x400000000, 256 << 20);
    let mut at = 0;
    let views: Vec<_> = f.views.iter().enumerate().map(|(i, &(_, bytes))| {
        let bytes = if [0, 1, 5, 10, 11, 12, 13, 14, 15, 16].contains(&i) { bytes / u64::from(f.rows) * 16 } else { bytes };
        let v = MappedRange::new(&map, at, bytes);
        at = (at + bytes + 4095) & !4095;
        v
    }).collect();
    let names: &[&[u8]] = &[b"Packed", b"GateBa", b"conv_state", b"recurrent_state", b"", b"gdn_indices", b"conv_weight", b"a_log", b"dt_bias", b"gdn_norm", b"Qkv", b"Z", b"B", b"A", b"Value", b"Normalized", b"Rstd"];
    let input = |name: &[u8]| Ok(names.iter().position(|n| *n == name).map_or(0, |i| views[i].address() as i64));
    let stage = [b"gated_delta".as_slice(), &16u32.to_le_bytes()].concat();
    let operands = [0, views[0].address(), views[1].address(), views[10].address(), views[14].address(), views[15].address(), 0, 0, views[5].address()];
    let mut calls = Vec::new();
    r.stage(&stage, 0, input, &operands, &mut |c| {
        if let Step::Kernel { role, parameters, grid, .. } = c {
            let op = u32::from_le_bytes(role[4..8].try_into().unwrap());
            if [Op::Convolution as u32, Op::Recurrence as u32, Op::GatedNorm as u32].contains(&op) {
                calls.push((op, grid, parameters.to_vec()));
            }
        }
        Ok(())
    }).unwrap();
    assert_eq!(calls.iter().map(|c| c.0).collect::<Vec<_>>(), [Op::Convolution as u32, Op::Recurrence as u32, Op::GatedNorm as u32]);
    assert_eq!(calls[0].1[0], 16);
    assert_eq!(calls[1].1[1], 16 * f.spec.value_heads);
    assert_eq!(calls[2].1[0], 16 * f.spec.value_heads);
    let p = &calls[1].2;
    let pointer = |at| u64::from_le_bytes(p[at..at + 8].try_into().unwrap());
    assert_eq!(pointer(48), views[3].address());
    assert_eq!(pointer(56), views[3].address());
    assert_eq!(&p[80..96], &[0; 16]);
    assert_eq!(pointer(0), views[10].address());
    assert_eq!(pointer(40), views[14].address());
    assert_eq!(u64::from_le_bytes(calls[2].2[8..16].try_into().unwrap()), views[15].address());
    let mut calls = 0;
    assert_eq!(r.stage(&stage, 0, input, &operands, &mut |_| {
        calls += 1;
        Err(Error::Busy)
    }), Err(Error::Busy));
    assert_eq!(calls, 1);
}

#[test]
#[ignore = "original cubins: set MODELOS_GDN_CAPTURE and run with --include-ignored"]
fn original_elf_admits_the_recorded_abi_boundaries() {
    let dir = std::path::PathBuf::from(
        std::env::var_os("MODELOS_GDN_CAPTURE").expect("original capture directory"),
    );
    let fixture = fixture();
    for ((file, name), (_, _, _, parameters)) in include_str!("fixtures/qwen35-gdn-modules.txt")
        .lines()
        .map(|line| line.split_once('\t').unwrap())
        .zip(&fixture.launches)
    {
        let module = std::fs::read(dir.join(file)).unwrap();
        let cubin = Cubin::parse(&module).unwrap();
        let kernel = cubin.kernel(name).unwrap();
        assert_eq!(kernel.parameter_bytes as usize, parameters.len());
        let expected: Vec<_> = kernel.parameters().map(|p| p.unwrap()).collect();
        assert_eq!(
            expected.len(),
            match name {
                "_fused_qkvzba_causal_conv1d_update_contiguous_kernel" => 11,
                "fused_recurrent_gated_delta_rule_packed_decode_kernel" => 12,
                _ => 14,
            }
        );
    }
}

#[test]
#[ignore = "set MODELOS_GDN_MTP_BINDINGS to original production MTP source"]
fn original_mtp_verification_uses_fresh_parameters_and_owned_temporal_state() {
    let data =
        std::fs::read(std::env::var_os("MODELOS_GDN_MTP_BINDINGS").expect("original MTP GDN bank"))
            .unwrap();
    assert_eq!(&data[..8], b"MOSMGS01");
    let mut at = 8;
    let mut word = || {
        let v = u32::from_le_bytes(data[at..at + 4].try_into().unwrap());
        at += 4;
        v
    };
    let w: Vec<_> = (0..10).map(|_| word()).collect();
    let mut wide = || {
        let v = u64::from_le_bytes(data[at..at + 8].try_into().unwrap());
        at += 8;
        v
    };
    let s: Vec<_> = (0..5).map(|_| wide()).collect();
    let objects: Vec<_> = (0..12).map(|_| (wide(), wide())).collect();
    let mut owner = support::Owner::new();
    let maps = captured_maps(&mut owner, &objects);
    let v = capture_views(&maps, &objects);
    let bytes = recipe::matrix();
    let recipe = Recipe::parse(&bytes).unwrap();
    let args: Vec<i64> = [w[0], w[3], 1, 256, 1, 1, 0, w[2], w[3], w[4], w[6], w[7], w[8], w[9]]
        .into_iter().map(i64::from).chain(s.iter().map(|v| *v as i64)).collect();
    let addresses: Vec<_> = v.iter().map(|v| v.address()).collect();
    let call = recipe.launch_frame::<192>(recipe.entry(b"gdn_mtp").unwrap(), &args, &addresses).unwrap();
    let mut word = || {
        let v = u32::from_le_bytes(data[at..at + 4].try_into().unwrap());
        at += 4;
        v
    };
    let grid = core::array::from_fn(|_| word());
    let block = core::array::from_fn(|_| word());
    let shared = word();
    let n = word() as usize;
    assert_eq!((call.grid, call.block, call.shared), (grid, block, shared));
    assert_eq!(&call.parameters[..call.bytes], &data[at..at + n]);
    assert_eq!(at + n, data.len());
    println!(
        "original MTP GDN parameter_bytes={n} differences=0; owned temporal state"
    );
}

#[test]
fn verification_keeps_each_convolution_prefix_by_lease_and_restores_before_overwrite() {
    use modelos_models::qwen3_5::{
        forward::Request,
        gdn::{ConvolutionBuffers, MtpBuffers, MtpVerification},
    };
    let f = fixture();
    let (page,directory,data) = hybrid_input::input();
    let header = modelos_core::image::NativeHeader::parse(&page, u64::from_le_bytes(page[16..24].try_into().unwrap())).unwrap();
    let schema = modelos_models::qwen3_5::image::Schema::parse(&data,header.bind(&directory).unwrap()).unwrap();
    let table = schema.compiled();
    let conv_program = table.unique(Op::Convolution).unwrap().program;
    let mtp_program = schema.mtp().gdn(&schema).unwrap().0;
    let recipe_bytes = recipe::hybrid(header.bind(&directory).unwrap());
    let recipe = Recipe::parse(&recipe_bytes).unwrap();
    let s = f.spec;
    assert_eq!((s.key_dim, s.value_dim), (128, 128));
    let mut owner = support::Owner::new();
    let map = owner.map(0x900000000, 256 << 20);
    let mut at = 0;
    let mut alloc = |bytes: u64| {
        let v = MappedRange::new(&map, at, bytes);
        at = (at + bytes + 255) & !255;
        v
    };
    let (kh, vh) = (s.key_heads as u64, s.value_heads as u64);
    let value = vh * 128;
    let channels = 2 * kh * 128 + value;
    let rows = 5;
    let cell = channels * (s.conv_width as u64 - 1) * 2;
    let packed = alloc(rows * (channels + value) * 2);
    let ba = alloc(rows * 2 * vh * 2);
    let state = alloc(s.state_slots as u64 * cell);
    let weight = alloc(channels * s.conv_width as u64 * 2);
    let indices = alloc(2 * 4);
    let qkv = alloc(rows * channels * 2);
    let z = alloc(rows * value * 2);
    let b = alloc(rows * vh * 2);
    let a = alloc(rows * vh * 2);
    let histories = alloc(s.state_slots as u64 * 3 * cell);
    let a_log = alloc(vh * 4);
    let dt = alloc(vh * 2);
    let temporal = alloc(2 * 3 * 4);
    let cu = alloc(3 * 4);
    let accepted = alloc(2 * 4);
    let recurrent = alloc(7 * value * 128 * 4);
    let norm = alloc(128 * 2);
    let output = alloc(rows * value * 2);
    // Row order deliberately differs from lease order; a previous short
    // accepted prefix must not be replaced by a later rejected candidate.
    let requests = [
        Request {
            slot: 1,
            tokens: 3,
            previous: 2,
        },
        Request {
            slot: 0,
            tokens: 2,
            previous: 1,
        },
    ];
    let mut copies = Vec::new();
    let mut copy = |source, destination| copies.push(modelos_core::gpu::program::CopyOperands { source, destination, bytes: cell as u32 });
    for q in requests { copy(histories.address() + (u64::from(q.slot) * 3 + u64::from(q.previous - 1)) * cell, state.address() + u64::from(q.slot) * cell); }
    for q in requests { for column in 0..q.tokens { copy(state.address() + u64::from(q.slot) * cell, histories.address() + (u64::from(q.slot) * 3 + u64::from(column)) * cell); } }
    for q in requests { copy(histories.address() + u64::from(q.slot) * 3 * cell, state.address() + u64::from(q.slot) * cell); }
    let verification = MtpVerification {
        requests: &requests,
        conv: ConvolutionBuffers {
            projected_qkvz: packed,
            projected_ba: ba,
            state,
            weight,
            indices,
            qkv,
            z,
            b,
            a,
        },
        copies: &copies,
        gdn: MtpBuffers {
            mixed_qkv: qkv,
            a,
            b,
            a_log,
            dt_bias: dt,
            state_indices: temporal,
            cu_seqlens: cu,
            accepted,
            state: recurrent,
            gate: z,
            norm_weight: norm,
            output,
        },
    };
    #[derive(Debug, PartialEq)]
    enum Event {
        Copy(u64, u64, u32),
        Kernel(u32, [u32; 3], Vec<u8>),
    }
    let mut events = Vec::new();
    verification
        .build(&recipe, |c| {
            events.push(match c {
                Step::Copy { source, destination, bytes } => Event::Copy(source, destination, bytes),
                Step::Kernel { role: (program, _), parameters, grid, .. } => Event::Kernel(program, grid, parameters.to_vec()),
            });
            Ok(())
        })
        .unwrap();
    assert_eq!(events.len(), 15);
    for (i, (slot, bank)) in [(1, 1), (0, 0)].into_iter().enumerate() {
        assert_eq!(events[i], Event::Copy(histories.address() + (slot * 3 + bank) * cell,
            state.address() + slot * cell, cell as u32), "all old selections must restore first");
    }
    let pointer = |p: &[u8], offset| u64::from_le_bytes(p[offset..offset + 8].try_into().unwrap());
    let mut row = 0;
    for (request, q) in requests.iter().enumerate() {
        for column in 0..q.tokens {
            match &events[2 + row * 2] {
                Event::Kernel(program, grid, p) => {
                    assert_eq!(
                        (*program, *grid),
                        (conv_program, [1, channels.div_ceil(s.conv_tile as u64) as u32, 1])
                    );
                    assert_eq!(
                        pointer(p, 32),
                        packed.address() + row as u64 * (channels + value) * 2
                    );
                    assert_eq!(pointer(p, 64), indices.address() + request as u64 * 4);
                    assert_eq!(pointer(p, 0), qkv.address() + row as u64 * channels * 2);
                }
                _ => panic!("convolution must precede its history snapshot"),
            }
            match events[3 + row * 2] {
                Event::Copy(source, destination, bytes) => assert_eq!(
                    (source, destination, bytes),
                    (
                        state.address() + q.slot as u64 * cell,
                        histories.address() + (q.slot as u64 * 3 + column as u64) * cell,
                        cell as u32
                    )
                ),
                _ => panic!("missing prefix history"),
            }
            row += 1;
        }
    }
    for (i, q) in requests.iter().enumerate() {
        assert_eq!(events[12 + i], Event::Copy(histories.address() + q.slot as u64 * 3 * cell,
            state.address() + q.slot as u64 * cell, cell as u32), "canonical history matches the first published input");
    }
    match events.last().unwrap() {
        Event::Kernel(program, grid, p) => {
            assert_eq!((*program, *grid, p.len()), (mtp_program, [2, s.value_heads, 1], 168));
            assert_eq!(
                (pointer(p, 0), pointer(p, 8), pointer(p, 16), pointer(p, 72)),
                (qkv.address(), a.address(), b.address(), z.address())
            );
            for (i, stride) in [channels, vh, vh, value, value * 128]
                .into_iter()
                .enumerate()
            {
                assert_eq!(pointer(p, 128 + i * 8), stride);
            }
        }
        _ => panic!("one fused recurrence follows all candidate histories"),
    }

    // A fresh Request keeps the same restore port, bound to its canonical
    // state. No previous history column is read and the shape stays fixed.
    let mut fresh = requests;
    fresh[1].previous = 0;
    let mut fresh_events = Vec::new();
    let mut fresh_copies = copies.clone();
    fresh_copies[1].source = fresh_copies[1].destination;
    MtpVerification { requests: &fresh, copies: &fresh_copies, ..verification }
        .build(&recipe, |c| {
            fresh_events.push(match c {
                Step::Copy { source, destination, bytes } => Event::Copy(source, destination, bytes),
                Step::Kernel { role: (program, _), parameters, grid, .. } => Event::Kernel(program, grid, parameters.to_vec()),
            });
            Ok(())
        })
        .unwrap();
    events[1] = Event::Copy(state.address() + fresh[1].slot as u64 * cell,
        state.address() + fresh[1].slot as u64 * cell, cell as u32);
    assert_eq!(fresh_events, events);
}
