// SPDX-License-Identifier: MIT
use modelos_core::gpu::program::Step;
use modelos_models::qwen3::native;
use native::{model::*, Cubin, Error};
pub(super) fn recipes() -> modelos_models::qwen3::native::program::Recipe<'static> {
    static BYTES: std::sync::LazyLock<Vec<u8>> = std::sync::LazyLock::new(super::recipe::matrix);
    modelos_models::qwen3::native::program::Recipe::parse(&BYTES).unwrap()
}
fn build(
    f: &Forward,
    last: &[u32],
    sample: bool,
    mut sink: impl FnMut(Step<'_>) -> modelos_core::gpu::Result<()>,
) -> modelos_core::gpu::Result<()> {
    let arch = super::graph::dense(f.layer_count, f.hidden_size, f.intermediate_size, f.query_heads, f.kv_heads, f.head_dim);
    let graph = modelos_core::model::graph::Graph::parse(&arch).unwrap();
    let segments = if sample { 0b11 } else { 0b01 };
    modelos_core::model::graph::compose(
        &graph,
        f,
        0..f.layer_count + 1,
        segments,
        f.rows,
        0,
        |_| modelos_core::gpu::Error::Invalid,
        |op, layer, _, o| f.lower(&recipes(), last, sample, op, layer, o, &mut sink),
    )
    .map(|_| ())
}
fn forward(rows: u32, outputs: u32, splits: u32) -> Forward<'static> {
    let mut p = 0x4200000000;
    let mut next = || {
        p += 0x4000000;
        p
    };
    Forward {
        config: ForwardConfig {
            rows,
            outputs,
            down_splits: splits,
            device_cores: 170,
            max_sequences: 8192,
            metadata_shared: 16,
            epsilon_bits: 1e-6f32.to_bits(),
            attention_maximum: 2,
            phase: if rows == outputs { 1 } else { 0 },
            max_extend: rows.div_ceil(outputs),
            kv_slots: 32769,
            ids: next(),
            positions: next(),
            slots: next(),
            lengths: next(),
            indptr: next(),
            indices: next(),
            splits: next(),
            uneven: next(),
            residual: next(),
            hidden: next(),
            qkv: next(),
            attention: next(),
            gate_up: next(),
            activation: next(),
            mid: next(),
            lse: next(),
            partial: next(),
            selected: next(),
            logits: next(),
            tokens: next(),
            embedding: next(),
            rope: next(),
            final_norm: next(),
            head: next(),
            logits_f32: next(),
            counters: next(),
            counter_zero: next(),
            qo: next(),
            layer_count: 28,
            hidden_size: 1024,
            intermediate_size: 3072,
            query_heads: 16,
            kv_heads: 8,
            head_dim: 128,
            vocab_size: 151936,
            decode_rows: 0,
            norm_abi: 1,
        },
        layers: Box::leak(
            (0..28)
                .map(|_| Layer {
                    input_norm: next(),
                    qkv_weight: next(),
                    q_norm: next(),
                    k_norm: next(),
                    k: next(),
                    v: next(),
                    output_weight: next(),
                    post_norm: next(),
                    gate_up_weight: next(),
                    down_weight: next(),
                })
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        ),
    }
}
type Seen = std::collections::HashMap<Vec<u8>, u32>;
fn n(seen: &Seen, role: &[u8]) -> u32 {
    seen.get(role).copied().unwrap_or(0)
}
/// A matrix launch: any GEMM or GEMV role, the prefill attention excepted.
fn linear(role: &[u8]) -> bool {
    role == b"gemv" || role.starts_with(b"gemm") || role.starts_with(b"prefill_") && role != b"prefill_attention"
}
fn word(p: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(p[at..at + 4].try_into().unwrap())
}
fn wide(p: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(p[at..at + 8].try_into().unwrap())
}
#[test]
fn live_decode_and_causal_prefill_compose_all_classes_and_final_rows() {
    for (rows, outputs, splits) in [
        (1, 1, 1),
        (5, 5, 8),
        (65, 5, 8),
        (127, 127, 8),
        (513, 1, 8),
        (2032, 16, 1),
        (8128, 127, 1),
        (8192, 64, 1),
    ] {
        let f = forward(rows, outputs, splits);
        let last: Vec<_> = (0..outputs).map(|i| (i + 1) * rows / outputs - 1).collect();
        let mut seen = Seen::new();
        let mut copies = 0;
        let mut linears = 0;
        let mut resets = 0;
        let mut reductions = 0;
        build(&f, &last, true, |op| {
            match op {
                Step::Kernel { role, launch } => {
                    *seen.entry(role.to_vec()).or_default() += 1;
                    assert!(!launch.grid.contains(&0));
                    assert!(!launch.block.contains(&0));
                    if linear(role) {
                        linears += 1;
                        let expected_rows = if linears == 113 { outputs } else { rows };
                        if role != b"gemv" && word(&launch.parameters[..launch.bytes], 32) > 1 {
                            reductions += 1;
                        }
                        if role == b"gemv" {
                            assert_eq!(expected_rows, 1);
                            assert_eq!(launch.block.iter().product::<u32>(), 64);
                        } else {
                            assert_eq!(word(&launch.parameters[..launch.bytes], 0), expected_rows);
                        }
                    }
                    match role {
                        b"embedding" => {
                            assert_eq!(wide(&launch.parameters[..launch.bytes], 0), f.residual);
                            assert_eq!(word(&launch.parameters[..launch.bytes], 440), rows);
                        }
                        b"metadata" => {
                            assert_eq!(wide(&launch.parameters[..launch.bytes], 0), f.splits);
                            assert_eq!(word(&launch.parameters[..launch.bytes], 32), f.device_cores);
                            assert_eq!(word(&launch.parameters[..launch.bytes], 28), 2);
                            assert_eq!(launch.shared, 16);
                        }
                        b"qk_norm" => {
                            assert_eq!(launch.bytes, 72);
                            assert_eq!(wide(&launch.parameters[..launch.bytes], 0), f.qkv);
                            assert!(f.layers.iter().any(|l| l.q_norm == wide(&launch.parameters[..launch.bytes], 48)));
                            assert!(f.layers.iter().any(|l| l.k_norm == wide(&launch.parameters[..launch.bytes], 56)));
                            assert_eq!(word(&launch.parameters[..launch.bytes], 64), rows);
                            assert_eq!(launch.grid, [3 * rows, 1, 1]);
                        }
                        b"rope" => {
                            assert_eq!(launch.bytes, 72);
                            assert_eq!(wide(&launch.parameters[..launch.bytes], 0), f.qkv);
                            assert_eq!(wide(&launch.parameters[..launch.bytes], 16), f.rope);
                            assert_eq!(wide(&launch.parameters[..launch.bytes], 24), f.positions);
                            assert_eq!(word(&launch.parameters[..launch.bytes], 64), rows);
                            assert_eq!(launch.grid, [3 * rows, 1, 1]);
                        }
                        b"kv_store" => {
                            assert_eq!(launch.bytes, 104);
                            assert_eq!(
                                wide(&launch.parameters[..launch.bytes], 0),
                                f.qkv + 16 * u64::from(f.head_dim) * 2
                            );
                            assert_eq!(wide(&launch.parameters[..launch.bytes], 88), f.kv_slots);
                            assert_eq!(word(&launch.parameters[..launch.bytes], 80), rows);
                            assert_eq!(launch.block, [32, 4, 1]);
                        }
                        b"attention1" => {
                            assert_eq!(launch.grid, [f.rows, 8, f.attention_maximum]);
                        }
                        b"argmax" => {
                            assert_eq!(wide(&launch.parameters[..launch.bytes], 1000), f.logits_f32);
                            assert_eq!(wide(&launch.parameters[..launch.bytes], 1008), f.tokens);
                            assert_eq!(word(&launch.parameters[..launch.bytes], 32), outputs);
                        }
                        _ => {}
                    }
                }
                Step::Copy {
                    source,
                    destination,
                    bytes,
                } => {
                    if (source, destination) == (f.counter_zero, f.counters) {
                        assert_eq!(bytes, outputs * 4);
                        assert!(
                            seen.is_empty(),
                            "independent counter preparation precedes compute"
                        );
                        resets += 1;
                    } else {
                        assert_eq!(source, f.hidden + u64::from(last[copies]) * 2048);
                        assert_eq!(destination, f.selected + copies as u64 * 2048);
                        assert_eq!(bytes % 2048, 0);
                        let run = bytes as usize / 2048;
                        for j in 0..run {
                            assert_eq!(last[copies + j], last[copies] + j as u32);
                        }
                        copies += run;
                    }
                }
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(linears, 113);
        assert_eq!(copies, outputs as usize);
        assert_eq!(n(&seen, b"embedding"), 1);
        assert_eq!(n(&seen, b"rms_norm"), 1);
        assert_eq!(n(&seen, b"qk_norm"), 28);
        assert_eq!(n(&seen, b"rope"), 28);
        assert_eq!(n(&seen, b"kv_store"), 28);
        assert_eq!(n(&seen, b"add_rms_norm"), 56);
        assert_eq!(n(&seen, b"silu"), 28);
        assert_eq!(n(&seen, b"metadata"), f.phase);
        assert_eq!(
            n(&seen, b"prefill_attention"),
            if f.phase == 0 { 28 } else { 0 }
        );
        assert_eq!(
            n(&seen, b"attention1"),
            if f.phase == 1 { 28 } else { 0 }
        );
        assert_eq!(
            n(&seen, b"attention2"),
            if f.phase == 1 { 28 } else { 0 }
        );
        assert_eq!(n(&seen, b"splitk"), reductions);
        assert_eq!(resets, u32::from(outputs == 1));
    }
}
#[test]
fn mixed_step_runs_decode_attention_on_leading_rows_and_extend_on_the_rest() {
    // 120 decode rows, then two 128-token prompts: 122 Requests, 376 rows.
    let mut f = forward(376, 122, 1);
    f.phase = 0;
    f.max_extend = 128;
    f.decode_rows = 120;
    let last: Vec<_> = (0..120).chain([247, 375]).collect();
    let mut seen = Seen::new();
    build(&f, &last, true, |op| {
        if let Step::Kernel { role, launch } = op {
            *seen.entry(role.to_vec()).or_default() += 1;
            match role {
                b"attention1" => assert_eq!(launch.grid, [120, 8, f.attention_maximum]),
                // Extend grid: its own Requests and heads, prompt tiles of 64.
                b"prefill_attention" => assert_eq!(launch.grid, [2, 16, 2]),
                b"kv_store" => assert_eq!(word(&launch.parameters[..launch.bytes], 80), 376),
                _ => {}
            }
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(n(&seen, b"metadata"), 1);
    for role in [b"prefill_attention" as &[u8], b"attention1", b"attention2"] {
        assert_eq!(n(&seen, role), 28);
    }
}
#[test]
fn changed_placement_is_used_and_failed_round_stops_emission() {
    let f = forward(5, 5, 8);
    let last = [0, 1, 2, 3, 4];
    let mut layers = f.layers.to_vec();
    layers[0].qkv_weight = 0x6100000000;
    let f = Forward {
        config: f.config,
        layers: &layers,
    };
    let mut calls = 0;
    assert_eq!(
        build(&f, &last, true, |op| {
            calls += 1;
            if let Step::Kernel { role, launch } = op {
                if linear(role) {
                    assert_eq!(wide(&launch.parameters[..launch.bytes], 288), f.layers[0].qkv_weight);
                    return Err(Error::Busy);
                }
            }
            Ok(())
        }),
        Err(Error::Busy)
    );
    assert_eq!(calls, 4);
}

#[test]
fn the_image_split_policy_may_be_any_count_the_kernels_hold() {
    // An Image's split policy may be any count the compiled kernels hold.
    for maximum in [1, 2, 8] {
        let mut f = forward(1, 1, 1);
        f.attention_maximum = maximum;
        assert!(build(&f, &[0], true, |_| Ok(())).is_ok());
    }
}
#[test]
fn every_forward_parameter_extent_matches_the_real_admitted_entry() {
    let Ok(root) = std::env::var("MODELOS_NATIVE_PROGRAMS") else {
        return;
    };
    let output=std::process::Command::new("python3").args(["-c",
        "import json,sys; x=json.load(open(sys.argv[1]+'/programs.json')); print(x['payload']['file']); [print(r['role'],r['offset'],r['bytes'],r['entry'],sep='\\t') for r in x['programs']]",&root]).output().unwrap();
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).unwrap();
    let mut lines = text.lines();
    let data = std::fs::read(std::path::Path::new(&root).join(lines.next().unwrap())).unwrap();
    let entries: Vec<_> = lines
        .map(|l| {
            let f: Vec<_> = l.split('\t').collect();
            (
                f[0].to_owned(),
                f[1].parse::<usize>().unwrap(),
                f[2].parse::<usize>().unwrap(),
                f[3].to_owned(),
            )
        })
        .collect();
    for (rows, last) in [(65, [12, 25, 38, 51, 64]), (5, [0, 1, 2, 3, 4])] {
        let f = forward(rows, 5, 8);
        build(&f, &last, true, |op| {
            if let Step::Kernel { role, launch } = op {
                let (_, off, n, name) = entries.iter().find(|e| e.0.as_bytes() == role).unwrap();
                let elf = Cubin::parse(&data[*off..off + n]).unwrap();
                let entry = elf.kernel(name).unwrap();
                assert_eq!(
                    entry.parameter_bytes as usize,
                    launch.bytes,
                    "{}",
                    String::from_utf8_lossy(role)
                );
                // Reuse the real admitted entry and its immutable template, then
                // construct a complete QMD for this source forward's geometry.
                let cb = entry.constant(0).unwrap();
                let mut bank = vec![
                    0;
                    cb.size
                        .max(entry.parameter_base as usize + launch.bytes)
                ];
                use modelos_core::gpu::{entry, launch};
                let windows = entry::DriverWindows {
                    local: 0x4000000000,
                    shared: 0x4100000000,
                };
                let prototype =
                    entry::template(elf, name, 0x4300000000, 0x4400000000, &mut bank, &windows)
                        .unwrap();
                let p = entry::rebind(&prototype, 0x4400000000, &mut bank, &&launch.parameters[..launch.bytes], &windows);
                let config = launch::Launch {
                    program: p.program,
                    code_bytes: p.code_bytes,
                    registers: p.registers,
                    barriers: p.barriers,
                    shared_bytes: p.shared_section_bytes.max(1024) + launch.shared,
                    local_bytes: p.local_bytes,
                    grid: launch.grid,
                    block: launch.block,
                    constants: p.constants,
                    release_address: 0x4500000000,
                    release_value: 73,
                };
                let per_thread = (p.local_bytes.max(16) + 15) & !15;
                let (_, bytes) = launch::LocalStorage::requirements(per_thread, 512).unwrap();
                launch::qmd_with_local(
                    &config,
                    &launch::LocalStorage {
                        address: 0x4700000000,
                        bytes,
                        bytes_per_thread: per_thread,
                        tpc_slots: 512,
                    },
                    None,
                )
                .unwrap();
                launch::constant_geometry(&mut bank, &config);
            }
            Ok(())
        })
        .unwrap();
    }
}

#[test]
fn parallel_split_linears_need_no_serial_zero_source() {
    let mut f = forward(8192, 64, 8);
    f.counters = 0;
    f.counter_zero = 0;
    let last: Vec<_> = (0..64).map(|i| (i + 1) * 128 - 1).collect();
    build(&f, &last, true, |op| {
        if let Step::Copy {
            source,
            destination,
            ..
        } = op
        {
            assert_ne!(source, 0);
            assert_ne!(destination, 0);
        }
        Ok(())
    })
    .unwrap();
}

#[test]
fn final_row_copies_preserve_gaps_and_request_order() {
    for (rows, last) in [
        (64, (0..64).collect::<Vec<u32>>()),
        (10, vec![0, 1, 4, 5, 6, 9]),
        (10, vec![5, 6, 3, 4, 4]),
    ] {
        let f = forward(rows, last.len() as u32, 8);
        let mut copies = Vec::new();
        build(&f, &last, true, |op| {
            if let Step::Copy {
                source,
                destination,
                bytes,
            } = op
            {
                if destination >= f.selected && destination < f.selected + f.outputs as u64 * 2048 {
                    copies.push((source, destination, bytes));
                }
            }
            Ok(())
        })
        .unwrap();
        // Simulate the emitted row-selection transfers, checking every element.
        let source: Vec<u32> = (0..rows * 512).collect();
        let mut output = vec![u32::MAX; last.len() * 512];
        for (src, dst, bytes) in copies {
            let at = (src - f.hidden) as usize / 4;
            let to = (dst - f.selected) as usize / 4;
            let n = bytes as usize / 4;
            output[to..to + n].copy_from_slice(&source[at..at + n]);
        }
        for (i, r) in last.into_iter().enumerate() {
            assert_eq!(
                &output[i * 512..(i + 1) * 512],
                &source[r as usize * 512..(r as usize + 1) * 512]
            );
        }
    }
}





#[test]
fn exact_contiguous_hidden_view_needs_no_selection_dma() {
    for (rows, last) in [
        (64, (0..64).collect::<Vec<u32>>()),
        (128, vec![127]),
        (10, vec![4, 5, 6]),
    ] {
        let mut f = forward(rows, last.len() as u32, 8);
        f.selected = f.hidden + u64::from(last[0]) * 2048;
        let mut gathers = 0;
        let mut heads = 0;
        build(&f, &last, true, |op| {
            match op {
                Step::Copy { destination, .. }
                    if destination >= f.selected
                        && destination < f.selected + last.len() as u64 * 2048 =>
                {
                    gathers += 1
                }
                Step::Kernel { launch, .. } if launch.parameters[..launch.bytes].windows(8).any(|v| v == f.head.to_le_bytes()) => {
                    heads += 1;
                    assert!(launch.parameters[..launch.bytes]
                        .windows(8)
                        .any(|v| v == f.selected.to_le_bytes()));
                }
                _ => {}
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(gathers, 0);
        assert_eq!(heads, 1);
    }
}
