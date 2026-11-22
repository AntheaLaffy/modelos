// SPDX-License-Identifier: MIT
use modelos_models::qwen3::native;
use native::{model::*, Cubin, Error};
#[path = "../support/native_commands.rs"]
mod commands;

fn compare_graph(
    f: &Forward<'_>,
    last: &[u32],
    adapters: Option<&Lora>,
    tape: Option<&LoraTape>,
    sample: bool,
) {
    let mut expected = Vec::new();
    f.build_reference(last, adapters, tape, sample, |op| {
        expected.push(commands::own(&op));
        Ok(())
    })
    .unwrap();
    let mut actual = Vec::new();
    let mut sink = |op: Op<'_>| {
        actual.push(commands::own(&op));
        Ok(())
    };
    if sample {
        f.build_with_lora_tape(last, adapters, tape, &mut sink)
            .unwrap();
    } else {
        f.build_hidden(last, &mut sink).unwrap();
    }
    assert_eq!(
        actual, expected,
        "graph preserves every original kernel/copy/write"
    );
}

#[test]
fn shared_graph_matches_the_original_dense_walk_for_live_shapes_and_adapters() {
    for (rows, outputs) in [
        (1, 1),
        (5, 5),
        (16, 16),
        (64, 4),
        (128, 1),
        (257, 1),
        (4097, 1),
    ] {
        let mut f = forward(rows, outputs, 8);
        let last: Vec<_> = (1..=outputs).map(|i| i * rows / outputs - 1).collect();
        compare_graph(&f, &last, None, None, true);
        compare_graph(&f, &last, None, None, false);
        if outputs == 1 {
            f.selected = f.hidden + u64::from(last[0]) * u64::from(f.hidden_size) * 2;
            compare_graph(&f, &last, None, None, true);
        }
    }
    let f = forward(64, 1, 8);
    let lora = adapters();
    let rows: Vec<_> = (0..64).collect();
    compare_graph(&f, &rows, Some(&lora), None, true);
    let tape = LoraTape {
        address: 0x9000000000,
        bytes: LoraTape::base_bytes(&f).unwrap() + 28 * 524288,
        final_inputs: 0xa000000000,
        qkv_layer_bytes: 524288,
        saved: LayerTape::default(),
    };
    compare_graph(&f, &rows, Some(&lora), Some(&tape), true);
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
        let mut seen = [0u32; Role::UnsplitGateUp as usize + 1];
        let mut copies = 0;
        let mut linears = 0;
        let mut resets = 0;
        let mut reductions = 0;
        f.build(&last, |op| {
            match op {
                Op::Write { .. } => {
                    panic!("Triton source attention stages metadata before the round")
                }
                Op::Kernel(k) => {
                    seen[k.role as usize] += 1;
                    assert!(!k.grid.contains(&0));
                    assert!(!k.block.contains(&0));
                    let linear = matches!(
                        k.role,
                        Role::Gemm
                            | Role::Gemv
                            | Role::Wmma32K128
                            | Role::Wmma32K64
                            | Role::Wmma16OneStage
                    ) || k.role as u32 >= Role::PrefillQkv as u32
                        && k.role != Role::Prefill;
                    if linear {
                        linears += 1;
                        let expected_rows = if linears == 113 { outputs } else { rows };
                        if k.role != Role::Gemv && word(k.parameters, 32) > 1 {
                            reductions += 1;
                        }
                        if k.role == Role::Gemv {
                            assert_eq!(expected_rows, 1);
                            assert_eq!(k.block.iter().product::<u32>(), 64);
                        } else {
                            assert_eq!(word(k.parameters, 0), expected_rows);
                        }
                    }
                    match k.role {
                        Role::Embedding => {
                            assert_eq!(wide(k.parameters, 0), f.residual);
                            assert_eq!(word(k.parameters, 440), rows);
                        }
                        Role::Metadata => {
                            assert_eq!(wide(k.parameters, 0), f.splits);
                            assert_eq!(word(k.parameters, 32), f.device_cores);
                            assert_eq!(word(k.parameters, 28), 2);
                            assert_eq!(k.shared, 16);
                        }
                        Role::Qk => {
                            assert_eq!(k.parameters.len(), 72);
                            assert_eq!(wide(k.parameters, 0), f.qkv);
                            assert!(f.layers.iter().any(|l| l.q_norm == wide(k.parameters, 48)));
                            assert!(f.layers.iter().any(|l| l.k_norm == wide(k.parameters, 56)));
                            assert_eq!(word(k.parameters, 64), rows);
                            assert_eq!(k.grid, [3 * rows, 1, 1]);
                        }
                        Role::Rope => {
                            assert_eq!(k.parameters.len(), 72);
                            assert_eq!(wide(k.parameters, 0), f.qkv);
                            assert_eq!(wide(k.parameters, 16), f.rope);
                            assert_eq!(wide(k.parameters, 24), f.positions);
                            assert_eq!(word(k.parameters, 64), rows);
                            assert_eq!(k.grid, [3 * rows, 1, 1]);
                        }
                        Role::Kv => {
                            assert_eq!(k.parameters.len(), 104);
                            assert_eq!(
                                wide(k.parameters, 0),
                                f.qkv + 16 * u64::from(f.head_dim) * 2
                            );
                            assert_eq!(wide(k.parameters, 88), f.kv_slots);
                            assert_eq!(word(k.parameters, 80), rows);
                            assert_eq!(k.block, [32, 4, 1]);
                        }
                        Role::Attention1 => {
                            assert_eq!(k.grid, [f.rows, 8, f.attention_maximum]);
                        }
                        Role::Argmax => {
                            assert_eq!(wide(k.parameters, 1000), f.logits_f32);
                            assert_eq!(wide(k.parameters, 1008), f.tokens);
                            assert_eq!(word(k.parameters, 32), outputs);
                        }
                        _ => {}
                    }
                }
                Op::Copy {
                    source,
                    destination,
                    bytes,
                } => {
                    if (source, destination) == (f.counter_zero, f.counters) {
                        assert_eq!(bytes, outputs * 4);
                        assert!(
                            seen.iter().all(|&n| n == 0),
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
        assert_eq!(seen[Role::Embedding as usize], 1);
        assert_eq!(seen[Role::Rms as usize], 1);
        assert_eq!(seen[Role::Qk as usize], 28);
        assert_eq!(seen[Role::Rope as usize], 28);
        assert_eq!(seen[Role::Kv as usize], 28);
        assert_eq!(seen[Role::AddRms as usize], 56);
        assert_eq!(seen[Role::Silu as usize], 28);
        assert_eq!(seen[Role::Metadata as usize], f.phase);
        assert_eq!(
            seen[Role::Prefill as usize],
            if f.phase == 0 { 28 } else { 0 }
        );
        assert_eq!(
            seen[Role::Attention1 as usize],
            if f.phase == 1 { 28 } else { 0 }
        );
        assert_eq!(
            seen[Role::Attention2 as usize],
            if f.phase == 1 { 28 } else { 0 }
        );
        assert_eq!(seen[Role::SplitK as usize], reductions);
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
    let mut seen = [0u32; Role::UnsplitGateUp as usize + 1];
    f.build(&last, |op| {
        if let Op::Kernel(k) = op {
            seen[k.role as usize] += 1;
            match k.role {
                Role::Attention1 => assert_eq!(k.grid, [120, 8, f.attention_maximum]),
                // Extend grid: its own Requests and heads, prompt tiles of 64.
                Role::Prefill => assert_eq!(k.grid, [2, 16, 2]),
                Role::Kv => assert_eq!(word(k.parameters, 80), 376),
                _ => {}
            }
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(seen[Role::Metadata as usize], 1);
    for role in [Role::Prefill, Role::Attention1, Role::Attention2] {
        assert_eq!(seen[role as usize], 28);
    }
    // A mixed Step keeps at least one extend Request.
    f.decode_rows = 122;
    assert!(f.build(&last, |_| Ok(())).is_err());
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
        f.build(&last, |op| {
            calls += 1;
            if let Op::Kernel(k) = op {
                if matches!(
                    k.role,
                    Role::Gemm | Role::Wmma32K128 | Role::Wmma32K64 | Role::Wmma16OneStage
                ) {
                    assert_eq!(wide(k.parameters, 288), f.layers[0].qkv_weight);
                    return Err(Error::Busy);
                }
            }
            Ok(())
        }),
        Err(Error::Busy)
    );
    assert_eq!(calls, 4);
    let mut visited = false;
    assert_eq!(
        f.build(&[0, 1, 2, 3, 5], |_| {
            visited = true;
            Ok(())
        }),
        Err(Error::Invalid)
    );
    assert!(!visited);
}

#[test]
fn numerical_configuration_is_checked_before_any_round_is_staged() {
    // An Image's split policy may be any count the compiled kernels hold.
    for maximum in [1, 2, 8] {
        let mut f = forward(1, 1, 1);
        f.attention_maximum = maximum;
        assert!(f.build(&[0], |_| Ok(())).is_ok());
    }
    for maximum in [0, 9] {
        let mut f = forward(1, 1, 1);
        f.attention_maximum = maximum;
        let mut emitted = false;
        assert_eq!(
            f.build(&[0], |_| {
                emitted = true;
                Ok(())
            }),
            Err(Error::Invalid)
        );
        assert!(!emitted);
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
        f.build(&last, |op| {
            if let Op::Kernel(k) = op {
                let (_, off, n, name) = entries.iter().find(|e| e.0 == k.role.name()).unwrap();
                let elf = Cubin::parse(&data[*off..off + n]).unwrap();
                let entry = elf.kernel(name).unwrap();
                assert_eq!(
                    entry.parameter_bytes as usize,
                    k.parameters.len(),
                    "{}",
                    k.role.name()
                );
                // Reuse the real admitted entry and its immutable template, then
                // construct a complete QMD for this source forward's geometry.
                let cb = entry.constant(0).unwrap();
                let mut bank = vec![
                    0;
                    cb.size
                        .max(entry.parameter_base as usize + k.parameters.len())
                ];
                use modelos_core::gpu::{entry, launch};
                let windows = entry::DriverWindows {
                    local: 0x4000000000,
                    shared: 0x4100000000,
                };
                let prototype =
                    entry::template(elf, name, 0x4300000000, 0x4400000000, &mut bank, &windows)
                        .unwrap();
                let p = entry::rebind(&prototype, 0x4400000000, &mut bank, &k.parameters, &windows)
                    .unwrap();
                let config = launch::Launch {
                    program: p.program,
                    code_bytes: p.code_bytes,
                    registers: p.registers,
                    barriers: p.barriers,
                    shared_bytes: p.shared_section_bytes.max(1024) + k.shared,
                    local_bytes: p.local_bytes,
                    grid: k.grid,
                    block: k.block,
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
                )
                .unwrap();
                launch::constant_geometry(&mut bank, &config).unwrap();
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
    f.build(&last, |op| {
        if let Op::Copy {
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
fn final_row_copy_runs_preserve_gaps_and_request_order() {
    for (rows, last, expected_runs) in [
        (64, (0..64).collect::<Vec<u32>>(), 1),
        (10, vec![0, 1, 4, 5, 6, 9], 3),
        (10, vec![5, 6, 3, 4, 4], 3),
    ] {
        let f = forward(rows, last.len() as u32, 8);
        let mut copies = Vec::new();
        f.build(&last, |op| {
            if let Op::Copy {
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
        assert_eq!(copies.len(), expected_runs);
        // Simulate only the emitted row-selection transfers, checking every
        // element rather than reproducing the coalescing algorithm.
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

fn adapters() -> Lora<'static> {
    let mut p = 0x7000000000;
    let mut next = || {
        p += 0x4000000;
        p
    };
    Lora {
        partial: next(),
        z: next(),
        delta: next(),
        layers: Box::leak(
            (0..28)
                .map(|_| LoraLayer {
                    a_q: next(),
                    b_q: next(),
                    a_v: next(),
                    b_v: next(),
                })
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        ),
    }
}
#[test]
fn training_lora_precedes_qk_and_selects_all_rows_of_one_causal_request() {
    let f = forward(64, 1, 8);
    let lora = adapters();
    let rows: Vec<_> = (0..64).collect();
    assert_eq!(f.build(&rows, |_| Ok(())), Err(Error::Invalid));
    let mut adds = 0;
    let mut layers = 0;
    f.build_with_lora(&rows, Some(&lora), |op| {
        match op {
            Op::Kernel(k) if matches!(k.role, Role::LoraAddQ | Role::LoraAddV) => {
                adds += 1;
                assert_eq!(k.grid, [128, 1, 1]);
                assert_eq!(k.block, [128, 1, 1]);
                assert_eq!(wide(k.parameters, 0), f.qkv);
                assert_eq!(wide(k.parameters, 8), lora.delta);
                assert_eq!(wide(k.parameters, 16), f.qkv);
                assert_eq!(
                    word(k.parameters, 24),
                    if k.role == Role::LoraAddQ {
                        131072
                    } else {
                        65536
                    }
                );
                assert_eq!(wide(k.parameters, 32), 0);
                assert_eq!(wide(k.parameters, 40), 0);
            }
            Op::Kernel(k) if k.role == Role::Qk => {
                layers += 1;
                assert_eq!(adds, 2 * layers);
            }
            Op::Kernel(k) if k.role == Role::Argmax => assert_eq!(k.grid[0], 64),
            Op::Copy { destination, .. } => {
                assert!(destination < f.qkv || destination >= f.qkv + 64 * 8192);
            }
            _ => {}
        }
        Ok(())
    })
    .unwrap();
    assert_eq!((adds, layers), (56, 28));
}
#[test]
fn training_lora_rejects_aliases_before_staging_and_propagates_sink_failure() {
    let f = forward(64, 1, 8);
    let mut lora = adapters();
    lora.z = lora.partial;
    let mut staged = 0;
    assert_eq!(
        f.build_with_lora(&[63], Some(&lora), |_| {
            staged += 1;
            Ok(())
        }),
        Err(Error::Invalid)
    );
    assert_eq!(staged, 0);
    let lora = adapters();
    assert_eq!(
        forward(5, 1, 8).build_with_lora(&[4], Some(&lora), |_| {
            staged += 1;
            Ok(())
        }),
        Err(Error::Bounds)
    );
    assert_eq!(staged, 0);
    assert_eq!(
        f.build_with_lora(&[63], Some(&lora), |op| {
            if matches!(op,Op::Kernel(k) if matches!(k.role,Role::LoraAddQ|Role::LoraAddV)) {
                return Err(Error::Bounds);
            }
            Ok(())
        }),
        Err(Error::Bounds)
    );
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
        f.build(&last, |op| {
            match op {
                Op::Copy { destination, .. }
                    if destination >= f.selected
                        && destination < f.selected + last.len() as u64 * 2048 =>
                {
                    gathers += 1
                }
                Op::Kernel(k) if k.parameters.windows(8).any(|v| v == f.head.to_le_bytes()) => {
                    heads += 1;
                    assert!(k
                        .parameters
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
    // A shifted overlapping destination is not the same view and cannot be copied safely.
    let mut f = forward(10, 2, 8);
    f.selected = f.hidden + 3 * 2048;
    assert_eq!(f.build(&[2, 3], |_| Ok(())), Err(Error::Invalid));
    f.selected = f.hidden + 3 * 2048;
    assert_eq!(f.build(&[3, 2], |_| Ok(())), Err(Error::Invalid));
}

#[test]
fn training_tape_preserves_x_and_each_reduced_z_before_scratch_reuse() {
    let f = forward(64, 1, 8);
    let lora = adapters();
    let tape = LoraTape {
        address: 0x9000000000,
        bytes: LoraTape::base_bytes(&f).unwrap() + 28 * 524288,
        final_inputs: 0xa000000000,
        qkv_layer_bytes: 524288,
        saved: LayerTape::default(),
    };
    let mut views = 0;
    let mut raw_views = 0;
    let mut final_inputs = 0;
    let mut last_role = None;
    f.build_with_lora_tape(
        &(0..64).collect::<Vec<_>>(),
        Some(&lora),
        Some(&tape),
        |op| {
            match op {
                Op::Kernel(k) => {
                    if k.role == Role::AddRms && final_inputs > 0 {
                        assert_eq!(final_inputs, 2);
                    }
                    last_role = Some(k.role);
                }
                Op::Copy {
                    source,
                    destination,
                    bytes,
                } if destination >= tape.final_inputs
                    && destination < tape.final_inputs + 262144 =>
                {
                    assert_eq!(destination, tape.final_inputs + final_inputs * 131072);
                    assert_eq!(
                        source,
                        if final_inputs == 0 {
                            f.hidden
                        } else {
                            f.residual
                        }
                    );
                    assert_eq!(bytes, 131072);
                    final_inputs += 1;
                }
                Op::Copy {
                    source,
                    destination,
                    bytes,
                } if destination >= tape.address + LoraTape::base_bytes(&f).unwrap()
                    && destination < tape.address + tape.bytes =>
                {
                    assert_eq!(source, f.qkv);
                    assert_eq!(
                        destination,
                        tape.address
                            + LoraTape::base_bytes(&f).unwrap()
                            + raw_views * tape.qkv_layer_bytes
                    );
                    assert_eq!(bytes as u64, tape.qkv_layer_bytes);
                    assert_eq!(last_role, Some(Role::LoraAddV));
                    raw_views += 1;
                }
                Op::Copy {
                    source,
                    destination,
                    bytes,
                } if destination >= tape.address && destination < tape.address + tape.bytes => {
                    assert_eq!(
                        destination,
                        tape.address
                            + (views / 3) as u64 * 163840
                            + match views % 3 {
                                0 => 0,
                                1 => 131072,
                                _ => 147456,
                            }
                    );
                    assert_eq!(source, if views % 3 == 0 { f.hidden } else { lora.z });
                    assert_eq!(bytes, if views % 3 == 0 { 131072 } else { 16384 });
                    if views % 3 != 0 {
                        assert_eq!(last_role, Some(Role::SplitK));
                    }
                    views += 1;
                }
                _ => {}
            }
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(views, 84);
    assert_eq!(raw_views, 28);
    assert_eq!(final_inputs, 2);
    let alias = LoraTape {
        address: lora.z,
        bytes: LoraTape::base_bytes(&f).unwrap(),
        final_inputs: 0,
        qkv_layer_bytes: 0,
        saved: LayerTape::default(),
    };
    let mut staged = 0;
    assert_eq!(
        f.build_with_lora_tape(&[63], Some(&lora), Some(&alias), |_| {
            staged += 1;
            Ok(())
        }),
        Err(Error::Invalid)
    );
    assert_eq!(staged, 0);
}

#[test]
fn layer_activation_tape_preserves_sources_and_rejects_short_owner_storage() {
    let f = forward(64, 1, 8);
    let lora = adapters();
    let view = |slot: u64| SavedActivation {
        offset: slot * 16,
        bytes: 16,
    };
    let saved = LayerTape {
        layer_bytes: 7 * 16,
        input_hidden: view(0),
        input_residual: view(1),
        post_hidden: view(2),
        post_residual: view(3),
        gate_up: view(4),
        rotated_qkv: view(5),
        attention: view(6),
    };
    let tape = LoraTape {
        address: 0x9000000000,
        bytes: LoraTape::base_bytes(&f).unwrap() + 28 * (524288 + saved.layer_bytes),
        final_inputs: 0,
        qkv_layer_bytes: 524288,
        saved,
    };
    let base = tape.address + LoraTape::base_bytes(&f).unwrap() + 28 * tape.qkv_layer_bytes;
    let mut seen = std::collections::BTreeSet::new();
    let mut last = None;
    f.build_with_lora_tape(&[63], Some(&lora), Some(&tape), |op| {
        match op {
            Op::Kernel(k) => last = Some(k.role),
            Op::Copy {
                source,
                destination,
                bytes,
            } if destination >= base && destination < tape.address + tape.bytes => {
                let relative = destination - base;
                let layer = relative / saved.layer_bytes;
                let slot = relative % saved.layer_bytes / 16;
                assert!(seen.insert((layer, slot)));
                assert_eq!(bytes, 16);
                assert_eq!(
                    source,
                    match slot {
                        0 | 2 => f.hidden,
                        1 | 3 => f.residual,
                        4 => f.gate_up,
                        5 => f.qkv,
                        6 => f.attention,
                        _ => unreachable!(),
                    }
                );
                if slot == 5 {
                    assert_eq!(last, Some(Role::Kv));
                }
                if slot == 6 {
                    assert_eq!(last, Some(Role::Prefill));
                }
            }
            _ => {}
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(seen.len(), 28 * 7 - 1);
    assert!(!seen.contains(&(0, 0)));
    let short = LoraTape {
        bytes: tape.bytes - 1,
        ..tape
    };
    let mut staged = 0;
    assert_eq!(
        f.build_with_lora_tape(&[63], Some(&lora), Some(&short), |_| {
            staged += 1;
            Ok(())
        }),
        Err(Error::Bounds)
    );
    assert_eq!(staged, 0);
}

#[test]
fn adapter_layer_count_and_tape_offsets_follow_the_selected_forward() {
    for count in [1usize, 3, 28, 36] {
        let original = forward(64, 1, 8);
        let original_lora = adapters();
        let layers: Vec<_> = original
            .layers
            .iter()
            .copied()
            .cycle()
            .take(count)
            .collect();
        let adapters: Vec<_> = original_lora
            .layers
            .iter()
            .copied()
            .cycle()
            .take(count)
            .collect();
        let f = Forward {
            config: ForwardConfig {
                layer_count: count as u32,
                ..original.config
            },
            layers: &layers,
        };
        let lora = Lora {
            partial: original_lora.partial,
            z: original_lora.z,
            delta: original_lora.delta,
            layers: &adapters,
        };
        let base = LoraTape::base_bytes(&f).unwrap();
        // Storage follows the selected geometry even when this fixed source
        // adapter specialization would not admit that geometry for execution.
        let other = Forward {
            config: ForwardConfig {
                rows: 32,
                hidden_size: 2048,
                ..f.config
            },
            layers: &layers,
        };
        assert_eq!(
            LoraTape::base_bytes(&other).unwrap(),
            32 * (2048 + 256) * 2 * count as u64
        );
        let tape = LoraTape {
            address: 0x9000000000,
            bytes: base + count as u64 * 524288,
            final_inputs: 0,
            qkv_layer_bytes: 524288,
            saved: LayerTape::default(),
        };
        let mut raw = Vec::new();
        let mut adds = 0;
        f.build_with_lora_tape(&[63], Some(&lora), Some(&tape), |op| {
            match op {
                Op::Copy {
                    destination, bytes, ..
                } if bytes == 524288 => raw.push(destination),
                Op::Kernel(k) if matches!(k.role, Role::LoraAddQ | Role::LoraAddV) => adds += 1,
                _ => {}
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(adds, count * 2);
        assert_eq!(
            raw,
            (0..count)
                .map(|i| tape.address + base + i as u64 * 524288)
                .collect::<Vec<_>>()
        );
        let bad = Lora {
            layers: &adapters[..count - 1],
            ..lora
        };
        let mut staged = 0;
        assert_eq!(
            f.build_with_lora(&[63], Some(&bad), |_| {
                staged += 1;
                Ok(())
            }),
            Err(Error::Invalid)
        );
        assert_eq!(staged, 0);
    }
    let mut oversized = forward(64, 1, 8);
    oversized.config.rows = u32::MAX;
    oversized.config.hidden_size = u32::MAX;
    assert_eq!(LoraTape::base_bytes(&oversized), Err(Error::Bounds));
}
