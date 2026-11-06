// SPDX-License-Identifier: MIT
use modelos_gpu_native::{flashinfer_forward::AttentionStep, model::*, Cubin, Error};
fn forward(rows: u32, outputs: u32, splits: u32) -> Forward {
    let mut p = 0x4200000000;
    let mut next = || {
        p += 0x4000000;
        p
    };
    Forward {
        rows,
        outputs,
        down_splits: splits,
        device_cores: 170,
        max_sequences: 8192,
        metadata_shared: 16,
        epsilon_bits: 1e-6f32.to_bits(),
        reserved: 0,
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
        flashinfer: AttentionStep {
            kv_lengths: [if rows == outputs { 129 } else { 0 }; 64],
            decode_blocks_per_sm: 9,
            merge_blocks_per_sm: 10,
            integer: next(),
            prefix_integer: next(),
            qo: next(),
            indices: next(),
            last: next(),
            prefix_output: next(),
            new_lse: next(),
            prefix_lse: next(),
        },
        layers: core::array::from_fn(|_| Layer {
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
        }),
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
    for (rows, outputs, splits) in [(1, 1, 1), (5, 5, 8), (65, 5, 8), (513, 1, 8), (8192, 64, 1)] {
        let f = forward(rows, outputs, splits);
        let last: Vec<_> = (0..outputs).map(|i| (i + 1) * rows / outputs - 1).collect();
        let mut seen = [0u32; 37];
        let mut copies = 0;
        let mut linears = 0;
        let mut resets = 0;
        f.build(&last, |op| {
            match op {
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
                    ) || (Role::PrefillQkv as u32..=Role::Tensor128x256K32 as u32)
                        .contains(&(k.role as u32));
                    if linear {
                        linears += 1;
                        let expected_rows = if linears == 113 { outputs } else { rows };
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
                            assert_eq!(k.shared, 16);
                        }
                        Role::Argmax => {
                            assert_eq!(wide(k.parameters, 1000), f.logits_f32);
                            assert_eq!(wide(k.parameters, 1008), f.tokens);
                            assert_eq!(word(k.parameters, 32), outputs);
                        }
                        _ => {}
                    }
                }
                Op::Write { destination, bytes } => {
                    assert!(destination != 0 && !bytes.is_empty() && bytes.len() <= 1024);
                }
                Op::Copy {
                    source,
                    destination,
                    bytes,
                } => {
                    if bytes != 2048 {
                        assert_eq!((source, destination), (f.counter_zero, f.counters));
                        assert_eq!(bytes, if rows == 8192 { 1024 } else { outputs * 4 });
                        resets += 1;
                    } else {
                        assert_eq!(source, f.hidden + u64::from(last[copies]) * 2048);
                        assert_eq!(destination, f.selected + copies as u64 * 2048);
                        copies += 1;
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
        assert_eq!(seen[Role::Metadata as usize], 0);
        assert_eq!(seen[Role::Prefill as usize], 0);
        assert_eq!(seen[Role::Attention1 as usize], 0);
        assert_eq!(
            seen[Role::FiDecode as usize],
            if f.phase == 1 { 28 } else { 0 }
        );
        let ragged = seen[Role::FiRagged16 as usize]
            + seen[Role::FiRagged64 as usize]
            + seen[Role::FiRagged128 as usize];
        assert_eq!(ragged, if f.phase == 0 { 28 } else { 0 });
        assert_eq!(
            seen[Role::SplitK as usize],
            match rows {
                5 => 28,
                65 => 56,
                _ => 0,
            }
        );
        assert_eq!(
            resets,
            if rows == 8192 {
                28
            } else if outputs == 1 {
                1
            } else {
                0
            }
        );
    }
}
#[test]
fn changed_placement_is_used_and_failed_round_stops_emission() {
    let mut f = forward(5, 5, 8);
    let last = [0, 1, 2, 3, 4];
    f.layers[0].qkv_weight = 0x6100000000;
    let mut calls = 0;
    assert_eq!(
        f.build(&last, |op| {
            calls += 1;
            if let Op::Kernel(k) = op {
                if k.role == Role::Gemm {
                    assert_eq!(wide(k.parameters, 288), f.layers[0].qkv_weight);
                    return Err(Error::Busy);
                }
            }
            Ok(())
        }),
        Err(Error::Busy)
    );
    assert_eq!(calls, 6);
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
                assert_eq!(
                    entry.local_bytes,
                    if k.role == Role::Prefill { 32 } else { 0 }
                );
                // Reuse the real admitted entry and its immutable template, then
                // construct a complete QMD for this source forward's geometry.
                let cb = entry.constant(0).unwrap();
                let mut bank = vec![
                    0;
                    cb.size
                        .max(entry.parameter_base as usize + k.parameters.len())
                ];
                let mut p = std::mem::MaybeUninit::uninit();
                let w = modelos_gpu_native::ffi::DriverWindows {
                    local: 0x4000000000,
                    shared: 0x4100000000,
                };
                unsafe {
                    use modelos_gpu_native::ffi::*;
                    assert_eq!(
                        mos_native_entry_template(
                            data[*off..].as_ptr(),
                            *n,
                            name.as_ptr(),
                            name.len(),
                            0x4300000000,
                            0x4400000000,
                            bank.as_mut_ptr(),
                            bank.len(),
                            &w,
                            p.as_mut_ptr()
                        ),
                        0
                    );
                    let p = p.assume_init();
                    let mut rebound = p;
                    assert_eq!(
                        mos_native_rebind(
                            &p,
                            0x4400000000,
                            bank.as_mut_ptr(),
                            bank.len(),
                            k.parameters.as_ptr(),
                            k.parameters.len(),
                            &w,
                            &mut rebound
                        ),
                        0
                    );
                    let l = modelos_gpu_native::launch::Launch {
                        program: p.program,
                        code_bytes: p.code_bytes,
                        registers: p.registers,
                        shared_bytes: p.shared_section_bytes.max(1024) + k.shared,
                        local_bytes: p.local_bytes,
                        grid: k.grid,
                        block: k.block,
                        constants: p.constants,
                        release_address: 0x4500000000,
                        release_value: 73,
                    };
                    let mut qmd = [0; 96];
                    assert_eq!(
                        mos_native_qmd_with_local(
                            &l,
                            &modelos_gpu_native::launch::LocalStorage {
                                address: 0x4700000000,
                                bytes: 64 << 20,
                                bytes_per_thread: 32,
                                tpc_slots: 512
                            },
                            qmd.as_mut_ptr(),
                            bank.as_mut_ptr(),
                            bank.len()
                        ),
                        0
                    );
                }
            }
            Ok(())
        })
        .unwrap();
    }
}

#[test]
fn forward_c_abi_and_callback_failure_do_not_publish_partial_work() {
    use modelos_gpu_native::ffi::{mos_native_model_forward, ModelOp};
    use std::{
        io::Write,
        process::{Command, Stdio},
    };
    let source=format!("#include <stddef.h>\n#include <stdint.h>\ntypedef uint8_t u8; typedef uint32_t u32; typedef uint64_t u64;\n#include \"../engine/native-forward.h\"\n_Static_assert(sizeof(struct mos_native_forward)=={},\"forward size\");\n_Static_assert(offsetof(struct mos_native_forward,layers)=={},\"layers\");\n_Static_assert(sizeof(struct mos_native_model_op)=={},\"op size\");\n_Static_assert(offsetof(struct mos_native_model_op,parameters)=={},\"params\");\n",std::mem::size_of::<Forward>(),std::mem::offset_of!(Forward,layers),std::mem::size_of::<ModelOp>(),std::mem::offset_of!(ModelOp,parameters));
    let mut cc = Command::new("cc")
        .args([
            "-std=c11",
            "-fsyntax-only",
            "-x",
            "c",
            "-I",
            env!("CARGO_MANIFEST_DIR"),
            "-",
        ])
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    cc.stdin
        .take()
        .unwrap()
        .write_all(source.as_bytes())
        .unwrap();
    assert!(cc.wait().unwrap().success());
    unsafe extern "C" fn stop(context: *mut core::ffi::c_void, op: *const ModelOp) -> i32 {
        let count = unsafe { &mut *context.cast::<u32>() };
        *count += 1;
        assert_eq!(unsafe { (*op).role }, Role::Embedding as u32);
        -28
    }
    let f = forward(5, 5, 8);
    let last = [0u32, 1, 2, 3, 4];
    let mut count = 0u32;
    unsafe {
        assert_eq!(
            mos_native_model_forward(
                &f,
                last.as_ptr(),
                5,
                (&mut count as *mut u32).cast(),
                Some(stop)
            ),
            -28
        );
        assert_eq!(count, 1);
        assert_eq!(
            mos_native_model_forward(
                &f,
                last.as_ptr(),
                4,
                (&mut count as *mut u32).cast(),
                Some(stop)
            ),
            -22
        );
        assert_eq!(count, 1);
    }
}

#[test]
fn serial_library_branch_requires_a_real_zero_source_and_semaphore_binding() {
    let mut f = forward(8192, 64, 8);
    f.counters = 0;
    let last: Vec<_> = (0..64).map(|i| (i + 1) * 128 - 1).collect();
    let mut seen_serial = false;
    assert_eq!(
        f.build(&last, |op| {
            if let Op::Kernel(k) = op {
                if k.role == Role::Tensor128x256K32 {
                    seen_serial = true;
                }
            }
            Ok(())
        }),
        Err(Error::Invalid)
    );
    assert!(!seen_serial);
}

#[test]
fn mixed_prefix_step_stages_live_metadata_and_merges_both_original_attentions() {
    let mut f = forward(387, 3, 8);
    f.flashinfer.kv_lengths[..3].copy_from_slice(&[0, 129, 64]);
    let mut writes = std::collections::BTreeMap::new();
    let mut kernels = Vec::new();
    let mut copies = 0;
    f.build(&[128, 257, 386], |op| {
        match op {
            Op::Write { destination, bytes } => {
                assert!(writes.insert(destination, bytes.to_vec()).is_none());
            }
            Op::Kernel(k) => {
                kernels.push((k.role, k.parameters.to_vec()));
            }
            Op::Copy { .. } => {
                copies += 1;
            }
        }
        Ok(())
    })
    .unwrap();
    let qo = writes.get(&f.flashinfer.qo).unwrap();
    assert_eq!(
        qo.chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>(),
        [0, 129, 258, 387]
    );
    assert_eq!(
        writes.get(&f.flashinfer.last).unwrap(),
        &[1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]
    );
    for (role, count) in [
        (Role::FiRagged128, 28),
        (Role::FiPaged128, 28),
        (Role::FiReduce, 56),
        (Role::FiMerge, 28),
        (Role::FiDecode, 0),
    ] {
        assert_eq!(kernels.iter().filter(|(r, _)| *r == role).count(), count);
    }
    for (_, args) in kernels.iter().filter(|(r, _)| *r == Role::FiMerge) {
        assert_eq!(wide(args, 0), f.attention);
        assert_eq!(wide(args, 8), f.flashinfer.new_lse);
        assert_eq!(wide(args, 16), f.flashinfer.prefix_output);
        assert_eq!(wide(args, 24), f.flashinfer.prefix_lse);
        assert_eq!(wide(args, 32), f.attention);
    }
    assert!(
        kernels.len() + copies <= 512,
        "single native channel staging capacity exceeded"
    );
    // The two attentions each use distinct integer plans, while their
    // floating partials are ordered through reduction before they are reused.
    assert!(writes.contains_key(&f.flashinfer.integer));
    assert!(writes.contains_key(&f.flashinfer.prefix_integer));
    f.flashinfer.integer = 0;
    let mut writes_after_rejection = 0;
    assert!(f
        .build(&[128, 257, 386], |op| {
            if matches!(op, Op::Write { .. }) {
                writes_after_rejection += 1;
            }
            Ok(())
        })
        .is_err());
    assert_eq!(writes_after_rejection, 0);
}
