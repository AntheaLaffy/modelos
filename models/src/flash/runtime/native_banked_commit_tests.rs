// SPDX-License-Identifier: MIT
//! Actual retained bank/frame mappings and original ABIs, without device math.
use super::*;
use crate::flash::runtime::NativeCommitInputs;
use crate::flash::{
    arch, native_commit as c, native_ple as ple, native_qsa as qsa,
    vocabulary::{self as v, BankGroup, BankGroups},
};
use core::cell::UnsafeCell;
use modelos_core::{
    gpu::{entry::DriverWindows, launch::LocalStorage, program::Storage},
    model::graph::Places,
};

struct Base;
impl Places for Base {
    fn weight(&self, _: u32, _: u32) -> modelos_core::Result<(u64, u64)> {
        Err(Error::Invalid)
    }
    fn state(&self, _: u32) -> modelos_core::Result<(u64, u64)> {
        Err(Error::Invalid)
    }
    fn live(&self, _: u32, _: u32) -> modelos_core::Result<(u64, u64)> {
        Err(Error::Invalid)
    }
}
fn args<T: Copy>(raw: &[u8]) -> T {
    let mut padded = [0; 1024];
    padded[..raw.len()].copy_from_slice(raw);
    crate::flash::record(&padded, 0).unwrap()
}

pub(super) fn exercise(
    owner: &mut Owner,
    model: &Model<'_>,
    banks: &[BankBinding<'_>],
    state: &[&Mapping],
    native: &NativeExecutionFrame<'_>,
) {
    let groups = [
        BankGroup {
            bank: &banks[1],
            first: 0,
            rows: 2,
        },
        BankGroup {
            bank: &banks[0],
            first: 2,
            rows: 1,
        },
    ];
    let groups = BankGroups::new(&groups, 3);
    assert_eq!((groups.groups().len(), groups.rows()), (2, 3));
    let layout = native.layout;
    let window = unsafe {
        NativeWindowFrame::initialize_rows(
            layout.window,
            model,
            &[17, 19, 23],
            [30, 31, 7].into_iter(),
            false,
            native.cpu(layout.window_host),
            native.host.sub(layout.window_host.offset, layout.window_host.bytes).unwrap(),
            native.workspace.sub(layout.window_device.offset, layout.window_device.bytes).unwrap(),
        )
    }
    .unwrap();
    let version0 = native.version(0);
    let version1 = native.version(1);
    assert_eq!(window.inputs().tokens(), [17, 19, 23]);
    assert_eq!(
        unsafe { window.inputs().positions() }
            .unwrap()
            .words()
            .chunks_exact(4)
            .map(|r| r[0])
            .collect::<Vec<_>>(),
        [30, 31, 7]
    );
    let stride = window.layout().capacity as usize + 2;
    assert_eq!(stride, 10);
    let read = |places: &dyn Places| {
        let (address, bytes) = places.live(0, v::NATIVE_COMMIT_HOST).unwrap();
        assert_eq!(bytes, 2 * stride as u64 * 4);
        unsafe {
            core::slice::from_raw_parts(
                native
                    .cpu
                    .as_ptr()
                    .cast::<u8>()
                    .add((address - native.host.address() - layout.window_host.offset) as usize)
                    .cast::<i32>(),
                bytes as usize / 4,
            )
        }
        .to_vec()
    };
    {
        let (places, _) = unsafe { window.prepare_banked_commit(groups, &[1, 1], &Base) }.unwrap();
        let before = read(&places);
        assert_eq!(&before[..3], &[1, 0, 30]);
        assert!(before[3..stride].iter().all(|&n| n == -1));
        assert_eq!(&before[stride..stride + 3], &[1, 0, 7]);
        assert!(before[stride + 3..].iter().all(|&n| n == -1));
        assert_eq!(read(&places), before);
    }
    let (commit_places, commit_groups) =
        unsafe { window.prepare_banked_commit(groups, &[2, 1], &Base) }.unwrap();
    let records = read(&commit_places);
    assert_eq!(&records[..4], &[2, 1, 30, 31]);
    assert!(records[4..stride].iter().all(|&n| n == -1));
    assert_eq!(&records[stride..stride + 3], &[1, 0, 7]);
    let record_device = commit_places.live(0, v::NATIVE_COMMIT_RECORDS).unwrap().0;
    let g = model.prompt().weights().geometry().unwrap();
    let n = u64::from(g.n) * 4;
    let d = n * u64::from(g.hc);
    let history = 9 * d;
    let mut spans = Vec::new();
    for role in 32..=36 {
        let w = model.prompt().weights().tensor(1, role).unwrap();
        spans.push((
            w.data,
            u64::from(w.ne0) * u64::from(w.ne1.max(1)) * if w.kind == 30 { 2 } else { 4 },
        ));
    }
    spans.push((model.prompt().weights().state().unwrap().ple_conv, d * 2));
    for layer in (g.attention_interval - 1..g.layers).step_by(g.attention_interval as usize) {
        for role in [21, 22, 25, 26] {
            let w = model.prompt().weights().tensor(layer, role).unwrap();
            spans.push((w.data, u64::from(w.ne0) * 4));
        }
    }
    let rotary = model.rotary().unwrap();
    let table = u64::from(rotary.max_pos) * u64::from(g.rope_dims / 2) * 4;
    spans.extend([(rotary.cos, table), (rotary.sin, table)]);
    let mut spans: Vec<_> = spans
        .into_iter()
        .map(|(a, n)| (a & !4095, (a + n).next_multiple_of(4096)))
        .collect();
    spans.sort();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (a, b) in spans {
        if let Some(last) = merged.last_mut().filter(|last| a <= last.1) {
            last.1 = last.1.max(b);
        } else {
            merged.push((a, b));
        }
    }
    let weights: Vec<_> = merged
        .into_iter()
        .map(|(a, b)| owner.map(a, b - a))
        .collect();
    let roles = [
        ple::NORM_KEY,
        ple::GATE_KEY,
        ple::BROADCAST_KEY,
        ple::CONV_KEY,
        ple::ADVANCE_KEY,
        qsa::SNAPSHOT_KEY,
        crate::flash::native_mmvf::key(1).unwrap(),
        crate::flash::native_mmvf::key(2).unwrap(),
        c::CONV_KEY,
        c::STEP_KEY,
        c::index_key(true),
        c::COPY_KEY,
        "_ZN6sglang11speculative16VerifyTreeGreedyIliEEvPT_S3_S3_PT0_S5_S5_S5_S5_jjj",
    ]
    .map(|name| model.prompt().kernel_role(name).unwrap().unwrap());
    let registry::Modules {
        modules,
        code,
        indices,
        mut templates,
        max_local,
    } = registry::modules_with(model, owner, &roles);
    let command = owner.map_in(Tier::Ram, 0x4000000000, (1 << 20) + 8192);
    let prompt_data = owner.map(0x8000000000, 1 << 30);
    let seed = owner.map_in(Tier::Ram, 0x8500000000, 4096);
    let windows = DriverWindows {
        shared: 0x5000000000,
        local: 0x5800000000,
    };
    let (entries, functions) = registry::register(
        model,
        &indices,
        &modules,
        &code,
        &mut templates,
        command.virtual_address(),
        &windows,
    );
    let (_, local_bytes) = LocalStorage::requirements(max_local, 512).unwrap();
    let local = owner.map(0x6000000000, local_bytes);
    {
        let mut maps = state.to_vec();
        maps.extend(weights.iter());
        maps.extend(code.iter());
        maps.extend([
            native.host.mapping(),
            native.workspace.mapping(),
            &command,
            &local,
            &seed,
        ]);
        // The production prompt QSA keeps its TC scorer for >8 rows and its
        // complete recording unchanged when the coherent positions advance.
        for rows in [3, 257] {
            let chunk = |i: u64| MappedRange::new(&prompt_data, i * (64 << 20), 64 << 20);
            let mut positions = vec![0; rows as usize * 4];
            let mut first = None;
            for position in [0, 33] {
                crate::flash::qsa::PositionRows::write_iter(&mut positions, position..position + rows, g.idx_top_k, 4);
                let mut calls = Vec::new();
                model.qsa_calls(&crate::flash::qsa::Qsa {
                    layer: g.attention_interval - 1, rows, bank: &banks[0],
                    positions: unsafe { crate::flash::qsa::PositionRows::after_upload(&positions, chunk(0)) },
                    head_positions: MappedRange::new(&prompt_data, 1 << 20,
                        512 * u64::from(g.heads + g.kv_heads + g.idx_heads) * 4),
                    buffers: crate::flash::qsa::Buffers {
                        mixed_f16: chunk(1), mixed_bf16: chunk(2), mixed_low: None,
                        key: chunk(3), value: chunk(4), query_gate: chunk(5), query: chunk(6),
                        index_key: chunk(7), index_query: chunk(8), scores: chunk(9), ids: chunk(10),
                        attention: chunk(11), attention_f16: chunk(12), output: chunk(13), scratch: chunk(14),
                    },
                }, &maps, &mut |call| {
                    calls.push((call.index, call.parameters.to_vec(), call.grid, call.block, call.shared));
                    Ok(())
                }).unwrap();
                assert_eq!(calls.iter().filter(|call| call.0 == 40).count(), rows.div_ceil(256) as usize);
                if let Some(first) = &first { assert_eq!(&calls, first); } else { first = Some(calls); }
            }
        }
        let arguments = |groups: v::BankGroups<'_, '_>| {
            let mut ports = Vec::new();
            for group in groups.groups() {
                let schema = model.slot_schema(group.bank.selected()).unwrap();
                ports.resize(((group.first + 1) * schema.ranges()) as usize, 0);
                for i in 0..schema.ranges() {
                    ports[(group.first * schema.ranges() + i) as usize] = schema.range(i).unwrap().1;
                }
            }
            ports
        };
        let mut calls = Vec::new();
        let role = |name| model.prompt().kernel_role(name).unwrap().unwrap();
        let mut sink = |call: crate::flash::program::Call<'_>| {
            calls.push(call.parameters.to_vec());
            Ok(())
        };
        use ple::decode_ple_buffer as p;
        model
            .native_ple_banked_calls(&ple::Buffers {
                    rows: 3,
                    bank: &banks[0],
                    input: window.ple_buffer(p::INPUT).unwrap(),
                    residual: window.inputs().residual().unwrap(),
                    key: window.ple_buffer(p::KEY).unwrap(),
                    value: window.ple_buffer(p::VALUE).unwrap(),
                    key_norm: window.ple_buffer(p::KEY_NORM).unwrap(),
                    normalized: window.ple_buffer(p::NORMALIZED).unwrap(),
                    gate: window.ple_buffer(p::GATE).unwrap(),
                    gated: window.ple_buffer(p::GATED).unwrap(),
                    conv: window.ple_buffer(p::CONV).unwrap(),
                    snapshots: window.ple_snapshots().unwrap(),
                }, groups, &maps, &mut sink)
            .unwrap();
        assert_eq!(calls.len(), 28);
        let (canonical, bytes) = crate::flash::state::ple_history(model.state().unwrap()).unwrap();
        assert_eq!(bytes, history);
        for (group, start) in groups.groups().iter().zip([0, 18]) {
            let bank = group.bank.range(canonical, bytes).unwrap();
            for row in 0..group.rows as usize {
                let at = start + 2 + row * 8;
                let conv = args::<ple::ConvResidual>(&calls[at + 5]);
                let advance = args::<ple::Advance>(&calls[at + 6]);
                let snapshot = args::<qsa::Snapshot>(&calls[at + 7]);
                assert_eq!(conv.history, bank.address());
                assert_eq!(advance.history, bank.address());
                assert_eq!(snapshot.input, bank.address());
                assert_eq!(
                    conv.hidden,
                    window.inputs().residual().unwrap().address()
                        + (u64::from(group.first) + row as u64) * d
                );
                assert_eq!(
                    snapshot.output,
                    window.ple_snapshots().unwrap().address()
                        + (u64::from(group.first) + row as u64) * history
                );
            }
        }
        for layer in 0..g.layers {
            calls.clear();
            let mut sink = |call: crate::flash::program::Call<'_>| {
                calls.push(call.parameters.to_vec());
                Ok(())
            };
            match window.commit_inputs(layer).unwrap() {
                NativeCommitInputs::Gdn {
                    qkv,
                    convolved,
                    gate,
                    beta,
                    ..
                } => {
                    let records =
                        modelos_core::image::retained_range(&maps, record_device, 2 * stride as u64 * 4)
                            .unwrap();
                    assert!(model
                        .native_gdn_banked_commit_calls(&c::GdnInput {
                                layer,
                                records,
                                qkv,
                                convolved,
                                gate,
                                beta
                            }, groups, [role(c::CONV_KEY), role(c::STEP_KEY)], &mut sink)
                        .is_err());
                    model
                        .native_gdn_banked_commit_calls(&c::GdnInput {
                                layer,
                                records,
                                qkv,
                                convolved,
                                gate,
                                beta,
                            }, commit_groups, [role(c::CONV_KEY), role(c::STEP_KEY)], &mut sink)
                        .unwrap();
                    assert_eq!(calls.len(), 4);
                    let (a, bytes) = crate::flash::state::gdn_layer(
                        model.state().unwrap(),
                        layer - layer / g.attention_interval,
                    )
                    .unwrap();
                    for (i, group) in groups.groups().iter().enumerate() {
                        let conv = args::<c::ConvLayers>(&calls[i * 2]);
                        let step = args::<c::StepLayers>(&calls[i * 2 + 1]);
                        let selected = group.bank.range(a, bytes).unwrap().address();
                        let record =
                            record_device + i as u64 * stride as u64 * 4;
                        assert_eq!(conv.keep, record);
                        assert_eq!(step.keep, record);
                        assert_eq!(step.state, selected);
                        assert_eq!(
                            conv.history,
                            selected + model.prompt().weights().state().unwrap().gdn_conv_offset
                        );
                        assert_eq!(conv.qkv, qkv.address() + u64::from(group.first) * 10240 * 4);
                        assert_eq!(
                            step.convolved,
                            convolved.address() + u64::from(group.first) * 10240 * 4
                        );
                        assert_eq!(
                            step.gate,
                            gate.address() + u64::from(group.first) * u64::from(g.hv) * 4
                        );
                    }
                }
                NativeCommitInputs::Qsa {
                    index_key,
                    snapshot,
                } => {
                    let records =
                        modelos_core::image::retained_range(&maps, record_device, 2 * stride as u64 * 4)
                            .unwrap();
                    model
                        .native_qsa_banked_commit_calls(&c::IndexInput {
                                layer,
                                records,
                                key: index_key,
                                snapshot,
                            }, commit_groups, role(c::index_key(true)), &maps, &mut sink)
                        .unwrap();
                    assert_eq!(calls.len(), 2);
                    let state = crate::flash::state::qsa_layer(
                        model.state().unwrap(),
                        layer / g.attention_interval,
                    )
                    .unwrap();
                    let tail = u64::from(state.index_block - 1) * u64::from(state.index_width) * 4;
                    for (i, group) in groups.groups().iter().enumerate() {
                        let p = args::<c::IndexAppendLayers>(&calls[i]);
                        assert_eq!(
                            p.positions,
                            record_device
                                + i as u64 * stride as u64 * 4
                                + 8
                        );
                        assert_eq!(p.steps, group.rows);
                        assert_eq!(
                            p.input,
                            index_key.address() + u64::from(group.first) * u64::from(g.idx_dim) * 4
                        );
                        assert_eq!(
                            p.layers.tail_source[0],
                            snapshot.address() + u64::from(group.first) * tail
                        );
                        assert_eq!(
                            p.layers.tail[0],
                            group.bank.range(state.running.tail, tail)
                                .unwrap()
                                .address()
                        );
                    }
                }
            }
        }
        calls.clear();
        model
            .native_ple_banked_commit_calls(&c::PleInput {
                    records: modelos_core::image::retained_range(
                        &maps,
                        record_device,
                        2 * stride as u64 * 4,
                    )
                    .unwrap(),
                    snapshots: window.ple_snapshots().unwrap(),
                }, commit_groups, role(c::COPY_KEY), &mut |call| {
                    calls.push(call.parameters.to_vec());
                    Ok(())
                })
            .unwrap();
        for (i, group) in groups.groups().iter().enumerate() {
            let p = args::<c::CopyIndexed>(&calls[i]);
            assert_eq!(
                p.index,
                record_device + i as u64 * stride as u64 * 4 + 4
            );
            assert_eq!(
                p.input,
                window.ple_snapshots().unwrap().address() + u64::from(group.first) * history
            );
            assert_eq!(
                p.output,
                group.bank.range(canonical, history)
                    .unwrap()
                    .address()
            );
        }
        let works = [
            Work {
                handle: modelos_core::Handle {
                    slot: 1,
                },
                request: 1,
                position: 30,
                token: 17,
                count: 2,
            },
            Work {
                handle: modelos_core::Handle {
                    slot: 2,
                },
                request: 2,
                position: 7,
                token: 23,
                count: 1,
            },
        ];
        for commit in [false, true] {
            let places = window.places(&Base, crate::flash::runtime::Stage::Inputs);
            let (graph, places, arena, segments, groups): (_, &dyn Places, _, _, _) = if commit {
                (
                    window.commit(),
                    &commit_places,
                    window.inputs().arena().address(),
                    1 << arch::segment::COMMIT,
                    commit_groups,
                )
            } else {
                (
                    window.ple(),
                    &places,
                    window.ple_arena().address(),
                    1 << arch::segment::ATTENTION,
                    groups,
                )
            };
            let mut stage = vec![0; 1 << 20];
            let mut push = vec![0; 1024];
            let signal = UnsafeCell::new(0);
            let mut template = Storage {
                        descriptors: MappedRange::new(&command, 0, 1 << 20),
                        descriptor_source: None,
                        descriptor_bytes: &mut stage,
                        push: MappedRange::new(&command, 1 << 20, 4096),
                        push_words: &mut push,
                        signal: MappedRange::new(&command, (1 << 20) + 4096, 4),
                        signal_cpu: &signal,
                        value: 91,
                        windows: DriverWindows {
                            shared: windows.shared,
                            local: windows.local,
                        },
                        local: LocalStorage {
                            address: local.virtual_address(),
                            bytes: local.bytes(),
                            bytes_per_thread: max_local,
                            tpc_slots: 512,
                        },
                        timing: None,
                        initialize_context: true,
                    };
            let preparation = native.preparation();
            let frame_slot = preparation.slots().reserve().unwrap();
            let (mut commands, relocations) = unsafe { preparation.slot_recording_storage(&frame_slot, template.windows, template.local) }.unwrap();
            commands.value = template.value;
            commands.initialize_context = template.initialize_context;
            let mut sequence = commands.record(Some(relocations), &[]);
            model.compile_graph(&[crate::flash::vocabulary::Part {
                        banks: groups,
                        rows: 3,
                        graph: graph,
                        layers: 0..g.layers,
                        segments: segments,
                        arena: arena,
                        places: crate::flash::vocabulary::PlanPlaces::new(places),
                    }], &[], None, crate::flash::program::Registry {
                        entries: &entries,
                        functions: &functions,
                    }, &mut sequence, &maps, None, None).unwrap();
            let program = sequence.finish_template().unwrap();
            assert_eq!(program.recording.kernels, if commit { 171 } else { 29 });
            if commit {
                // The original head's final mapped readback and the real Commit
                // suffix share one recording with GPU acceptance.
                let mut raw = [0; 1024];
                let mut writer = modelos_core::model::graph::Writer::<0, 0, 1, 64>::new([]);
                let live = |index| modelos_core::model::graph::Operand { kind: modelos_core::model::graph::Operand::LIVE, index };
                writer.stage("mapped_i32", 0, 0, 0, 0, arch::segment::HEAD,
                    &[live(v::NATIVE_WINDOW_TOKENS), live(v::NATIVE_TARGET_IDS)]).unwrap();
                let used = writer.finish(&mut raw).unwrap();
                let head = modelos_core::model::graph::Graph::parse(&raw[..used]).unwrap();
                for banked in [false, true] {
                  let single = [v::BankGroup { bank: &banks[0], first: 0, rows: 3 }];
                  let selected = if banked { groups } else { v::BankGroups::new(&single, 3) };
                  let mut original = None;
                  for known_seed in [None, Some(41)] {
                    let next = unsafe { native.window_rows(model, &[17, 19, 23], &[30, 31, 32], false) }.unwrap();
                    let mut seeds = [None; crate::flash::runtime::MAX_WINDOW];
                    seeds[0] = Some((full(&seed).sub(0,4).unwrap(), known_seed));
                    unsafe { next.prepare_acceptance(if banked { None } else { Some(false) }, seeds) };
                    let parts = [
                        v::Part {
                            banks: selected,
                            rows: 3,
                            graph: &head, layers: 0..1, segments: 1 << arch::segment::HEAD,
                            arena: 0, places: next.places(&Base, crate::flash::runtime::Stage::Head { acceptance: true }),
                        },
                        v::Part {
                            banks: selected,
                            rows: 3,
                            graph: next.commit(), layers: 0..g.layers, segments: 1 << arch::segment::COMMIT,
                            arena: next.inputs().arena().address(),
                            places: next.places(&Base, crate::flash::runtime::Stage::Commit { banked }),
                        },
                    ];
                    let mut storage = Some(Storage {
                        descriptor_bytes: &mut *template.descriptor_bytes,
                        push_words: &mut *template.push_words,
                        ..template
                    });
                    let compiled = support::record(&mut storage, &None.into_iter().collect::<Vec<_>>(), |sequence| model.compile_graph(&parts, &[], None, crate::flash::program::Registry { entries: &entries, functions: &functions }, sequence, &maps, None, None)).unwrap();
                    let address = seed.virtual_address();
                    let source = next.places(&Base,crate::flash::runtime::Stage::Head { acceptance:false }).live(0,v::NATIVE_TARGET_IDS).unwrap().0;
                    let mut prefix = Vec::new();
                    for word in [address, source, 1] { prefix.extend_from_slice(&word.to_le_bytes()); }
                    assert!(compiled.1.descriptor_bytes[..compiled.0.bytes].windows(prefix.len()).any(|p| p == prefix));
                    // Seed origin changes only the table, never the command image.
                    let bytes = (compiled.1.descriptor_bytes[..compiled.0.bytes].to_vec(),
                        compiled.1.push_words[..compiled.0.words].to_vec());
                    if let Some(original) = &original { assert_eq!(original, &bytes); }
                    else { original = Some(bytes); }
                    // Head, GPU acceptance, seed selection and Commit stay in one Program.
                    assert_eq!(compiled.0.kernels, if banked { 173 } else { 90 });
                  }
                }
            }
            if commit {
                let descriptors = program.descriptors.to_vec();
                let push = program.push_words.to_vec();
                let slot = frame_slot;
                let mut key = modelos_core::model::graph::TemplateKey {
                    image: preparation.image, shape: crate::flash::arch::EXECUTION_CLASS,
                    pass: None, mask: u32::MAX, dimensions: [0; 20],
                };
                key.dimensions[0] = 3;
                let installed = unsafe { preparation.retain_and_install(&program, &[], key, Default::default()) }.unwrap();
                let mut spare = Some(commands);
                let next = unsafe { native.window_rows(model, &[29, 31, 37], &[50, 51, 11], false) }.unwrap();
                let (places, _) = unsafe { next.prepare_banked_commit(groups, &[1, 1], &Base) }.unwrap();
                let records = read(&places);
                assert_eq!(&records[..3], &[1, 0, 50]);
                assert_eq!(&records[stride..stride + 3], &[1, 0, 11]);
                let second = support::record(&mut spare, &None.into_iter().collect::<Vec<_>>(), |sequence| model.compile_graph(&[crate::flash::vocabulary::Part {
                        banks: groups,
                        rows: 3,
                        graph, layers: 0..g.layers, segments, arena,
                        places,
                    }], &[], None, crate::flash::program::Registry { entries: &entries, functions: &functions }, sequence, &maps, None, None)).unwrap();
                assert!(unsafe { support::submission(&second.1, second.0, &maps) }.is_ok());
                let bound = unsafe { modelos_core::model::program::bind(
                    installed, slot, second.1, (&[], &arguments(groups)), &[],
                ) }.unwrap();
                assert!(preparation.slots().reserve().is_none());
                assert!(unsafe { bound.submission(&maps) }.requires_compute());
                let original_id = bound.program();
                drop(bound);
                for _ in 0..32 {
                    let slot = preparation.slots().reserve().unwrap();
                    let (mut replay, _) = unsafe { preparation.slot_recording_storage(&slot, template.windows, template.local) }.unwrap();
                    assert_eq!(&replay.descriptor_bytes[..descriptors.len()], descriptors);
                    assert_eq!(&replay.push_words[..push.len()], push);
                    replay.value = template.value;
                    replay.initialize_context = template.initialize_context;
                    let bound = unsafe { modelos_core::model::program::bind(installed, slot, replay, (&[], &arguments(groups)), &[]) }.unwrap();
                    assert!(unsafe { bound.submission(&maps) }.requires_compute());
                    drop(bound);
                }
                // Rebind the same retained Commit to the opposite state banks.
                // Compare all command bytes with an independent original-kernel recording.
                let swapped = [
                    v::BankGroup { bank: &banks[0], first: 0, rows: 2 },
                    v::BankGroup { bank: &banks[1], first: 2, rows: 1 },
                ];
                let swapped = v::BankGroups::new(&swapped, 3);
                let (places, swapped) = unsafe { next.prepare_banked_commit(swapped, &[2, 1], &Base) }.unwrap();
                let installed = unsafe { preparation.cached(&key) }.unwrap();
                let slot = preparation.slots().reserve().unwrap();
                slot.begin_recording();
                let (mut fresh, sites) = unsafe { preparation.slot_recording_storage(&slot, template.windows, template.local) }.unwrap();
                fresh.value = template.value;
                fresh.initialize_context = template.initialize_context;
                let mut sequence = fresh.record(Some(sites), &[]);
                model.compile_graph(&[v::Part {
                    banks: swapped, rows: 3, graph, layers: 0..g.layers, segments, arena,
                    places,
                }], &[], None, crate::flash::program::Registry { entries: &entries, functions: &functions },
                    &mut sequence, &maps, None, None).unwrap();
                let reference = sequence.finish_template().unwrap();
                let expected = (reference.descriptors.to_vec(), reference.push_words.to_vec());
                drop(slot);
                let slot = preparation.slots().reserve().unwrap();
                let (mut replay, _) = unsafe { preparation.slot_recording_storage(&slot, template.windows, template.local) }.unwrap();
                replay.value = template.value;
                replay.initialize_context = template.initialize_context;
                let bound = unsafe { modelos_core::model::program::bind(installed, slot, replay,
                    (&[], &arguments(swapped)), &[]) }.unwrap();
                assert_eq!(bound.program(), original_id);
                drop(bound);
                let slot = preparation.slots().reserve().unwrap();
                let (replay, _) = unsafe { preparation.slot_recording_storage(&slot, template.windows, template.local) }.unwrap();
                assert_eq!(&replay.descriptor_bytes[installed.commands.0.clone()], expected.0);
                assert_eq!(&replay.push_words[installed.commands.1.clone()], expected.1);
                drop(slot);
                // Record a genuinely different width, then alternate both
                // original CUBIN command images through the same public slot.
                let short_groups = [
                    v::BankGroup { bank: groups.groups()[0].bank, first: 0, rows: 1 },
                    v::BankGroup { bank: groups.groups()[1].bank, first: 1, rows: 1 },
                ];
                let short_groups = v::BankGroups::new(&short_groups, 2);
                let next = unsafe { native.window_rows(model, &[29, 31], &[50, 11], false) }.unwrap();
                let (places, short_groups) = unsafe { next.prepare_banked_commit(short_groups, &[1, 1], &Base) }.unwrap();
                let slot = preparation.slots().reserve().unwrap();
                let (mut commands, relocations) = unsafe { preparation.slot_recording_storage(&slot, template.windows, template.local) }.unwrap();
                commands.value = template.value;
                commands.initialize_context = template.initialize_context;
                let mut sequence = commands.record(Some(relocations), &[]);
            model.compile_graph(&[v::Part {
                    banks: short_groups, rows: 2,
                    graph, layers: 0..g.layers, segments, arena,
                    places,
                }], &[], None, crate::flash::program::Registry { entries: &entries, functions: &functions }, &mut sequence, &maps, None, None).unwrap();
            let short = sequence.finish_template().unwrap();
                let short_descriptors = short.descriptors.to_vec();
                let short_push = short.push_words.to_vec();
                assert_ne!(short_descriptors, descriptors);
                let mut short_key = key;
                short_key.dimensions[0] = 2;
                let installed = unsafe { preparation.retain_and_install(&short, &[], short_key, Default::default()) }.unwrap();
                let bound = unsafe { modelos_core::model::program::bind(installed, slot, commands, (&[], &arguments(short_groups)), &[]) }.unwrap();
                let short_id = bound.program();
                assert_ne!(short_id, original_id);
                drop(bound);
                // Independently record the original kernels at the selected
                // arena window, then compare every descriptor and push word.
                let short_commands = installed.commands.clone();
                let slot = preparation.slots().reserve().unwrap();
                slot.begin_recording();
                let (mut fresh, sites) = unsafe { preparation.slot_recording_storage(&slot, template.windows, template.local) }.unwrap();
                fresh.value = template.value;
                fresh.initialize_context = template.initialize_context;
                fresh.descriptors = fresh.descriptors.sub(short_commands.0.start as u64, short_commands.0.len() as u64).unwrap();
                fresh.descriptor_source = fresh.descriptor_source.map(|source|
                    source.sub(short_commands.0.start as u64, short_commands.0.len() as u64).unwrap());
                fresh.descriptor_bytes = &mut fresh.descriptor_bytes[short_commands.0.clone()];
                fresh.push = fresh.push.sub((short_commands.1.start * 4) as u64, (short_commands.1.len() * 4) as u64).unwrap();
                fresh.push_words = &mut fresh.push_words[short_commands.1.clone()];
                let mut sequence = fresh.record(Some(sites), &[]);
                model.compile_graph(&[v::Part {
                    banks: short_groups, rows: 2, graph, layers: 0..g.layers, segments, arena, places,
                }], &[], None, crate::flash::program::Registry { entries: &entries, functions: &functions },
                    &mut sequence, &maps, None, None).unwrap();
                let reference = sequence.finish_template().unwrap();
                let short_descriptors = reference.descriptors.to_vec();
                let short_push = reference.push_words.to_vec();
                drop(slot);
                for step in 0..32 {
                    let (key, id, descriptors, push) = if step % 2 == 0 {
                        (key, original_id, &descriptors, &push)
                    } else { (short_key, short_id, &short_descriptors, &short_push) };
                    let installed = unsafe { preparation.cached(&key) }.unwrap();
                    let slot = preparation.slots().reserve().unwrap();
                    let (mut commands, relocations) = unsafe { preparation.slot_recording_storage(&slot, template.windows, template.local) }.unwrap();
                    commands.value = template.value;
                    commands.initialize_context = template.initialize_context;
                    let ports = arguments(if step % 2 == 0 { groups } else { short_groups });
                    let bound = unsafe { modelos_core::model::program::bind(installed, slot, commands, (&[], &ports), &[]) }.unwrap();
                    assert_eq!(bound.program(), id);
                    assert!(unsafe { bound.submission(&maps) }.requires_compute());
                    drop(bound);
                    let slot = preparation.slots().reserve().unwrap();
                    let (commands, _) = unsafe { preparation.slot_recording_storage(&slot, template.windows, template.local) }.unwrap();
                    assert_eq!(&commands.descriptor_bytes[installed.commands.0.clone()], descriptors);
                    assert_eq!(&commands.push_words[installed.commands.1.clone()], push);
                }
            }
        }
    }
    assert_eq!(native.version(0), version0);
    assert_eq!(native.version(1), version1);
    owner.retire(local);
    owner.retire(seed);
    owner.retire(prompt_data);
    owner.retire(command);
    for m in code {
        owner.retire(m);
    }
    for m in weights {
        owner.retire(m);
    }
}
