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
    gpu::{entry::DriverWindows, execution::Key, launch::LocalStorage, program::Storage},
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
    // Groups must be contiguous from row 0, non-empty, on distinct banks and
    // cover exactly the active rows.
    let group = |bank: usize, first, rows| BankGroup {
        bank: &banks[bank],
        first,
        rows,
    };
    assert!(BankGroups::new(&[], 3).is_err());
    assert!(BankGroups::new(&groups, 0).is_err());
    assert!(BankGroups::new(&groups, 4).is_err());
    assert!(BankGroups::new(&groups, 2).is_err());
    assert!(BankGroups::new(&[group(1, 1, 2)], 3).is_err());
    assert!(BankGroups::new(&[group(1, 0, 0), group(0, 0, 3)], 3).is_err());
    assert!(BankGroups::new(&[group(1, 0, 2), group(1, 2, 1)], 3).is_err());
    assert!(BankGroups::new(&[group(1, 0, u32::MAX), group(0, u32::MAX, 1)], 3).is_err());
    let groups = BankGroups::new(&groups, 3).unwrap();
    assert_eq!((groups.groups().len(), groups.rows()), (2, 3));
    // A commit record needs a capacity of at least the rows.
    assert!(groups.for_commit(2).is_err());
    assert!(groups.for_commit(u32::MAX).is_err());
    let layout = native.layout;
    let window = unsafe {
        NativeWindowFrame::initialize_rows(
            layout.window,
            model,
            &[17, 19, 23],
            [30, 31, 7].into_iter(),
            false,
            native.cpu(layout.window_host),
            range(native.host, layout.window_host).unwrap(),
            range(native.workspace, layout.window_device).unwrap(),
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
        assert_eq!(&before[..3], &[1, 0, 7]);
        assert!(before[3..stride].iter().all(|&n| n == -1));
        assert_eq!(&before[stride..stride + 3], &[1, 0, 30]);
        assert!(before[stride + 3..].iter().all(|&n| n == -1));
        assert_eq!(read(&places), before);
    }
    let (commit_places, commit_groups) =
        unsafe { window.prepare_banked_commit(groups, &[2, 1], &Base) }.unwrap();
    let records = read(&commit_places);
    assert_eq!(&records[..3], &[1, 0, 7]);
    assert_eq!(&records[stride..stride + 4], &[2, 1, 30, 31]);
    assert!(records[stride + 4..].iter().all(|&n| n == -1));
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
        let w = model.prompt().weights().tensor(layer, 25).unwrap();
        spans.push((w.data, u64::from(w.ne0) * 4));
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
        ]);
        let mut calls = Vec::new();
        let role = |name| model.prompt().kernel_role(name).unwrap().unwrap();
        let mut sink = |call: crate::flash::program::Call<'_>| {
            calls.push(call.parameters.to_vec());
            Ok(())
        };
        use arch::decode_ple_buffer as p;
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
            let bank = model.bank_operand(group.bank, canonical, bytes).unwrap();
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
                        crate::flash::program::locate(&maps, record_device, 2 * stride as u64 * 4)
                            .unwrap();
                    assert!(model
                        .native_gdn_banked_commit_calls(&c::GdnInput {
                                layer,
                                rows: 3,
                                bank: &banks[0],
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
                                rows: 3,
                                bank: &banks[0],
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
                        let selected = model.bank_operand(group.bank, a, bytes).unwrap().address();
                        let record =
                            record_device + u64::from(group.bank.selected()) * stride as u64 * 4;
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
                        crate::flash::program::locate(&maps, record_device, 2 * stride as u64 * 4)
                            .unwrap();
                    model
                        .native_qsa_banked_commit_calls(&c::IndexInput {
                                layer,
                                rows: 3,
                                bank: &banks[0],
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
                                + u64::from(group.bank.selected()) * stride as u64 * 4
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
                            model
                                .bank_operand(group.bank, state.running.tail, tail)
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
                    rows: 3,
                    bank: &banks[0],
                    records: crate::flash::program::locate(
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
                record_device + u64::from(group.bank.selected()) * stride as u64 * 4 + 4
            );
            assert_eq!(
                p.input,
                window.ple_snapshots().unwrap().address() + u64::from(group.first) * history
            );
            assert_eq!(
                p.output,
                model
                    .bank_operand(group.bank, canonical, history)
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
            let program = model
                .compile_graph(
                    &[crate::flash::vocabulary::Part {
                        graph: graph,
                        layers: 0..g.layers,
                        segments: segments,
                        arena: arena,
                        places: places,
                    }],
                    3,
                    &[],
                    &[],
                    crate::flash::vocabulary::StateBanks::Groups(groups),
                    None,
                    crate::flash::program::Registry {
                        entries: &entries,
                        functions: &functions,
                    },
                    &mut Some(Storage {
                        descriptors: MappedRange::new(&command, 0, 1 << 20).unwrap(),
                        descriptor_source: None,
                        descriptor_bytes: &mut stage,
                        push: MappedRange::new(&command, 1 << 20, 4096).unwrap(),
                        push_words: &mut push,
                        signal: MappedRange::new(&command, (1 << 20) + 4096, 4).unwrap(),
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
                    }),
                    Key {
                        program: 1,
                        segment: 1,
                        bindings: 1,
                    },
                    &works,
                    &works,
                    &maps,
                    &[],
                    v::MtpRows::all(3),
                )
                .unwrap();
            assert_eq!(program.recording().kernels, if commit { 171 } else { 29 });
        }
    }
    assert_eq!(native.version(0), version0);
    assert_eq!(native.version(1), version1);
    owner.retire(local);
    owner.retire(command);
    for m in code {
        owner.retire(m);
    }
    for m in weights {
        owner.retire(m);
    }
}
