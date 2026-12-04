// SPDX-License-Identifier: MIT
//! Actual retained bank/frame mappings and original ABIs, without device math.
use super::*;
use crate::flash::runtime::{NativeWindowFrame, Stage};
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
    fn live(&self, _: u32, _: u32) -> modelos_core::Result<(u64, u64)> {
        Err(Error::Invalid)
    }
}
fn args<T: Copy>(raw: &[u8]) -> T {
    let mut padded = [0; 1024];
    padded[..raw.len()].copy_from_slice(raw);
    unsafe { modelos_core::image::record(&padded, 0) }.unwrap()
}

fn record_rows(
    model: &Model<'_>, window: &NativeWindowFrame<'_>, mut banks: BankGroups<'_, '_>, part: u32,
    registry: crate::flash::program::Registry<'_>, sequence: &mut modelos_core::gpu::program::Sequence<'_>,
    mappings: &[&Mapping],
) -> modelos_core::gpu::Result<()> {
    use modelos_core::model::graph::compose;
    let layer = if part == 3 { model.prompt().weights().geometry().attention_interval - 1 } else { 0 };
    let (graph, arena, stage, layers, segments) = match part {
        0 => (window.ple(), (window.ple_arena().address(), window.ple_offsets()), Stage::Inputs, 0..2, 1 << arch::segment::ATTENTION),
        1 => (window.commit(), (window.inputs().arena().address(), &[][..]), Stage::Commit { banked: true },
            0..model.experts().layers(), 1 << arch::segment::COMMIT),
        _ => (window.layer(layer).graph(window.self_commits()), (window.layer(layer).arena().address(), window.layer(layer).offsets(window.self_commits())),
            Stage::Body { ids: (window.inputs().arena().address(), 4096) }, layer..layer + 1, 1 << arch::segment::ATTENTION),
    };
    if part == 1 { banks.commit_stride = Some(window.layout().capacity + 2); }
    let mut copies = Vec::new();
    compose(graph, &v::PlanPlaces::window(&Base, window, stage), layers, segments, window.inputs().rows(), arena,
        modelos_core::gpu::Error::from, |op, layer, rows, operands| {
            if part < 2 || matches!(op, "native_gdn_phase" | "native_qsa_index" | "native_qsa_kv" | "native_qsa_attention") {
                v::Vocabulary { model, banks, operands: mappings, registry, plans: &[], positions: None, input: None }
                    .emit(sequence, op, layer, rows, operands, &mut copies)?;
            }
            Ok(())
        })?;
    Ok(())
}

pub(super) fn exercise(
    owner: &mut Owner,
    model: &Model<'_>,
    banks: &[BankBinding<'_>],
    state: &[&Mapping],
    native: &NativeExecutionFrame<'_>,
) {
    let groups = [
        BankGroup { bank: &banks[1], first: 0, rows: 2 },
        BankGroup { bank: &banks[0], first: 2, rows: 1 },
    ];
    let groups = BankGroups::new(&groups, 3);
    assert_eq!((groups.groups().len(), groups.rows()), (2, 3));
    let layout = native.layout;
    let window = unsafe {
        NativeWindowFrame::initialize_rows(&layout.window,
            native.inputs.stage(&[17, 19, 23], layout.window.capacity, [30, 31, 7].iter().copied()).unwrap(), false,
            native.cpu(layout.window_host), native.host.sub(layout.window_host.offset, layout.window_host.bytes),
            native.workspace.sub(layout.window_device.offset, layout.window_device.bytes))
    }
    .unwrap();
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
        assert_eq!(bytes, u64::from(window.layout().capacity) * stride as u64 * 4);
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
    let untouched = read(&v::PlanPlaces::window(&Base, &window, Stage::Commit { banked: true }));
    {
        unsafe { window.prepare_banked_commit(groups, &[1, 1]) }.unwrap();
        let places = v::PlanPlaces::window(&Base, &window, crate::flash::runtime::Stage::Commit { banked: true });
        let before = read(&places);
        assert_eq!(&before[..3], &[1, 0, 30]);
        assert_eq!(&before[3..stride], &untouched[3..stride]);
        assert_eq!(&before[stride..stride + 2], &[0, -1]);
        assert_eq!(&before[2 * stride..2 * stride + 3], &[1, 0, 7]);
    }
    unsafe { window.prepare_banked_commit(groups, &[2, 1]) }.unwrap();
    let commit_places = v::PlanPlaces::window(&Base, &window, crate::flash::runtime::Stage::Commit { banked: true });
    let mut commit_groups = groups; commit_groups.commit_stride = Some(window.layout().capacity + 2);
    let records = read(&commit_places);
    assert_eq!(&records[..4], &[2, 1, 30, 31]);
    assert_eq!(&records[4..stride], &untouched[4..stride]);
    assert_eq!(&records[2 * stride..2 * stride + 3], &[1, 0, 7]);
    let record_device = commit_places.live(0, v::NATIVE_COMMIT_RECORDS).unwrap().0;
    let g = model.prompt().weights().geometry();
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
    for layer in 0..g.layers {
        let roles: &[u32] = if (layer + 1) % g.attention_interval == 0 { &[21, 22, 25, 26] } else { &[11, 12, 13, 14, 15, 16] };
        for &role in roles {
            let w = model.prompt().weights().tensor(layer, role).unwrap();
            spans.push((w.data, u64::from(w.ne0) * u64::from(w.ne1.max(1)) * if w.kind == 0 { 4 } else { 2 }));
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
        crate::flash::native_mmvf::key(3).unwrap(),
        c::CONV_KEY,
        c::STEP_KEY,
        c::index_key(true),
        c::COPY_KEY,
        crate::flash::native_gdn::ab_key(3).unwrap(),
        crate::flash::native_gdn::ab_key(2).unwrap(),
        crate::flash::native_gdn::CONV_KEY,
        crate::flash::native_gdn::step_key(true, false),
        qsa::SCORES_KEY, qsa::TOPK_KEY, qsa::chunks_key(1).unwrap(), qsa::MERGE_KEY, qsa::GATE_KEY,
        (0..model.prompt().kernels()).find(|&i| model.prompt().kernel(i).unwrap().is_some_and(|e| e.name == "_ZN6sglang11speculative16VerifyTreeGreedyIliEEvPT_S3_S3_PT0_S5_S5_S5_S5_jjj")).unwrap(),
    ]
    ;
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
    let entries = registry::register(
        model,
        &indices,
        &modules,
        &code,
        &mut templates,
        command.virtual_address(),
        &windows,
    );
    let registry = crate::flash::program::Registry { entries: &entries };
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
                model.qsa_calls(registry, &crate::flash::qsa::Qsa {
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
                    calls.push((crate::flash::runtime::tests::call_index(model, &call), call.parameters.to_vec(), call.grid, call.block, call.shared));
                    Ok(())
                }).unwrap();
                assert_eq!(calls.iter().filter(|call| call.0 == 40).count(), rows.div_ceil(256) as usize);
                if let Some(first) = &first { assert_eq!(&calls, first); } else { first = Some(calls); }
            }
        }
        let arguments = |groups: v::BankGroups<'_, '_>, port| groups.argument(model, port);
        let mut calls = Vec::new();
        let role = |name| model.entry(registry, name).unwrap();
        let mut sink = |call: crate::flash::program::Call<'_>| {
            calls.push(call.parameters.to_vec());
            Ok(())
        };
        use ple::decode_ple_buffer as p;
        model
            .native_ple_banked_calls(registry, &ple::Buffers {
                    rows: 3,
                    input: window.ple_arena().sub(window.ple_offsets()[p::INPUT as usize], window.ple().buffer_bytes(p::INPUT, window.inputs().rows()).unwrap()),
                    residual: window.inputs().residual().unwrap(),
                    key: window.ple_arena().sub(window.ple_offsets()[p::KEY as usize], window.ple().buffer_bytes(p::KEY, window.inputs().rows()).unwrap()),
                    value: window.ple_arena().sub(window.ple_offsets()[p::VALUE as usize], window.ple().buffer_bytes(p::VALUE, window.inputs().rows()).unwrap()),
                    key_norm: window.ple_arena().sub(window.ple_offsets()[p::KEY_NORM as usize], window.ple().buffer_bytes(p::KEY_NORM, window.inputs().rows()).unwrap()),
                    normalized: window.ple_arena().sub(window.ple_offsets()[p::NORMALIZED as usize], window.ple().buffer_bytes(p::NORMALIZED, window.inputs().rows()).unwrap()),
                    gate: window.ple_arena().sub(window.ple_offsets()[p::GATE as usize], window.ple().buffer_bytes(p::GATE, window.inputs().rows()).unwrap()),
                    gated: window.ple_arena().sub(window.ple_offsets()[p::GATED as usize], window.ple().buffer_bytes(p::GATED, window.inputs().rows()).unwrap()),
                    conv: window.ple_arena().sub(window.ple_offsets()[p::CONV as usize], window.ple().buffer_bytes(p::CONV, window.inputs().rows()).unwrap()),
                    snapshots: window.ple_arena().sub(window.ple_offsets()[ple::decode_ple_buffer::SNAPSHOTS as usize], window.ple().buffer_bytes(ple::decode_ple_buffer::SNAPSHOTS, window.inputs().rows()).unwrap()),
                }, groups, &maps, &mut sink)
            .unwrap();
        assert_eq!(calls.len(), 26);
        let (canonical, bytes) = model.state().unwrap().ple_history();
        assert_eq!(bytes, history);
        for group in groups.groups() {
            let bank = group.bank.range(canonical, bytes).unwrap();
            for row in 0..group.rows as usize {
                let at = 2 + (group.first as usize + row) * 8;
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
                    window.ple_arena().sub(window.ple_offsets()[ple::decode_ple_buffer::SNAPSHOTS as usize], window.ple().buffer_bytes(ple::decode_ple_buffer::SNAPSHOTS, window.inputs().rows()).unwrap()).address()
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
            let range = |role| {
                let (address, bytes) = window.live(Stage::Commit { banked: true }, layer, role).unwrap().unwrap();
                modelos_core::image::retained_range(&maps, address, bytes).unwrap()
            };
            if window.layer(layer).layout.ports.gdn_commit.is_some() {
                let [qkv, convolved, gate, beta] = [
                    v::NATIVE_COMMIT_QKV, v::NATIVE_COMMIT_CONVOLVED,
                    v::NATIVE_COMMIT_GATE, v::NATIVE_COMMIT_BETA,
                ].map(range);
                let records =
                    modelos_core::image::retained_range(&maps, record_device, 3 * stride as u64 * 4)
                        .unwrap();
                model
                    .native_gdn_banked_commit_calls(&c::GdnInput {
                            layer,
                            records,
                            qkv,
                            convolved,
                            gate,
                            beta
                        }, groups, [role(c::CONV_KEY), role(c::STEP_KEY)], &mut |_| Ok(()))
                    .unwrap();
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
                assert_eq!(calls.len(), 6);
                let (a, bytes) = model.state().unwrap().gdn_layer(layer - layer / g.attention_interval);
                for group in groups.groups() {
                    let i = group.first as usize;
                    let conv = args::<[u64; 6]>(&calls[i * 2]);
                    let step = args::<[u64; 10]>(&calls[i * 2 + 1]);
                    let selected = group.bank.range(a, bytes).unwrap().address();
                    let record =
                        record_device + i as u64 * stride as u64 * 4;
                    assert_eq!(conv, [
                        selected + model.prompt().weights().state().unwrap().gdn_conv_offset,
                        0, qkv.address() + u64::from(group.first) * 10240 * 4, 0, 10240, record,
                    ]);
                    assert_eq!(step, [
                        selected, 0, convolved.address() + u64::from(group.first) * 10240 * 4, 0,
                        10240, gate.address() + u64::from(group.first) * u64::from(g.hv) * 4,
                        beta.address() + u64::from(group.first) * u64::from(g.hv) * 4, 0,
                        u64::from(g.hk) | (u64::from(g.hv) << 32), record,
                    ]);
                }
            } else {
                let [index_key, snapshot] = [v::NATIVE_COMMIT_INDEX, v::NATIVE_COMMIT_SNAPSHOT].map(range);
                let records =
                    modelos_core::image::retained_range(&maps, record_device, 3 * stride as u64 * 4)
                        .unwrap();
                model
                    .native_qsa_banked_commit_calls(&c::IndexInput {
                            layer,
                            records,
                            key: index_key,
                            snapshot,
                        }, commit_groups, role(c::index_key(true)), &maps, &mut sink)
                    .unwrap();
                assert_eq!(calls.len(), 3);
                let state = model.state().unwrap().qsa_layer(layer / g.attention_interval);
                let tail = u64::from(state.index_block - 1) * u64::from(state.index_width) * 4;
                for group in groups.groups() {
                    let i = group.first as usize;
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
        calls.clear();
        model
            .native_ple_banked_commit_calls(&c::PleInput {
                    records: modelos_core::image::retained_range(
                        &maps,
                        record_device,
                        3 * stride as u64 * 4,
                    )
                    .unwrap(),
                    snapshots: window.ple_arena().sub(window.ple_offsets()[ple::decode_ple_buffer::SNAPSHOTS as usize], window.ple().buffer_bytes(ple::decode_ple_buffer::SNAPSHOTS, window.inputs().rows()).unwrap()),
                }, commit_groups, role(c::COPY_KEY), &mut |call| {
                    calls.push(call.parameters.to_vec());
                    Ok(())
                })
            .unwrap();
        for group in groups.groups() {
                        let i = group.first as usize;
            let p = args::<c::CopyIndexed>(&calls[i]);
            assert_eq!(
                p.index,
                record_device + i as u64 * stride as u64 * 4 + 4
            );
            assert_eq!(
                p.input,
                window.ple_arena().sub(window.ple_offsets()[ple::decode_ple_buffer::SNAPSHOTS as usize], window.ple().buffer_bytes(ple::decode_ple_buffer::SNAPSHOTS, window.inputs().rows()).unwrap()).address() + u64::from(group.first) * history
            );
            assert_eq!(
                p.output,
                group.bank.range(canonical, history)
                    .unwrap()
                    .address()
            );
        }
        for part in 0..4 {
            let window = unsafe { NativeWindowFrame::initialize_rows(&layout.window,
                native.inputs.stage(&[17, 19, 23], layout.window.capacity, [30, 31, 7].iter().copied()).unwrap(), false,
                native.cpu(layout.window_host), native.host.sub(layout.window_host.offset, layout.window_host.bytes),
                native.workspace.sub(layout.window_device.offset, layout.window_device.bytes)) }.unwrap();
            unsafe { window.prepare_banked_commit(groups, &[2, 1]) }.unwrap();
            let mut stage = vec![0; 1 << 20];
            let mut push = vec![0; 1024];
            let signal = UnsafeCell::new(0);
            let template = Storage {
                descriptors: MappedRange::new(&command, 0, 1 << 20), descriptor_source: None,
                descriptor_bytes: &mut stage, push: MappedRange::new(&command, 1 << 20, 4096), push_words: &mut push,
                signal: MappedRange::new(&command, (1 << 20) + 4096, 4), signal_cpu: &signal, value: 91,
                windows, local: LocalStorage { address: local.virtual_address(), bytes: local.bytes(),
                    bytes_per_thread: max_local, tpc_slots: 512 }, timing: None, initialize_context: true,
            };
            let preparation = native.preparation;
            let key = modelos_core::model::graph::TemplateKey {
                shape: arch::EXECUTION_CLASS, mask: u32::MAX,
                dimensions: core::array::from_fn(|i| match i { 0 => 3, 1 => u64::from(part), _ => 0 }),
            };
            let frame_slot = preparation.slots().reserve().unwrap();
            frame_slot.begin_recording();
            let (mut commands, sites) = unsafe { preparation.slot_recording_storage(&frame_slot, windows, template.local) };
            commands.value = template.value;
            commands.initialize_context = true;
            let mut sequence = commands.record(sites, &[]);
            record_rows(model, &window, groups, part, registry, &mut sequence, &maps).unwrap();
            let program = sequence.finish_template().unwrap();
            assert_eq!(program.recording.kernels, [27, 256, 5, 27][part as usize]);
            let original = (program.descriptors.to_vec(), program.push_words.to_vec());
            let installed = unsafe { preparation.retain_and_install(&program, &[], key) }.unwrap();
            drop(frame_slot);
            let variants = [
                vec![BankGroup { bank: &banks[0], first: 0, rows: 1 }, BankGroup { bank: &banks[1], first: 1, rows: 2 }],
                vec![BankGroup { bank: &banks[1], first: 0, rows: 3 }],
                groups.groups().to_vec(),
                vec![BankGroup { bank: &banks[0], first: 0, rows: 1 }, BankGroup { bank: &banks[1], first: 1, rows: 1 }],
            ];
            for variant in &variants {
                let rows = variant.iter().map(|g| g.rows).sum::<u32>();
                let banks = BankGroups::new(variant, rows);
                let next = unsafe { NativeWindowFrame::initialize_rows(&layout.window,
                    native.inputs.stage(&[29, 31, 37][..rows as usize], layout.window.capacity, [50, 51, 11][..rows as usize].iter().copied()).unwrap(), false,
                    native.cpu(layout.window_host), native.host.sub(layout.window_host.offset, layout.window_host.bytes),
                    native.workspace.sub(layout.window_device.offset, layout.window_device.bytes)) }.unwrap();
                unsafe { next.prepare_banked_commit(banks, &variant.iter().map(|g| g.rows).collect::<Vec<_>>()) }.unwrap();
                let slot = preparation.slots().reserve().unwrap();
                slot.begin_recording();
                let (mut fresh, sites) = unsafe { preparation.slot_recording_storage(&slot, windows, template.local) };
                fresh.value = template.value;
                fresh.initialize_context = true;
                let mut sequence = fresh.record(sites, &[]);
                record_rows(model, &next, banks, part, registry, &mut sequence, &maps).unwrap();
                let reference = sequence.finish_template().unwrap();
                let expected = (reference.descriptors.to_vec(), reference.push_words.to_vec());
                let mut short_key = key;
                short_key.dimensions[0] = u64::from(rows);
                let current = if rows == 3 { installed } else {
                    assert_ne!(expected, original);
                    unsafe { preparation.retain_and_install(&reference, &[], short_key) }.unwrap()
                };
                drop(slot);
                // Reuse one retained Program across 2+1, 1+2, and one Request,
                // then switch row shape. Compare every descriptor and push word.
                for _ in 0..2 {
                    let slot = preparation.slots().reserve().unwrap();
                    let (mut replay, _) = unsafe { preparation.slot_recording_storage(&slot, windows, template.local) };
                    replay.value = template.value;
                    replay.initialize_context = true;
                    let bound = unsafe { modelos_core::model::program::bind(current, slot, replay,
                        (&[], &|port| arguments(banks, port)), &[]) }.unwrap();
                    unsafe { bound.submission(&maps) };
                    drop(bound);
                    let slot = preparation.slots().reserve().unwrap();
                    let (replay, _) = unsafe { preparation.slot_recording_storage(&slot, windows, template.local) };
                    let actual = &replay.descriptor_bytes[..current.descriptors.len()];
                    assert_eq!(actual.len(), expected.0.len());
                    assert_eq!(actual.iter().zip(&expected.0).position(|(a, b)| a != b), None, "part={part} rows={rows}");
                    assert_eq!(&replay.push_words[..current.push_words.len()], expected.1);
                }
            }
            if part == 1 {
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
                    let next = unsafe { NativeWindowFrame::initialize_rows(&layout.window,
                        native.inputs.stage(&[17, 19, 23], layout.window.capacity, [30, 31, 32].iter().copied()).unwrap(), false,
                        native.cpu(layout.window_host), native.host.sub(layout.window_host.offset, layout.window_host.bytes),
                        native.workspace.sub(layout.window_device.offset, layout.window_device.bytes)) }.unwrap();
                    let mut seeds = [None; crate::flash::runtime::MAX_WINDOW];
                    seeds[0] = Some((full(&seed).sub(0,4), known_seed));
                    unsafe { next.prepare_acceptance(if banked { None } else { Some(false) }, seeds, None) };
                    let parts = [
                        (0..1, 1 << arch::segment::HEAD, modelos_core::model::graph::Fragment {
                        graph: Some(head), places: v::PlanPlaces::window(&Base, &next, crate::flash::runtime::Stage::Head), context: selected,
        rows: 3, arena: (0, &[]),
    }),
                        (0..g.layers, 1 << arch::segment::COMMIT, modelos_core::model::graph::Fragment {
                        graph: Some(*next.commit()), places: v::PlanPlaces::window(&Base, &next, crate::flash::runtime::Stage::Commit { banked }), context: selected,
        rows: 3, arena: (next.inputs().arena().address(), &[]),
    }),
                    ];
                    let mut storage = Some(Storage {
                        descriptor_bytes: &mut *template.descriptor_bytes,
                        push_words: &mut *template.push_words,
                        ..template
                    });
                    let compiled = support::record(&mut storage, &None.into_iter().collect::<Vec<_>>(), |sequence| crate::flash::vocabulary::tests::record_graph(&model, &parts, &[], None, crate::flash::program::Registry { entries: &entries }, sequence, &maps, None)).unwrap();
                    let address = seed.virtual_address();
                    let source = v::PlanPlaces::window(&Base, &next, crate::flash::runtime::Stage::Head).live(0,v::NATIVE_TARGET_IDS).unwrap().0;
                    let mut prefix = Vec::new();
                    for word in [address, source, 1] { prefix.extend_from_slice(&word.to_le_bytes()); }
                    assert!(compiled.1.descriptor_bytes[..compiled.0.bytes].windows(prefix.len()).any(|p| p == prefix));
                    // Seed origin changes only the table, never the command image.
                    let bytes = (compiled.1.descriptor_bytes[..compiled.0.bytes].to_vec(),
                        compiled.1.push_words[..compiled.0.words].to_vec());
                    if let Some(original) = &original { assert_eq!(original, &bytes); }
                    else { original = Some(bytes); }
                    // Head, GPU acceptance, seed selection and Commit stay in one Program.
                    assert_eq!(compiled.0.kernels, if banked { 258 } else { 90 });
                  }
                }
            }
        }
    }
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
