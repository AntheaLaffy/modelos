// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use crate::flash::{
    self, native_hc, native_mmvf, native_mmvq, native_moe, native_mtp_experts, program::Registry,
    state,
};
use core::cell::{RefCell, UnsafeCell};
use modelos_core::image::Part;
use modelos_core::{
    gpu::{
        entry::DriverWindows, execution::Key, launch::LocalStorage, page_tables::Mapping,
        program::Storage,
    },
    image::BankBinding,
    memory::{state::transfer::MappedRange, Tier},
    model::graph::{self, Places, Resolved, MAX_BUFFERS},
    Handle, Work,
};
use std::vec::Vec;
#[path = "../../../tests/support/flash_catalogue.rs"]
mod catalogue;
#[path = "../../../tests/support/gpu_program.rs"]
mod support;
use support::Owner;
#[path = "../../../tests/support/flash_registry.rs"]
mod flash_registry;

#[derive(Default)]
struct Trace(RefCell<Vec<(std::string::String, Vec<Resolved>)>>);
impl Trace {
    fn emit(&self, op: &str, _: u32, rows: u32, o: &[Resolved]) -> Result<()> {
        assert_eq!(rows, 1);
        self.0.borrow_mut().push((op.into(), o.to_vec()));
        Ok(())
    }
}
struct Addresses;
impl Places for Addresses {
    fn weight(&self, _: u32, _: u32) -> Result<(u64, u64)> {
        Err(Error::Invalid)
    }
    fn state(&self, _: u32) -> Result<(u64, u64)> {
        Err(Error::Invalid)
    }
    fn live(&self, _: u32, role: u32) -> Result<(u64, u64)> {
        Ok((0xe000000000 + u64::from(role) * (64 << 20), 64 << 20))
    }
}

#[test]
fn native_input_prefix_keeps_e9_branches_without_its_hc_or_cache_suffix() {
    struct PrefixPorts;
    impl Places for PrefixPorts {
        fn weight(&self, layer: u32, role: u32) -> Result<(u64, u64)> {
            assert_eq!(layer, 0);
            Ok((0xf000000000 + u64::from(role) * (64 << 20), 64 << 20))
        }
        fn state(&self, _: u32) -> Result<(u64, u64)> {
            Err(Error::Invalid)
        }
        fn live(&self, layer: u32, role: u32) -> Result<(u64, u64)> {
            Addresses.live(layer, role)
        }
    }
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = flash::runtime::tests::physical_parts().unwrap();
            let model = Model::parse(&data).unwrap();
            let options = model.prompt().weights().draft_options().unwrap();
            let mut prefix = std::vec![0; GRAPH_BYTES];
            let mut full = std::vec![0; GRAPH_BYTES];
            let n = draft_inputs(&model, 1, 80, options, &mut prefix).unwrap();
            let m = draft_kv(&model, 1, 80, options, &mut full).unwrap();
            let prefix = Graph::parse(&prefix[..n]).unwrap();
            let full = Graph::parse(&full[..m]).unwrap();
            assert_eq!(prefix.buffers(), full.buffers());
            assert_eq!(prefix.facts(), full.facts());
            let prefix_trace = Trace::default();
            let full_trace = Trace::default();
            graph::compose(
                &prefix,
                &PrefixPorts,
                0..1,
                u32::MAX,
                1,
                0xd000000000,
                core::convert::identity,
                |op, layer, rows, operands| prefix_trace.emit(op, layer, rows, operands),
            )
            .unwrap();
            graph::compose(
                &full,
                &PrefixPorts,
                0..1,
                u32::MAX,
                1,
                0xd000000000,
                core::convert::identity,
                |op, layer, rows, operands| full_trace.emit(op, layer, rows, operands),
            )
            .unwrap();
            let prefix_calls = prefix_trace.0.borrow();
            let full_calls = full_trace.0.borrow();
            assert_eq!(prefix_calls.len(), 9);
            assert_eq!(prefix_calls.last().unwrap().0, "mtp_add");
            assert_eq!(full_calls[prefix_calls.len()].0, "mtp_hc");
            for (p, f) in prefix_calls.iter().zip(full_calls.iter()) {
                assert_eq!(p.0, f.0);
                assert_eq!(p.1.len(), f.1.len());
                for (a, b) in p.1.iter().zip(&f.1) {
                    assert_eq!((a.value, a.bytes), (b.value, b.bytes));
                }
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
#[test]
fn mtp_rest_graph_carries_both_writes_and_selects_raw_residual_after_its_own_head() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = flash::runtime::tests::physical_parts().unwrap();
            let mut model = Model::parse(&data).unwrap();
            model.prompt = flash::Prompt::parse(catalogue::load()).unwrap();
            let weights = model.prompt().weights();
            for capacity in [64, 8192] {
                let mut raw = std::vec![0;GRAPH_BYTES];
                let (n, ports) = draft_rest(&model, capacity, 3, &mut raw).unwrap();
                let graph = Graph::parse(&raw[..n]).unwrap();
                assert_eq!(graph.facts(), 0);
                assert_eq!(graph.buffers(), 36);
                assert_eq!(graph.stages(), 22);
                let trace = Trace::default();
                let arena = 0xd000000000;
                let mut offsets = [0; MAX_BUFFERS];
                graph.layout(1, &mut offsets).unwrap();
                graph::compose(
                    &graph,
                    &Addresses,
                    0..1,
                    u32::MAX,
                    1,
                    arena,
                    core::convert::identity,
                    |op, layer, rows, operands| trace.emit(op, layer, rows, operands),
                ).unwrap();
                let calls = trace.0.borrow();
                let address = |role| Addresses.live(0, role).unwrap().0;
                let find = |op| &calls.iter().find(|c| c.0 == op).unwrap().1;
                let q = &calls[0].1;
                assert_eq!(calls[0].0, "native_mmvq");
                assert_eq!(q[0].value, address(V::NATIVE_MTP_QUANTIZED));
                assert_eq!(
                    q[3].value,
                    u64::from(weights.draft_global(W::QUERY).unwrap())
                );
                assert_eq!(q[4].value, 1);
                let attn = find("native_mtp_attention");
                assert_eq!(attn[0].value, u64::from(capacity));
                assert_eq!(attn[1].value, q[2].value);
                assert_eq!(attn[2].value, address(V::NATIVE_WINDOW_POSITIONS));
                assert_eq!(attn[4].value, address(V::NATIVE_WINDOW_STEPS));
                assert_eq!(attn[5].value, address(V::NATIVE_MTP_IDS));
                assert_eq!(calls[2].1[0].value, attn[8].value);
                assert_eq!(calls[3].1[0].value, calls[2].1[1].value);
                let hcs: Vec<_> = calls.iter().filter(|c| c.0 == "native_mtp_hc").collect();
                assert_eq!(hcs.len(), 2);
                let ffn = &hcs[0].1;
                let output = &hcs[1].1;
                assert_eq!((ffn[0].value, ffn[1].value), (1, 1));
                assert_eq!(ffn[2].value, address(V::NATIVE_RESIDUAL));
                assert_eq!(ffn[8].value, calls[3].1[2].value);
                assert_eq!(ffn[9].value, address(V::NATIVE_INJECTION));
                assert_eq!(
                    find("native_router")[0].value,
                    calls
                        .iter()
                        .find(|c| c.0 == "native_mmvf"
                            && c.1[2].value == u64::from(weights.draft_global(W::ROUTER).unwrap()))
                        .unwrap()
                        .1[1]
                        .value
                );
                assert_eq!(find("native_mtp_experts")[0].value, ffn[6].value);
                assert_eq!(calls[5].1[0].value, ffn[6].value);
                let combined = find("native_combine")[3].value;
                assert_eq!(combined, arena + offsets[ports.combined as usize]);
                let post = find("native_hc_write");
                assert_eq!(post[0].value, ffn[2].value);
                assert_eq!(post[1].value, combined);
                assert_eq!(post[2].value, ffn[5].value);
                assert_eq!((output[0].value, output[1].value), (2, 0));
                assert_eq!(output[2].value, post[0].value);
                assert_eq!(output[5].value, 0);
                for i in [3, 4, 6, 7] {
                    assert_eq!(output[i].value, ffn[i].value);
                }
                let head = &calls[calls.len() - 3].1;
                assert_eq!(calls[calls.len() - 3].0, "native_mmvq");
                assert_eq!(
                    head[3].value,
                    u64::from(weights.head_global(Tensor::Draft).unwrap())
                );
                assert_eq!(head[4].value, 1);
                let quant = &calls[calls.len() - 4].1;
                assert_eq!(quant[0].value, output[6].value);
                assert_eq!(quant[1].value, head[0].value);
                let greedy = find("native_greedy");
                assert_eq!(greedy[0].value, head[2].value);
                assert_eq!(greedy[2].value, 58963);
                let tail = find("native_mtp_head_tail");
                assert_eq!(tail[0].value, 3);
                assert_eq!(tail[1].value, head[2].value);
                assert_eq!(tail[2].value, greedy[1].value);
                assert_eq!(tail[4].value, arena + offsets[ports.top_scratch as usize]);
                assert_eq!(tail[4].bytes, 144);
                assert_eq!(tail[5].value, post[0].value);
                assert_ne!(tail[5].value, output[6].value);
                for (i, role) in [
                    (6, V::NATIVE_MTP_ROW),
                    (7, V::NATIVE_MTP_NEXT_RESIDUAL),
                    (8, V::NATIVE_MTP_NEXT_TOKEN),
                    (9, V::NATIVE_MTP_OUTPUT),
                    (10, V::NATIVE_MTP_PROBABILITY),
                ] {
                    assert_eq!(tail[i].value, address(role));
                }
                assert!(!calls.iter().any(|c| matches!(
                    c.0.as_str(),
                    "native_head_mix" | "mtp_hc" | "qsa" | "native_qsa_index"
                )));
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

fn state_maps(model: &Model<'_>, owner: &mut Owner) -> Vec<Mapping> {
    let schema = model.slot_schema(0).unwrap();
    if schema.ranges() != 0 {
        return (0..schema.ranges())
            .map(|i| {
                let (_, address, bytes) = schema.range(i).unwrap();
                owner.map(address, bytes)
            })
            .collect();
    }
    let mut regions = Vec::new();
    state::visit_access_regions(model.image().part(Part::State).unwrap().unwrap(), |_, r| {
        regions.push(r);
        Ok(())
    })
    .unwrap();
    let t = &model.image().tensors;
    (0..t.maps())
        .filter_map(|i| {
            let a = t.alias(i).unwrap();
            let b = t.bank(a.bank).unwrap();
            regions
                .iter()
                .any(|r| a.va <= r.address && r.address < a.va + b.bytes)
                .then(|| owner.map(a.va, b.bytes))
        })
        .collect()
}
fn assets(model: &Model<'_>, owner: &mut Owner, states: &[Mapping]) -> Vec<Mapping> {
    let w = model.prompt().weights();
    let g = w.geometry().unwrap();
    let r = w.state().unwrap().rotary;
    let first = w.draft_tensor(W::EMBEDDING).unwrap().native;
    let last = w.draft_tensor(W::HIDDEN_NORM).unwrap().data + u64::from(g.n) * u64::from(g.hc) * 4;
    let head = w.head_tensor(Tensor::Draft).unwrap();
    let map = w.head_tensor(Tensor::Vocabulary).unwrap();
    let embedding = w.global(0).unwrap();
    let embedding_block = (0..w.blocks())
        .map(|i| w.block(i).unwrap())
        .find(|b| b.kind == embedding.kind)
        .unwrap();
    let pool = w.draft_experts().unwrap();
    let block = (0..w.blocks())
        .map(|i| w.block(i).unwrap())
        .find(|b| b.kind == head.kind)
        .unwrap();
    let mut spans: Vec<_> = [
        (first, last - first),
        (
            embedding.native,
            u64::from(embedding.ne0 / embedding_block.elements)
                * u64::from(embedding.ne1)
                * u64::from(embedding_block.bytes),
        ),
        (
            head.native,
            u64::from(head.ne0 / block.elements) * u64::from(head.ne1) * u64::from(block.bytes),
        ),
        (map.data, u64::from(map.ne0) * 4),
        (pool.data, u64::from(pool.ne0)),
        (r.cos, u64::from(r.max_pos) * 32 * 4),
        (r.sin, u64::from(r.max_pos) * 32 * 4),
    ]
    .into_iter()
    .map(|(at, n)| (at & !4095, (at + n).next_multiple_of(4096)))
    .collect();
    spans.sort();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (lo, hi) in spans {
        if let Some(last) = merged.last_mut().filter(|last| lo <= last.1) {
            last.1 = last.1.max(hi)
        } else {
            merged.push((lo, hi));
        }
    }
    merged
        .into_iter()
        .filter(|&(lo, hi)| {
            !states
                .iter()
                .any(|m| m.virtual_address() <= lo && hi <= m.virtual_address() + m.bytes())
        })
        .map(|(lo, hi)| owner.map(lo, hi - lo))
        .collect()
}
struct Ports<'a, 'image> {
    model: &'a Model<'image>,
    device: &'a Mapping,
    host: &'a Mapping,
    capacity: u32,
}
impl Places for Ports<'_, '_> {
    fn weight(&self, _: u32, role: u32) -> Result<(u64, u64)> {
        let w = self.model.prompt().weights();
        let t = w.draft_tensor(role)?;
        let count = u64::from(t.ne0) * u64::from(t.ne1.max(1));
        match t.kind {
            0 => Ok((t.data, count * 4)),
            30 => Ok((t.data, count * 2)),
            8 => {
                let b = (0..w.blocks())
                    .map(|i| w.block(i))
                    .find_map(|b| b.ok().filter(|b| b.kind == 8))
                    .ok_or(Error::Invalid)?;
                Ok((t.native, count / u64::from(b.elements) * u64::from(b.bytes)))
            }
            _ => Err(Error::Invalid),
        }
    }
    fn state(&self, _: u32) -> Result<(u64, u64)> {
        Err(Error::Invalid)
    }
    fn live(&self, _: u32, role: u32) -> Result<(u64, u64)> {
        let (at, n) = match role {
            V::NATIVE_MTP_OUTPUT => return Ok((self.host.virtual_address(), 64)),
            V::NATIVE_MTP_PROBABILITY => return Ok((self.host.virtual_address() + 4096, 64)),
            V::MTP_NEXT_TOKENS => (200 << 10, 4),
            V::MTP_RESIDUAL => (204 << 10, 10240 * 4),
            V::MTP_BOUNDS => (248 << 10, 16),
            V::MTP_MMQ_FIXUP => (256 << 10, 16 << 20),
            V::NATIVE_MTP_QUANTIZED => (0, 2560 / 32 * 36),
            V::NATIVE_RESIDUAL => (4096, 10240 * 4),
            V::NATIVE_INJECTION => (48 << 10, 16),
            V::NATIVE_MTP_IDS => (64 << 10, u64::from(self.capacity) * 4),
            V::NATIVE_WINDOW_STEPS => (128 << 10, 16),
            V::NATIVE_WINDOW_POSITIONS => (132 << 10, 24 * 4),
            V::NATIVE_MTP_ROW => (136 << 10, 4),
            V::NATIVE_MTP_NEXT_RESIDUAL => (140 << 10, 10240 * 4),
            V::NATIVE_MTP_NEXT_TOKEN => (184 << 10, 4),
            _ => return Err(Error::Invalid),
        };
        Ok((self.device.virtual_address() + at, n))
    }
}
#[test]
fn native_mtp_rest_and_forward_compile_with_retained_inputs_state_and_publications() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let data = flash::runtime::tests::physical_parts().unwrap();
            // The installed Image supplies weights, original modules and
            // entry bindings together; no in-memory catalogue substitution.
            let model = Model::parse(&data).unwrap();
            let mut owner = Owner::new();
            let states = state_maps(&model, &mut owner);
            let state_refs: Vec<_> = states.iter().collect();
            let bank = unsafe {
                BankBinding::after_activation(model.slot_schema(0).unwrap(), &state_refs)
            }
            .unwrap();
            let weights = assets(&model, &mut owner, &states);
            let inputs = owner.map(0xb800000000, (16 << 20) + (256 << 10));
            let outputs = owner.map_in(Tier::Ram, 0xb900000000, 8192);
            let keys = [
                native_mmvq::QUANTIZE_KEY,
                native_hc::down_key(1).unwrap(),
                native_hc::up_key(1).unwrap(),
                native_hc::POST_KEY,
                native_qsa::norm_rope_key(true),
                native_qsa::FWHT_KEY,
                native_qsa::chunks_key(1).unwrap(),
                native_qsa::MERGE_KEY,
                native_qsa::GATE_KEY,
                native_mmvf::key(1).unwrap(),
                native_moe::router_key(1).unwrap(),
                native_moe::SWIGLU_KEY,
                native_moe::SCALE_KEY,
                "16combine_k10_vec4EPK6float4PKfS4_PS2_l",
                native_mtp_experts::RESIDENT_KEY,
                native_mtp_experts::QUANTIZE_KEY,
                native_mtp_experts::GU_KEY,
                native_mtp_experts::SWIGLU_KEY,
                native_mtp_experts::DOWN_KEY,
                flash::native_head::GREEDY_KEY,
                native_mtp_head::PROBABILITY_KEY,
                native_mtp_head::MAP_KEY,
                native_mtp_head::SELECT_KEY,
            ];
            let w = model.prompt().weights();
            let mut extra: Vec<_> = keys
                .iter()
                .map(|k| model.prompt().kernel_role(k).unwrap().unwrap())
                .collect();
            for weight in [
                W::KEY,
                W::VALUE,
                W::QUERY,
                W::OUTPUT,
                W::SHARED_GATE,
                W::SHARED_UP,
                W::SHARED_DOWN,
            ]
            .map(|role| w.draft_tensor(role).unwrap())
            .into_iter()
            .chain([w.head_tensor(Tensor::Draft).unwrap()])
            {
                let rows = if weight.kind == 8 {
                    0
                } else {
                    model
                        .prompt()
                        .native_mmvq_for(weight.kind, 1, weight.ne1)
                        .unwrap()
                        .unwrap()
                };
                let s = native_mmvq::Selection::new(
                    flash::PromptNativeMmvq {
                        kind: weight.kind,
                        columns: 1,
                        outputs: weight.ne1,
                        warp_rows: rows,
                    },
                    weight.ne0,
                )
                .unwrap();
                extra.push(model.prompt().kernel_role(&s.symbol).unwrap().unwrap());
            }
            let flash_registry::Modules {
                modules,
                code,
                indices,
                mut templates,
                max_local,
            } = flash_registry::modules_with(&model, &mut owner, &extra);
            let frame = owner.map_in(Tier::Ram, 0x4000000000, (1 << 20) + 32768);
            let windows = DriverWindows {
                shared: 0x5000000000,
                local: 0x5800000000,
            };
            let (entries, functions) = flash_registry::register(
                &model,
                &indices,
                &modules,
                &code,
                &mut templates,
                frame.virtual_address(),
                &windows,
            );
            let (_, n) = LocalStorage::requirements(max_local, 512).unwrap();
            let local_map = owner.map(0x6000000000, n);
            let local = LocalStorage {
                address: local_map.virtual_address(),
                bytes: local_map.bytes(),
                bytes_per_thread: max_local,
                tpc_slots: 512,
            };
            let mut full_kernels = 0;
            for capacity in [64, 8192] {
                let mut prefix_kernels = 0;
                for mode in 0..4u32 {
                    let mut raw = std::vec![0;GRAPH_BYTES];
                    let mut top = None;
                    let n = match mode {
                        0 => draft_rest(&model, capacity, 3, &mut raw).unwrap().0,
                        1 => draft_inputs(&model, 1, 80, w.draft_options().unwrap(), &mut raw)
                            .unwrap(),
                        2 => draft_front(&model, 80, &mut raw).unwrap().0,
                        _ => {
                            let (n, p) = draft_forward(&model, 80, capacity, 3, &mut raw).unwrap();
                            top = Some(p.top_scratch);
                            n
                        }
                    };
                    let graph = Graph::parse(&raw[..n]).unwrap();
                    let size = graph.layout(1, &mut [0; MAX_BUFFERS]).unwrap();
                    let arena = owner.map(
                        0xba00000000
                            + u64::from(capacity) * (16 << 20)
                            + u64::from(mode) * (1 << 40),
                        size,
                    );
                    let ports = Ports {
                        model: &model,
                        device: &inputs,
                        host: &outputs,
                        capacity,
                    };
                    let mut maps = state_refs.clone();
                    maps.extend(weights.iter());
                    maps.extend(code.iter());
                    maps.extend([&frame, &local_map, &inputs, &arena, &outputs]);
                    let batch = [Work {
                        handle: Handle {
                            slot: 0,
                            generation: 1,
                        },
                        request: 1,
                        position: 7,
                        token: 7,
                        count: 1,
                    }];
                    let attention = if w.draft_options().unwrap().rotate_cache {
                        11
                    } else {
                        9
                    };
                    let mut cases = std::vec![
                        (1 << segment::ATTENTION, attention),
                        (1 << segment::ROUTE, 2),
                        (1 << segment::SHARED, 7),
                        (1 << segment::GROUPS, 5),
                        (1 << segment::EXPERTS, 2),
                        (1 << segment::HEAD, 8),
                        (u32::MAX, attention + 24),
                    ];
                    let front_add = if w.draft_options().unwrap().rotate_cache {
                        10
                    } else {
                        8
                    };
                    if mode != 0 {
                        cases = std::vec![(
                            u32::MAX,
                            match mode {
                                1 => 0,
                                2 => prefix_kernels + front_add,
                                _ => prefix_kernels + front_add + attention + 24,
                            }
                        )];
                    }
                    let mut offsets = [0; MAX_BUFFERS];
                    graph.layout(1, &mut offsets).unwrap();
                    let copies: Vec<_> = top
                        .into_iter()
                        .map(|id| {
                            (
                                outputs.virtual_address() + 8188,
                                arena.virtual_address() + offsets[id as usize],
                                4,
                            )
                        })
                        .collect();
                    for (mask, count) in cases {
                        let mut descriptor_bytes = std::vec![0;1<<20];
                        let mut push_words = std::vec![0;4096];
                        let signal = UnsafeCell::new(0);
                        let p = model
                            .compile_graph(
                                &graph,
                                0..1,
                                mask,
                                1,
                                arena.virtual_address(),
                                &ports,
                                &[],
                                &[],
                                crate::flash::vocabulary::StateBanks::One(&bank),
                                None,
                                Registry {
                                    entries: &entries,
                                    functions: &functions,
                                },
                                Storage {
                                    descriptors: MappedRange::new(&frame, 0, 1 << 20).unwrap(),
                                    descriptor_source: None,
                                    descriptor_bytes: &mut descriptor_bytes,
                                    push: MappedRange::new(&frame, 1 << 20, 16384).unwrap(),
                                    push_words: &mut push_words,
                                    signal: MappedRange::new(&frame, (1 << 20) + 16384, 4).unwrap(),
                                    signal_cpu: &signal,
                                    value: 91,
                                    windows: DriverWindows {
                                        shared: windows.shared,
                                        local: windows.local,
                                    },
                                    local,
                                    timing: None,
                                    initialize_context: true,
                                },
                                Key {
                                    program: 1,
                                    segment: mask,
                                    bindings: 1,
                                },
                                &batch,
                                &batch,
                                &maps,
                                &copies,
                                V::MtpRows::all(1),
                            )
                            .unwrap_or_else(|e| {
                                panic!("mode={mode} capacity={capacity} mask={mask}: {e:?}")
                            });
                        if mode == 1 {
                            prefix_kernels = p.recording().kernels;
                        } else {
                            assert_eq!(p.recording().kernels, count, "mode={mode}");
                        }
                        if mode == 3 {
                            full_kernels = p.recording().kernels;
                        }
                        assert_eq!(
                            p.recording().copies,
                            match mode {
                                0 => 0,
                                1 | 2 => 3,
                                _ => 4,
                            }
                        );
                        assert!(unsafe { p.submission(&maps) }.is_ok());
                        assert!(unsafe { p.submission(&maps[..maps.len() - 1]) }.is_err());
                        assert!(unsafe { p.submission(&maps[state_refs.len()..]) }.is_err());
                    }
                }
            }
            // Use a real charged coherent alias for the production frame's
            // CPU metadata and zero word; device arithmetic stays unexecuted.
            use flash::runtime::{NativeMtpFrame, NativeMtpInput, NativeMtpLayout};
            use std::alloc::{alloc, dealloc};
            let layout = NativeMtpLayout::new(&model, 80, 8192, 4).unwrap();
            let allocation = core::alloc::Layout::from_size_align(
                layout.host.size().next_multiple_of(4096),
                2 << 20,
            )
            .unwrap();
            let cpu = unsafe { alloc(allocation) };
            assert!(!cpu.is_null());
            let physical = modelos_core::memory::Range {
                address: cpu as u64,
                bytes: allocation.size() as u64,
            };
            owner.memory.add_range(Tier::Ram, physical).unwrap();
            let id = owner
                .memory
                .import(modelos_core::memory::Kind::Program, Tier::Ram, physical)
                .unwrap();
            let mtp_host = owner.map_object(id, 0xd300000000);
            let mtp_device = owner.map(0xd400000000, layout.device.size() as u64);
            let work = Work {
                handle: Handle {
                    slot: 0,
                    generation: 1,
                },
                request: 1,
                position: 7,
                token: 7,
                count: 1,
            };
            let mtp = unsafe {
                layout
                    .initialize(
                        &model,
                        core::slice::from_raw_parts_mut(cpu, layout.host.size()),
                    )
                    .unwrap();
                NativeMtpFrame::bind(
                    layout,
                    &model,
                    work,
                    3,
                    core::slice::from_raw_parts(cpu.cast(), layout.host.size()),
                    MappedRange::new(&mtp_host, 0, mtp_host.bytes()).unwrap(),
                    MappedRange::new(&mtp_device, 0, mtp_device.bytes()).unwrap(),
                )
            }
            .unwrap();
            let input = NativeMtpInput {
                residual: MappedRange::new(&inputs, 204 << 10, 10240 * 4).unwrap(),
                token: MappedRange::new(&inputs, 200 << 10, 4).unwrap(),
            };
            let mut maps = state_refs.clone();
            maps.extend(weights.iter());
            maps.extend(code.iter());
            maps.extend([&frame, &local_map, &inputs, &mtp_device, &mtp_host]);
            let mut descriptor_bytes = std::vec![0;1<<20];
            let mut push_words = std::vec![0;4096];
            let signal = UnsafeCell::new(0);
            let p = mtp
                .compile(
                    &model,
                    input,
                    &bank,
                    Registry {
                        entries: &entries,
                        functions: &functions,
                    },
                    Storage {
                        descriptors: MappedRange::new(&frame, 0, 1 << 20).unwrap(),
                        descriptor_source: None,
                        descriptor_bytes: &mut descriptor_bytes,
                        push: MappedRange::new(&frame, 1 << 20, 16384).unwrap(),
                        push_words: &mut push_words,
                        signal: MappedRange::new(&frame, (1 << 20) + 16384, 4).unwrap(),
                        signal_cpu: &signal,
                        value: 91,
                        windows: DriverWindows {
                            shared: windows.shared,
                            local: windows.local,
                        },
                        local,
                        timing: None,
                        initialize_context: true,
                    },
                    Key {
                        program: 1,
                        segment: 0,
                        bindings: 1,
                    },
                    mtp.work(),
                    &maps,
                    true,
                )
                .unwrap();
            assert_eq!(p.recording().kernels, full_kernels + 1); // original dense iota
            assert_eq!(p.recording().copies, 4);
            assert!(unsafe { p.submission(&maps) }.is_ok());
            assert!(unsafe { p.submission(&maps[..maps.len() - 1]) }.is_err());
            assert!(unsafe { p.submission(&maps[state_refs.len()..]) }.is_err());
            let full_descriptors = p.descriptor_bytes().to_vec();
            let full_push = p.push_words().to_vec();
            let suffix = if w.draft_options().unwrap().rotate_cache {
                35
            } else {
                33
            };
            let front = mtp
                .compile(
                    &model,
                    input,
                    &bank,
                    Registry {
                        entries: &entries,
                        functions: &functions,
                    },
                    p.into_storage(),
                    Key {
                        program: 1,
                        segment: 1,
                        bindings: 1,
                    },
                    mtp.work(),
                    &maps,
                    false,
                )
                .unwrap();
            assert_eq!(front.recording().kernels, full_kernels + 1 - suffix);
            assert_eq!(front.recording().copies, 3); // inputs only; no head counter reader
            assert!(unsafe { front.submission(&maps) }.is_ok());
            assert!(unsafe { front.submission(&maps[..maps.len() - 1]) }.is_err());
            let front_descriptors = front.descriptor_bytes().to_vec();
            let front_push = front.push_words().to_vec();
            // The unrelated held Work deliberately comes first at cell30;
            // this frame still records its own one-row input at cell7.
            let batch = [
                Work {
                    handle: Handle {
                        slot: 2,
                        generation: 1,
                    },
                    request: 2,
                    position: 30,
                    token: 17,
                    count: 1,
                },
                work,
            ];
            let mut storage = front.into_storage();
            for complete in [true, false] {
                let registry = Registry {
                    entries: &entries,
                    functions: &functions,
                };
                let key = Key {
                    program: 1,
                    segment: 2,
                    bindings: 1,
                };
                let mut program = mtp
                    .compile(
                        &model, input, &bank, registry, storage, key, &batch, &maps, complete,
                    )
                    .unwrap();
                assert_eq!(mtp.work()[0].position, 7);
                assert_eq!(
                    program.descriptor_bytes(),
                    if complete {
                        &full_descriptors
                    } else {
                        &front_descriptors
                    }
                );
                assert_eq!(
                    program.push_words(),
                    if complete { &full_push } else { &front_push }
                );
                assert!(unsafe { program.submission(&maps) }.is_ok());
                let before = program.push_words().to_vec();
                // A refused alias must leave the retained recording unchanged.
                let command_alias = MappedRange::new(&frame, 0, 4).unwrap();
                assert!(unsafe {
                    program.rebind_mtp_inputs(command_alias, input.residual)
                }.is_err());
                assert_eq!(program.push_words(), before);
                let chain = mtp.chain_input().unwrap();
                unsafe { program.rebind_mtp_inputs(chain.token, chain.residual) }.unwrap();
                assert_ne!(program.push_words(), before);
                assert_eq!(
                    program.descriptor_bytes(),
                    if complete { &full_descriptors } else { &front_descriptors }
                );
                unsafe { program.rebind_mtp_inputs(input.token, input.residual) }.unwrap();
                assert_eq!(program.push_words(), before);
                storage = program.into_storage();
            }
            // The input Work loan ends with recording. Only the full engine
            // batch and the original mapped leases outlive this local table.
            let program = {
                let selected = [work];
                let places = mtp.places(&model, &maps, input).unwrap();
                model
                    .compile_graph(
                        mtp.graph(),
                        0..1,
                        u32::MAX,
                        1,
                        mtp.arena().unwrap().address(),
                        &places,
                        &[],
                        &[],
                        crate::flash::vocabulary::StateBanks::One(&bank),
                        None,
                        Registry {
                            entries: &entries,
                            functions: &functions,
                        },
                        storage,
                        Key {
                            program: 1,
                            segment: 3,
                            bindings: 1,
                        },
                        &batch,
                        &selected,
                        &maps,
                        &mtp.counter_copy().unwrap(),
                        V::MtpRows::all(1),
                    )
                    .unwrap()
            };
            assert_eq!(program.descriptor_bytes(), full_descriptors);
            assert_eq!(program.push_words(), full_push);
            drop(program);
            // A retained graph view must survive selecting another output
            // slot and updating the chain's Work/row records.
            let original = *mtp.graph();
            let stages: Vec<_> = (0..original.stages())
                .map(|index| original.stage(index).unwrap())
                .collect();
            let mtp = unsafe {
                mtp.advance(
                    &model,
                    Work {
                        position: work.position + 1,
                        ..work
                    },
                    1,
                )
            }
            .unwrap();
            assert_eq!(mtp.work()[0].position, work.position + 1);
            assert_eq!(
                (0..original.stages())
                    .map(|index| original.stage(index).unwrap())
                    .collect::<Vec<_>>(),
                stages,
                "advance must not rewrite any retained pass graph"
            );
            let mtp = unsafe { mtp.advance(&model, work, 3) }.unwrap();
            assert_eq!(
                (0..mtp.graph().stages())
                    .map(|index| mtp.graph().stage(index).unwrap())
                    .collect::<Vec<_>>(),
                stages
            );
            drop(mtp);
            // A later Step binds only data into the same activation. It must
            // preserve graph views retained from the preceding Step as well.
            let rebound = unsafe {
                NativeMtpFrame::bind(
                    layout,
                    &model,
                    Work { token: 11, ..work },
                    1,
                    core::slice::from_raw_parts(cpu.cast(), layout.host.size()),
                    MappedRange::new(&mtp_host, 0, mtp_host.bytes()).unwrap(),
                    MappedRange::new(&mtp_device, 0, mtp_device.bytes()).unwrap(),
                )
            }
            .unwrap();
            assert_eq!(rebound.work()[0].token, 11);
            assert_eq!(
                (0..original.stages())
                    .map(|index| original.stage(index).unwrap())
                    .collect::<Vec<_>>(),
                stages,
                "a new Step must preserve the activation's immutable graphs"
            );
            drop(rebound);
            drop(maps);
            owner.retire(mtp_device);
            owner.retire(mtp_host);
            unsafe {
                dealloc(cpu, allocation);
            }
        })
        .unwrap()
        .join()
        .unwrap();
}
