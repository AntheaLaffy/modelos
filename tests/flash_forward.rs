// SPDX-License-Identifier: MIT
//! One Flash forward: the Ops a round emits, in the order the engine posts
//! them, over the same stage list the engine plans.
use modelos_core::engine::step::{Op, Producer, Release, Rows};
use modelos_models::flash::forward::{forward, Expert, Phase};
use modelos_models::flash::prompt_step::{stages, stages_capacity, Layer, Stage};
use modelos_models::flash::WeightGeometry as Geometry;

fn geometry(layers: u32, interval: u32) -> Geometry {
    let mut g: Geometry = unsafe { core::mem::zeroed() };
    g.layers = layers;
    g.attention_interval = interval;
    g.experts = 256;
    g.top_k = 8;
    g
}

/// One walk per Expert stage is what the forward requires; its rendezvous
/// flags are not exercised here (the owner builds them from retained words).
fn walks(count: usize) -> Vec<Expert> {
    (0..count)
        .map(|index| Expert {
            kernel: 100 + index as u64,
            args: 200 + index as u64,
            producer: Producer::NONE,
            release: Release::NONE,
        })
        .collect()
}

#[test]
fn the_forward_emits_one_op_per_stage_in_the_planned_order() {
    let g = geometry(4, 4);
    let mut buffer = vec![
        Stage {
            layer: 0,
            kind: Layer::Embed,
            program: 0
        };
        stages_capacity(&g)
    ];
    let count = stages(&g, 1, &mut buffer).unwrap();
    let planned: Vec<(u32, Layer, u64)> = buffer[..count]
        .iter()
        .map(|s| (s.layer, s.kind, s.program))
        .collect();
    let experts = walks(
        planned
            .iter()
            .filter(|(_, k, _)| *k == Layer::Expert)
            .count(),
    );
    let (_, f) = forward(
        g,
        &mut buffer,
        &experts,
        Phase::Prefill,
        Rows { first: 0, count: 8 },
    )
    .unwrap();
    // `Op<'_>` borrows the round, so the sink records what each op names.
    let mut ops: Vec<(u64, u64, u32, u32)> = Vec::new();
    let emitted = f
        .build(|op| {
            match op {
                Op::Gpu {
                    program,
                    segment,
                    bindings,
                } => ops.push((program, u64::MAX, segment, bindings as u32)),
                Op::Cpu {
                    kernel, args, rows, ..
                } => ops.push((kernel, args, rows.first, rows.count)),
                _ => panic!("a Flash round emits only GPU and CPU ops"),
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(emitted, count);
    assert_eq!(ops.len(), planned.len());
    // Every GPU stage names its own program; every Expert stage names its
    // own CPU kernel. The order is the plan's, which is the engine's.
    let mut gpu = 0;
    let mut cpu = 0;
    for (op, (layer, kind, program)) in ops.iter().zip(&planned) {
        match (*kind, op) {
            (Layer::Expert, (kernel, _, _, _)) => {
                assert_eq!(*kernel, 100 + cpu as u64, "walk {cpu} uses its own kernel");
                cpu += 1;
            }
            (_, (named, _, segment, bindings)) => {
                assert_eq!(named, program, "layer {layer} places program {program}");
                assert_eq!((*segment, *bindings), (0, 0));
                assert_ne!(named, &u64::MAX, "a GPU stage names a program");
                gpu += 1;
            }
        }
    }
    assert_eq!(gpu + cpu, planned.len());
    assert_eq!(
        cpu,
        planned
            .iter()
            .filter(|(_, k, _)| *k == Layer::Expert)
            .count()
    );
}

#[test]
fn each_expert_walk_follows_its_own_layers_recurrence() {
    let g = geometry(6, 3);
    let mut buffer = vec![
        Stage {
            layer: 0,
            kind: Layer::Embed,
            program: 0
        };
        stages_capacity(&g)
    ];
    let count = stages(&g, 1, &mut buffer).unwrap();
    let plan: Vec<(u32, Layer)> = buffer[..count].iter().map(|s| (s.layer, s.kind)).collect();
    let experts = walks(plan.iter().filter(|(_, k)| *k == Layer::Expert).count());
    let (_, f) = forward(
        g,
        &mut buffer,
        &experts,
        Phase::Decode,
        Rows { first: 5, count: 1 },
    )
    .unwrap();
    let mut seen: Vec<(u32, Layer)> = Vec::new();
    let mut walks_seen = 0;
    f.build(|op| {
        match op {
            Op::Gpu { .. } => {
                let stage = plan
                    .iter()
                    .filter(|(_, kind)| *kind != Layer::Expert)
                    .nth(seen.len())
                    .unwrap();
                seen.push(*stage);
            }
            Op::Cpu { rows, kernel, .. } => {
                assert_eq!(
                    rows,
                    Rows { first: 5, count: 1 },
                    "a decode round advances the owner's rows"
                );
                assert_eq!(kernel, 100 + walks_seen as u64);
                walks_seen += 1;
                // The walk's layer is the one whose recurrence just ran.
                let (layer, kind) = *seen.last().expect("a walk follows its recurrence");
                assert_ne!(kind, Layer::Expert);
                assert_eq!(layer, stage_layer_of_walk(&plan, walks_seen - 1));
            }
            _ => panic!("a Flash round emits only GPU and CPU ops"),
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(walks_seen, experts.len());
}

fn stage_layer_of_walk(plan: &[(u32, Layer)], walk: usize) -> u32 {
    plan.iter()
        .filter(|(_, kind)| *kind == Layer::Expert)
        .nth(walk)
        .unwrap()
        .0
}

#[test]
fn a_forward_needs_one_walk_per_expert_stage_and_nonempty_rows() {
    let g = geometry(2, 2);
    let mut buffer = vec![
        Stage {
            layer: 0,
            kind: Layer::Embed,
            program: 0
        };
        stages_capacity(&g)
    ];
    let count = stages(&g, 1, &mut buffer).unwrap();
    let walks_needed = buffer[..count]
        .iter()
        .filter(|s| s.kind == Layer::Expert)
        .count();
    let rows = Rows { first: 0, count: 1 };
    assert!(forward(
        g,
        &mut buffer,
        &walks(walks_needed + 1),
        Phase::Prefill,
        rows
    )
    .is_err());
    assert!(forward(
        g,
        &mut buffer,
        &walks(walks_needed - 1),
        Phase::Prefill,
        rows
    )
    .is_err());
    assert!(forward(
        g,
        &mut buffer,
        &walks(walks_needed),
        Phase::Prefill,
        Rows { first: 0, count: 0 }
    )
    .is_err());
    assert!(forward(g, &mut buffer, &walks(walks_needed), Phase::Prefill, rows).is_ok());
}

#[test]
fn a_stage_list_too_small_for_its_geometry_is_refused() {
    let g = geometry(8, 4);
    let mut small = vec![
        Stage {
            layer: 0,
            kind: Layer::Embed,
            program: 0
        };
        4
    ];
    assert_eq!(
        stages(&g, 1, &mut small),
        Err(modelos_core::Error::Capacity)
    );
}
