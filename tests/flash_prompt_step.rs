// SPDX-License-Identifier: MIT
//! The stage list one Flash prompt pass places: architecture facts from the
//! Image's geometry, numbered in that Image's own program table.
use modelos_models::flash::prompt_step::Stage;
use modelos_models::flash::prompt_step::{stages, stages_capacity, Layer};
use modelos_models::flash::WeightGeometry as Geometry;

/// The smallest useful geometry: four layers, the full-attention one every
/// fourth, which is the builders' `layer % interval == interval - 1`.
fn geometry(layers: u32, interval: u32) -> Geometry {
    let mut g: Geometry = unsafe { core::mem::zeroed() };
    g.layers = layers;
    g.attention_interval = interval;
    g.experts = 256;
    g.top_k = 8;
    g
}

fn place(g: &Geometry, prefix: u64) -> Vec<(u32, Layer, u64)> {
    let mut buffer = vec![
        Stage {
            layer: 0,
            kind: Layer::Embed,
            program: 0
        };
        stages_capacity(g)
    ];
    let count = stages(g, prefix, &mut buffer).expect("the planner accepts this geometry");
    buffer[..count]
        .iter()
        .map(|s| (s.layer, s.kind, s.program))
        .collect()
}

#[test]
fn the_full_attention_layer_is_the_last_of_every_interval() {
    let g = geometry(8, 4);
    let placed = place(&g, 1);
    // Layers 0..8, numbered from zero as the Image numbers them: 3 and 7 are
    // the QSA layers, everything else after 0 is a gated recurrence.
    let recurrence: Vec<(u32, Layer)> = placed
        .iter()
        .filter(|(_, kind, _)| matches!(kind, Layer::Qsa | Layer::Gdn))
        .map(|(layer, kind, _)| (*layer, *kind))
        .collect();
    assert_eq!(
        recurrence,
        vec![
            (0, Layer::Gdn),
            (1, Layer::Gdn),
            (2, Layer::Gdn),
            (3, Layer::Qsa),
            (4, Layer::Gdn),
            (5, Layer::Gdn),
            (6, Layer::Gdn),
            (7, Layer::Qsa),
        ]
    );
}

#[test]
fn layer_zero_carries_the_embedding_then_the_ple_block() {
    let placed = place(&geometry(2, 4), 100);
    assert_eq!(
        &placed[..2],
        &[(0, Layer::Embed, 100), (0, Layer::Ple, 101)],
        "the embedding is the graph's root and layer 0's PLE block follows it"
    );
}

#[test]
fn every_layer_ends_with_the_expert_walk_that_reads_its_routing() {
    let placed = place(&geometry(6, 4), 1);
    for layer in 0..6u32 {
        let last = placed
            .iter()
            .filter(|(at, _, _)| *at == layer)
            .last()
            .expect("every layer places at least a recurrence and a walk");
        assert_eq!(
            last.1,
            Layer::Expert,
            "layer {layer} ends with its Expert walk"
        );
    }
    assert_eq!(
        placed.len(),
        6 * 2 + 2,
        "one recurrence and one walk per layer, plus layer 0's two"
    );
}

#[test]
fn the_program_ordinals_are_contiguous_from_the_prefix() {
    let placed = place(&geometry(48, 4), 7);
    for (index, (_, _, program)) in placed.iter().enumerate() {
        assert_eq!(
            *program,
            7 + index as u64,
            "stage {index} names the next program"
        );
    }
    // 48 layers, one recurrence and one walk each, plus layer 0's two.
    assert_eq!(placed.len(), 48 * 2 + 2);
}

#[test]
fn the_admitted_flash_image_places_its_twelve_full_attention_layers() {
    // The Image this workspace boots carries 48 layers and an attention
    // interval of 4 (an admitted `inputs.json` records both), so layers
    // 3, 7, ... 47 are the full-attention ones: twelve of the forty-eight.
    let g = geometry(48, 4);
    let placed = place(&g, 1);
    let qsa: Vec<u32> = placed
        .iter()
        .filter(|(_, kind, _)| *kind == Layer::Qsa)
        .map(|(layer, _, _)| *layer)
        .collect();
    assert_eq!(qsa, (0..12).map(|i| i * 4 + 3).collect::<Vec<u32>>());
    assert_eq!(
        placed
            .iter()
            .filter(|(_, kind, _)| *kind == Layer::Gdn)
            .count(),
        36,
        "the other thirty-six layers are the gated recurrence"
    );
}

#[test]
fn an_empty_or_malformed_geometry_is_rejected() {
    let mut buffer = [Stage {
        layer: 0,
        kind: Layer::Embed,
        program: 0,
    }; 8];
    assert_eq!(
        stages(&geometry(0, 4), 1, &mut buffer),
        Err(modelos_core::Error::Invalid)
    );
    assert_eq!(
        stages(&geometry(4, 0), 1, &mut buffer),
        Err(modelos_core::Error::Invalid)
    );
    // A prefix of zero is a real program ordinal here, so the engine
    // accepts it; only the geometry's own emptiness is invalid.
    assert_eq!(
        stages(&geometry(4, 4), 0, &mut buffer),
        Err(modelos_core::Error::Capacity),
        "an 8-slot buffer still cannot hold four layers"
    );
    // A buffer too small for the geometry says so rather than truncating.
    assert_eq!(
        stages(&geometry(4, 4), 1, &mut buffer),
        Err(modelos_core::Error::Capacity)
    );
}
