// SPDX-License-Identifier: MIT
//! Actual CUTLASS parameter banks, borrowed mappings and explicit relocation.
use modelos_core::memory::state::transfer::MappedRange;
#[path = "support/original_recipe.rs"]
mod original_recipe;
#[path = "support/gpu_program.rs"]
mod support;
#[path = "support/capture_views.rs"]
mod views;

struct Fixture {
    frame: Vec<u8>,
    views: Vec<(u64, u64)>,
    reference: Vec<u8>,
}
fn word(p: &mut &[u8]) -> u32 {
    let v = u32::from_le_bytes(p[..4].try_into().unwrap());
    *p = &p[4..];
    v
}
fn wide(p: &mut &[u8]) -> u64 {
    let v = u64::from_le_bytes(p[..8].try_into().unwrap());
    *p = &p[8..];
    v
}
fn bank() -> Vec<Fixture> {
    let data = std::fs::read(
        std::env::var_os("MODELOS_FP4_BINDINGS").expect("original blockscaled source bank"),
    )
    .unwrap();
    assert_eq!(&data[..8], b"MOSFP4B1");
    let mut p = &data[8..];
    let count = word(&mut p);
    let fixtures = (0..count)
        .map(|_| {
            let n = word(&mut p) as usize;
            let frame = p[..n].to_vec();
            p = &p[n..];
            let views = (0..6).map(|_| (wide(&mut p), wide(&mut p))).collect();
            let n = word(&mut p) as usize;
            let reference = p[..n].to_vec();
            p = &p[n..];
            Fixture {
                frame,
                views,
                reference,
            }
        })
        .collect();
    assert!(p.is_empty());
    fixtures
}
fn u32_at(p: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(p[at..at + 4].try_into().unwrap())
}

#[test]
#[ignore = "set MODELOS_FP4_BINDINGS to the original blockscaled bank; run with --include-ignored"]
fn every_original_fp4_call_matches_live_parameters_and_launch_geometry() {
    let f = bank();
    assert!(!f.is_empty());
    let mut total = 0;
    for f in &f {
        let mut owner = support::Owner::new();
        let maps = views::captured_maps(&mut owner, &f.views);
        let v = views::capture_views(&maps, &f.views);
        let call = original_recipe::launch(1, &f.frame, &v.iter().map(|v| v.address()).collect::<Vec<_>>()).unwrap();
        assert_eq!(&call.parameters[..call.bytes], f.reference);
        let triple = |at| core::array::from_fn(|i| u32_at(&f.frame, at + i * 4));
        assert_eq!(call.grid, triple(60));
        assert_eq!(call.block, triple(72));
        assert_eq!(call.shared, u32_at(&f.frame, 84));
        total += &call.parameters[..call.bytes].len();
    }
    println!(
        "original FP4 calls={} parameter_bytes={total} differences=0",
        f.len()
    );
}

#[test]
#[ignore = "set MODELOS_FP4_BINDINGS to the original blockscaled bank; run with --include-ignored"]
fn relocated_views_change_only_the_six_explicit_operands() {
    // Cover every specialization, including swapped M/N and the large head.
    let mut seen = std::collections::BTreeSet::new();
    for f in bank() {
        let key = f.frame[44..60].to_vec();
        if !seen.insert(key) {
            continue;
        }
        let mut owner = support::Owner::new();
        let relocated: Vec<_> = f
            .views
            .iter()
            .enumerate()
            .map(|(i, &(_, n))| (0x400000000 + i as u64 * (1 << 30), n))
            .collect();
        let maps = views::captured_maps(&mut owner, &relocated);
        let v = views::capture_views(&maps, &relocated);
        let call = original_recipe::launch(1, &f.frame, &v.iter().map(|v| v.address()).collect::<Vec<_>>()).unwrap();
        let mut reference = f.reference.clone();
        for role in 0..6 {
            let at = u32_at(&f.frame, 88 + role * 16 + 4) as usize;
            reference[at..at + 8].copy_from_slice(&relocated[role].0.to_le_bytes());
        }
        assert_eq!(&call.parameters[..call.bytes], reference);

    }
    println!("original FP4 specializations relocated={}", seen.len());
}

#[test]
#[ignore = "set MODELOS_FP4_BINDINGS to the original blockscaled bank; run with --include-ignored"]
fn a_truncated_template_is_refused() {
    let f = bank().remove(0);
    for end in [0, 8, 88, 184, f.frame.len() - 1] {
        assert!(original_recipe::compiler::hybrid::original(1, &f.frame[..end]).is_err());
    }
}

#[test]
#[ignore = "retained original CUTLASS module and MODELOS_FP4_BINDINGS; host ABI only"]
fn original_fp4_entry_rebinds_cluster_builtins_without_changing_model_parameters() {
    use modelos_core::gpu::{entry, Cubin};
    let row = include_str!("fixtures/qwen35-fp4-module.txt").trim();
    let (path, name) = row.split_once('\t').unwrap();
    let raw = std::fs::read(path).unwrap();
    let c = Cubin::parse(&raw).unwrap();
    let r = entry::requirements(c, c.kernel(name).unwrap(), c.image_bytes().unwrap()).unwrap();
    assert_eq!(
        (
            r.parameter_base,
            r.parameter_bytes,
            r.registers,
            r.shared_section_bytes
        ),
        (896, 2304, 168, 1024)
    );
    let mut bytes = vec![0; r.constant0_bytes];
    let windows = entry::DriverWindows {
        shared: 0xb00000000,
        local: 0xa00000000,
    };
    let template =
        entry::template(c.kernel(name).unwrap(), &r, 0x400000000, 0x500000000, &mut bytes, &windows).unwrap();
    // Reuse of a staging arena must still take this generated QMD's geometry.
    bytes[0x2a0..0x2a4].copy_from_slice(&8u32.to_le_bytes());
    let reference = bank().remove(0).reference;
    let rebound = entry::rebind(&template, 0xeb4b2700, &mut bytes, &reference, &windows);
    let original = include_bytes!("fixtures/cuda-single-cta-cluster.bin");
    for (i, at) in [0x200, 0x210, 0x2a0, 0x2b0].into_iter().enumerate() {
        assert_eq!(&bytes[at..at + 12], &original[i * 12..(i + 1) * 12]);
    }
    assert_eq!(&bytes[896..3200], reference);
    assert_eq!(
        &bytes[0x348..0x350],
        &(rebound.constants[0].address + 896).to_le_bytes()
    );
}
