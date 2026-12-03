// SPDX-License-Identifier: MIT
//! The placement table and the adaptive tier's swaps.
extern crate std;
use super::*;
use modelos_core::engine::policy::abi::Placement;

#[test]
fn the_route_tail_skip_applies_only_to_a_decode_window_of_one_request() {
    let filler = Filler::new();
    filler.set_placement(Placement { tail_skip: 3, ..Placement::NONE });
    filler.open_round(true, true);
    assert_eq!(filler.fills.round_tail.load(Ordering::Relaxed), 3);
    filler.open_round(false, true);
    assert_eq!(filler.fills.round_tail.load(Ordering::Relaxed), 0);
    assert_eq!(filler.fills.round_decode.load(Ordering::Relaxed), 1);
    filler.open_round(false, false);
    assert_eq!(filler.fills.round_decode.load(Ordering::Relaxed), 0);
}

#[test]
fn opening_a_round_clears_the_abort_a_failed_walk_raised() {
    let filler = Filler::new();
    filler.fills.abort.store(1, Ordering::Relaxed);
    filler.open_round(false, false);
    assert_eq!(filler.fills.abort.load(Ordering::Relaxed), 0);
}

#[test]
fn a_landed_swap_moves_its_slot_in_the_residency_table_and_others_stay_pending() {
    const EXPERTS: u32 = 4;
    let mut table = [-1i32; 8];
    table[1] = 5; // layer 0: Expert 1 is resident in VRAM slot 5.
    let filler = Filler::new();
    filler.fills.resident_view.set(Some(unsafe { ResidentSources::after_activation(0, EXPERTS,
        core::slice::from_raw_parts(table.as_ptr().cast(), table.len()), &[0; 6], 6) }));
    filler.resident.set(1);
    let swap = Swap { layer: 0, incoming: 2, outgoing: 1, slot: 5, round: 1, gain: 0.0 };
    let later = Swap { layer: 1, incoming: 3, outgoing: 0, slot: 6, round: 1, gain: 0.0 };
    filler.fills.pending[0].set(swap);
    filler.fills.pending_state[0].store(2, Ordering::Release);
    filler.fills.pending[1].set(later);
    filler.fills.pending_state[1].store(1, Ordering::Release);
    assert_eq!(filler.fills.resident_view.get().and_then(|view| view.slot(0, 1)), Some(5));
    assert_eq!(filler.land_swaps(true), 1);
    assert_eq!(filler.fills.resident_view.get().and_then(|view| view.slot(0, 1)), None);
    assert_eq!(filler.fills.resident_view.get().and_then(|view| view.slot(0, 2)), Some(5));
    assert_eq!(filler.resident.get(), 1);
    assert_eq!(filler.fills.pending[0].get().round, 0);
    assert_eq!(filler.fills.pending[1].get(), later);
    assert_eq!(filler.fills.windows.load(Ordering::Relaxed), 1);
    // Nothing more has landed; a non-decode round does not count a window.
    assert_eq!(filler.land_swaps(false), 0);
    assert_eq!(filler.fills.windows.load(Ordering::Relaxed), 1);
}

#[test]
fn without_a_residency_table_nothing_lands_and_no_window_counts() {
    let filler = Filler::new();
    assert_eq!(filler.land_swaps(true), 0);
    assert_eq!(filler.fills.windows.load(Ordering::Relaxed), 0);
    assert_eq!(filler.fills.resident_view.get().and_then(|view| view.slot(0, 0)), None);
}

#[test]
fn the_runtime_swap_records_use_the_current_residency_and_keep_their_rounds() {
    use modelos_core::engine::policy::abi::{Swap, Swaps};
    let filler = Filler::new();
    let mut residency = [-1i32; 4];
    residency[1] = 5;
    unsafe { modelos_core::engine::policy::abi::Join::set_fact(&mut *filler.resident_sources.get(), 0, 1, true); }
    filler.fills.resident_view.set(Some(unsafe { ResidentSources::after_activation(0, 4,
        core::slice::from_raw_parts(residency.as_ptr().cast(), residency.len()), &[0; 6], 6) }));
    #[cfg(not(feature = "kernel"))]
    let _pool = unsafe { filler.test_source_pool(4096, 1, 4) };
    if let Some(usage) = filler.fills.source.tier.usage() { usage.fill(4.0); }
    let mut records = unsafe { std::boxed::Box::<Swaps>::new_zeroed().assume_init() };
    assert!(filler.read_swaps(&mut records));
    if let Some(usage) = filler.fills.source.tier.usage() { assert_eq!(records.usage, usage.as_ptr()); }
    assert_eq!(records.decay, 1.0);
    assert_eq!((records.layers, records.experts), (1, 4));
    assert!(modelos_core::engine::policy::abi::Join::fact(filler.sources().0, 0, 1));
    assert!(!modelos_core::engine::policy::abi::Join::fact(filler.sources().0, 0, 2));
    records.set(0, Swap { gain: 1.0, layer: 0, incoming: 2, outgoing: 1, round: 7, ..Default::default() });
    records.decay = 0.7;
    filler.write_swaps(&records);
    if let Some(usage) = filler.fills.source.tier.usage() { assert_eq!(usage, &[2.8; 4]); }
    let pending = filler.fills.pending[0].get();
    assert_eq!((pending.layer, pending.incoming, pending.outgoing, pending.slot), (0, 2, 1, 5));
    assert!(filler.read_swaps(&mut records));
    assert_eq!(unsafe { records.current(0) }.round, 7);
    assert_eq!(records.changed, [0; 2]);
    filler.fills.pending_state[0].store(2, Ordering::Release);
    filler.write_swaps(&records);
    assert_eq!(filler.fills.pending_state[0].load(Ordering::Acquire), 2);
    records.set(0, Swap::default());
    records.changed[1] = 1 << 63; // An external output index beyond the table is ignored.
    filler.write_swaps(&records);
    assert_eq!(filler.fills.pending[0].get().round, 0);
}

#[test]
fn residency_coverage_follows_slot_replacements_without_scanning_the_dictionary() {
    let mut table = [0i32, 1, 2, 3, 4, 5, 6, 7];
    let filler = Filler::new();
    filler.fills.resident_view.set(Some(unsafe { ResidentSources::after_activation(0, 4,
        core::slice::from_raw_parts(table.as_ptr().cast(), table.len()), &[0; 8], 8) }));
    filler.resident.set(8);
    assert_eq!(filler.resident.get(), table.len() as u32);
    // An already-resident incoming key, a self replacement and an ordinary
    // replacement exercise both sides of coverage.
    for (outgoing, incoming, slot, expected) in [(1, 2, 1, 7), (2, 2, 1, 7),
        (3, 1, 3, 7), (3, 0, 0, 7)] {
        filler.fills.pending[0].set(Swap {
            layer: 0, incoming, outgoing, slot, round: 1, gain: 0.0,
        });
        filler.fills.pending_state[0].store(2, Ordering::Release);
        assert_eq!(filler.land_swaps(false), 1);
        assert_eq!(filler.resident.get(), expected);
        assert_eq!(filler.resident.get(), table.iter().filter(|&&slot| slot >= 0).count() as u32);
    }
}
