// SPDX-License-Identifier: MIT
//! A round's PCIe share, the placement table and the adaptive tier's swaps.
extern crate std;
use super::*;
use modelos_core::engine::policy::abi::Placement;

#[test]
fn a_pending_swap_packs_into_one_word_and_an_empty_word_is_none() {
    let swap = Pending { layer: 63, incoming: 0xabc, outgoing: 0x123, slot: 0xf_ffff, landed: false };
    let word = swap.pack();
    assert_ne!(word & PENDING_VALID, 0);
    assert_eq!(word & PENDING_LANDED, 0);
    assert_eq!(Pending::unpack(word), Some(swap));
    let landed = Pending { landed: true, ..swap };
    assert_eq!(Pending::unpack(landed.pack()), Some(landed));
    assert_eq!(Pending::unpack(0), None);
}

#[test]
fn the_round_share_is_the_tables_then_the_auto_one_alone_then_the_images() {
    let filler = Filler::new();
    filler.fills.pcie_image.store(100, Ordering::Relaxed);
    // No table share: a one-Request window takes the refined one, a mixed
    // window the Image's.
    filler.set_placement(Placement { pcie_auto: 64, ..Placement::NONE });
    filler.open_round(true, true, true);
    assert_eq!(filler.prompt_pcie(), 64);
    filler.open_round(false, true, true);
    assert_eq!(filler.prompt_pcie(), 100);
    // A native body has no second group list: no share at all.
    filler.open_round(true, true, false);
    assert_eq!(filler.prompt_pcie(), 0);
    // A fixed share wins in both, capped at the whole (256).
    filler.set_placement(Placement { pcie_num: 32, pcie_auto: 64, ..Placement::NONE });
    filler.open_round(true, false, true);
    assert_eq!(filler.prompt_pcie(), 32);
    filler.open_round(false, false, true);
    assert_eq!(filler.prompt_pcie(), 32);
    filler.set_placement(Placement { pcie_num: 1000, ..Placement::NONE });
    filler.open_round(false, false, true);
    assert_eq!(filler.prompt_pcie(), 256);
}

#[test]
fn the_route_tail_skip_applies_only_to_a_decode_window_of_one_request() {
    let filler = Filler::new();
    filler.set_placement(Placement { tail_skip: 3, ..Placement::NONE });
    filler.open_round(true, true, false);
    assert_eq!(filler.fills.round_tail.load(Ordering::Relaxed), 3);
    filler.open_round(false, true, false);
    assert_eq!(filler.fills.round_tail.load(Ordering::Relaxed), 0);
    assert_eq!(filler.fills.round_decode.load(Ordering::Relaxed), 1);
    filler.open_round(false, false, false);
    assert_eq!(filler.fills.round_decode.load(Ordering::Relaxed), 0);
}

#[test]
fn opening_a_round_clears_the_abort_a_failed_walk_raised() {
    let filler = Filler::new();
    filler.fills.abort.store(1, Ordering::Relaxed);
    filler.open_round(false, false, false);
    assert_eq!(filler.fills.abort.load(Ordering::Relaxed), 0);
}

#[test]
fn last_round_is_the_round_half_of_the_walked_word() {
    let filler = Filler::new();
    assert_eq!(filler.last_round(), 0);
    filler.fills.walked.store(7 << 16 | 5, Ordering::Release);
    assert_eq!(filler.last_round(), 7);
}

#[test]
fn a_landed_swap_moves_its_slot_in_the_residency_table_and_others_stay_pending() {
    const EXPERTS: u32 = 4;
    let mut table = [-1i32; 8];
    table[1] = 5; // layer 0: Expert 1 is resident in VRAM slot 5.
    let filler = Filler::new();
    filler.fills.residency_at.store(table.as_mut_ptr() as u64, Ordering::Relaxed);
    filler.fills.geometry.store(2 << 32 | u64::from(EXPERTS), Ordering::Relaxed);
    filler.fills.cache_filled.store(6, Ordering::Relaxed);
    filler.resident.set(1);
    let swap = Pending { layer: 0, incoming: 2, outgoing: 1, slot: 5, landed: false };
    let later = Pending { layer: 1, incoming: 3, outgoing: 0, slot: 6, landed: false };
    filler.fills.pending[0].store(Pending { landed: true, ..swap }.pack(), Ordering::Release);
    filler.fills.pending[1].store(later.pack(), Ordering::Release);
    assert_eq!(filler.residency(0, 1), Some(5));
    assert_eq!(filler.land_swaps(true), 1);
    assert_eq!(filler.residency(0, 1), None);
    assert_eq!(filler.residency(0, 2), Some(5));
    assert_eq!(filler.resident.get(), 1);
    assert_eq!(filler.fills.pending[0].load(Ordering::Relaxed), 0);
    assert_eq!(Pending::unpack(filler.fills.pending[1].load(Ordering::Relaxed)), Some(later));
    assert_eq!(filler.fills.windows.load(Ordering::Relaxed), 1);
    // Nothing more has landed; a non-decode round does not count a window.
    assert_eq!(filler.land_swaps(false), 0);
    assert_eq!(filler.fills.windows.load(Ordering::Relaxed), 1);
    // Out-of-range keys have no slot.
    assert_eq!(filler.residency(2, 0), None);
    assert_eq!(filler.residency(0, EXPERTS), None);
}

#[test]
fn without_a_residency_table_nothing_lands_and_no_window_counts() {
    let filler = Filler::new();
    assert_eq!(filler.land_swaps(true), 0);
    assert_eq!(filler.fills.windows.load(Ordering::Relaxed), 0);
    assert_eq!(filler.residency(0, 0), None);
}

#[test]
fn the_runtime_swap_records_use_the_current_residency_and_keep_their_rounds() {
    use modelos_core::engine::policy::abi::{Swap, Swaps};
    let filler = Filler::new();
    let mut residency = [-1i32; 4];
    residency[1] = 5;
    filler.fills.residency_at.store(residency.as_mut_ptr() as u64, Ordering::Relaxed);
    filler.fills.geometry.store(1 << 32 | 4, Ordering::Relaxed);
    filler.fills.cache_filled.store(6, Ordering::Relaxed);
    let mut records = unsafe { std::boxed::Box::<Swaps>::new_zeroed().assume_init() };
    assert!(filler.read_swaps(&mut records));
    assert_eq!((records.layers, records.experts), (1, 4));
    assert!(Swaps::bit(&records.resident, 1));
    assert!(!Swaps::bit(&records.resident, 2));
    records.entries[0] = Swap { gain: 1.0, layer: 0, incoming: 2, outgoing: 1 };
    records.rounds[0] = 7;
    filler.write_swaps(&records);
    let pending = Pending::unpack(filler.fills.pending[0].load(Ordering::Acquire)).unwrap();
    assert_eq!((pending.layer, pending.incoming, pending.outgoing, pending.slot), (0, 2, 1, 5));
    assert!(filler.read_swaps(&mut records));
    assert_eq!(records.rounds[0], 7);
    records.rounds[0] = 0;
    filler.write_swaps(&records);
    assert_eq!(filler.fills.pending[0].load(Ordering::Acquire), 0);
}

#[test]
fn residency_coverage_follows_slot_replacements_without_scanning_the_dictionary() {
    let mut table = [0i32, 1, 2, 3, 4, 5, 6, 7];
    let filler = Filler::new();
    filler.fills.residency_at.store(table.as_mut_ptr() as u64, Ordering::Relaxed);
    filler.fills.geometry.store(2 << 32 | 4, Ordering::Relaxed);
    filler.fills.cache_filled.store(8, Ordering::Relaxed);
    filler.resident.set(8);
    assert_eq!(filler.resident.get(), table.len() as u32);
    // An already-resident incoming key, a self replacement, an ordinary
    // replacement and an unfilled slot exercise both sides of coverage.
    for (outgoing, incoming, slot, expected) in [(1, 2, 1, 7), (2, 2, 1, 7),
        (3, 1, 3, 7), (0, 3, 8, 6), (3, 0, 0, 7)] {
        filler.fills.pending[0].store(Pending {
            layer: 0, incoming, outgoing, slot, landed: true,
        }.pack(), Ordering::Release);
        assert_eq!(filler.land_swaps(false), 1);
        assert_eq!(filler.resident.get(), expected);
        assert_eq!(filler.resident.get(), table.iter().filter(|&&slot| slot >= 0 && slot < 8).count() as u32);
    }
}

#[test]
fn ple_reads_only_selected_rows_and_keeps_out_of_order_destinations() {
    use modelos_core::memory::tier::resident::SlotReads;
    struct Reader {
        pending: std::vec::Vec<u32>,
        offsets: std::vec::Vec<u64>,
    }
    impl SlotReads for Reader {
        unsafe fn landed(&mut self) -> Result<Option<u32>> { Ok(self.pending.pop()) }
        fn free(&self) -> bool { self.pending.len() < 2 }
        fn busy(&self) -> bool { !self.pending.is_empty() }
        unsafe fn read(&mut self, source: FileRange, to: *mut u8, tag: u32) -> Result<bool> {
            assert!(self.free());
            assert_eq!(source.bytes, super::super::ple::ROW_BYTES);
            self.offsets.push(source.offset);
            let code = ((source.offset - 4096) / source.bytes) as u8 & 15;
            let row = core::slice::from_raw_parts_mut(to, source.bytes as usize);
            for block in row.chunks_exact_mut(18) {
                block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
                block[2..].fill(code | code << 4);
            }
            self.pending.push(tag);
            Ok(true)
        }
    }
    let filler = Filler::new();
    filler.ple_base.set(4096);
    let mut reader = Reader { pending: std::vec::Vec::new(), offsets: std::vec::Vec::new() };
    let rows = [7, 13, 8];
    let mut out = [99.; 3 * super::super::ple::HEAD_DIM];
    unsafe {
        assert!(!filler.serve_ple(&mut reader).unwrap());
        assert!(reader.offsets.is_empty());
        filler.start_ple(rows.as_ptr(), rows.len(), out.as_mut_ptr()).unwrap();
        assert!(filler.serve_ple(&mut reader).unwrap());
        assert_eq!(reader.offsets.len(), 2);
        assert!(out.iter().all(|&value| value == 99.));
        filler.land(&mut reader).unwrap();
        assert!(filler.serve_ple(&mut reader).unwrap());
        filler.land(&mut reader).unwrap();
        assert!(!filler.serve_ple(&mut reader).unwrap());
    }
    assert_eq!(reader.offsets, rows.map(|row| 4096 + u64::from(row) * super::super::ple::ROW_BYTES));
    for (row, expected) in out.chunks_exact(super::super::ple::HEAD_DIM).zip([-10., 69., 1.]) {
        assert!(row.iter().all(|&value| value == expected));
    }
    assert!(!reader.busy());
    assert_eq!(filler.inflight.get(), 0);
}
