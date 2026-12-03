// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
#[test]
fn a_slot_reads_the_current_table_and_only_a_filled_slot_is_resident() {
    let (layers, experts) = (2, 4);
    let cells: std::vec::Vec<_> = (0..layers * experts).map(|_| UnsafeCell::new(-1)).collect();
    let offsets = [0u64, 4096, 8192];
    let at = |layer: u32, expert: u32| (layer * experts + expert) as usize;
    unsafe {
        *cells[at(0, 0)].get() = 0;
        *cells[at(0, experts - 1)].get() = 1;
        *cells[at(layers - 1, 0)].get() = 2;
        *cells[at(layers - 1, experts - 1)].get() = i32::MIN;
    }
    let full = unsafe { ResidentSources::after_activation(0x100000, experts, &cells, &offsets, 3) };
    let empty = unsafe { ResidentSources::after_activation(0x100000, experts, &cells, &offsets, 0) };
    assert_eq!(full.slot(layers - 1, 0), Some(2));
    assert_eq!(unsafe { full.blob(layers - 1, 0) }, Some(0x102000));
    assert_eq!(unsafe { full.blob(0, experts - 1) }, Some(0x101000));
    assert_eq!(empty.slot(0, 0), None);
    let sources = unsafe { ResidentSources::after_activation(0x100000, experts, &cells, &offsets, 2) };
    assert_eq!(sources.slot(0, 0), Some(0));
    assert_eq!(sources.slot(0, experts - 1), Some(1));
    assert_eq!(sources.slot(0, 1), None);
    assert_eq!(sources.slot(layers - 1, 0), None);
    assert_eq!(sources.slot(layers - 1, experts - 1), None);
    // The owner rewrites assignments only between fenced Steps.
    unsafe { *cells[at(0, 1)].get() = 1; }
    assert_eq!(sources.slot(0, 1), Some(1));
    unsafe { *cells[at(0, 0)].get() = -1; }
    assert_eq!(sources.slot(0, 0), None);
    assert_eq!(sources.slot(layers, 0), None);
    assert_eq!(sources.slot(0, experts), None);
    assert_eq!(unsafe { sources.blob(0, 0) }, None);
    assert_eq!(unsafe { sources.blob(0, experts) }, None);
}
