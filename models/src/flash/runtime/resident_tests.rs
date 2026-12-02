// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use std::vec::Vec;

fn table(entries: &[i32]) -> Vec<UnsafeCell<i32>> {
    entries.iter().map(|&e| UnsafeCell::new(e)).collect()
}

#[test]
fn a_table_must_cover_every_layer_expert_and_the_filled_prefix_must_fit_the_offsets() {
    let data = crate::flash::runtime::tests::physical_parts().unwrap();
    let model = Model::parse(&data).unwrap();
    let entries = model.experts().layers() as usize * model.experts().experts() as usize;
    let offsets = [0u64, 4096, 8192];
    let full = table(&std::vec![-1; entries]);
    let short = table(&std::vec![-1; entries - 1]);
    let long = table(&std::vec![-1; entries + 1]);
    unsafe {
        assert!(ResidentSources::after_activation(&model, &full, &offsets, 3, &[]).is_ok());
        assert!(ResidentSources::after_activation(&model, &full, &offsets, 0, &[]).is_ok());
        assert_eq!(
            ResidentSources::after_activation(&model, &short, &offsets, 3, &[]).err(),
            Some(Error::Invalid)
        );
        assert_eq!(
            ResidentSources::after_activation(&model, &long, &offsets, 3, &[]).err(),
            Some(Error::Invalid)
        );
        assert_eq!(
            ResidentSources::after_activation(&model, &full, &offsets, 4, &[]).err(),
            Some(Error::Invalid)
        );
    }
}

#[test]
fn a_slot_reads_the_current_table_and_only_a_filled_slot_is_resident() {
    let data = crate::flash::runtime::tests::physical_parts().unwrap();
    let model = Model::parse(&data).unwrap();
    let layers = model.experts().layers();
    let experts = model.experts().experts();
    let entries = layers as usize * experts as usize;
    let offsets = [0u64, 4096, 8192];
    let cells = table(&std::vec![-1; entries]);
    let at = |layer: u32, expert: u32| layer as usize * experts as usize + expert as usize;
    unsafe {
        *cells[at(0, 0)].get() = 0;
        *cells[at(0, experts - 1)].get() = 1;
        *cells[at(layers - 1, 0)].get() = 2; // not filled yet
        *cells[at(layers - 1, experts - 1)].get() = i32::MIN;
    }
    let sources =
        unsafe { ResidentSources::after_activation(&model, &cells, &offsets, 2, &[]) }.unwrap();
    assert!(!sources.complete());
    assert_eq!(sources.slot(0, 0).unwrap(), Some(0));
    assert_eq!(sources.slot(0, experts - 1).unwrap(), Some(1));
    assert_eq!(sources.slot(0, 1).unwrap(), None);
    assert_eq!(sources.slot(layers - 1, 0).unwrap(), None);
    assert_eq!(sources.slot(layers - 1, experts - 1).unwrap(), None);
    // The owner rewrites the table between Steps; the next read sees it.
    unsafe { *cells[at(0, 1)].get() = 1 };
    assert_eq!(sources.slot(0, 1).unwrap(), Some(1));
    unsafe { *cells[at(0, 0)].get() = -1 };
    assert_eq!(sources.slot(0, 0).unwrap(), None);
    assert_eq!(sources.slot(layers, 0).err(), Some(Error::Invalid));
    assert_eq!(sources.slot(0, experts).err(), Some(Error::Invalid));
    for cell in &cells { unsafe { cell.get().write(0) }; }
    assert!(sources.complete());
    unsafe { cells[entries - 1].get().write(2) };
    assert!(!sources.complete(), "an unfilled slot keeps the host planner");
    unsafe { cells[entries - 1].get().write(1) };
    assert!(sources.complete());
}

#[test]
fn a_blob_of_an_unassigned_expert_is_absent_and_an_unknown_expert_is_refused() {
    let data = crate::flash::runtime::tests::physical_parts().unwrap();
    let model = Model::parse(&data).unwrap();
    let experts = model.experts().experts();
    let entries = model.experts().layers() as usize * experts as usize;
    let cells = table(&std::vec![-1; entries]);
    let sources =
        unsafe { ResidentSources::after_activation(&model, &cells, &[0], 1, &[]) }.unwrap();
    assert!(unsafe { sources.blob(0, 0) }.unwrap().is_none());
    assert_eq!(unsafe { sources.blob(0, experts) }.err(), Some(Error::Invalid));
}
