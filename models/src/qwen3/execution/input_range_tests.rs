// SPDX-License-Identifier: MIT
//! A binding input over a KV in several extents (`retained_alone`).
extern crate std;
use super::retained_alone;
use modelos_core::{
    memory::{state::transfer::MappedRange, Kind, Tier},
    Error,
};
#[path = "../../../../tests/support/gpu_program.rs"]
mod support;

#[test]
fn a_kv_in_several_extents_is_one_input_when_the_binding_retains_every_extent() {
    let mut owner = support::Owner::new();
    let mib = 1u64 << 20;
    // Three RAM extents mapped back to back from one VA, as a growth's
    // pieces are (`Space::reserve_run`), and one unrelated Mapping.
    let mut va = 0xe300000000;
    let mut maps = std::vec::Vec::new();
    for _ in 0..3 {
        let id = owner
            .memory
            .allocate(Kind::KvBlock, Tier::Ram, 4 * mib, 2 * mib)
            .unwrap();
        let mapping = owner.map_object(id, va);
        va += mapping.bytes();
        maps.push(mapping);
    }
    let other = owner.map(0xe400000000, 2 * mib);
    let more = [&maps[1], &maps[2]];
    let kv = MappedRange::over(&maps[0], &more, 0, 12 * mib).unwrap();
    assert_eq!(
        retained_alone(&[&maps[0], &maps[1], &maps[2], &other], kv),
        Ok(())
    );
    // An extent the binding does not retain is refused.
    assert_eq!(
        retained_alone(&[&maps[0], &maps[2], &other], kv),
        Err(Error::Invalid)
    );
    // One extent as its own input overlaps none of the others.
    let one = MappedRange::new(&maps[1], 0, 4 * mib).unwrap();
    assert_eq!(
        retained_alone(&[&maps[0], &maps[1], &maps[2], &other], one),
        Ok(())
    );
    // Two of the three extents are an input too.
    let two = MappedRange::over(&maps[0], &more[..1], 0, 8 * mib).unwrap();
    assert_eq!(retained_alone(&[&maps[0], &maps[1], &other], two), Ok(()));
}
