// SPDX-License-Identifier: MIT
//! The loaded policy writes the complete dictionary once before a Step.
use modelos_policy_abi::{Join, Placement, JOIN_BITS, JOIN_ENTRIES};

pub fn publish(table: &mut Join, resident: &[u8; JOIN_BITS], at_hand: &[u8; JOIN_BITS], placement: Placement, image: u32) {
    table.pcie = if table.pcie_supported == 0 { 0 } else {
        placement.share().or_else(|| if table.window != 0 { placement.automatic() } else { None })
            .map_or(image, u32::from).min(256)
    };
    for layer in 0..table.layers {
        let out = &mut table.targets[layer as usize * JOIN_ENTRIES..][..table.entries as usize];
        let mut misses = 0;
        for (key, target) in out.iter_mut().enumerate() {
            *target = if Join::fact(resident, layer, key as u32) {
                0
            } else {
                misses += 1;
                if Join::fact(at_hand, layer, key as u32) { 1 } else { 2 }
            };
        }
        table.strategy[layer as usize] = u32::from(misses != 0);
    }
    table.publish = 1;
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::boxed::Box;

    fn table(layers: u32, entries: u32, pcie_supported: u32, room: u32) -> (Box<Join>, [u8; JOIN_BITS], [u8; JOIN_BITS]) {
        let mut table = unsafe { Box::<Join>::new_zeroed().assume_init() };
        table.layers = layers;
        table.entries = entries;
        table.pcie_supported = pcie_supported;
        table.room = room;
        (table, [0; JOIN_BITS], [0; JOIN_BITS])
    }
    #[test]
    fn a_resident_expert_stays_resident_and_a_miss_goes_to_the_cpu() {
        let (mut t, mut resident, at_hand) = table(2, 4, 0, 0);
        Join::set_fact(&mut resident, 0, 0, true);
        Join::set_fact(&mut resident, 0, 2, true);
        publish(&mut t, &resident, &at_hand, Placement::NONE, 0);
        assert_eq!(t.publish, 1);
        assert_eq!(t.strategy[..2], [1, 1]);
        assert_eq!(t.targets[..4], [0, 2, 0, 2]);
        assert_eq!(t.targets[JOIN_ENTRIES..JOIN_ENTRIES + 4], [2; 4]);
    }
    #[test]
    fn a_layer_whose_dictionary_is_all_resident_is_the_devices() {
        let (mut t, mut resident, mut at_hand) = table(1, 4, 1, 4);
        for key in 0..4 {
            Join::set_fact(&mut resident, 0, key, true);
        }
        at_hand.fill(255);
        publish(&mut t, &resident, &at_hand, Placement::NONE, 0);
        assert_eq!(t.strategy[0], 0);
        assert_eq!(t.targets[..4], [0; 4]);
        Join::set_fact(&mut resident, 0, 1, false);
        at_hand.fill(0);
        publish(&mut t, &resident, &at_hand, Placement::NONE, 0);
        assert_eq!(t.strategy[0], 1);
        assert_eq!(t.targets[..4], [0, 2, 0, 0]);
    }
    #[test]
    fn source_availability_does_not_select_a_dictionary_suffix() {
        let (mut t, mut resident, mut at_hand) = table(1, 8, 1, 2);
        at_hand.fill(255);
        Join::set_fact(&mut resident, 0, 0, true);
        Join::set_fact(&mut at_hand, 0, 7, false);
        for pcie in [0, 64, 128, 256] {
            publish(&mut t, &resident, &at_hand, Placement { pcie_num: pcie as i32, ..Placement::NONE }, 0);
            assert_eq!(t.targets[..8], [0, 1, 1, 1, 1, 1, 1, 2]);
            assert_eq!((t.pcie, t.room), (pcie, 2));
        }
    }
    #[test]
    fn the_round_share_is_the_tables_then_the_auto_one_alone_then_the_images() {
        let (mut t, resident, at_hand) = table(0, 0, 0, 0);
        for (window, supported, fixed, auto, image, expected) in [
            (1, 1, -1, 64, 100, 64), (0, 1, -1, 64, 100, 100),
            (1, 0, 32, 64, 100, 0), (0, 0, 32, 64, 100, 0),
            (1, 1, 32, 64, 100, 32), (0, 1, 32, 64, 100, 32),
            (0, 1, 1000, -1, 100, 256), (0, 1, -1, -1, 1000, 256),
            (1, 1, -1, 1000, 100, 256), (1, 1, -1, -1, 100, 100),
        ] {
            t.window = window;
            t.pcie_supported = supported;
            publish(&mut t, &resident, &at_hand, Placement { pcie_num: fixed, pcie_auto: auto, ..Placement::NONE }, image);
            assert_eq!((t.pcie, t.publish), (expected, 1));
        }
    }
}
