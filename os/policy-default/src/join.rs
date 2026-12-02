// SPDX-License-Identifier: MIT
//! The loaded policy writes the complete dictionary once before a Step.
use modelos_policy_abi::{Join, JOIN_ENTRIES};

pub fn publish(table: &mut Join) {
    for layer in 0..table.layers {
        let out = &mut table.targets[layer as usize * JOIN_ENTRIES..][..table.entries as usize];
        let mut misses = 0;
        for (key, target) in out.iter_mut().enumerate() {
            *target = if Join::fact(&table.resident, layer, key as u32) {
                0
            } else {
                misses += 1;
                2
            };
        }
        table.strategy[layer as usize] = u32::from(misses != 0);
        let share = misses * table.pcie as usize >> 8;
        let mut chosen = 0;
        for entry in &table.priority[..table.priority_len as usize] {
            if chosen == table.room as usize {
                break;
            }
            let key = entry.incoming as usize;
            if entry.layer == layer && out[key] == 2 && Join::fact(&table.probe, layer, key as u32)
            {
                out[key] = 1;
                chosen += 1;
            }
        }
        let mut at = 0;
        for (key, target) in out.iter_mut().enumerate() {
            if *target == 0 {
                continue;
            }
            if at >= misses - share
                && chosen < table.room as usize
                && *target != 1
                && Join::fact(&table.probe, layer, key as u32)
            {
                *target = 1;
                chosen += 1;
            }
            at += 1;
        }
    }
    table.publish = 1;
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use modelos_policy_abi::Swap;
    use std::boxed::Box;

    fn table(layers: u32, entries: u32, pcie: u32, room: u32) -> Box<Join> {
        let mut table = unsafe { Box::<Join>::new_zeroed().assume_init() };
        table.layers = layers;
        table.entries = entries;
        table.pcie = pcie;
        table.room = room;
        table
    }
    #[test]
    fn a_resident_expert_stays_resident_and_a_miss_goes_to_the_cpu() {
        let mut t = table(2, 4, 0, 0);
        Join::set_fact(&mut t.resident, 0, 0, true);
        Join::set_fact(&mut t.resident, 0, 2, true);
        publish(&mut t);
        assert_eq!(t.publish, 1);
        assert_eq!(t.strategy[..2], [1, 1]);
        assert_eq!(t.targets[..4], [0, 2, 0, 2]);
        assert_eq!(t.targets[JOIN_ENTRIES..JOIN_ENTRIES + 4], [2; 4]);
    }
    #[test]
    fn a_layer_whose_dictionary_is_all_resident_is_the_devices() {
        let mut t = table(1, 4, 256, 4);
        for key in 0..4 {
            Join::set_fact(&mut t.resident, 0, key, true);
        }
        publish(&mut t);
        assert_eq!(t.strategy[0], 0);
        assert_eq!(t.targets[..4], [0; 4]);
        Join::set_fact(&mut t.resident, 0, 1, false);
        publish(&mut t);
        assert_eq!(t.strategy[0], 1);
        assert_eq!(t.targets[..4], [0, 2, 0, 0]);
    }
    #[test]
    fn the_lantern_share_takes_the_last_misses_and_only_a_warm_one() {
        let mut t = table(1, 4, 256, 1);
        for key in [2, 3] {
            Join::set_fact(&mut t.probe, 0, key, true);
        }
        publish(&mut t);
        assert_eq!(t.targets[..4], [2, 2, 1, 2]);
        t.pcie = 64;
        t.room = 4;
        publish(&mut t);
        assert_eq!(t.targets[..4], [2, 2, 2, 1]);
        t.pcie = 0;
        Join::set_fact(&mut t.resident, 0, 0, true);
        publish(&mut t);
        assert_eq!(t.targets[..4], [0, 2, 2, 2]);
    }
    #[test]
    fn repeated_adaptive_keys_count_once_before_the_dictionary_suffix() {
        let mut t = table(2, 4, 64, 2);
        t.probe.fill(255);
        t.priority[..3].copy_from_slice(&[
            Swap {
                layer: 1,
                incoming: 2,
                ..Swap::default()
            },
            Swap {
                layer: 0,
                incoming: 1,
                ..Swap::default()
            },
            Swap {
                layer: 0,
                incoming: 1,
                ..Swap::default()
            },
        ]);
        t.priority_len = 3;
        publish(&mut t);
        assert_eq!(t.targets[..4], [2, 1, 2, 1]);
        assert_eq!(t.targets[JOIN_ENTRIES..JOIN_ENTRIES + 4], [2, 2, 1, 1]);
        t.pcie = 0;
        t.room = 1;
        publish(&mut t);
        assert_eq!(t.targets[..4], [2, 1, 2, 2]);
        assert_eq!(t.targets[JOIN_ENTRIES..JOIN_ENTRIES + 4], [2, 2, 1, 2]);
    }
}
