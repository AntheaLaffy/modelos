// SPDX-License-Identifier: MIT
//! C365 sample counts accumulated while a Step runs and folded into its
//! Instance's heat at the between-Step publication. Memory retains each
//! Object's decaying heat too; this policy writes its next tier between Steps.
//! Whole-Instance pressure ordering uses the same heat rule.

/// One placed KV block's input heat and next placement. The owner supplies
/// actual charged sizes and the VRAM room left after mandatory backing.
pub struct Block {
    pub object: crate::memory::Object,
    pub heat: u64,
    pub target: crate::memory::Tier,
}
pub fn place_blocks(rows: &mut [Block], mut room: u64) {
    use crate::memory::Tier;
    // Equal heat keeps existing VRAM ahead of RAM, avoiding pointless swaps.
    rows.sort_by_key(|row| (core::cmp::Reverse(row.heat), row.object.location.tier != Tier::Vram));
    for row in rows {
        row.target = if row.object.bytes <= room {
            room -= row.object.bytes;
            Tier::Vram
        } else {
            Tier::Ram
        };
    }
}

/// The order in which idle Instances give their VRAM, and with it their KV,
/// back: `order` is the order the VRAM budget chose (`budget::park_order`)
/// and `heat` each one's row at the same instant, in the same order. A
/// stable sort by heat puts the coldest KV first and keeps the budget's
/// order among equal heat, so while no counter is armed (every heat 0) the
/// order is unchanged. Both slices are permuted together.
pub fn coldest_first<T>(order: &mut [T], heat: &mut [u64]) {
    let n = order.len().min(heat.len());
    for i in 1..n {
        let mut j = i;
        while j > 0 && heat[j - 1] > heat[j] {
            heat.swap(j - 1, j);
            order.swap(j - 1, j);
            j -= 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use {super::*, crate::memory::access::{decay, Heat, HALF_LIFE_NS}};
    const H: u64 = HALF_LIFE_NS;
    #[test]
    fn kv_heat_halves_every_half_life_of_owner_time() {
        assert_eq!(decay(1024, 0), 1024);
        assert_eq!(decay(1024, H - 1), 1024);
        assert_eq!(decay(1024, H), 512);
        assert_eq!(decay(1024, 3 * H + H / 2), 128);
        assert_eq!(decay(u64::MAX, 64 * H), 0);
        assert_eq!(decay(u64::MAX, u64::MAX), 0);
        let mut row = Heat::default();
        assert_eq!(row.at(0), 0, "never observed: cold");
        row.observe(1000, 5 * H);
        assert_eq!(row.at(5 * H), 1000);
        assert_eq!(row.at(7 * H), 250);
        assert_eq!(row.at(14 * H), 1);
        assert_eq!(row.at(15 * H), 0);
        row.observe(100, 7 * H);
        assert_eq!(row.at(7 * H), 350);
        assert_eq!(row.at(8 * H), 175);
    }
    #[test]
    fn kv_rows_rank_coldest_first_and_keep_the_order_among_equals() {
        let mut order = ['a', 'b', 'c', 'd', 'e'];
        let mut heat = [0, 900, 5, 0, 900];
        coldest_first(&mut order, &mut heat);
        assert_eq!(order, ['a', 'd', 'c', 'b', 'e']);
        assert_eq!(heat, [0, 0, 5, 900, 900]);
        let mut order = [3, 1, 2];
        coldest_first(&mut order, &mut [0; 3]);
        assert_eq!(order, [3, 1, 2]);
    }
    #[test]
    fn blocks_keep_the_hottest_bytes_and_preserve_equal_heat_placement() {
        use crate::memory::{Kind, Location, Object, ObjectId, Tier};
        let row = |slot, tier, heat| Block {
            object: Object { id: ObjectId { namespace: 1, slot }, kind: Kind::KvBlock,
                bytes: 4096, location: Location { tier, address: u64::from(slot) * 4096 }, version: 1 },
            heat, target: tier,
        };
        let mut rows = [row(0, Tier::Vram, 0), row(1, Tier::Ram, 100), row(2, Tier::Vram, 100)];
        place_blocks(&mut rows, 8192);
        assert_eq!(rows.map(|r| (r.object.id.slot, r.target)), [(2, Tier::Vram), (1, Tier::Vram), (0, Tier::Ram)]);
    }
    #[test]
    fn pressure_parks_the_idle_instance_whose_kv_is_coldest_first() {
        use super::super::budget::{park_order, Candidate};
        let candidate = |slot, value| Candidate {
            slot,
            last_active_ns: 0,
            value: Some(value),
        };
        let mut rows = [Heat::default(); 3];
        rows[0].observe(1000, 0);
        rows[1].observe(1 << 20, 9 * H);
        let mut idle = [candidate(0, 30), candidate(1, 10), candidate(2, 20)];
        park_order(&mut idle);
        assert_eq!(idle.map(|c| c.slot), [1, 2, 0], "the budget's order");
        let now = 10 * H;
        let mut heat = idle.map(|c| rows[c.slot].at(now));
        coldest_first(&mut idle, &mut heat);
        assert_eq!(idle.map(|c| c.slot), [2, 0, 1]);
        let mut idle = [candidate(0, 30), candidate(1, 10), candidate(2, 20)];
        park_order(&mut idle);
        coldest_first(&mut idle, &mut [0; 3]);
        assert_eq!(idle.map(|c| c.slot), [1, 2, 0]);
    }
}
