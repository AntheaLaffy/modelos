// SPDX-License-Identifier: MIT
//! C365 sample counts accumulated while a Step runs and folded into its
//! Instance's heat at the between-Step publication. Memory retains each
//! Object's decaying heat too; this policy writes its next tier between Steps.
//! Whole-Instance pressure ordering uses the same heat rule.

#[cfg(test)]
mod tests {
    use crate::memory::access::{decay, Heat, HALF_LIFE_NS};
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
        use super::super::budget::{park_order, Candidate};
        let heats = [0, 900, 5, 0, 900];
        let mut order: [Candidate; 5] = core::array::from_fn(|slot| Candidate {
            heat: heats[slot], value: None, last_active_ns: 0, slot,
        });
        park_order(&mut order);
        assert_eq!(order.map(|c| c.slot), [0, 3, 2, 1, 4]);
    }
    #[test]
    fn pressure_parks_the_idle_instance_whose_kv_is_coldest_first() {
        use super::super::budget::{park_order, Candidate};
        let candidate = |slot, value, heat| Candidate {
            slot, last_active_ns: 0, value: Some(value), heat,
        };
        let mut rows = [Heat::default(); 3];
        rows[0].observe(1000, 0);
        rows[1].observe(1 << 20, 9 * H);
        let mut idle = core::array::from_fn::<_, 3, _>(|slot| {
            candidate(slot, [30, 10, 20][slot], rows[slot].at(10 * H))
        });
        park_order(&mut idle);
        assert_eq!(idle.map(|c| c.slot), [2, 0, 1]);
        for c in &mut idle { c.heat = 0; }
        park_order(&mut idle);
        assert_eq!(idle.map(|c| c.slot), [1, 2, 0]);
    }
}
