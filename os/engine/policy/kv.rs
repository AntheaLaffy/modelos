// SPDX-License-Identifier: MIT
//! C365 sample counts accumulated while a Step runs and folded into its
//! Instance's heat at the between-Step publication. Heat halves every
//! `HALF_LIFE_NS` of owner time. The VRAM pressure policy reads it to rank
//! whole idle Instances.

/// Owner-clock time over which a row's heat halves. A KV whose Instance
/// stopped running with heat `h` stays hot for `log2(h) + 1` half-lives: an
/// agent's tool call shorter than that keeps its KV in VRAM ahead of every
/// colder one.
pub const HALF_LIFE_NS: u64 = 1_000_000_000;

/// `heat` after `elapsed_ns` of owner time: halved once per whole half-life.
pub fn decay(heat: u64, elapsed_ns: u64) -> u64 {
    let halvings = elapsed_ns / HALF_LIFE_NS;
    if halvings >= u64::from(u64::BITS) {
        0
    } else {
        heat >> halvings
    }
}

/// One Instance's row: its KV access heat as of `at_ns`. A KV is hot while
/// its heat at the reading instant is nonzero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Heat {
    heat: u64,
    at_ns: u64,
}

impl Heat {
    /// The heat at `now`, decayed since the last observation.
    pub fn at(&self, now: u64) -> u64 {
        decay(self.heat, now.saturating_sub(self.at_ns))
    }
    /// Add this publication's raw notification counts, already accumulated
    /// across all retained KV Objects. Object counters remain cumulative policy
    /// inputs; switching between them cannot recount an earlier sample here.
    pub fn observe(&mut self, accesses: u64, now: u64) {
        self.heat = self.at(now).saturating_add(accesses);
        self.at_ns = self.at_ns.max(now);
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
    use super::*;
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
        // 1000 < 2^10: hot (nonzero) through nine half-lives, cold at the
        // tenth.
        assert_eq!(row.at(14 * H), 1);
        assert_eq!(row.at(15 * H), 0);
        // A later observation lands on the decayed heat.
        row.observe(100, 7 * H);
        assert_eq!(row.at(7 * H), 350);
        assert_eq!(row.at(8 * H), 175);
    }
    #[test]
    fn a_kv_row_adds_each_published_batch_of_samples_once() {
        let mut row = Heat::default();
        row.observe(30 + 20, 0);
        assert_eq!(row.at(0), 50);
        row.observe(0, 0);
        assert_eq!(row.at(0), 50, "no notifications add nothing");
        row.observe(5 + 5, 0);
        assert_eq!(row.at(0), 60);
    }
    #[test]
    fn kv_rows_rank_coldest_first_and_keep_the_order_among_equals() {
        let mut order = ['a', 'b', 'c', 'd', 'e'];
        let mut heat = [0, 900, 5, 0, 900];
        coldest_first(&mut order, &mut heat);
        assert_eq!(order, ['a', 'd', 'c', 'b', 'e']);
        assert_eq!(heat, [0, 0, 5, 900, 900]);
        // No counter armed: every heat 0, the order stands.
        let mut order = [3, 1, 2];
        coldest_first(&mut order, &mut [0; 3]);
        assert_eq!(order, [3, 1, 2]);
    }
    #[test]
    fn pressure_parks_the_idle_instance_whose_kv_is_coldest_first() {
        use super::super::budget::{park_order, Candidate};
        let candidate = |slot, value| Candidate {
            slot,
            last_active_ns: 0,
            value: Some(value),
        };
        // Slot 1's agent is in a tool call: its VRAM is worth least per
        // byte, but its long context was read a second ago. Slot 0's KV
        // was read ten half-lives ago; slot 2's never.
        let mut rows = [Heat::default(); 3];
        rows[0].observe(1000, 0);
        rows[1].observe(1 << 20, 9 * H);
        let mut idle = [candidate(0, 30), candidate(1, 10), candidate(2, 20)];
        park_order(&mut idle);
        assert_eq!(idle.map(|c| c.slot), [1, 2, 0], "the budget's order");
        let now = 10 * H;
        let mut heat = idle.map(|c| rows[c.slot].at(now));
        coldest_first(&mut idle, &mut heat);
        // The two cold KVs yield first, in the budget's order; the hot one
        // stays in VRAM.
        assert_eq!(idle.map(|c| c.slot), [2, 0, 1]);
        // With no counter armed the budget's order is the park order.
        let mut idle = [candidate(0, 30), candidate(1, 10), candidate(2, 20)];
        park_order(&mut idle);
        coldest_first(&mut idle, &mut [0; 3]);
        assert_eq!(idle.map(|c| c.slot), [1, 2, 0]);
    }
}
