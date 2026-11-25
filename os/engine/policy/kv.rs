// SPDX-License-Identifier: MIT
//! KV hot and cold per Instance (docs/osdi/experiments.md RQ3, access
//! counters: "KV hot and cold for long-context agents: which blocks stay in
//! VRAM across tool calls"). The KV observation each Instance publishes
//! between Steps (`memory::access::Usage`, at `Instance::observe`) is folded
//! into that Instance's row here: its KV access heat, which halves every
//! `HALF_LIFE_NS` of owner time. The VRAM pressure path
//! (`Retained::request_pressure`) reads the rows: when an idle Instance must
//! give its VRAM back, and with it move its KV to RAM, the coldest KV goes
//! first (`coldest_first`) and the hottest stays in VRAM longest.
//!
//! A row covers a whole KV backing, because that is the smallest unit the
//! code places: each Instance has one KV pool Object (`memory::state::kv`,
//! slot 4 of its Resources), the counters are attributed to that Object as a
//! whole (`memory::access::observe`), and its one move to RAM is a park,
//! which saves the whole Object into one RAM backup (`Resources::park_state`).
//! Growth places a whole new backing too.

use crate::memory::{access::Usage, ObjectId};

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
    /// The observation interval its last folded row came from: the KV
    /// Object, its placement version and the sampling epoch.
    interval: Option<(ObjectId, u64, u64)>,
    /// That interval's cumulative access count when it was folded in.
    accesses: u64,
    heat: u64,
    at_ns: u64,
}

impl Heat {
    pub const fn new() -> Self {
        Self {
            interval: None,
            accesses: 0,
            heat: 0,
            at_ns: 0,
        }
    }
    /// The heat at `now`, decayed since the last observation.
    pub fn at(&self, now: u64) -> u64 {
        decay(self.heat, now.saturating_sub(self.at_ns))
    }
    /// Fold in one published observation at `now`. A `Usage` is cumulative
    /// within its interval, so a row adds only the accesses counted since
    /// the last row of the same interval; a new interval (another Object,
    /// placement version or epoch) adds all of its own.
    pub fn observe(&mut self, usage: Usage, now: u64) {
        let interval = (usage.object, usage.version, usage.epoch);
        let added = match self.interval {
            Some(seen) if seen == interval && usage.counts.accesses >= self.accesses => {
                usage.counts.accesses - self.accesses
            }
            _ => usage.counts.accesses,
        };
        self.heat = self.at(now).saturating_add(added);
        self.at_ns = self.at_ns.max(now);
        self.interval = Some(interval);
        self.accesses = usage.counts.accesses;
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
    use crate::memory::access::AccessCounts;
    const H: u64 = HALF_LIFE_NS;
    fn usage(epoch: u64, version: u64, accesses: u64) -> Usage {
        Usage {
            object: ObjectId {
                namespace: 2,
                slot: 5,
                generation: 1,
            },
            version,
            epoch,
            counts: AccessCounts {
                notifications: 1,
                accesses,
                subregions: 1,
            },
        }
    }
    #[test]
    fn kv_heat_halves_every_half_life_of_owner_time() {
        assert_eq!(decay(1024, 0), 1024);
        assert_eq!(decay(1024, H - 1), 1024);
        assert_eq!(decay(1024, H), 512);
        assert_eq!(decay(1024, 3 * H + H / 2), 128);
        assert_eq!(decay(u64::MAX, 64 * H), 0);
        assert_eq!(decay(u64::MAX, u64::MAX), 0);
        let mut row = Heat::new();
        assert_eq!(row.at(0), 0, "never observed: cold");
        row.observe(usage(1, 1, 1000), 5 * H);
        assert_eq!(row.at(5 * H), 1000);
        assert_eq!(row.at(7 * H), 250);
        // 1000 < 2^10: hot (nonzero) through nine half-lives, cold at the
        // tenth.
        assert_eq!(row.at(14 * H), 1);
        assert_eq!(row.at(15 * H), 0);
        // A later observation lands on the decayed heat.
        row.observe(usage(2, 1, 100), 7 * H);
        assert_eq!(row.at(7 * H), 350);
        assert_eq!(row.at(8 * H), 175);
    }
    #[test]
    fn a_kv_row_adds_only_the_accesses_counted_since_the_last() {
        let mut row = Heat::new();
        row.observe(usage(3, 7, 30), 0);
        // The same interval is cumulative: 50 after 30 adds 20.
        row.observe(usage(3, 7, 50), 0);
        assert_eq!(row.at(0), 50);
        row.observe(usage(3, 7, 50), 0);
        assert_eq!(row.at(0), 50, "the same row again adds nothing");
        // A new epoch, or the moved Object's next version, counts anew.
        row.observe(usage(4, 7, 5), 0);
        assert_eq!(row.at(0), 55);
        row.observe(usage(4, 8, 5), 0);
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
        let mut rows = [Heat::new(); 3];
        rows[0].observe(usage(1, 1, 1000), 0);
        rows[1].observe(usage(1, 1, 1 << 20), 9 * H);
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
