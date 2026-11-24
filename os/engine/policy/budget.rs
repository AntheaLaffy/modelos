// SPDX-License-Identifier: MIT
//! The cross-model VRAM budget's first table (docs/osdi/experiments.md RQ1:
//! "one VRAM budget across Instances as a policy table ... park and wake by
//! it"): the order in which idle Instances yield their memory when another
//! needs room. The mechanism (`Retained::request_pressure`) reads it.

/// One idle Instance that could park.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Candidate {
    /// Its retained-activation slot.
    pub slot: usize,
    /// When it last had ready work (`Instance::last_active_ns`); 0 for never.
    pub last_active_ns: u64,
}

/// Least recently active first; equal ones keep their slot order.
pub fn park_order(candidates: &mut [Candidate]) {
    candidates.sort_unstable_by(|a, b| {
        a.last_active_ns
            .cmp(&b.last_active_ns)
            .then(a.slot.cmp(&b.slot))
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn the_least_recently_active_idle_instance_parks_first() {
        let mut c = [
            Candidate {
                slot: 0,
                last_active_ns: 900,
            },
            Candidate {
                slot: 1,
                last_active_ns: 100,
            },
            Candidate {
                slot: 2,
                last_active_ns: 0,
            },
            Candidate {
                slot: 3,
                last_active_ns: 100,
            },
        ];
        park_order(&mut c);
        assert_eq!(c.map(|c| c.slot), [2, 1, 3, 0]);
    }
}
