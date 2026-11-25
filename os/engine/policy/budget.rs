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

/// A parked Instance whose resident placement request waits for a wake.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Waiting {
    pub instance: u64,
    /// The request's place in the order resident placements were posted
    /// across all Instances (`Instance::placement_order`).
    pub posted: u64,
    /// The earliest deadline among the requests waiting for it
    /// (`Instance::waiting_deadline`, from each request's `X-Deadline-Ms`);
    /// None when none of them carries one.
    pub deadline: Option<u64>,
}

/// The one to wake next: the Instance whose waiting request is due first
/// (experiments.md RQ1: TTFT SLOs per model), then the oldest resident
/// request across models, then the lower Instance id. A request without a
/// deadline sorts after every one that has one.
pub fn wake_next(waiting: impl IntoIterator<Item = Waiting>) -> Option<Waiting> {
    waiting
        .into_iter()
        .min_by_key(|w| (w.deadline.is_none(), w.deadline, w.posted, w.instance))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn the_oldest_resident_request_across_models_wakes_first() {
        let w = |instance, posted| Waiting {
            instance,
            posted,
            deadline: None,
        };
        assert_eq!(wake_next([w(1, 9), w(2, 4), w(3, 7)]), Some(w(2, 4)));
        assert_eq!(wake_next([w(5, 3), w(4, 3)]), Some(w(4, 3)));
        assert_eq!(wake_next(core::iter::empty()), None);
    }
    #[test]
    fn the_earliest_waiting_deadline_across_models_wakes_first() {
        let w = |instance, posted, deadline| Waiting {
            instance,
            posted,
            deadline,
        };
        // Deadline first, whatever order the requests were posted in.
        assert_eq!(
            wake_next([w(1, 1, Some(900)), w(2, 5, Some(300)), w(3, 2, Some(600))]),
            Some(w(2, 5, Some(300)))
        );
        // Equal deadlines: the older posted request, then the lower id.
        assert_eq!(
            wake_next([w(1, 7, Some(300)), w(3, 4, Some(300)), w(2, 4, Some(300))]),
            Some(w(2, 4, Some(300)))
        );
        // A request without a deadline sorts after every one that has one.
        assert_eq!(
            wake_next([w(1, 1, None), w(2, 9, Some(u64::MAX))]),
            Some(w(2, 9, Some(u64::MAX)))
        );
        // None carries one: the oldest posted request.
        assert_eq!(
            wake_next([w(5, 8, None), w(6, 3, None), w(4, 3, None)]),
            Some(w(4, 3, None))
        );
    }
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
