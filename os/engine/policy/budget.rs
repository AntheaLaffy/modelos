// SPDX-License-Identifier: MIT
//! The cross-model VRAM budget's first table (docs/osdi/experiments.md RQ1:
//! "one VRAM budget across Instances as a policy table ... park and wake by
//! it"): the order in which idle Instances yield their memory when another
//! needs room. The mechanism (`Retained::request_pressure`) reads it.

/// What the engine measured of one idle Instance, the inputs of its value
/// (`Instance::budget_measured`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Measured {
    /// Requests it admitted since its last wake reached ready
    /// (`Accounting::admitted`).
    pub requests: u64,
    /// Time since that wake reached ready: the window `requests` counts over.
    pub resident_ns: u64,
    /// That wake's owner-wall time from prepare through ready
    /// (`ROLE_IMAGE activation_total`); 0 until it has woken once.
    pub wake_ns: u64,
    /// Device bytes charged to it (`Accounting::device`): what its VRAM
    /// holds of its weights and prefix cache, which a park gives back.
    pub vram_bytes: u64,
}

/// The marginal value of the VRAM one Instance holds, per byte, scaled by
/// 2^64:
///
/// `value = requests / resident_ns * wake_ns / vram_bytes`
///
/// `requests / resident_ns` is its measured demand, Requests per ns over
/// the window since its last wake; times `wake_ns`, the measured time a
/// Request waits when this Instance must wake again, it is the wake time
/// that keeping it resident saves per ns; over `vram_bytes`, that saving
/// per byte held. A woken Instance with no Request since is worth 0. With
/// any input unmeasured (never woken, an empty window, no device bytes)
/// the value is unknown: `None`.
pub fn value(m: Measured) -> Option<u128> {
    if m.wake_ns == 0 || m.resident_ns == 0 || m.vram_bytes == 0 {
        return None;
    }
    let saved = u128::from(m.requests).saturating_mul(u128::from(m.wake_ns));
    let held = u128::from(m.resident_ns) * u128::from(m.vram_bytes);
    Some(saved.saturating_mul(1 << 64) / held)
}

/// One idle Instance that could park.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Candidate {
    /// Its retained-activation slot.
    pub slot: usize,
    /// When it last had ready work (`Instance::last_active_ns`); 0 for never.
    pub last_active_ns: u64,
    /// Its VRAM's value per byte (`value`); `None` while unmeasured.
    pub value: Option<u128>,
}

/// The park order: least valuable VRAM per byte first. An Instance whose
/// value is unknown has no measured wake yet, so it parks first, and its
/// next wake measures it. Equal values, and every candidate when nothing is
/// measured, go least recently active first, then in slot order.
pub fn park_order(candidates: &mut [Candidate]) {
    candidates.sort_unstable_by(|a, b| {
        a.value
            .cmp(&b.value)
            .then(a.last_active_ns.cmp(&b.last_active_ns))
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
    fn candidate(slot: usize, last_active_ns: u64, value: Option<u128>) -> Candidate {
        Candidate {
            slot,
            last_active_ns,
            value,
        }
    }
    #[test]
    fn the_value_is_demand_times_wake_time_per_byte() {
        let m = Measured {
            requests: 4,
            resident_ns: 2_000,
            wake_ns: 500,
            vram_bytes: 1 << 30,
        };
        // 4 / 2000 ns * 500 ns / 2^30 bytes = 2^-30, scaled by 2^64.
        assert_eq!(value(m), Some(1 << 34));
        // The same saving over twice the bytes is worth half per byte.
        let m2 = Measured {
            vram_bytes: 1 << 31,
            ..m
        };
        assert_eq!(value(m2), Some(1 << 33));
        // Woken with no Request since: measured, worth 0.
        assert_eq!(value(Measured { requests: 0, ..m }), Some(0));
        // Any input unmeasured: unknown.
        assert_eq!(value(Measured { wake_ns: 0, ..m }), None);
        assert_eq!(
            value(Measured {
                resident_ns: 0,
                ..m
            }),
            None
        );
        assert_eq!(value(Measured { vram_bytes: 0, ..m }), None);
        // The largest inputs saturate.
        let big = Measured {
            requests: u64::MAX,
            resident_ns: 1,
            wake_ns: u64::MAX,
            vram_bytes: 1,
        };
        assert_eq!(value(big), Some(u128::MAX));
    }
    #[test]
    fn the_least_valuable_vram_per_byte_parks_first() {
        let mut c = [
            candidate(0, 100, Some(30)),
            candidate(1, 900, Some(10)),
            candidate(2, 500, Some(20)),
        ];
        park_order(&mut c);
        // By value: the most recently active one parks first here.
        assert_eq!(c.map(|c| c.slot), [1, 2, 0]);
    }
    #[test]
    fn with_nothing_measured_the_least_recently_active_parks_first() {
        let mut c = [
            candidate(0, 900, None),
            candidate(1, 100, None),
            candidate(2, 0, None),
            candidate(3, 100, None),
        ];
        park_order(&mut c);
        assert_eq!(c.map(|c| c.slot), [2, 1, 3, 0]);
    }
    #[test]
    fn unmeasured_parks_first_and_equal_values_go_by_recency() {
        let mut c = [
            candidate(0, 50, Some(7)),
            candidate(1, 900, None),
            candidate(2, 10, Some(7)),
            candidate(3, 10, Some(7)),
            candidate(4, 0, Some(9)),
        ];
        park_order(&mut c);
        assert_eq!(c.map(|c| c.slot), [1, 2, 3, 0, 4]);
    }
}
