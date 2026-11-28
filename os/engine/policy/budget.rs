// SPDX-License-Identifier: MIT
//! The cross-model memory budget's first table (docs/osdi/experiments.md RQ1:
//! "one VRAM budget across Instances as a policy table ... park and wake by
//! it"): the order in which idle Instances yield their memory when another
//! needs room. The mechanism (`Retained::request_room`) reads it.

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
    /// (`ROLE_IMAGE activation_total`); a first activation's prepare to
    /// ready counts the same. 0 until it has been ready once.
    pub wake_ns: u64,
    /// The VRAM it holds, which a park gives back: the device bytes charged
    /// to it (`Accounting::device`: its weights and prefix cache) plus the
    /// KV its activation holds in VRAM (`Resources::kv_vram_bytes`, added
    /// by `holding`).
    pub vram_bytes: u64,
}
impl Measured {
    /// These inputs with `kv_vram`, the KV the Instance's activation holds
    /// in VRAM (`Resources::kv_vram_bytes`), added to its held bytes: the
    /// device charge (`Accounting::device`) leaves it out.
    pub fn holding(self, kv_vram: u64) -> Self {
        Self {
            vram_bytes: self.vram_bytes.saturating_add(kv_vram),
            ..self
        }
    }
    /// These inputs over the `ram` bytes the Instance holds in RAM in
    /// place of its VRAM: the RAM budget values an Instance's RAM by the
    /// same demand and wake time (`Retained::write_ram_shares`).
    pub fn in_ram(self, ram: u64) -> Self {
        Self {
            vram_bytes: ram,
            ..self
        }
    }
}

/// What a wake or a first activation does about the RAM it reads into,
/// `need`, with `free` RAM free (`admit_ram`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RamAdmission {
    /// It fits: the body starts reading.
    Start,
    /// RAM another Instance holds is being reclaimed for it
    /// (`Retained::request_room` started a change): it asks again next pass.
    Wait,
    /// Nothing is reclaimable: the wake is refused and the Instance stays
    /// parked, or the first activation is deferred, until RAM frees.
    Refuse,
}

/// The RAM admission of a wake or a first activation: start when `need`
/// fits in `free`; otherwise have lower-value RAM reclaimed (`reclaim`:
/// `Retained::request_room`, in `RAM_RECLAIM`'s order) and wait while that
/// runs; refuse only
/// when nothing is reclaimable. A body that cannot get its RAM no longer
/// starts and waits out its 120 s admission in the one pipeline.
pub fn admit_ram(need: u64, free: u64, reclaim: impl FnOnce() -> bool) -> RamAdmission {
    if need <= free {
        RamAdmission::Start
    } else if reclaim() {
        RamAdmission::Wait
    } else {
        RamAdmission::Refuse
    }
}

/// Where memory a need lacks comes back from (design.md 5, item 7:
/// "Policies produce tables"): `Retained::request_room` tries the rows of
/// its tier's table in order, lowest value first, and the first that
/// starts a change, or has one under way, answers. Live Requests, their
/// state, pending copies and anything a GPU reader maps are in no row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reclaim {
    /// The wake hold of another Retained Instance that has no demand
    /// pending (no placement request, no request waiting for it): RAM held
    /// back for a wake nobody asked for, worth nothing until a request
    /// comes. The least valuable such Instance yields its hold first; the
    /// hold is taken again as soon as that Instance has demand.
    IdleHolds,
    /// Another Instance's idle saved prefixes, the Instance whose RAM is
    /// worth least per byte first (`park_order` over the RAM each holds).
    SavedPrefixes,
    /// A live neighbour's RAM tier pool past its share, given back chunk
    /// by chunk at its Step boundary while its Instance keeps running.
    PoolSurplus,
    /// For a live Instance's KV growth, its own body copy: the weights a
    /// native body keeps in RAM only so a wake after a park copies them
    /// instead of reading the weight disk. Taken when that makes the
    /// growth fit; the Instance's next park then evicts it, and its wake
    /// reads the body from disk.
    OwnBodyCopy,
    /// For a live Instance's KV growth, its own idle saved prefixes.
    OwnPrefixes,
    /// One idle neighbour past its equal share of the requested tier yields,
    /// least valuable per byte and coldest KV
    /// first: a parked one's RAM is evicted (its wake reads its body from
    /// disk), a Ready one parks first. A neighbour's park or eviction under
    /// way finishes before another is chosen.
    IdleNeighbour,
}
/// The RAM table. A hold nobody's demand stands behind costs nothing now
/// (its Instance takes it back with its next request); a neighbour's idle
/// prefixes and pool surplus cost no wake; the asker's own body copy costs
/// only the asker's next wake; its own saved prefixes cost its own prefix
/// hits; an idle neighbour's eviction costs that neighbour's next wake.
pub const RAM_RECLAIM: [Reclaim; 6] = [
    Reclaim::IdleHolds,
    Reclaim::SavedPrefixes,
    Reclaim::PoolSurplus,
    Reclaim::OwnBodyCopy,
    Reclaim::OwnPrefixes,
    Reclaim::IdleNeighbour,
];
/// The VRAM table: an idle neighbour's park gives VRAM back.
pub const VRAM_RECLAIM: [Reclaim; 1] = [Reclaim::IdleNeighbour];
/// The table `request_room` reads for `tier`.
pub fn reclaim_order(tier: crate::memory::Tier) -> &'static [Reclaim] {
    match tier {
        crate::memory::Tier::Ram => &RAM_RECLAIM,
        _ => &VRAM_RECLAIM,
    }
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

/// The wake time keeping one Instance resident saves per ns: its demand,
/// Requests per ns since its last wake, times that wake's measured time,
/// scaled by 2^32. It is `value` times the bytes held, so the bytes cancel
/// when a waiting Image is weighed against the neighbours its room would
/// displace (`drain_pays`). A parked Instance's window runs on while it is
/// parked, so its demand fades with the time nobody asked for it. Unknown
/// (`None`) with no measured wake or an empty window.
pub fn worth(m: Measured) -> Option<u128> {
    if m.wake_ns == 0 || m.resident_ns == 0 {
        return None;
    }
    Some(
        u128::from(m.requests)
            .saturating_mul(u128::from(m.wake_ns))
            .saturating_mul(1 << 32)
            / u128::from(m.resident_ns),
    )
}

/// Whether draining a cover for a waiting Image pays: the waiter's worth
/// exceeds the sum of the worths of the neighbours it displaces (RQ1 count-6
/// on b52f95593: four 0.6B Images, drained again and again for an 8B whose
/// requests missed their SLOs anyway, met 164 SLOs against 1042 under fixed
/// shares). A waiter never measured (its first activation) is let in once,
/// so its wake measures it; a neighbour never measured counts as nothing, as
/// it parks first.
pub fn drain_pays(waiter: Option<u128>, cover: impl IntoIterator<Item = Option<u128>>) -> bool {
    let Some(waiter) = waiter else {
        return true;
    };
    let lost = cover
        .into_iter()
        .map(|worth| worth.unwrap_or(0))
        .fold(0u128, u128::saturating_add);
    waiter > lost
}

/// The VRAM fixed shares give each of `bound` Instances: what the models can
/// hold over their number, the cap of RQ1's fixed-share twins.
pub fn equal_share(models_bytes: u64, bound: u64) -> u64 {
    if bound == 0 {
        models_bytes
    } else {
        models_bytes / bound
    }
}

/// Whether an Instance holding `held` bytes of VRAM keeps them against any
/// waiter: one within its equal share does, so the budget moves only VRAM
/// that fixed shares would leave unused and serves no model worse than they
/// would. RQ1 count-8 on cac574c8d: the 8Bs' wakes parked the six 0.6B
/// Images one to four times each and 460 of 2400 requests completed (SLO
/// attainment 9%), while the fixed-share twin, which never serves the 8Bs,
/// completed 1769 with six of eight models at 90% (71%).
pub fn keeps_share(held: u64, share: u64) -> bool {
    held <= share
}

/// Whether pressure may displace a neighbour in `tier`. The equal-share
/// floor applies before either a Ready park or a Retained body eviction:
/// RAM pressure must not bypass the VRAM floor by evicting the same small
/// neighbours' bodies (RQ1 count-12, job 1795882042729921120).
/// Object-record pressure keeps the existing VRAM escape: retiring an
/// owner releases records even when its device bytes are within its share.
/// It never turns a RAM shortfall into permission to take an in-share body.
pub fn may_displace(tier: crate::memory::Tier, held: u64, share: u64, records_short: bool) -> bool {
    !keeps_share(held, share) || (tier == crate::memory::Tier::Vram && records_short)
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

/// The prefix of the existing park order whose original VRAM grants cover
/// a waiting Image's shortfall. This writes the choice table only: the
/// owner closes admission and drains Requests before it moves any state.
/// When the whole order cannot cover it, nobody is chosen: draining
/// neighbours that cannot make the room helps no one and leaves them parked
/// behind a waiter that never fits (RQ1 count-6 on 29306453c: four 0.6B
/// Images drained for a second 8B that 12.8 GB could not hold, and no Image
/// woke for the rest of the run).
pub(crate) fn park_cover(
    candidates: &mut [Candidate],
    shortfall: u64,
    mut bytes: impl FnMut(usize) -> u64,
) -> usize {
    park_order(candidates);
    if shortfall == 0 {
        return 0;
    }
    let mut covered = 0u64;
    for (index, candidate) in candidates.iter().enumerate() {
        covered = covered.saturating_add(bytes(candidate.slot));
        if covered >= shortfall {
            return index + 1;
        }
    }
    0
}

/// One Instance whose state is active in VRAM, as the share table sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Claim {
    /// The VRAM it cannot serve without: its fixed resident Objects (weights,
    /// code, shader-local and metadata) plus one full-sequence Request's KV.
    pub floor: u64,
    /// Its VRAM's value per byte (`value`); `None` while unmeasured.
    pub value: Option<u128>,
    /// A share the operator set, through creation or the control route
    /// (`registry::explicit_vram_share`): kept as it is, never divided.
    pub fixed: Option<u64>,
}

/// The VRAM share table (experiments.md RQ1: "one VRAM budget across
/// Instances as a policy table (marginal value of VRAM per model, ...)"):
/// `device` bytes of VRAM divided among `claims`, each share written into
/// `shares` at its claim's index. The rule:
///
/// 1. An operator's share (`fixed`) stays as set and comes off the device
///    first.
/// 2. Every other Instance gets its floor. When the floors exceed what is
///    left, each gets exactly its floor, and the park order (`park_order`)
///    decides who yields.
/// 3. What is left past the floors goes in proportion to value per byte.
///    An unmeasured value counts as 0, as it parks first. When no claim has
///    a positive value, the rest is split equally.
///
/// Shares round down, so less than one byte per Instance stays undivided.
/// The RAM budget divides RAM by the same rule (`Retained::write_ram_shares`).
pub fn divide(device: u64, claims: &[Claim], shares: &mut [u64]) {
    let open = || claims.iter().filter(|c| c.fixed.is_none());
    let fixed = claims
        .iter()
        .filter_map(|c| c.fixed)
        .fold(0u64, |sum, bytes| sum.saturating_add(bytes));
    let floors = open().fold(0u64, |sum, c| sum.saturating_add(c.floor));
    let rest = u128::from(device.saturating_sub(fixed).saturating_sub(floors));
    // Values scaled to at most 56 bits, so rest * weight fits in u128.
    let top = open().filter_map(|c| c.value).max().unwrap_or(0);
    let shift = (128 - top.leading_zeros()).saturating_sub(56);
    let weight = |c: &Claim| c.value.unwrap_or(0) >> shift;
    let total: u128 = open().map(weight).sum();
    let count = open().count() as u128;
    for (c, share) in claims.iter().zip(shares.iter_mut()) {
        *share = match c.fixed {
            Some(bytes) => bytes,
            None => {
                let part = if total == 0 {
                    rest / count
                } else {
                    rest * weight(c) / total
                };
                c.floor.saturating_add(part as u64)
            }
        };
    }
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

/// `wake_next` with every Instance whose footprint fits its equal VRAM share
/// before every one `over` it. Under the floor (`keeps_share`) a wake over
/// its share can wait for room the in-share Instances keep, and as the head
/// it held the in-share wakes behind it: RQ1 count-6 on a3895d9d4, an 8B's
/// wake stood first while the 0.6B Images' growth re-activations waited
/// behind it, and the copy m03 completed nothing after 200 s (937 of 1800).
pub fn wake_next_within(
    waiting: impl IntoIterator<Item = Waiting>,
    over: impl Fn(u64) -> bool,
) -> Option<Waiting> {
    waiting.into_iter().min_by_key(|w| {
        (
            over(w.instance),
            w.deadline.is_none(),
            w.deadline,
            w.posted,
            w.instance,
        )
    })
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
    fn claim(floor: u64, value: Option<u128>, fixed: Option<u64>) -> Claim {
        Claim {
            floor,
            value,
            fixed,
        }
    }
    #[test]
    fn the_rest_past_the_floors_goes_by_value_per_byte() {
        let mut s = [0; 2];
        // 100 bytes, floors 20 and 40: 40 left, split 3 : 1.
        divide(
            100,
            &[claim(20, Some(3), None), claim(40, Some(1), None)],
            &mut s,
        );
        assert_eq!(s, [50, 50]);
        // Rounding down leaves less than a byte per Instance undivided.
        divide(
            100,
            &[claim(0, Some(1), None), claim(0, Some(2), None)],
            &mut s,
        );
        assert_eq!(s, [33, 66]);
        // The largest values neither overflow nor lose the proportion.
        divide(
            u64::MAX,
            &[
                claim(0, Some(u128::MAX), None),
                claim(0, Some(u128::MAX), None),
            ],
            &mut s,
        );
        assert_eq!(s, [u64::MAX / 2, u64::MAX / 2]);
    }
    #[test]
    fn an_operators_share_stays_and_comes_off_the_device_first() {
        let mut s = [0; 3];
        // The fixed 60 is kept whatever its value; 100 - 60 - 20 = 20 left.
        divide(
            100,
            &[
                claim(10, Some(1 << 40), Some(60)),
                claim(10, Some(1), None),
                claim(10, Some(1), None),
            ],
            &mut s,
        );
        assert_eq!(s, [60, 20, 20]);
        // An operator's 0 (no cap) stays 0, and fixed shares past the device
        // leave the others their floors.
        divide(
            100,
            &[
                claim(10, None, Some(0)),
                claim(10, None, Some(200)),
                claim(30, Some(9), None),
            ],
            &mut s,
        );
        assert_eq!(s, [0, 200, 30]);
    }
    #[test]
    fn the_held_bytes_add_the_kv_in_vram() {
        let m = Measured {
            requests: 4,
            resident_ns: 2_000,
            wake_ns: 500,
            vram_bytes: 1 << 30,
        };
        assert_eq!(m.holding(1 << 30).vram_bytes, 1 << 31);
        // The same saving over the weights and the KV is worth half per byte.
        assert_eq!(value(m.holding(1 << 30)), Some(1 << 33));
        assert_eq!(m.holding(0), m);
        assert_eq!(m.holding(u64::MAX).vram_bytes, u64::MAX);
    }
    #[test]
    fn a_ram_need_starts_waits_for_reclaim_or_is_refused() {
        let mut asked = 0;
        // It fits: nothing is reclaimed for it.
        assert_eq!(
            admit_ram(8, 8, || {
                asked += 1;
                true
            }),
            RamAdmission::Start
        );
        assert_eq!(asked, 0);
        // Past the free RAM: it waits while RAM is reclaimed for it...
        assert_eq!(admit_ram(9, 8, || true), RamAdmission::Wait);
        // ...and is refused only when nothing is reclaimable.
        assert_eq!(admit_ram(9, 8, || false), RamAdmission::Refuse);
        // A parked Image whose body stayed in RAM needs nothing back.
        assert_eq!(admit_ram(0, 0, || false), RamAdmission::Start);
        // The RAM budget values RAM by the same demand and wake time.
        let m = Measured {
            requests: 4,
            resident_ns: 2_000,
            wake_ns: 500,
            vram_bytes: 1 << 30,
        };
        assert_eq!(value(m.in_ram(1 << 31)), Some(1 << 33));
        assert_eq!(value(m.in_ram(0)), None);
    }
    #[test]
    fn floors_past_the_device_get_only_their_floors() {
        let mut s = [0; 2];
        divide(
            50,
            &[claim(30, Some(5), None), claim(40, Some(1), None)],
            &mut s,
        );
        assert_eq!(s, [30, 40]);
    }
    #[test]
    fn unmeasured_and_worthless_keep_their_floors_and_nothing_measured_splits_equally() {
        let mut s = [0; 3];
        divide(
            100,
            &[
                claim(10, None, None),
                claim(10, Some(0), None),
                claim(10, Some(5), None),
            ],
            &mut s,
        );
        assert_eq!(s, [10, 10, 80]);
        divide(
            100,
            &[
                claim(10, None, None),
                claim(20, Some(0), None),
                claim(30, None, None),
            ],
            &mut s,
        );
        // 40 left, a third each, rounded down.
        assert_eq!(s, [23, 33, 43]);
        // Nothing to divide among: nothing written.
        divide(100, &[], &mut []);
    }
    #[test]
    fn a_cover_is_drained_only_for_a_waiter_worth_more_than_it() {
        let m = |requests, wake_ns| Measured {
            requests,
            resident_ns: 300_000_000_000,
            wake_ns,
            vram_bytes: 1,
        };
        // RQ1 count-6 on b52f95593: equal demand, the 8B's 3.06 s wake
        // against four 0.6B Images' 1.48 s wakes.
        let big = worth(m(150, 3_057_369_303));
        let small = worth(m(150, 1_475_118_586));
        assert!(big.is_some() && small.is_some());
        assert!(!drain_pays(big, [small; 4]));
        assert!(drain_pays(big, [small]), "count-2: one 0.6B for the 8B");
        assert!(
            drain_pays(None, [small; 4]),
            "an unmeasured waiter wakes once to be measured"
        );
        assert!(
            drain_pays(big, [None, None]),
            "unmeasured neighbours count as nothing, as they park first"
        );
        assert!(
            !drain_pays(Some(0), [None]),
            "a waiter worth nothing displaces nobody"
        );
        assert_eq!(worth(m(0, 1)), Some(0));
        assert_eq!(
            worth(Measured {
                resident_ns: 0,
                ..m(1, 1)
            }),
            None
        );
        // Half the demand halves the worth: a parked waiter's fades.
        assert_eq!(worth(m(75, 3_057_369_303)).unwrap() * 2, big.unwrap() & !1);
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

#[cfg(test)]
mod room_cover_tests {
    use super::*;
    #[test]
    fn only_the_least_value_prefix_covering_the_shortfall_yields() {
        let mut peers = [
            Candidate {
                slot: 19,
                last_active_ns: 9,
                value: Some(99),
            },
            Candidate {
                slot: 7,
                last_active_ns: 3,
                value: Some(1),
            },
            Candidate {
                slot: 2,
                last_active_ns: 1,
                value: Some(1),
            },
        ];
        let n = park_cover(&mut peers, 3, |_| 2);
        assert_eq!(n, 2);
        assert_eq!([peers[0].slot, peers[1].slot], [2, 7]);
        assert_eq!(park_cover(&mut peers, 0, |_| 2), 0);
        // Three peers of 2 cannot cover 9: none is drained for it.
        assert_eq!(park_cover(&mut peers, 9, |_| 2), 0);
    }
    #[test]
    fn an_instance_within_its_equal_share_keeps_it() {
        // RQ1's fixed twins: 33,755,758,592 bytes over eight models.
        let share = equal_share(33_755_758_592, 8);
        assert_eq!(share, 4_219_469_824);
        assert_eq!(equal_share(7, 0), 7);
        // A 0.6B Image's weights and KV stay; an 8B's 16 GiB is over.
        assert!(keeps_share(2 << 30, share));
        assert!(keeps_share(share, share));
        assert!(!keeps_share(16 << 30, share));
    }
    #[test]
    fn an_in_share_wake_goes_before_an_over_share_one() {
        let w = |instance, posted, deadline| Waiting {
            instance,
            posted,
            deadline,
        };
        // Instance 2 is over its share: due first, it still waits for 7.
        let over = |id| id == 2;
        let waiting = [w(2, 1, Some(10)), w(7, 5, Some(90))];
        assert_eq!(wake_next_within(waiting, over), Some(w(7, 5, Some(90))));
        // Among over-share wakes alone, the deadline order holds.
        let all = |_| true;
        assert_eq!(
            wake_next_within([w(3, 4, Some(50)), w(2, 1, Some(10))], all),
            Some(w(2, 1, Some(10)))
        );
        assert_eq!(wake_next_within(core::iter::empty(), over), None);
    }
    #[test]
    fn ram_pressure_preserves_in_share_neighbours_before_park_and_eviction() {
        use crate::memory::Tier;
        let share = equal_share(120, 12);
        // A large cold wake needs 60, but the free 4 and every small peer
        // within its 10 cannot supply it. A record shortage is immaterial
        // to this RAM demand, both before and after the peer parks.
        for records_short in [false, true] {
            let mut displaced = 0;
            let admission = admit_ram(60, 4, || {
                for held in [0, 6, share] {
                    if may_displace(Tier::Ram, held, share, records_short) {
                        displaced += 1;
                    }
                }
                displaced != 0
            });
            assert_eq!(admission, RamAdmission::Refuse);
            assert_eq!(displaced, 0);
        }
        // Sharing remains possible: a neighbour over its RAM share yields.
        assert_eq!(
            admit_ram(60, 4, || may_displace(Tier::Ram, 70, share, false)),
            RamAdmission::Wait
        );
        assert_eq!(
            admit_ram(60, 60, || panic!("no reclaim needed")),
            RamAdmission::Start
        );
    }
    #[test]
    fn displacement_uses_the_requested_tiers_share_at_any_scale() {
        use crate::memory::Tier;
        let ram_share = equal_share(96, 6);
        let vram_share = equal_share(48, 6);
        // Over VRAM, within RAM: a RAM wake cannot evict this body.
        assert!(!may_displace(Tier::Ram, 12, ram_share, false));
        assert!(may_displace(Tier::Vram, 12, vram_share, false));
        // Over RAM, within VRAM: the reverse demand has the reverse result.
        assert!(may_displace(Tier::Ram, 20, ram_share, false));
        assert!(!may_displace(Tier::Vram, 4, vram_share, false));
        assert!(may_displace(Tier::Vram, 4, vram_share, true));
        // No count, byte unit or model identity changes the boundary.
        assert!(!may_displace(
            Tier::Ram,
            u64::MAX,
            equal_share(u64::MAX, 1),
            false
        ));
        assert!(may_displace(Tier::Ram, 1, equal_share(0, 0), false));
    }
}
