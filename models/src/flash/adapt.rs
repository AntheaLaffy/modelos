// SPDX-License-Identifier: MIT
//! Strata's adaptive tier, its choice of swaps (`adapt` in
//! `src/program/generate.cpp`, Strata 0.1.45.3): every decode window adds one
//! to each routed (layer, Expert) count; every few windows, each layer pairs
//! its missing Experts routed at least twice, most-routed first, with its
//! resident ones, least-routed first, and takes a pair while the incoming
//! count beats the outgoing by more than the minimum gain; all layers' pairs
//! are ranked by gain and the round takes at most its swap budget; then every
//! count decays (`docs/algorithms.md` F2).

/// Strata's settings in its RAM-tier modes (`generate.cpp` 3075): a round
/// every 4 decode windows, at most 96 swaps, counts x 0.7 after each round;
/// a missing Expert is a candidate from 2 routings, and a swap needs a gain
/// above 1.5 (`--adapt-min-gain`).
pub const EVERY: u32 = 4;
pub const SWAPS: usize = 96;
pub const DECAY: f32 = 0.7;
pub const CANDIDATE: f32 = 2.0;
pub const MIN_GAIN: f32 = 1.5;
/// The most Experts a layer has (Flash: 512).
pub const MAX_EXPERTS: usize = 512;

/// One swap: `incoming` takes `outgoing`'s VRAM slot in `layer`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Swap {
    pub gain: f32,
    pub layer: u32,
    pub incoming: u32,
    pub outgoing: u32,
}

/// Choose a round's swaps into `out` (at most `out.len()`, best gain
/// first) from `usage`, the decayed counts in (layer, Expert) order;
/// `resident(layer, expert)` says whether VRAM holds it, and `eligible`
/// whether a missing one can come in now (its blob is at hand). Returns how
/// many.
pub fn choose(
    usage: &[f32],
    layers: u32,
    experts: u32,
    resident: impl Fn(u32, u32) -> bool,
    eligible: impl Fn(u32, u32) -> bool,
    out: &mut [Swap],
) -> usize {
    let cap = out.len();
    let experts_n = experts as usize;
    if cap == 0 || experts_n == 0 || experts_n > MAX_EXPERTS {
        return 0;
    }
    let mut taken = 0usize;
    let mut cand = [(0f32, 0u32); MAX_EXPERTS];
    let mut vict = [(0f32, 0u32); MAX_EXPERTS];
    for layer in 0..layers {
        let Some(row) = usage.get(layer as usize * experts_n..(layer as usize + 1) * experts_n)
        else {
            break;
        };
        let (mut nc, mut nv) = (0usize, 0usize);
        for (e, &u) in row.iter().enumerate() {
            let e = e as u32;
            if resident(layer, e) {
                vict[nv] = (u, e);
                nv += 1;
            } else if u >= CANDIDATE && eligible(layer, e) {
                cand[nc] = (u, e);
                nc += 1;
            }
        }
        if nc == 0 || nv == 0 {
            continue;
        }
        cand[..nc].sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        vict[..nv].sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        for i in 0..nc.min(nv) {
            let (cu, ce) = cand[i];
            let (vu, ve) = vict[i];
            if cu < vu + MIN_GAIN {
                break;
            }
            let swap = Swap {
                gain: cu - vu,
                layer,
                incoming: ce,
                outgoing: ve,
            };
            // Keep the best `cap` of all layers: a full list gives up its
            // weakest swap for a stronger one.
            if taken < cap {
                out[taken] = swap;
                taken += 1;
            } else {
                let (weakest, at) =
                    out.iter()
                        .enumerate()
                        .fold((f32::INFINITY, 0), |(w, at), (j, s)| {
                            if s.gain < w {
                                (s.gain, j)
                            } else {
                                (w, at)
                            }
                        });
                if swap.gain > weakest {
                    out[at] = swap;
                } else {
                    // This layer's later pairs gain less still.
                    break;
                }
            }
        }
    }
    out[..taken].sort_unstable_by(|a, b| b.gain.total_cmp(&a.gain));
    taken
}

/// After a round: every count decays.
pub fn decay(usage: &mut [f32]) {
    for u in usage {
        *u *= DECAY;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_most_routed_missing_expert_replaces_the_least_routed_resident() {
        // One layer of four: 0 and 1 resident (3.0, 0.5), 2 and 3 missing (5.0, 1.0).
        let usage = [3.0, 0.5, 5.0, 1.0];
        let mut out = [Swap::default(); 4];
        let n = choose(&usage, 1, 4, |_, e| e < 2, |_, _| true, &mut out);
        assert_eq!(
            n, 1,
            "3.0 against 1.0 is below the candidate line and the gain"
        );
        assert_eq!(
            out[0],
            Swap {
                gain: 4.5,
                layer: 0,
                incoming: 2,
                outgoing: 1
            }
        );
    }

    #[test]
    fn a_small_gain_or_a_blob_not_at_hand_swaps_nothing() {
        let usage = [2.0, 2.4];
        let mut out = [Swap::default(); 2];
        assert_eq!(
            choose(&usage, 1, 2, |_, e| e == 0, |_, _| true, &mut out),
            0
        );
        let usage = [0.0, 9.0];
        assert_eq!(
            choose(&usage, 1, 2, |_, e| e == 0, |_, _| false, &mut out),
            0
        );
    }

    #[test]
    fn the_budget_keeps_the_best_gains_across_layers() {
        // Two layers of two: layer 0 gains 3, layer 1 gains 8; a budget of 1.
        let usage = [0.0, 3.0, 1.0, 9.0];
        let mut out = [Swap::default(); 1];
        let n = choose(&usage, 2, 2, |_, e| e == 0, |_, _| true, &mut out);
        assert_eq!((n, out[0].layer, out[0].incoming), (1, 1, 1));
    }

    #[test]
    fn counts_decay_after_a_round() {
        let mut usage = [10.0, 1.0];
        decay(&mut usage);
        assert!((usage[0] - 7.0).abs() < 1e-6 && (usage[1] - 0.7).abs() < 1e-6);
    }
}
