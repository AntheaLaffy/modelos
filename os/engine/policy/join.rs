// SPDX-License-Identifier: MIT
//! The Join split: which routed Experts of one layer run on the CPU, which
//! may take a warm probe source, and which stay resident.
//!
//! It is a placement answer, not a batch plan: it reads one layer's routed
//! membership and the placement table's own per-key facts, and writes one
//! destination per Expert into the split table the mechanism reads. The
//! adaptive tier (`super::adapt`) chooses the order those destinations are
//! swapped into; `super::pcie` sizes the GPU share.

/// The per-key split the composed prompt's planner publishes for one layer
/// (`JoinWriter`'s adapter): which routed Experts run on the CPU, as
/// `join::Target` values, and the strategy that dispatch follows.
///
/// The destinations are the ones `models/src/flash/runtime/prompt.rs`'s
/// `cpu_assignment` chose, kept exactly: a resident Expert stays `Resident`;
/// the misses keep the order their keys first routed them in; the last
/// `misses * pcie_num / 256` of that order may go to the GPU when the probe
/// source is warm, up to `room` of them; every other miss is `Cpu`. The
/// mechanism is the same mixed one, which is `join::Strategy::Probe`.
///
/// `keys` are the layer's routed Expert ids (repeats allowed and ignored
/// after the first), `resident`/`probe` are the policy's own per-key facts
/// (`join::Eligibility`: in VRAM, and a warm RAM-tier copy with a retained
/// GPU alias), `pcie_num` is the placement table's captured share (0 to 256;
/// 256 keeps every miss's chance at the GPU), `room` bounds how many misses
/// may actually take it, and `out` is one destination per Expert, which is
/// the split table's own length. `priority` carries already eligible adaptive
/// fetches in their original order; they take room before the same miss suffix.
pub fn join_split(
    _strategy: crate::model::join::Strategy,
    keys: &[i32],
    resident: &[bool],
    probe: &[bool],
    pcie_num: u32,
    room: usize,
    priority: &[u32],
    out: &mut [u32],
) -> crate::Result<crate::model::join::Strategy> {
    // First occurrence orders the misses; duplicates keep the first one's
    // place and never count twice.
    let mut misses = [0u32; super::adapt::MAX_EXPERTS];
    let mut count = 0usize;
    let mut seen = [false; super::adapt::MAX_EXPERTS];
    for (expert, target) in out.iter_mut().enumerate() {
        *target = if resident[expert] { crate::model::join::Target::Resident }
            else { crate::model::join::Target::Cpu } as u32;
    }
    for &key in keys {
        let expert = key as usize;
        if resident[expert] || seen[expert] {
            continue;
        }
        seen[expert] = true;
        misses[count] = expert as u32;
        count += 1;
    }
    // The table's share of the misses, in the order they first routed, is
    // the set a warm probe source may take; `room` caps how many do.
    let share = count * pcie_num as usize >> 8;
    let mut chosen = 0usize;
    for &expert in priority.iter().filter(|e| misses[..count].contains(e))
        .chain(misses[count - share..count].iter()) {

        if chosen == room {
            break;
        }
        if probe[expert as usize] && out[expert as usize] != crate::model::join::Target::Probe as u32 {
            out[expert as usize] = crate::model::join::Target::Probe as u32;
            chosen += 1;
        }
    }
    Ok(crate::model::join::Strategy::Probe)
}
