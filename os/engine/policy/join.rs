// SPDX-License-Identifier: MIT
//! Between-Step placement over the Instance's Expert dictionary. The policy
//! sizes the kept-source GPU share and writes one target per key; the worker
//! groups current routed rows according to those published destinations.

/// The compiled between-Step policy, in its own dictionary/priority order.
/// Resident keys stay resident; the requested suffix of misses may use kept
/// mapped RAM sources, bounded by `room`, after eligible adaptive priorities.
/// Repeated keys count once. Workers consume only the published destinations.
pub fn join_split(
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
    let mut misses = [0u32; super::abi::JOIN_ENTRIES];
    let mut count = 0usize;
    let mut seen = [false; super::abi::JOIN_ENTRIES];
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
    Ok(if count == 0 {
        crate::model::join::Strategy::Resident
    } else {
        crate::model::join::Strategy::Probe
    })
}
