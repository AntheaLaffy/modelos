// SPDX-License-Identifier: MIT
//! Captured Probe's original adaptive emission and first-occurrence claims.
//! The policy publishes available sources; selection uses this window's misses.
use crate::flash::walk::{Pending, MAX_MISSES, PENDING_LANDED};
use core::sync::atomic::{AtomicU64, Ordering};
use modelos_core::{model::join::{Table, Target}, Error, Result};
pub(in crate::flash::walk) struct ProbeRows<'a> {
    pub layer: u32,
    pub misses: &'a mut [u32],
    pub room: usize,
    pub pending: &'a [AtomicU64],
    pub resident: modelos_core::model::experts::resident::ResidentSources<'a>,
    /// This window's grouped row counts for the layer's Experts.
    pub counts: &'a [u32],
}
/// # Safety
/// One captured Walk owns these coherent tables after routing fenced. Source
/// lookup returns this owner's already-held warm pool aliases. Emit writes only
/// the original plan arrays, held until the same Step's accepted readers drain.
pub(in crate::flash::walk) unsafe fn probe_rows(
    join: Table<'_>,
    p: ProbeRows<'_>,
    mut source: impl FnMut(u32) -> Option<u64>,
    mut emit: impl FnMut(usize, u32, u64, u64) -> Result<()>,
) -> Result<(usize, usize)> {
    let missed = p.misses.len();
    let share = missed * join.pcie as usize >> 8;
    let room = p.room.min(join.room as usize);
    let (mut cpu, mut fetches) = (missed, 0);
    if missed != 0 {
        let mut picked = [false; MAX_MISSES];
        // Retained policy swaps carry adaptive priority and VRAM destination.
        for entry in p.pending {
            let word = entry.load(Ordering::Acquire);
            let Some(swap) = Pending::unpack(word) else {
                continue;
            };
            if swap.layer != p.layer || swap.landed || fetches == room {
                continue;
            }
            // Strata fetches only into the slot of "the next least-routed
            // resident expert of the layer that the window does not route
            // (its slot is read by nothing until the next window)"
            // (`expert_source.cpp`, STRATA_ADAPT_FETCH). The policy chose this
            // swap between Steps; when this window routes its outgoing
            // Expert, the fetch would overwrite the VRAM slot that Expert's
            // hit rows read in this same Step, so the swap waits for a window
            // that does not route it and the incoming Expert is an ordinary
            // miss here.
            if p.counts[swap.outgoing as usize] != 0 {
                continue;
            }
            if join.target(swap.incoming) != Target::Probe {
                continue;
            }
            let Some(k) = p.misses.iter().position(|&e| e == swap.incoming) else {
                continue;
            };
            if picked[k] { continue; }
            let Some(blob) = source(swap.incoming) else {
                continue;
            };
            let into = p.resident.address(swap.slot);
            emit(fetches, swap.incoming, blob, into)?;
            entry.store(word | PENDING_LANDED, Ordering::Release);
            picked[k] = true;
            fetches += 1;
        }
        for k in missed - share..missed {
            if join.target(p.misses[k]) != Target::Probe {
                continue;
            }
            if fetches == room {
                break;
            }
            if picked[k] {
                continue;
            }
            let Some(blob) = source(p.misses[k]) else {
                continue;
            };
            emit(fetches, p.misses[k], blob, 0)?;
            picked[k] = true;
            fetches += 1;
        }
        if fetches != 0 {
            // Source claims keep first routed occurrence order, independently
            // of the adaptive-first order in the GPU's fetch plan.
            let mut order = [0; MAX_MISSES];
            let (mut first, mut rest) = (0, fetches);
            for k in 0..missed {
                if picked[k] {
                    order[first] = p.misses[k];
                    first += 1;
                } else {
                    order[rest] = p.misses[k];
                    rest += 1;
                }
            }
            p.misses.copy_from_slice(&order[..missed]);
            cpu = missed - fetches;
        }
    }
    Ok((cpu, fetches))
}
#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use modelos_core::model::join::{Bank, Strategy};
    #[test]
    fn probe_tables_preserve_adaptive_emit_order_and_first_occurrence_claims() {
        for loaded in [false, true] {
            let keys = [5, 2, 7, 1];
            let mut strategy = [Strategy::Probe as u32; 3];
            let mut targets = [Target::Cpu as u32; 8];
            let bank = unsafe { Bank::from_coherent(
                1, 8,
                core::slice::from_raw_parts(strategy.as_ptr().cast(), 3),
                core::slice::from_raw_parts(targets.as_ptr().cast(), 8),
            ) };
            targets[if loaded { 2 } else { 1 }] = Target::Probe as u32;
            targets[7] = Target::Probe as u32;
            let selected = targets;
            unsafe { bank.publish(&[Strategy::Probe as u32], &selected, 8, 256, 4) }.unwrap();
            let join = unsafe { bank.layer(0) };
            let pending = [AtomicU64::new(
                Pending {
                    layer: 0,
                    incoming: 7,
                    outgoing: 0,
                    slot: 1,
                    landed: false,
                }
                .pack(),
            )];
            let mut misses = keys.map(|e| e as u32);
            let mut emitted = std::vec::Vec::new();
            let summary = unsafe {
                probe_rows(
                    join,
                    ProbeRows {
                        layer: 0,
                        misses: &mut misses,
                        room: 4,
                        pending: &pending,
                        resident: unsafe { modelos_core::model::experts::resident::ResidentSources::after_activation(0x100000, 0, &[], &[128, 4096], 2) },
                        counts: &[0; 8],
                    },
                    |e| {
                        [1, 2, 7]
                            .contains(&e)
                            .then_some(0x200000 + u64::from(e) * 4096)
                    },
                    |rank, e, blob, into| {
                        emitted.push((rank, e, blob, into));
                        Ok(())
                    },
                )
            }
            .unwrap();
            assert_eq!(summary, (2, 2));
            let other = if loaded { 2 } else { 1 };
            assert_eq!(
                emitted,
                std::vec![
                    (0, 7, 0x207000, 0x101000),
                    (1, other, 0x200000 + u64::from(other) * 4096, 0)
                ]
            );
            assert_eq!(misses, if loaded { [2, 7, 5, 1] } else { [7, 1, 5, 2] });
            assert!(
                Pending::unpack(pending[0].load(Ordering::Acquire))
                    .unwrap()
                    .landed
            );
            assert_eq!(unsafe { join.target(other) }, Target::Probe);
            // The same pending swap while the window routes its outgoing
            // Expert 0: no fetch into Expert 0's VRAM slot, the swap stays
            // pending, and Expert 7 is an ordinary share entry.
            pending[0].store(
                Pending {
                    layer: 0,
                    incoming: 7,
                    outgoing: 0,
                    slot: 1,
                    landed: false,
                }
                .pack(),
                Ordering::Release,
            );
            let mut routed = keys.map(|e| e as u32);
            let mut held = std::vec::Vec::new();
            let summary = unsafe {
                probe_rows(
                    join,
                    ProbeRows {
                        layer: 0,
                        misses: &mut routed,
                        room: 4,
                        pending: &pending,
                        resident: unsafe { modelos_core::model::experts::resident::ResidentSources::after_activation(0x100000, 0, &[], &[128, 4096], 2) },
                        counts: &[1, 0, 0, 0, 0, 0, 0, 0],
                    },
                    |e| {
                        [1, 2, 7]
                            .contains(&e)
                            .then_some(0x200000 + u64::from(e) * 4096)
                    },
                    |rank, e, blob, into| {
                        held.push((rank, e, blob, into));
                        Ok(())
                    },
                )
            }
            .unwrap();
            assert_eq!(summary, (2, 2));
            assert!(held.iter().all(|&(_, _, _, into)| into == 0), "{held:?}");
            assert!(held.iter().any(|&(_, e, _, _)| e == 7), "{held:?}");
            assert!(
                !Pending::unpack(pending[0].load(Ordering::Acquire))
                    .unwrap()
                    .landed
            );
            if loaded {
                assert_eq!(targets[1], Target::Cpu as u32);
                // A missing warm source emits nothing and leaves the swap pending.
                pending[0].store(
                    Pending {
                        layer: 0,
                        incoming: 7,
                        outgoing: 0,
                        slot: 1,
                        landed: false,
                    }
                    .pack(),
                    Ordering::Release,
                );
                let mut missing = keys.map(|e| e as u32);
                assert_eq!(
                    unsafe {
                        probe_rows(
                            join,
                            ProbeRows {
                                layer: 0,
                                misses: &mut missing,
                                room: 4,
                                pending: &pending,
                                resident: unsafe { modelos_core::model::experts::resident::ResidentSources::after_activation(0x100000, 0, &[], &[128, 4096], 2) },
                                counts: &[0; 8],
                            },
                            |_| None,
                            |_, _, _, _| panic!("no source"),
                        )
                    },
                    Ok((keys.len(), 0))
                );
                assert!(
                    !Pending::unpack(pending[0].load(Ordering::Acquire))
                        .unwrap()
                        .landed
                );
            }
        }
    }
    #[test]
    fn the_share_and_room_apply_to_routed_misses_instead_of_dictionary_keys() {
        let targets = [Target::Probe; 8];
        for (keys, pcie, room, expected) in [
            ([0, 1, 2, 3], 128, 4, [2, 3].as_slice()),
            ([7, 4, 6, 5], 128, 4, [6, 5].as_slice()),
            ([3, 2, 1, 0], 256, 1, [3].as_slice()),
            ([0, 1, 2, 3], 0, 4, [].as_slice()),
        ] {
            let mut misses = keys;
            let mut fetched = std::vec::Vec::new();
            let (cpu, gpu) = unsafe { probe_rows(
                Table::from_policy(Strategy::Probe, &targets, pcie, room),
                ProbeRows {
                    layer: 0, misses: &mut misses, room: 4, pending: &[], counts: &[0; 8],
                    resident: modelos_core::model::experts::resident::ResidentSources::after_activation(
                        0x100000, 0, &[], &[0], 1),
                },
                |e| Some(u64::from(e) + 1),
                |_, e, _, _| { fetched.push(e); Ok(()) },
            ) }.unwrap();
            assert_eq!(&fetched, expected);
            assert_eq!((cpu, gpu), (4 - expected.len(), expected.len()));
            assert_eq!(&misses[..gpu], expected);
        }
    }

}
