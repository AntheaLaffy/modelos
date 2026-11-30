// SPDX-License-Identifier: MIT
//! Captured Probe's original group/claim ordering. A prepared policy bank
//! supplies membership; compatibility mode keeps Strata's existing suffix.
use super::WindowJoin;
use crate::flash::walk::{Pending, MAX_MISSES, PENDING_LANDED};
use core::sync::atomic::{AtomicU64, Ordering};
use modelos_core::{model::join::Target, Error, Result};
pub(in crate::flash::walk) struct ProbeRows<'a> {
    pub layer: u32,
    pub misses: &'a mut [u32],
    pub share: usize,
    pub room: usize,
    pub mapped: bool,
    pub pending: &'a [AtomicU64],
    pub cache_base: u64,
    pub cache_offsets: &'a [u64],
    /// Whether a row of this window routes the Expert in this layer.
    pub routes: &'a dyn Fn(u32) -> bool,
}
/// # Safety
/// One captured Walk owns these coherent tables after routing fenced. Source
/// lookup returns this owner's already-held warm pool aliases. Emit writes only
/// the original plan arrays, held until the same Step's accepted readers drain.
pub(in crate::flash::walk) unsafe fn probe_rows(
    join: &WindowJoin,
    p: ProbeRows<'_>,
    mut source: impl FnMut(u32) -> Option<u64>,
    mut emit: impl FnMut(usize, u32, u64, u64) -> Result<()>,
) -> Result<(usize, usize)> {
    let missed = p.misses.len();
    if missed > MAX_MISSES || p.share > missed {
        return Err(Error::Capacity);
    }
    let prepared = join.prepared();
    let (mut cpu, mut fetches) = (missed, 0);
    if p.mapped && missed != 0 {
        let mut picked = [false; MAX_MISSES];
        // Adaptive fetches retain their original priority and VRAM destination.
        for entry in p.pending {
            let word = entry.load(Ordering::Acquire);
            let Some(swap) = Pending::unpack(word) else {
                continue;
            };
            if swap.layer != p.layer || swap.landed || fetches == p.room {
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
            if (p.routes)(swap.outgoing) {
                continue;
            }
            if prepared && join.target(swap.incoming)? != Target::Probe {
                continue;
            }
            let Some(k) = p.misses.iter().position(|&e| e == swap.incoming) else {
                continue;
            };
            let Some(blob) = source(swap.incoming) else {
                continue;
            };
            let into = p.cache_base
                + p.cache_offsets
                    .get(swap.slot as usize)
                    .ok_or(Error::State)?;
            if !prepared {
                join.set_probe(swap.incoming)?;
            }
            emit(fetches, swap.incoming, blob, into)?;
            entry.store(word | PENDING_LANDED, Ordering::Release);
            picked[k] = true;
            fetches += 1;
        }
        let first = if prepared { 0 } else { missed - p.share };
        for k in first..missed {
            if prepared && join.target(p.misses[k])? != Target::Probe {
                continue;
            }
            if fetches == p.room {
                break;
            }
            if picked[k] {
                continue;
            }
            let Some(blob) = source(p.misses[k]) else {
                continue;
            };
            if !prepared {
                join.set_probe(p.misses[k])?;
            }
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
    for (i, &expert) in p.misses.iter().enumerate() {
        let expected = if i < fetches {
            Target::Probe
        } else {
            Target::Cpu
        };
        if join.target(expert)? != expected {
            return Err(Error::State);
        }
    }
    Ok((cpu, fetches))
}
#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::flash::walk::join::*;
    use core::cell::UnsafeCell;
    use modelos_core::model::{
        graph::{Operand, Resolved},
        join::{Declaration, Strategy},
    };
    #[test]
    fn probe_tables_preserve_adaptive_emit_order_and_first_occurrence_claims() {
        for prepared in [false, true] {
            let keys = [5, 2, 7, 1];
            let mut strategy = Strategy::Probe as u32;
            let mut targets = [Target::Cpu as u32; 8];
            let version = UnsafeCell::new(0u64);
            let port = |value, bytes| Resolved {
                kind: Operand::LIVE,
                value,
                bytes,
            };
            let mut join = WindowJoin {
                declaration: Declaration {
                    group: 0,
                    layer: 0,
                    rows: 4,
                    top_k: 1,
                    entries: 8,
                    keys: port(0x1000, 16),
                    strategy: port(0x2000, 4),
                    table: port(0x3000, 32),
                },
                layers: 1,
                keys: keys.as_ptr(),
                strategy: &mut strategy,
                targets: targets.as_mut_ptr(),
                version: 0,
                layer: 0,
                policy_version: version.get(),
            };
            unsafe {
                join.publish(17, 0, 4, |_, targets| {
                    targets.fill(Target::Cpu as u32);
                    Ok(Strategy::Probe)
                })
            }
            .unwrap();
            if prepared {
                // The policy chooses2+7, overriding the legacy suffix7+1.
                targets[2] = Target::Probe as u32;
                targets[7] = Target::Probe as u32;
                unsafe {
                    version.get().write_volatile(23);
                    join.publish(0, 0, 4, |_, _| panic!("late writer"))
                }
                .unwrap();
            }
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
                    &join,
                    ProbeRows {
                        layer: 0,
                        misses: &mut misses,
                        share: 2,
                        room: 4,
                        mapped: true,
                        pending: &pending,
                        cache_base: 0x100000,
                        cache_offsets: &[128, 4096],
                        routes: &|_| false,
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
            let other = if prepared { 2 } else { 1 };
            assert_eq!(
                emitted,
                std::vec![
                    (0, 7, 0x207000, 0x101000),
                    (1, other, 0x200000 + u64::from(other) * 4096, 0)
                ]
            );
            assert_eq!(misses, if prepared { [2, 7, 5, 1] } else { [7, 1, 5, 2] });
            assert!(
                Pending::unpack(pending[0].load(Ordering::Acquire))
                    .unwrap()
                    .landed
            );
            assert_eq!(unsafe { join.target(other) }, Ok(Target::Probe));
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
                    &join,
                    ProbeRows {
                        layer: 0,
                        misses: &mut routed,
                        share: 2,
                        room: 4,
                        mapped: true,
                        pending: &pending,
                        cache_base: 0x100000,
                        cache_offsets: &[128, 4096],
                        routes: &|e| e == 0,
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
            if prepared {
                assert_eq!(targets[1], Target::Cpu as u32);
                // A published GPU target with no warm mapped source must not
                // silently become a CPU target or mark its swap landed.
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
                            &join,
                            ProbeRows {
                                layer: 0,
                                misses: &mut missing,
                                share: 2,
                                room: 4,
                                mapped: false,
                                pending: &pending,
                                cache_base: 0x100000,
                                cache_offsets: &[128, 4096],
                                routes: &|_| false,
                            },
                            |_| None,
                            |_, _, _, _| panic!("no source"),
                        )
                    },
                    Err(Error::State)
                );
                assert!(
                    !Pending::unpack(pending[0].load(Ordering::Acquire))
                        .unwrap()
                        .landed
                );
            }
        }
    }
}
