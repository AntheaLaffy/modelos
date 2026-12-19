// SPDX-License-Identifier: MIT
//! Shared prompt and captured-window route grouping in charged scratch.
//! Probe groups routed misses; Scan prepares the whole layer dictionary.
//! Prompt GPU groups keep ascending Expert IDs; CPU groups start with the
//! most routed rows. Captured groups keep first occurrence and pair order.
use modelos_core::{model::join::{Strategy, Table, Target}, Error, Result};

pub const GROUP: usize = 16;
/// Owner-provided scratch, either coherent RAM or temporary recording data.
/// GPU/CPU readers must be fenced before rebuilding any of these tables.
pub struct Tables<'a> {
    pub counts: &'a mut [u32],
    pub offsets: &'a mut [u32],
    /// Probe routes or the Scan dictionary: prompt GPU block then CPU tail.
    pub order: &'a mut [u32],
    pub slots: &'a mut [i32],
    pub source: &'a mut [i32],
    /// Output positions: identity for prompt, original pairs for captured.
    pub identity: &'a mut [i32],
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Summary {
    pub experts: usize,
    /// Prompt GPU source prefix; captured plans materialize their own ports.
    pub gpu_experts: usize,
    pub gpu_rows: u32,
    pub cpu_rows: u32,
}
impl Tables<'_> {
    /// Probe keeps routed keys; Scan includes every nonresident source even
    /// without rows. Both preserve each Expert's original pair order.
    pub fn build(&mut self, ids: &[i32], top_k: u32, table: Table<'_>, captured: bool) -> Result<Summary> {
        let experts = table.entries();
        let scan = table.strategy == Strategy::Scan;
        self.counts[..experts].fill(0);
        let mut count = 0;
        for &e in ids {
            let e = usize::try_from(e).ok().filter(|&e| e < experts).ok_or(Error::Invalid)?;
            if captured && !scan && self.counts[e] == 0 {
                self.order[count] = e as u32;
                count += 1;
            }
            self.counts[e] += 1;
        }
        let (mut row, mut gpu_rows, mut gpu_experts) = (0, 0, 0);
        if captured {
            if scan {
                for e in 0..experts { self.order[e] = e as u32; }
                count = experts;
            }
        } else {
            let misses = (0..experts).filter(|&e| (scan || self.counts[e] != 0)
                && table.target(e as u32) != Target::Resident).count();
            // Spend the same blob quota on the most routed available sources.
            // Offsets are not live yet; use them to select a row-count cutoff.
            let mut available = 0;
            for e in 0..experts {
                if (scan || self.counts[e] != 0) && table.target(e as u32) == Target::Probe {
                    self.offsets[available] = e as u32;
                    available += 1;
                }
            }
            let quota = available.min((misses * table.pcie as usize + 128) >> 8).min(table.room as usize);
            let key = |e: u32| (self.counts[e as usize], e);
            let cutoff = (quota != 0).then(|| {
                let (_, expert, _) = self.offsets[..available]
                    .select_nth_unstable_by_key(available - quota, |&e| key(e));
                key(*expert)
            });
            let mut cpu_experts = 0;
            // Classify once, retaining the GPU list and CPU tail in scratch.
            for e in 0..experts {
                let target = table.target(e as u32);
                if self.counts[e] == 0 && !(scan && target != Target::Resident) { continue; }
                let gpu = target == Target::Resident || (target == Target::Probe
                    && cutoff.is_some_and(|cutoff| key(e as u32) >= cutoff));
                if gpu {
                    self.order[gpu_experts] = e as u32;
                    gpu_experts += 1;
                    gpu_rows += self.counts[e];
                } else {
                    self.offsets[cpu_experts] = e as u32;
                    cpu_experts += 1;
                }
            }
            // Source requests fill in this order and reuse a bounded slot batch
            // only after all readers drain. Start the longest CPU groups first
            // so their reads and eight-row jobs overlap the shorter groups.
            self.offsets[..cpu_experts].sort_unstable_by_key(|&e|
                (core::cmp::Reverse(self.counts[e as usize]), e));
            count = gpu_experts + cpu_experts;
            self.order[gpu_experts..count].copy_from_slice(&self.offsets[..cpu_experts]);
        }
        for &e in &self.order[..count] {
            self.offsets[e as usize] = row;
            row += self.counts[e as usize];
            if captured && table.target(e) != Target::Cpu { gpu_rows += self.counts[e as usize]; }
        }
        self.offsets[experts] = row;
        // Reuse counts as fill cursors within each Expert. They end with
        // the same counts, without a second retained cursor allocation.
        self.counts[..experts].fill(0);
        for (pair, &e) in ids.iter().enumerate() {
            let e = e as usize;
            let at = (self.offsets[e] + self.counts[e]) as usize;
            self.counts[e] += 1;
            self.slots[pair] = at as i32;
            self.source[at] = (pair / top_k as usize) as i32;
            self.identity[if captured { at } else { pair }] = pair as i32;
        }
        Ok(Summary {
            experts: count,
            gpu_experts,
            gpu_rows,
            cpu_rows: row - gpu_rows,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gpu_order_and_cpu_tail_preserve_routed_pair_order() {
        let (mut counts, mut offsets, mut order) = ([0; 4], [0; 5], [0; 4]);
        let (mut slots, mut source, mut identity) = ([0; 8], [0; 8], [0; 8]);
        let mut t = Tables { counts: &mut counts, offsets: &mut offsets, order: &mut order,
            slots: &mut slots, source: &mut source, identity: &mut identity };
        let ids = [3, 1, 0, 3, 1, 2, 3, 0];
        let s = t.build(&ids, 2, Table { strategy: modelos_core::model::join::Strategy::Probe, split: &[Target::Resident, Target::Cpu, Target::Probe, Target::Resident], pcie: 256, room: 4 }, false).unwrap();
        assert_eq!(s, Summary { experts: 4, gpu_experts: 3, gpu_rows: 6, cpu_rows: 2 });
        assert_eq!((&t.counts[..], &t.offsets[..]), (&[2, 2, 1, 3][..], &[0, 6, 2, 3, 8][..]));
        assert_eq!(&t.order[..s.experts], &[0, 2, 3, 1]);
        assert_eq!(t.slots, &[3, 6, 0, 4, 7, 2, 5, 1]);
        assert_eq!(t.source, &[1, 3, 2, 0, 1, 3, 0, 2]);
        assert_eq!(t.identity, &[0, 1, 2, 3, 4, 5, 6, 7]);
        let s = t.build(&ids, 2, Table { strategy: modelos_core::model::join::Strategy::Probe, split: &[Target::Resident, Target::Cpu, Target::Probe, Target::Resident], pcie: 256, room: 4 }, true).unwrap();
        assert_eq!((s.gpu_rows, s.cpu_rows), (6, 2));
        assert_eq!((&t.order[..4], &t.offsets[..], &t.identity[..]), (&[3, 1, 0, 2][..], &[5, 3, 7, 0, 8][..], &[0, 3, 6, 1, 4, 2, 7, 5][..]));
        for (pcie, room, gpu, rows, expected, split) in [(128, 4, 2, 5, &[1, 3, 0, 2][..], [Target::Probe; 4]), (256, 1, 1, 3, &[3, 0, 1, 2][..], [Target::Probe; 4]), (0, 4, 0, 0, &[3, 0, 1, 2][..], [Target::Probe; 4]), (128, 4, 2, 4, &[0, 1, 3, 2][..], [Target::Probe, Target::Probe, Target::Cpu, Target::Cpu])] {
            let s = t.build(&ids, 2, Table { strategy: modelos_core::model::join::Strategy::Probe,
                split: &split, pcie, room }, false).unwrap();
            assert_eq!(&t.order[..s.experts], expected);
            assert_eq!((t.order[..s.experts].partition_point(|&e| t.offsets[e as usize] < s.gpu_rows), s.gpu_rows), (gpu, rows));
            assert_eq!(s.gpu_rows + s.cpu_rows, ids.len() as u32);
        }
        // Rebuild the same storage for no GPU groups; no previous rows leak.
        let s = t.build(&ids, 2, Table { strategy: modelos_core::model::join::Strategy::Scan, split: &[Target::Cpu; 4], pcie: 0, room: 0 }, false).unwrap();
        assert_eq!(s, Summary { experts: 4, gpu_experts: 0, gpu_rows: 0, cpu_rows: 8 });
        assert_eq!((&t.slots[..], &t.order[..s.experts]), (&[0, 5, 3, 1, 6, 7, 2, 4][..], &[3, 0, 1, 2][..]));
        for captured in [false, true] {
            let scan = Table { strategy: Strategy::Scan, split: &[Target::Resident, Target::Cpu, Target::Probe, Target::Cpu], pcie: 256, room: 1 };
            let s = t.build(&[0, 0], 2, scan, captured).unwrap();
            assert_eq!(&t.counts[..], &[2, 0, 0, 0]);
            if captured { assert_eq!(&t.order[..s.experts], &[0, 1, 2, 3]); }
            else { assert_eq!((&t.order[..s.experts], s.gpu_experts, s.gpu_rows, s.cpu_rows), (&[0, 2, 1, 3][..], 2, 2, 0)); }
        }
        let s = t.build(&[], 2, Table { strategy: Strategy::Scan, split: &[Target::Cpu; 4], pcie: 0, room: 0 }, false).unwrap();
        assert_eq!((s.experts, s.gpu_experts, s.gpu_rows, s.cpu_rows), (4, 0, 0, 0));
    }
    #[test]
    fn row_priority_orders_both_tiers_and_rejects_invalid_ids() {
        let (mut counts, mut offsets, mut order) = ([0; 4], [0; 5], [0; 4]);
        let (mut slots, mut source, mut identity) = ([0; 512], [0; 512], [0; 512]);
        let mut t = Tables { counts: &mut counts, offsets: &mut offsets, order: &mut order,
            slots: &mut slots, source: &mut source, identity: &mut identity };
        extern crate std;
        let ids: std::vec::Vec<_> = [1, 2, 8, 501].into_iter().enumerate()
            .flat_map(|(e, n)| core::iter::repeat_n(e as i32, n)).collect();
        for strategy in [Strategy::Probe, Strategy::Scan] {
            for pcie in [0, 64, 128, 256] { for room in 0..=4 {
                let table = Table { strategy, split: &[Target::Probe; 4], pcie, room };
                let s = t.build(&ids, 1, table, false).unwrap();
                let selected = ((4 * pcie as usize + 128) >> 8).min(room as usize);
                assert_eq!((s.gpu_experts, s.gpu_rows), (selected, [0, 501, 509, 511, 512][selected]));
                assert_eq!(&t.order[selected..s.experts], &(0..(4 - selected) as u32).rev().collect::<std::vec::Vec<_>>());
                assert_eq!(&t.order[..selected], &((4 - selected) as u32..4).collect::<std::vec::Vec<_>>());
                for (pair, &e) in ids.iter().enumerate() {
                    let at = t.slots[pair] as usize;
                    assert!((t.offsets[e as usize]..t.offsets[e as usize] + t.counts[e as usize]).contains(&(at as u32)));
                    assert_eq!((t.source[at], t.identity[pair]), (pair as i32, pair as i32));
                }
                for ids in [&[-1, 1][..], &[4, 1][..]] { assert!(t.build(ids, 1, table, false).is_err()); }
            } }
        }
    }
}
