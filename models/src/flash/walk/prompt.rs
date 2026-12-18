// SPDX-License-Identifier: MIT
//! Shared prompt and captured-window route grouping in charged scratch.
//! Probe groups routed misses; Scan prepares the whole layer dictionary.
//! Prompt groups keep ascending Expert IDs; captured groups keep first
//! occurrence and original pair order.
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
            // Spend the miss quota on available sources, never on CPU-only keys.
            let available = (0..experts).filter(|&e| (scan || self.counts[e] != 0)
                && table.target(e as u32) == Target::Probe).count();
            let skip = available.saturating_sub(misses * table.pcie as usize >> 8);
            let (mut at, mut picked, mut cpu_experts) = (0, 0, 0);
            // Classify once, retaining ascending GPU and CPU lists in scratch.
            for e in 0..experts {
                let target = table.target(e as u32);
                if self.counts[e] == 0 && !(scan && target != Target::Resident) { continue; }
                let gpu = target == Target::Resident || (at >= skip && target == Target::Probe && picked < table.room);
                if target == Target::Probe { at += 1; }
                if gpu {
                    self.order[gpu_experts] = e as u32;
                    gpu_experts += 1;
                    if target == Target::Probe { picked += 1; }
                    gpu_rows += self.counts[e];
                } else {
                    self.offsets[cpu_experts] = e as u32;
                    cpu_experts += 1;
                }
            }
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
        let mut counts = [0; 4];
        let mut offsets = [0; 5];
        let mut order = [0; 4];
        let mut slots = [0; 8];
        let mut source = [0; 8];
        let mut identity = [0; 8];
        let mut t = Tables {
            counts: &mut counts,
            offsets: &mut offsets,
            order: &mut order,
            slots: &mut slots,
            source: &mut source,
            identity: &mut identity,
        };
        let ids = [3, 1, 0, 3, 1, 2, 3, 0];
        let s = t.build(&ids, 2, Table { strategy: modelos_core::model::join::Strategy::Probe, split: &[Target::Resident, Target::Cpu, Target::Probe, Target::Resident], pcie: 256, room: 4 }, false).unwrap();
        assert_eq!(s, Summary { experts: 4, gpu_experts: 3, gpu_rows: 6, cpu_rows: 2 });
        assert_eq!(t.counts, &[2, 2, 1, 3]);
        assert_eq!(t.offsets, &[0, 6, 2, 3, 8]);
        assert_eq!(&t.order[..s.experts], &[0, 2, 3, 1]);
        assert_eq!(t.slots, &[3, 6, 0, 4, 7, 2, 5, 1]);
        assert_eq!(t.source, &[1, 3, 2, 0, 1, 3, 0, 2]);
        assert_eq!(t.identity, &[0, 1, 2, 3, 4, 5, 6, 7]);
        let s = t.build(&ids, 2, Table { strategy: modelos_core::model::join::Strategy::Probe, split: &[Target::Resident, Target::Cpu, Target::Probe, Target::Resident], pcie: 256, room: 4 }, true).unwrap();
        assert_eq!((s.gpu_rows, s.cpu_rows), (6, 2));
        assert_eq!((&t.order[..4], &t.offsets[..], &t.identity[..]), (&[3, 1, 0, 2][..], &[5, 3, 7, 0, 8][..], &[0, 3, 6, 1, 4, 2, 7, 5][..]));
        for (pcie, room, gpu, rows, expected, split) in [(128, 4, 2, 4, &[2, 3, 0, 1][..], [Target::Probe; 4]), (256, 1, 1, 2, &[0, 1, 2, 3][..], [Target::Probe; 4]), (0, 4, 0, 0, &[0, 1, 2, 3][..], [Target::Probe; 4]), (128, 4, 2, 4, &[0, 1, 2, 3][..], [Target::Probe, Target::Probe, Target::Cpu, Target::Cpu])] {
            let s = t.build(&ids, 2, Table { strategy: modelos_core::model::join::Strategy::Probe,
                split: &split, pcie, room }, false).unwrap();
            assert_eq!(&t.order[..s.experts], expected);
            assert_eq!((t.order[..s.experts].partition_point(|&e| t.offsets[e as usize] < s.gpu_rows), s.gpu_rows), (gpu, rows));
            assert_eq!(s.gpu_rows + s.cpu_rows, ids.len() as u32);
        }
        // Rebuild the same storage for no GPU groups; no previous rows leak.
        let s = t.build(&ids, 2, Table { strategy: modelos_core::model::join::Strategy::Scan, split: &[Target::Cpu; 4], pcie: 0, room: 0 }, false).unwrap();
        assert_eq!(s, Summary { experts: 4, gpu_experts: 0, gpu_rows: 0, cpu_rows: 8 });
        assert_eq!(t.slots, &[5, 2, 0, 6, 3, 4, 7, 1]);
        assert_eq!(&t.order[..s.experts], &[0, 1, 2, 3]);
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
    fn out_of_range_expert_ids_are_refused() {
        let (mut counts, mut offsets, mut order) = ([0; 18], [0; 19], [0; 18]);
        let (mut slots, mut source, mut identity) = ([0; 4], [0; 4], [0; 4]);
        let mut t = Tables {
            counts: &mut counts,
            offsets: &mut offsets,
            order: &mut order,
            slots: &mut slots,
            source: &mut source,
            identity: &mut identity,
        };
        assert!(t.build(&[-1, 1], 2, Table { strategy: modelos_core::model::join::Strategy::Resident, split: &[Target::Resident; 18], pcie: 0, room: 0 }, false).is_err());
        assert!(t.build(&[18, 1], 2, Table { strategy: modelos_core::model::join::Strategy::Resident, split: &[Target::Resident; 18], pcie: 0, room: 0 }, false).is_err());
    }
}
