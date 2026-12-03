// SPDX-License-Identifier: MIT
//! Shared prompt and captured-window route grouping in charged scratch.
//! Policy publishes sources and a share; grouping selects routed misses.
//! Prompt groups keep ascending Expert IDs; captured groups keep first
//! occurrence and original pair order.
use modelos_core::{model::join::{Table, Target}, Error, Result};

pub const GROUP: usize = 16;
/// Owner-provided scratch, either coherent RAM or temporary recording data.
/// GPU/CPU readers must be fenced before rebuilding any of these tables.
pub struct Tables<'a> {
    pub counts: &'a mut [u32],
    pub offsets: &'a mut [u32],
    /// Active Experts: prompt GPU groups then CPU tail, captured first occurrence.
    pub order: &'a mut [u32],
    pub slots: &'a mut [i32],
    pub source: &'a mut [i32],
    /// Output positions: identity for prompt, original pairs for captured.
    pub identity: &'a mut [i32],
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Summary {
    pub experts: usize,
    pub gpu_rows: u32,
    pub cpu_rows: u32,
}
impl Tables<'_> {
    /// Prompt GPU groups use ascending IDs before the CPU tail. Captured
    /// groups use first occurrence order; both keep each Expert's pair order.
    pub fn build(&mut self, ids: &[i32], top_k: u32, table: Table<'_>, captured: bool) -> Result<Summary> {
        let experts = table.entries();
        self.counts[..experts].fill(0);
        let mut count = 0;
        for &e in ids {
            let e = usize::try_from(e).ok().filter(|&e| e < experts).ok_or(Error::Invalid)?;
            if captured && self.counts[e] == 0 {
                self.order[count] = e as u32;
                count += 1;
            }
            self.counts[e] += 1;
        }
        let (mut row, mut gpu_rows) = (0, 0);
        if captured {
            for &e in &self.order[..count] {
                self.offsets[e as usize] = row;
                row += self.counts[e as usize];
                if table.target(e) != Target::Cpu { gpu_rows += self.counts[e as usize]; }
            }
        } else {
            count = 0;
            let misses = (0..experts).filter(|&e| self.counts[e] != 0
                && table.target(e as u32) != Target::Resident).count();
            let skip = misses - (misses * table.pcie as usize >> 8);
            // GPU block, then CPU block, exactly as prefill.cpp's m.off.
            for cpu in [false, true] {
                let (mut at, mut picked) = (0, 0);
                for e in 0..experts {
                    let target = table.target(e as u32);
                    let gpu = target == Target::Resident || (self.counts[e] != 0
                        && at >= skip && target == Target::Probe && picked < table.room);
                    if target != Target::Resident && self.counts[e] != 0 { at += 1; }
                    if gpu && target == Target::Probe { picked += 1; }
                    if gpu == cpu { continue; }
                    self.offsets[e] = row;
                    row += self.counts[e];
                    if self.counts[e] != 0 {
                        self.order[count] = e as u32;
                        count += 1;
                    }
                }
                if !cpu { gpu_rows = row; }
            }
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
        let s = t.build(&ids, 2, Table::from_policy(modelos_core::model::join::Strategy::Probe, &[Target::Resident, Target::Cpu, Target::Probe, Target::Resident], 256, 4), false).unwrap();
        assert_eq!(s, Summary { experts: 4, gpu_rows: 6, cpu_rows: 2 });
        assert_eq!(t.counts, &[2, 2, 1, 3]);
        assert_eq!(t.offsets, &[0, 6, 2, 3, 8]);
        assert_eq!(&t.order[..s.experts], &[0, 2, 3, 1]);
        assert_eq!(t.slots, &[3, 6, 0, 4, 7, 2, 5, 1]);
        assert_eq!(t.source, &[1, 3, 2, 0, 1, 3, 0, 2]);
        assert_eq!(t.identity, &[0, 1, 2, 3, 4, 5, 6, 7]);
        let s = t.build(&ids, 2, Table::from_policy(modelos_core::model::join::Strategy::Probe, &[Target::Resident, Target::Cpu, Target::Probe, Target::Resident], 256, 4), true).unwrap();
        assert_eq!((s.gpu_rows, s.cpu_rows), (6, 2));
        assert_eq!((&t.order[..4], &t.offsets[..], &t.identity[..]), (&[3, 1, 0, 2][..], &[5, 3, 7, 0, 8][..], &[0, 3, 6, 1, 4, 2, 7, 5][..]));
        for (pcie, room, gpu, rows, expected) in [(128, 4, 2, 4, &[2, 3, 0, 1][..]), (256, 1, 1, 2, &[0, 1, 2, 3][..]), (0, 4, 0, 0, &[0, 1, 2, 3][..])] {
            let s = t.build(&ids, 2, Table::from_policy(modelos_core::model::join::Strategy::Probe,
                &[Target::Probe; 4], pcie, room), false).unwrap();
            assert_eq!(&t.order[..s.experts], expected);
            assert_eq!((t.order[..s.experts].partition_point(|&e| t.offsets[e as usize] < s.gpu_rows), s.gpu_rows), (gpu, rows));
            assert_eq!(s.gpu_rows + s.cpu_rows, ids.len() as u32);
        }
        // Rebuild the same storage for no GPU groups; no previous rows leak.
        let s = t.build(&ids, 2, Table::from_policy(modelos_core::model::join::Strategy::Scan, &[Target::Cpu; 4], 0, 0), false).unwrap();
        assert_eq!(s, Summary { experts: 4, gpu_rows: 0, cpu_rows: 8 });
        assert_eq!(t.slots, &[5, 2, 0, 6, 3, 4, 7, 1]);
        assert_eq!(&t.order[..s.experts], &[0, 1, 2, 3]);
        let resident = Table::from_policy(modelos_core::model::join::Strategy::Resident, &[Target::Resident; 4], 0, 0);
        let s = t.build(&[3, 0, 3, 0], 2, resident, false).unwrap();
        assert_eq!((&t.order[..s.experts], s.gpu_rows, s.cpu_rows), (&[0, 3][..], 4, 0));
        assert_eq!(&t.slots[..4], &[2, 0, 3, 1]);
        let s = t.build(&[], 2, resident, false).unwrap();
        assert_eq!(s, Summary { experts: 0, gpu_rows: 0, cpu_rows: 0 });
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
        assert!(t.build(&[-1, 1], 2, Table::from_policy(modelos_core::model::join::Strategy::Resident, &[Target::Resident; 18], 0, 0), false).is_err());
        assert!(t.build(&[18, 1], 2, Table::from_policy(modelos_core::model::join::Strategy::Resident, &[Target::Resident; 18], 0, 0), false).is_err());
    }
}
