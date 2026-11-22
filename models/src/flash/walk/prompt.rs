// SPDX-License-Identifier: MIT
//! Strata's single-GPU prompt routing tables (prefill.cpp's host grouping).
//! Placement has already chosen the CPU Experts. This only materializes
//! their rows and the GPU groups, preserving Expert-id and routed-pair order.
use modelos_core::{Error, Result};

pub const GROUP: usize = 16;
pub fn bounds_words(experts: usize) -> Result<usize> {
    experts
        .checked_add(1)
        .and_then(|n| {
            experts
                .div_ceil(GROUP)
                .checked_mul(GROUP + 1)?
                .checked_add(n)
        })
        .ok_or(Error::Capacity)
}

/// Owner-provided scratch, either coherent RAM or temporary recording data.
/// GPU/CPU readers must be fenced before rebuilding any of these tables.
pub struct Tables<'a> {
    pub counts: &'a mut [u32],
    pub offsets: &'a mut [u32],
    pub order: &'a mut [u32],
    pub slots: &'a mut [i32],
    pub source: &'a mut [i32],
    pub bounds: &'a mut [i32],
    pub identity: &'a mut [i32],
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Summary {
    pub experts: usize,
    pub gpu_rows: u32,
    pub cpu_rows: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupRows {
    /// Expert order entries; the weight gather uses exactly this interval.
    pub first: usize,
    pub experts: usize,
    pub row: u32,
    pub rows: u32,
    pub max_rows: u32,
    /// Word offsets into bounds: global for gate/up, group-relative for down.
    pub gate_up_bounds: usize,
    pub down_bounds: usize,
}
impl Summary {
    pub fn groups(self) -> usize {
        self.experts.div_ceil(GROUP)
    }
    pub fn group(self, tables: &Tables<'_>, group: usize) -> Result<GroupRows> {
        if group >= self.groups() {
            return Err(Error::Invalid);
        }
        let first = group * GROUP;
        let end = (first + GROUP).min(self.experts);
        Ok(GroupRows {
            first,
            experts: end - first,
            row: tables.bounds[first] as u32,
            rows: (tables.bounds[end] - tables.bounds[first]) as u32,
            max_rows: tables.order[first..end]
                .iter()
                .map(|&e| tables.counts[e as usize])
                .max()
                .ok_or(Error::Invalid)?,
            gate_up_bounds: first,
            down_bounds: self.experts + 1 + group * (GROUP + 1),
        })
    }
}
impl Tables<'_> {
    /// Intersect the existing stable GPU order with one complete Scan interval.
    /// Empty intervals still transfer their weights; they have no matrix work.
    pub fn scan_group(
        &mut self,
        summary: Summary,
        first: u32,
        experts: u32,
    ) -> Result<Option<GroupRows>> {
        if first as usize % GROUP != 0
            || experts == 0
            || experts as usize > GROUP
            || first
                .checked_add(experts)
                .is_none_or(|end| end > self.counts.len() as u32)
            || summary.cpu_rows != 0
            || summary.experts > self.order.len()
            || self.bounds.len() < bounds_words(self.counts.len())?
        {
            return Err(Error::Invalid);
        }
        let order = &self.order[..summary.experts];
        let begin = order.partition_point(|&e| e < first);
        let end = order.partition_point(|&e| e < first + experts);
        if begin == end {
            return Ok(None);
        }
        let row = self.bounds[begin];
        let down = summary.experts + 1 + (first as usize / GROUP) * (GROUP + 1);
        for i in 0..=GROUP {
            self.bounds[down + i] = self.bounds[(begin + i).min(end)] - row;
        }
        Ok(Some(GroupRows {
            first: begin,
            experts: end - begin,
            row: row as u32,
            rows: (self.bounds[end] - row) as u32,
            max_rows: order[begin..end]
                .iter()
                .map(|&e| self.counts[e as usize])
                .max()
                .ok_or(Error::Invalid)?,
            gate_up_bounds: begin,
            down_bounds: down,
        }))
    }
    /// `on_cpu` is the placement decision, not a share selected here. The
    /// CPU's rows form the final block; GPU Experts keep ascending ids, and
    /// each Expert's rows keep the original token/top-k traversal order.
    pub fn build(&mut self, ids: &[i32], top_k: u32, on_cpu: &[bool]) -> Result<Summary> {
        let experts = on_cpu.len();
        if experts == 0 || top_k == 0 || ids.is_empty() || ids.len() % top_k as usize != 0 {
            return Err(Error::Invalid);
        }
        if ids.len() > i32::MAX as usize
            || self.counts.len() < experts
            || self.offsets.len() < experts + 1
            || self.order.len() < experts
            || [self.slots.len(), self.source.len(), self.identity.len()]
                .into_iter()
                .any(|n| n < ids.len())
            || self.bounds.len() < bounds_words(experts)?
        {
            return Err(Error::Capacity);
        }
        self.counts[..experts].fill(0);
        for &e in ids {
            let count = usize::try_from(e)
                .ok()
                .filter(|&e| e < experts)
                .map(|e| &mut self.counts[e])
                .ok_or(Error::Invalid)?;
            *count += 1;
        }
        let mut row = 0;
        let mut count = 0;
        // GPU block, then CPU block, exactly as prefill.cpp's m.off.
        for cpu in [false, true] {
            for (e, &selected) in on_cpu.iter().enumerate() {
                if selected != cpu {
                    continue;
                }
                self.offsets[e] = row;
                row += self.counts[e];
                if !cpu && self.counts[e] != 0 {
                    self.order[count] = e as u32;
                    count += 1;
                }
            }
        }
        self.offsets[experts] = row;
        let gpu_rows = self.order[..count]
            .iter()
            .map(|&e| self.counts[e as usize])
            .sum();
        // Reuse counts as fill cursors within each Expert. They end with
        // the same counts, without a second retained cursor allocation.
        self.counts[..experts].fill(0);
        for (pair, &e) in ids.iter().enumerate() {
            let e = e as usize;
            let at = (self.offsets[e] + self.counts[e]) as usize;
            self.counts[e] += 1;
            self.slots[pair] = at as i32;
            self.source[at] = (pair / top_k as usize) as i32;
            self.identity[pair] = pair as i32;
        }
        for (j, &e) in self.order[..count].iter().enumerate() {
            self.bounds[j] = self.offsets[e as usize] as i32;
        }
        self.bounds[count] = gpu_rows as i32;
        self.relative_bounds(count);
        Ok(Summary {
            experts: count,
            gpu_rows,
            cpu_rows: row - gpu_rows,
        })
    }
    /// Consume fenced original GPU outputs. Expert membership, order, counts,
    /// slots, source rows and absolute bounds are already device-produced.
    /// Only CPU offsets/identity and down-group-relative views are materialized.
    pub fn from_device(&mut self, pairs: u32, footer: [u32; 3]) -> Result<Summary> {
        let experts = self.counts.len();
        let [active, gpu, gpu_rows] = footer;
        let active = active as usize;
        let gpu = gpu as usize;
        if experts == 0
            || active > experts
            || gpu > active
            || gpu_rows > pairs
            || pairs > i32::MAX as u32
            || self.offsets.len() < experts + 1
            || self.order.len() < experts
            || self.bounds.len() < bounds_words(experts)?
            || [self.slots.len(), self.source.len(), self.identity.len()]
                .into_iter()
                .any(|n| n < pairs as usize)
        {
            return Err(Error::Invalid);
        }
        if self.bounds[0] != 0
            || self.bounds[active] != pairs as i32
            || self.bounds[gpu] != gpu_rows as i32
        {
            return Err(Error::Invalid);
        }
        self.offsets[..experts].fill(0);
        for i in 0..active {
            let e = self.order[i] as usize;
            if e >= experts
                || self.bounds[i] < 0
                || self.bounds[i + 1] < self.bounds[i]
                || (self.bounds[i + 1] - self.bounds[i]) as u32 != self.counts[e]
            {
                return Err(Error::Invalid);
            }
            self.offsets[e] = self.bounds[i] as u32;
        }
        self.offsets[experts] = pairs;
        for (i, out) in self.identity[..pairs as usize].iter_mut().enumerate() {
            *out = i as i32;
        }
        self.relative_bounds(gpu);
        Ok(Summary {
            experts: gpu,
            gpu_rows,
            cpu_rows: pairs - gpu_rows,
        })
    }
    fn relative_bounds(&mut self, count: usize) {
        let (absolute, relative) = self.bounds.split_at_mut(count + 1);
        for (group, out) in relative[..count.div_ceil(GROUP) * (GROUP + 1)]
            .chunks_exact_mut(GROUP + 1)
            .enumerate()
        {
            for (i, at) in out.iter_mut().enumerate() {
                *at = absolute[count.min(group * GROUP + i)] - absolute[group * GROUP];
            }
        }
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
        let mut bounds = [0; 22];
        let mut identity = [0; 8];
        let mut t = Tables {
            counts: &mut counts,
            offsets: &mut offsets,
            order: &mut order,
            slots: &mut slots,
            source: &mut source,
            bounds: &mut bounds,
            identity: &mut identity,
        };
        let ids = [3, 1, 0, 3, 1, 2, 3, 0];
        let s = t.build(&ids, 2, &[false, true, false, false]).unwrap();
        assert_eq!(
            s,
            Summary {
                experts: 3,
                gpu_rows: 6,
                cpu_rows: 2
            }
        );
        assert_eq!(t.counts, &[2, 2, 1, 3]);
        assert_eq!(t.offsets, &[0, 6, 2, 3, 8]);
        assert_eq!(&t.order[..3], &[0, 2, 3]);
        assert_eq!(t.slots, &[3, 6, 0, 4, 7, 2, 5, 1]);
        assert_eq!(t.source, &[1, 3, 2, 0, 1, 3, 0, 2]);
        assert_eq!(t.identity, &[0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(&t.bounds[..8], &[0, 2, 3, 6, 0, 2, 3, 6]);
        assert!(t.bounds[8..21].iter().all(|&v| v == 6));
        assert_eq!(
            s.group(&t, 0).unwrap(),
            GroupRows {
                first: 0,
                experts: 3,
                row: 0,
                rows: 6,
                max_rows: 3,
                gate_up_bounds: 0,
                down_bounds: 4
            }
        );
        // Rebuild the same storage for no GPU groups; no previous rows leak.
        let s = t.build(&ids, 2, &[true; 4]).unwrap();
        assert_eq!(
            s,
            Summary {
                experts: 0,
                gpu_rows: 0,
                cpu_rows: 8
            }
        );
        assert_eq!(s.groups(), 0);
        assert_eq!(t.bounds[0], 0);
        assert_eq!(t.slots, &[5, 2, 0, 6, 3, 4, 7, 1]);
        assert!(s.group(&t, 0).is_err());
    }
    #[test]
    fn scan_intervals_keep_id_order_gaps_and_relative_rows() {
        let mut counts = [0; 64];
        let mut offsets = [0; 65];
        let mut order = [0; 64];
        let mut slots = [0; 10];
        let mut source = [0; 10];
        let mut identity = [0; 10];
        let mut bounds = [0; 133];
        let mut tables = Tables {
            counts: &mut counts,
            offsets: &mut offsets,
            order: &mut order,
            slots: &mut slots,
            source: &mut source,
            bounds: &mut bounds,
            identity: &mut identity,
        };
        let summary = tables
            .build(&[1, 1, 15, 17, 17, 20, 47, 47, 47, 47], 2, &[false; 64])
            .unwrap();
        for (first, rank, members, row, rows, max_rows, down) in [
            (0, 0, 2, 0, 3, 2, 6),
            (16, 2, 2, 3, 3, 2, 23),
            (32, 4, 1, 6, 4, 4, 40),
        ] {
            let group = tables.scan_group(summary, first, 16).unwrap().unwrap();
            assert_eq!(
                group,
                GroupRows {
                    first: rank,
                    experts: members,
                    row,
                    rows,
                    max_rows,
                    gate_up_bounds: rank,
                    down_bounds: down
                }
            );
            assert_eq!(tables.bounds[down], 0);
            assert_eq!(tables.bounds[down + members], rows as i32);
            assert!(tables.bounds[down + members..down + 17]
                .iter()
                .all(|&v| v == rows as i32));
        }
        assert_eq!(tables.scan_group(summary, 48, 16).unwrap(), None);
        assert_eq!(&tables.order[..5], &[1, 15, 17, 20, 47]);
    }
    #[test]
    fn fenced_device_tables_keep_device_membership_slots_and_order() {
        let mut counts = [2, 2, 2, 0, 2, 0, 0, 4];
        let mut offsets = [99; 9];
        let mut order = [0, 4, 2, 7, 1, 8, 8, 8];
        let mut slots = [6, 10, 2, 7, 4, 11, 0, 8, 3, 5, 9, 1];
        let original_slots = slots;
        let mut source = [3, 5, 1, 4, 2, 4, 0, 1, 3, 5, 0, 2];
        let original_source = source;
        let mut bounds = [0; 26];
        bounds[..9].copy_from_slice(&[0, 2, 4, 6, 10, 12, 12, 12, 12]);
        let mut identity = [99; 12];
        let mut tables = Tables {
            counts: &mut counts,
            offsets: &mut offsets,
            order: &mut order,
            slots: &mut slots,
            source: &mut source,
            bounds: &mut bounds,
            identity: &mut identity,
        };
        let summary = tables.from_device(12, [5, 4, 10]).unwrap();
        assert_eq!(
            summary,
            Summary {
                experts: 4,
                gpu_rows: 10,
                cpu_rows: 2
            }
        );
        assert_eq!(tables.offsets, [0, 10, 4, 0, 2, 0, 0, 6, 12]);
        assert_eq!(tables.order, [0, 4, 2, 7, 1, 8, 8, 8]);
        assert_eq!(tables.slots, original_slots);
        assert_eq!(tables.source, original_source);
        assert_eq!(tables.identity, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
        assert_eq!(&tables.bounds[5..10], &[0, 2, 4, 6, 10]);
        assert!(tables.bounds[10..22].iter().all(|&n| n == 10));
        assert_eq!(summary.group(&tables, 0).unwrap().max_rows, 4);
    }
    #[test]
    fn second_group_uses_absolute_gate_and_relative_down_bounds() {
        let mut counts = [0; 18];
        let mut offsets = [0; 19];
        let mut order = [0; 18];
        let mut slots = [0; 36];
        let mut source = [0; 36];
        let mut identity = [0; 36];
        let mut bounds = [0; 53];
        let mut t = Tables {
            counts: &mut counts,
            offsets: &mut offsets,
            order: &mut order,
            slots: &mut slots,
            source: &mut source,
            bounds: &mut bounds,
            identity: &mut identity,
        };
        let ids = core::array::from_fn::<_, 36, _>(|i| (17 - i % 18) as i32);
        let s = t.build(&ids, 2, &[false; 18]).unwrap();
        assert_eq!(s.groups(), 2);
        let g = s.group(&t, 1).unwrap();
        assert_eq!(
            g,
            GroupRows {
                first: 16,
                experts: 2,
                row: 32,
                rows: 4,
                max_rows: 2,
                gate_up_bounds: 16,
                down_bounds: 36
            }
        );
        assert_eq!(&t.bounds[16..19], &[32, 34, 36]);
        assert_eq!(&t.bounds[36..39], &[0, 2, 4]);
        assert!(t.bounds[39..].iter().all(|&v| v == 4));
        for (pair, &slot) in t.slots.iter().enumerate() {
            assert_eq!(t.source[slot as usize], (pair / 2) as i32);
        }
        assert!(t.build(&[-1, 1], 2, &[false; 18]).is_err());
        assert!(t.build(&[18, 1], 2, &[false; 18]).is_err());
    }
}
