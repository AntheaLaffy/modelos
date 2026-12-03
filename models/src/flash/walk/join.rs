// SPDX-License-Identifier: MIT
//! The captured window's declared Join at its actual coherent ports. Policy
//! destinations do not prove source initialization or grant source ownership.
use modelos_core::{model::join::{Table, Target}, Error, Result};
/// Original captured group ports, borrowed through the Walk's route fence.
pub(super) struct ResidentRows<'a> {
    pub ids: &'a [i32],
    pub width: usize,
    pub resident: modelos_core::model::experts::resident::ResidentSources<'a>,
    pub layer: u32,
    pub pointers: &'a mut [u64],
    pub starts: &'a mut [i32],
    pub destinations: &'a mut [i32],
    pub tokens: &'a mut [i32],
    pub missing_output: &'a mut [f32],
}
/// Materialize the original groups by reading published destinations. The
/// current cache assignment remains the source proof; a target alone is not.
/// The readback is fenced; grouping admits device IDs at this entry.
pub(super) unsafe fn resident_rows(
    join: Table<'_>,
    p: ResidentRows<'_>,
    tables: &mut super::prompt::Tables<'_>,
    top_k: u32,
    misses: &mut [u32],
) -> Result<(usize, usize, usize)> {
    let (mut groups, mut entries, mut missed) = (0, 0, 0);
    let summary = tables.build(p.ids, top_k, join, true)?;
    for &expert in &tables.order[..summary.experts] {
        if join.target(expert) != Target::Resident {
            *misses.get_mut(missed).ok_or(Error::Capacity)? = expert;
            missed += 1;
            continue;
        }
        if tables.counts[expert as usize] == 0 { continue; }
        p.pointers[groups] = p.resident.blob(p.layer, expert).ok_or(Error::State)?;
        p.starts[groups] = entries as i32;
        let e = expert as usize;
        for at in tables.offsets[e]..tables.offsets[e] + tables.counts[e] {
            let i = tables.identity[at as usize] as usize;
            p.destinations[entries] = i as i32;
            p.tokens[entries] = tables.source[at as usize];
            p.missing_output[i * p.width..(i + 1) * p.width].fill(0.0);
            entries += 1;
        }
        groups += 1;
    }
    Ok((groups, entries, missed))
}
#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use modelos_core::model::join::{Bank, Strategy};
    /// `resident_plan_kernel` (`verify_kernels.cu`) on host words: groups in the
    /// order their Experts first appear, each group's entries ascending, a
    /// group's pointer its slot's offset from the cache base.
    fn device_plan(ids: &[i32], top_k: usize, res: &[i32], offsets: &[u64], base: u64)
        -> (std::vec::Vec<u64>, std::vec::Vec<i32>, std::vec::Vec<i32>, std::vec::Vec<i32>)
    {
        let (mut ptr, mut start) = (std::vec![], std::vec![]);
        let (mut dst, mut tok) = (std::vec![0; ids.len()], std::vec![0; ids.len()]);
        let mut at = 0;
        for first in (0..ids.len()).filter(|&i| !ids[..i].contains(&ids[i])) {
            ptr.push(base + offsets[res[ids[first] as usize] as usize]);
            start.push(at as i32);
            for i in first..ids.len() {
                if ids[i] == ids[first] {
                    (dst[at], tok[at]) = (i as i32, (i / top_k) as i32);
                    at += 1;
                }
            }
        }
        start.push(ids.len() as i32);
        (ptr, start, dst, tok)
    }
    #[test]
    fn the_device_plan_and_the_host_grouping_write_the_same_tables() {
        let ids = [5, 3, 5, 9, 3, 3, 7, 5];
        let mut res = [-1; 16];
        for (expert, slot) in [(3, 0), (5, 2), (7, 1), (9, 3)] {
            res[expert] = slot;
        }
        let offsets = [4096, 128, 8192, 64];
        let mut split = [Target::Cpu; 16];
        for expert in [3, 5, 7, 9] {
            split[expert] = Target::Resident;
        }
        let (mut pointers, mut starts, mut dst, mut tokens) = ([0; 8], [0; 9], [0; 8], [0; 8]);
        let mut output = [1.; 16];
        let (groups, entries, missed) = unsafe {
            resident_rows(
                Table::from_policy(Strategy::Resident, &split, 0, 0),
                ResidentRows {
                    ids: &ids,
                    width: 2,
                    resident: modelos_core::model::experts::resident::ResidentSources::after_activation(0x100000, 16,
                        core::slice::from_raw_parts(res.as_ptr().cast(), 16), &offsets, 4), layer: 0,
                    pointers: &mut pointers,
                    starts: &mut starts,
                    destinations: &mut dst,
                    tokens: &mut tokens,
                    missing_output: &mut output,
                },
                &mut super::super::prompt::Tables {
                    counts: &mut [0; 16], offsets: &mut [0; 17], order: &mut [0; 16],
                    slots: &mut [0; 8], source: &mut [0; 8], identity: &mut [0; 8],
                }, 4,
                &mut [0; 8],
            )
        }
        .unwrap();
        starts[groups] = entries as i32;
        let (p, s, d, t) = device_plan(&ids, 4, &res, &offsets, 0x100000);
        assert_eq!((groups, entries, missed), (4, 8, 0));
        assert_eq!((&pointers[..groups], &starts[..=groups], &dst[..], &tokens[..]), (&p[..], &s[..], &d[..], &t[..]));
    }
    #[test]
    fn captured_groups_consume_targets_and_keep_original_pair_order() {
        for scan in [false, true] {
            let keys = if scan { [2; 6] } else { [2, 0, 2, 1, 0, 3] };
            let mut strategy = [Strategy::Probe as u32; 4];
            let mut split = [Target::Cpu as u32; 8];
            let mut pointers = [0; 6];
            let mut starts = [0; 7];
            let mut dst = [0; 6];
            let mut tokens = [0; 6];
            let mut output = [17.; 12];
            let mut misses = [0; 4];
            // Expert0 is deliberately sent to CPU despite an owned cache slot.
            // Expert1 has a probe destination; only2 is a resident GPU group.
            let bank = unsafe { Bank::from_coherent(
                2, 4,
                core::slice::from_raw_parts(strategy.as_ptr().cast(), 4),
                core::slice::from_raw_parts(split.as_ptr().cast(), 8),
            ) };
            unsafe {
                bank.publish(&[(if scan { Strategy::Scan } else { Strategy::Probe }) as u32; 2], &[2,1,0,2, 2,1,0,2], 4, 256, 4).unwrap();
            };
            let result = unsafe {
                resident_rows(
                    bank.layer(1),
                    ResidentRows {
                        ids: &keys,
                        width: 2,
                        resident: modelos_core::model::experts::resident::ResidentSources::after_activation(0x100000, 4,
                            core::slice::from_raw_parts([1i32, -1, 0, -1].as_ptr().cast(), 4), &[128, 4096], 2), layer: 0,
                        pointers: &mut pointers,
                        starts: &mut starts,
                        destinations: &mut dst,
                        tokens: &mut tokens,
                        missing_output: &mut output,
                    },
                    &mut super::super::prompt::Tables {
                        counts: &mut [0; 4], offsets: &mut [0; 5], order: &mut [0; 4],
                        slots: &mut [0; 6], source: &mut [0; 6], identity: &mut [0; 6],
                    }, 2,
                    &mut misses,
                )
            }
            .unwrap();
            assert_eq!(result, (1, if scan { 6 } else { 2 }, 3));
            assert_eq!(pointers[0], 0x100080);
            assert_eq!(&misses[..3], &[0, 1, 3]);
            if scan { assert_eq!((&dst[..], &tokens[..], &output[..]), (&[0, 1, 2, 3, 4, 5][..], &[0, 0, 1, 1, 2, 2][..], &[0.; 12][..])); }
            else {
                assert_eq!(&dst[..2], &[0, 2]);
                assert_eq!(&tokens[..2], &[0, 1]);
                assert_eq!(output, [0., 0., 17., 17., 0., 0., 17., 17., 17., 17., 17., 17.]);
            }
        }
    }
}

mod probe;
pub(super) use probe::{probe_rows, ProbeRows};
