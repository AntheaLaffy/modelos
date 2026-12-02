// SPDX-License-Identifier: MIT
//! The captured window's declared Join at its actual coherent ports. Policy
//! destinations do not prove source initialization or grant source ownership.
use modelos_core::{model::join::{Table, Target}, Error, Result};
/// Original captured group ports, borrowed through the Walk's route fence.
pub(super) struct ResidentRows<'a> {
    pub ids: &'a [i32],
    pub top_k: u32,
    pub width: usize,
    pub residency: &'a [i32],
    pub offsets: &'a [u64],
    pub cache_base: u64,
    pub pointers: &'a mut [u64],
    pub starts: &'a mut [i32],
    pub destinations: &'a mut [i32],
    pub tokens: &'a mut [i32],
    pub missing_output: &'a mut [f32],
}
/// Materialize the original groups by reading published destinations. The
/// current cache assignment remains the source proof; a target alone is not.
pub(super) unsafe fn resident_rows(
    join: Table<'_>,
    p: ResidentRows<'_>,
    misses: &mut [u32],
) -> Result<(usize, usize, usize)> {
    let (mut groups, mut entries, mut missed) = (0, 0, 0);
    for (first, &expert) in p.ids.iter().enumerate() {
        if expert < 0 || expert as usize >= p.residency.len() {
            return Err(Error::Invalid);
        }
        if p.ids[..first].contains(&expert) {
            continue;
        }
        if join.target(expert as u32)? != Target::Resident {
            *misses.get_mut(missed).ok_or(Error::Capacity)? = expert as u32;
            missed += 1;
            continue;
        }
        let slot = p.residency[expert as usize];
        let offset = usize::try_from(slot)
            .ok()
            .and_then(|s| p.offsets.get(s))
            .ok_or(Error::State)?;
        p.pointers[groups] = p.cache_base + offset;
        p.starts[groups] = entries as i32;
        for i in first..p.ids.len() {
            if p.ids[i] == expert {
                p.destinations[entries] = i as i32;
                p.tokens[entries] = (i / p.top_k as usize) as i32;
                p.missing_output[i * p.width..(i + 1) * p.width].fill(0.0);
                entries += 1;
            }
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
        let mut split = [Target::Cpu as u32; 16];
        for expert in [3, 5, 7, 9] {
            split[expert] = Target::Resident as u32;
        }
        let (mut pointers, mut starts, mut dst, mut tokens) = ([0; 8], [0; 9], [0; 8], [0; 8]);
        let mut output = [1.; 16];
        let (groups, entries, missed) = unsafe {
            resident_rows(
                Table::from_policy(Strategy::Resident, &split),
                ResidentRows {
                    ids: &ids,
                    top_k: 4,
                    width: 2,
                    residency: &res,
                    offsets: &offsets,
                    cache_base: 0x100000,
                    pointers: &mut pointers,
                    starts: &mut starts,
                    destinations: &mut dst,
                    tokens: &mut tokens,
                    missing_output: &mut output,
                },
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
        let keys = [2, 0, 2, 1, 0, 3];
        let mut strategy = [Strategy::Probe as u32; 2];
        let mut split = [Target::Cpu as u32; 8];
        let published = core::cell::UnsafeCell::new(0);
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
            core::slice::from_raw_parts(strategy.as_ptr().cast(), 2),
            core::slice::from_raw_parts(split.as_ptr().cast(), 8),
            &published,
        ) };
        unsafe {
            bank.publish(&[Strategy::Probe as u32; 2], &[2,1,0,2, 2,1,0,2], 4).unwrap();
            bank.route(1, &keys, &[], &[], 0, 0, &[])
        }.unwrap();
        let result = unsafe {
            resident_rows(
                bank.layer(1),
                ResidentRows {
                    ids: &keys,
                    top_k: 2,
                    width: 2,
                    residency: &[1, -1, 0, -1],
                    offsets: &[128, 4096],
                    cache_base: 0x100000,
                    pointers: &mut pointers,
                    starts: &mut starts,
                    destinations: &mut dst,
                    tokens: &mut tokens,
                    missing_output: &mut output,
                },
                &mut misses,
            )
        }
        .unwrap();
        assert_eq!(result, (1, 2, 3));
        assert_eq!(pointers[0], 0x100080);
        assert_eq!(&dst[..2], &[0, 2]);
        assert_eq!(&tokens[..2], &[0, 1]);
        assert_eq!(&misses[..3], &[0, 1, 3]);
        assert_eq!(
            output,
            [0., 0., 17., 17., 0., 0., 17., 17., 17., 17., 17., 17.]
        );
        unsafe {
            bank.publish(&[Strategy::Probe as u32; 2], &[0,2,0,2, 0,2,0,2], 4).unwrap();
            bank.route(1, &keys, &[], &[], 0, 0, &[])
        }.unwrap();
        assert_eq!(unsafe { bank.layer(1).target(0) }, Ok(Target::Resident));
        assert_eq!(unsafe { bank.layer(1).target(1) }, Ok(Target::Cpu));
        unsafe {
            bank.publish(&[Strategy::Probe as u32; 2], &[0,1,0,2, 0,1,0,2], 4).unwrap();
            bank.route(1, &keys, &[], &[], 0, 0, &[])
        }.unwrap();
        assert_eq!(unsafe { bank.layer(1).target(1) }, Ok(Target::Probe));
    }
}

mod probe;
pub(super) use probe::{probe_rows, ProbeRows};
