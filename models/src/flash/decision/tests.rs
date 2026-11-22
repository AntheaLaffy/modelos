// SPDX-License-Identifier: MIT
//! CPU execution of emitted original operators, including launch limits.
use modelos_core::{Error, Result};
extern crate std;
use super::*;
use std::vec;
use std::vec::Vec;
const HOST: u64 = 0x1000_0000;
const DEVICE: u64 = 0x2000_0000;
const COUNTS: u64 = 0x3000_0000;
struct Machine {
    host: Vec<u32>,
    device: Vec<u32>,
    counts: Vec<u32>,
    calls: u32,
    fail: u32,
}
impl Machine {
    fn get(&self, at: u64) -> u32 {
        assert_eq!(at % 4, 0);
        if at >= COUNTS {
            self.counts[(at - COUNTS) as usize / 4]
        } else if at >= DEVICE {
            self.device[(at - DEVICE) as usize / 4]
        } else {
            self.host[(at - HOST) as usize / 4]
        }
    }
    fn put(&mut self, at: u64, value: u32) {
        assert_eq!(at % 4, 0);
        if at >= COUNTS {
            self.counts[(at - COUNTS) as usize / 4] = value;
        } else if at >= DEVICE {
            self.device[(at - DEVICE) as usize / 4] = value;
        } else {
            self.host[(at - HOST) as usize / 4] = value;
        }
    }
    fn execute(&mut self, op: &ChoiceOp) {
        let a = |i| u64::from_le_bytes(op.args[i..i + 8].try_into().unwrap());
        let n = |i| u32::from_le_bytes(op.args[i..i + 4].try_into().unwrap());
        assert!(op.block > 0 && op.block <= 1024 && op.grid > 0);
        match op.role {
            0 => {
                assert_eq!(op.used, 32);
                assert_eq!(op.shared, n(16) * 4);
                for i in 0..a(8) {
                    let key = self.get(a(0) + i * 4);
                    if key < n(16) {
                        let dst = a(24) + u64::from(key) * 4;
                        self.put(dst, self.get(dst) + 1);
                    }
                }
            }
            1 => {
                assert_eq!(op.used, 44);
                assert_eq!(op.grid, 1);
                assert_eq!(op.block % 32, 0);
                assert!(op.block >= n(40));
                let (mut sum, mut tiles) = (0, 0);
                for i in 0..n(40) {
                    let count = self.get(a(0) + u64::from(i) * 4);
                    let nt = (count + 63) / 64;
                    self.put(a(8) + u64::from(i) * 4, sum);
                    self.put(a(16) + u64::from(i) * 4, sum);
                    self.put(a(24) + u64::from(i) * 4, tiles);
                    for tile in 0..nt {
                        self.put(a(32) + u64::from(tiles + tile) * 8, i);
                        self.put(a(32) + u64::from(tiles + tile) * 8 + 4, sum + tile * 64);
                    }
                    sum += count;
                    tiles += nt;
                }
                self.put(a(8) + u64::from(n(40)) * 4, sum);
                self.put(a(24) + u64::from(n(40)) * 4, tiles);
            }
            2 => {
                assert_eq!(op.used, 20);
                assert_eq!(op.grid, 1);
                assert!(op.block >= n(16));
                for i in 0..n(16) {
                    let dst = a(0) + u64::from(i) * 4;
                    self.put(dst, self.get(a(8) + u64::from(self.get(dst)) * 4));
                }
            }
            3 => {
                assert_eq!(op.used, 20);
                // Reverse order exposes duplicate destinations: real patch is parallel.
                for i in (0..n(16)).rev() {
                    let key = self.get(a(8) + u64::from(i) * 8);
                    let value = self.get(a(8) + u64::from(i) * 8 + 4);
                    self.put(a(0) + u64::from(key) * 4, value);
                }
            }
            4 => {
                assert_eq!(op.used, 40);
                for r in 0..a(24) {
                    let key = u64::from(self.get(a(16) + r * 4));
                    for c in 0..a(8) * 4 {
                        self.put(
                            a(32) + (r * a(8) * 4 + c) * 4,
                            self.get(a(0) + (key * a(8) * 4 + c) * 4),
                        );
                    }
                }
            }
            5 => {
                assert_eq!(op.used, 32);
                for r in 0..a(16) {
                    for c in 0..u64::from(n(24)) * 4 {
                        self.put(
                            a(0) + (r * u64::from(n(24)) * 4 + c) * 4,
                            self.get(a(8) + (r * u64::from(n(28)) * 4 + c) * 4),
                        );
                    }
                }
            }
            6 => {
                assert_eq!(op.used, 20);
                assert_eq!(op.grid, 1);
                for i in 0..n(16) {
                    self.put(a(0) + u64::from(i) * 4, self.get(a(8) + u64::from(i) * 4));
                }
            }
            7 => {
                assert_eq!(op.used, 80);
                for i in 0..a(8) {
                    let expert = self.get(a(0) + i * 4);
                    if expert >= n(20) {
                        self.put(a(64) + i * 4, 0);
                        continue;
                    }
                    let cursor = a(40) + u64::from(expert) * 4;
                    let row = self.get(cursor);
                    self.put(cursor, row + 1);
                    self.put(a(64) + i * 4, row);
                    self.put(a(72) + u64::from(row) * 4, (i / u64::from(n(16))) as u32);
                }
            }
            _ => panic!("unknown original role"),
        }
    }
}
fn emit(m: &mut Machine, op: &ChoiceOp) -> Result<()> {
    m.calls += 1;
    if m.calls == m.fail {
        return Err(Error::Engine);
    }
    m.execute(op);
    Ok(())
}

fn compare(counts: &[u32], placement: &[u32], take: impl Fn(u32) -> u32, row_cap: u32) -> Machine {
    let e = counts.len() as u32;
    let entries = counts.iter().copied().sum::<u32>().max(1);
    let l = Layout::new(e, entries).unwrap();
    let mut m = Machine {
        host: vec![77; l.out.host_bytes as usize / 4],
        device: vec![99; l.out.device_bytes as usize / 4],
        counts: counts.to_vec(),
        calls: 0,
        fail: 0,
    };
    seed_choice(e, entries, row_cap, &mut m.host).unwrap();
    for n in 0..=e {
        m.host[l.out.take as usize / 4 + n as usize] = take(n).min(e);
    }
    let (mut cp, mut gp) = (0, 0);
    for (expert, &place) in placement.iter().enumerate() {
        if place != 1 {
            m.host[l.out.cpu_patch as usize / 4 + cp * 2] = expert as u32;
            cp += 1;
        }
        if place == 0 {
            m.host[l.out.gpu_patch as usize / 4 + gp * 2] = expert as u32;
            gp += 1;
        }
    }
    let input = ChoiceInput {
        experts: e,
        entries,
        cpu_patches: cp as u32,
        gpu_patches: gp as u32,
        host: HOST,
        device: DEVICE,
        counts: COUNTS,
        roles: [0, 1, 2, 3, 4, 5, 6],
    };
    assert_eq!(compose_choice(&input, |op| emit(&mut m, op)), Ok(()));
    let streamed = counts
        .iter()
        .zip(placement)
        .filter(|(n, p)| **n != 0 && **p != 0)
        .count() as u32;
    let mut candidate: Vec<_> = (0..e as usize)
        .filter(|&i| placement[i] == 1 && (1..=8).contains(&counts[i]))
        .collect();
    candidate.sort_by_key(|&i| (counts[i], i));
    let (mut expected, mut rows, mut chosen) = (vec![0; e as usize], 0, 0);
    for expert in candidate {
        if chosen >= take(streamed) {
            break;
        }
        if counts[expert] <= row_cap - rows {
            expected[expert] = 1;
            rows += counts[expert];
            chosen += 1;
        }
    }
    let actual = &m.device[l.flags as usize / 4..l.flags as usize / 4 + e as usize];
    assert_eq!(
        actual,
        expected.as_slice(),
        "counts={counts:?}, placement={placement:?}"
    );
    assert_eq!(m.get(DEVICE + l.flags + u64::from(e) * 4), streamed);
    m
}
#[test]
fn stable_ties_and_colliding_boundaries() {
    let counts = [1, 1, 1, 2, 2, 0, 9, 8, 3, 4, 1, 1];
    let place = [1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 0, 1];
    compare(&counts, &place, |_| 2, 1536);
    compare(&counts, &place, |_| 0, 1536);
    compare(&counts, &place, |_| 12, 0);
    compare(&counts, &place, |_| 12, 3);
    compare(&counts, &place, |_| 12, 1536);
    compare(&[0; 32], &[1; 32], |n| n, 1536);
    compare(&[8; 32], &[0; 32], |n| n, 1536);
    compare(&[8; 32], &[2; 32], |n| n, 1536);
}
#[test]
fn full_geometry_row_budget_and_policy_table() {
    let counts: Vec<u32> = (0..512).map(|e| [0, 1, 2, 8, 9, 17, 5, 3][e % 8]).collect();
    let places: Vec<u32> = (0..512).map(|e| [0, 1, 1, 1, 1, 2, 1][e % 7]).collect();
    compare(&counts, &places, |n| (n * 450 + 500) / 1000, 1536);
    compare(&[8; 512], &[1; 512], |n| n, 1536);
}
#[test]
fn rejected_admission_and_emitter_failure() {
    assert_eq!(choice_layout(1024, 1), Err(Error::Invalid));
    let mut tiny = [17u32; 16];
    assert_eq!(
        seed_choice(512, 1280, 1536, &mut tiny),
        Err(Error::Capacity)
    );
    assert_eq!(tiny, [17; 16]);
    let mut m = compare(&[1; 32], &[1; 32], |n| n / 2, 1536);
    m.calls = 0;
    m.fail = 7;
    let input = ChoiceInput {
        experts: 32,
        entries: 32,
        cpu_patches: 0,
        gpu_patches: 0,
        host: HOST,
        device: DEVICE,
        counts: COUNTS,
        roles: [0, 1, 2, 3, 4, 5, 6],
    };
    assert_eq!(
        compose_choice(&input, |op| emit(&mut m, op)),
        Err(Error::Engine)
    );
    assert_eq!(m.calls, 7);
}

fn compare_rows(
    counts: &[u32],
    placement: &[u32],
    take: impl Fn(u32) -> u32,
    prefix: bool,
    sharing: bool,
) {
    use super::rows::*;
    let e = counts.len() as u32;
    let entries = counts.iter().sum::<u32>().max(1);
    let mut m = compare(counts, placement, take, 1536);
    let cl = Layout::new(e, entries).unwrap();
    let layout = rows_layout(e, entries).unwrap();
    m.host.resize(
        layout.host_bytes as usize / 4 + entries as usize * 2 + 16,
        77,
    );
    m.device.resize(
        layout.device_bytes as usize / 4 + entries as usize + e as usize + 1,
        99,
    );
    seed_rows(e, entries, &mut m.host).unwrap();
    for expert in 0..e as usize {
        m.host[layout.tiers as usize / 4 + expert] = if prefix && placement[expert] == 0 {
            0
        } else {
            1
        };
    }
    let flags: Vec<_> = (0..e as usize)
        .map(|i| {
            if sharing {
                m.device[cl.flags as usize / 4 + i]
            } else {
                0
            }
        })
        .collect();
    if !sharing {
        for i in 0..=e as usize {
            m.device[cl.flags as usize / 4 + i] = 99;
        }
    }
    let ids = HOST + layout.host_bytes;
    let src = ids + u64::from(entries) * 4;
    let slot = DEVICE + layout.device_bytes;
    let bounds = slot + u64::from(entries) * 4;
    let mut routed = Vec::new();
    for (expert, &count) in counts.iter().enumerate() {
        for _ in 0..count {
            routed.push(expert as u32);
        }
    }
    if routed.is_empty() {
        routed.push(e);
    } // original guarded invalid-ID placement
    for (i, &expert) in routed.iter().enumerate() {
        m.put(ids + i as u64 * 4, expert);
    }
    let input = ChoiceInput {
        experts: e,
        entries,
        cpu_patches: 0,
        gpu_patches: 0,
        host: HOST,
        device: DEVICE,
        counts: COUNTS,
        roles: [0, 1, 2, 3, 4, 5, 6],
    };
    let rows = RowsInput {
        ids,
        slot,
        src,
        bounds,
        rows: entries,
        top_k: 1,
        place_role: 7,
        choice: u32::from(sharing),
    };
    assert_eq!(compose_rows(&input, &rows, |op| emit(&mut m, op)), Ok(()));
    let mut expected: Vec<_> = (0..e as usize).filter(|&i| counts[i] != 0).collect();
    let group = |i: usize| {
        if flags[i] != 0 {
            2
        } else if prefix && placement[i] == 0 {
            0
        } else {
            1
        }
    };
    expected.sort_by_key(|&i| (group(i), i));
    let ng = expected.iter().filter(|&&i| group(i) != 2).count();
    let rows_gpu = expected[..ng].iter().map(|&i| counts[i]).sum::<u32>();
    let order = DEVICE + layout.order;
    assert_eq!(
        [
            m.get(order + u64::from(e) * 4),
            m.get(order + u64::from(e + 1) * 4),
            m.get(order + u64::from(e + 2) * 4)
        ],
        [expected.len() as u32, ng as u32, rows_gpu]
    );
    let mut offsets = vec![0; e as usize];
    let mut total = 0;
    for (rank, &expert) in expected.iter().enumerate() {
        assert_eq!(m.get(order + rank as u64 * 4), expert as u32);
        assert_eq!(m.get(bounds + rank as u64 * 4), total);
        offsets[expert] = total;
        total += counts[expert];
    }
    for rank in expected.len()..=e as usize {
        assert_eq!(m.get(bounds + rank as u64 * 4), total);
    }
    let mut used = vec![false; entries as usize];
    for (i, &expert) in routed.iter().enumerate() {
        let row = m.get(slot + i as u64 * 4);
        if expert == e {
            assert_eq!(row, 0);
            continue;
        }
        assert!(
            row >= offsets[expert as usize]
                && row < offsets[expert as usize] + counts[expert as usize]
        );
        assert!(!used[row as usize]);
        used[row as usize] = true;
        assert_eq!(m.get(src + u64::from(row) * 4), i as u32);
    }
    if !sharing {
        for i in 0..=e {
            assert_eq!(m.get(DEVICE + cl.flags + u64::from(i) * 4), 0);
        }
    }
    let calls = m.calls;
    m.calls = 0;
    m.fail = 7;
    assert_eq!(
        compose_rows(&input, &rows, |op| emit(&mut m, op)),
        Err(Error::Engine)
    );
    assert_eq!(m.calls, 7);
    assert!(calls > 70);
}
#[test]
fn device_rows_stable_tiers_bounds_and_guarded_placement() {
    let counts: Vec<_> = (0..32).map(|i| [0, 1, 2, 8, 9, 3, 5, 1][i % 8]).collect();
    let places: Vec<_> = (0..32).map(|i| [0, 1, 1, 2, 1][i % 5]).collect();
    compare_rows(&counts, &places, |n| (n + 1) / 2, true, true);
    compare_rows(&counts, &places, |n| n, false, true);
    compare_rows(&counts, &places, |_| 0, true, false);
    compare_rows(&[0; 32], &[1; 32], |_| 0, true, false);
    compare_rows(&[8; 512], &[1; 512], |n| n, true, true);
    // One long-count Expert stresses scan's carried tile backing beyond8*E.
    let mut long = vec![0; 512];
    long[0] = 8192;
    compare_rows(&long, &[0; 512], |_| 0, true, false);
}

#[test]
fn published_join_targets_drive_original_count_and_rows() {
    let e = 8;
    let ids = [7, 1, 4, 7, 2, 1, 0, 7, 4, 2, 7, 0];
    let l = rows_layout(e, ids.len() as u32).unwrap();
    let mut m = Machine {
        host: vec![0; l.host_bytes as usize / 4 + ids.len() * 2],
        device: vec![99; l.device_bytes as usize / 4 + ids.len() + e as usize + 1],
        counts: vec![99; e as usize],
        calls: 0,
        fail: 0,
    };
    seed_choice(e, ids.len() as u32, 6, &mut m.host).unwrap();
    seed_rows(e, ids.len() as u32, &mut m.host).unwrap();
    // All three policy targets, including unused Experts. No host recount.
    m.host[l.tiers as usize / 4..l.tiers as usize / 4 + e as usize]
        .copy_from_slice(&[0, 2, 1, 2, 0, 1, 2, 1]);
    let input = ChoiceInput {
        experts: e,
        entries: ids.len() as u32,
        cpu_patches: 0,
        gpu_patches: 0,
        host: HOST,
        device: DEVICE,
        counts: COUNTS,
        roles: [0, 1, 2, 3, 4, 5, 6],
    };
    let rows = RowsInput {
        ids: HOST + l.host_bytes,
        src: HOST + l.host_bytes + ids.len() as u64 * 4,
        slot: DEVICE + l.device_bytes,
        bounds: DEVICE + l.device_bytes + ids.len() as u64 * 4,
        rows: 6,
        top_k: 2,
        place_role: 7,
        choice: 0,
    };
    for (i, &key) in ids.iter().enumerate() {
        m.put(rows.ids + i as u64 * 4, key);
    }
    compose_join_rows(&input, &rows, |op| emit(&mut m, op)).unwrap();
    assert_eq!(m.counts, [2, 2, 2, 0, 2, 0, 0, 4]);
    let order = DEVICE + l.order;
    assert_eq!(
        (0..e + 3)
            .map(|i| m.get(order + i as u64 * 4))
            .collect::<Vec<_>>(),
        [0, 4, 2, 7, 1, 8, 8, 8, 5, 4, 10]
    );
    assert_eq!(
        (0..e + 1)
            .map(|i| m.get(rows.bounds + i as u64 * 4))
            .collect::<Vec<_>>(),
        [0, 2, 4, 6, 10, 12, 12, 12, 12]
    );
    let mut seen = [false; 12];
    for (pair, &key) in ids.iter().enumerate() {
        let slot = m.get(rows.slot + pair as u64 * 4) as usize;
        assert!(!seen[slot]);
        seen[slot] = true;
        assert_eq!(m.get(rows.src + slot as u64 * 4), (pair / 2) as u32);
        let (first, end) = match key {
            0 => (0, 2),
            4 => (2, 4),
            2 => (4, 6),
            7 => (6, 10),
            1 => (10, 12),
            _ => unreachable!(),
        };
        assert!((first..end).contains(&slot));
    }
    m.calls = 0;
    m.fail = 2;
    assert_eq!(
        compose_join_rows(&input, &rows, |op| emit(&mut m, op)),
        Err(Error::Engine)
    );
    assert_eq!(m.calls, 2);
}
