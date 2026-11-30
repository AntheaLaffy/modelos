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
