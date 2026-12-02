// SPDX-License-Identifier: MIT
//! Fenced publication of consumed inputs. The owner invalidates prepared work
//! when its state changes; Version records published state without an epoch.
use super::abi::Version;
use core::{ptr, sync::atomic::{fence, Ordering}};

#[repr(C)]
#[derive(Clone, Copy)]
/// One exclusive publication after all producing devices have fenced.
pub struct Commit {
    pub version: *mut Version,
    pub tokens: *const i32,
    pub rows: u32,
    pub keep: u32,
    pub position: u64,
}
impl Commit {
    /// Greedy verification keeps matching drafts and the input at column zero.
    /// Callers supply one validated target sample per input: one more than drafts.
    pub fn accepted_prefix(drafts: &[u32], samples: &[u32]) -> u32 {
        drafts
            .iter()
            .zip(samples)
            .take_while(|(draft, sample)| draft == sample)
            .count() as u32
            + 1
    }
}
impl Version {
    /// Only a contiguous committed bank can be reused as a prefix.
    pub fn checkpoint(&self) -> Result<Self, i32> {
        if self.valid == 1 { Ok(*self) } else { Err(-22) }
    }
}
/// # Safety
/// Exclusive live Version storage; the initialization fence has completed.
pub unsafe fn initialize(version: *mut Version) -> i32 {
    ptr::write(version, Version { history: [-1, -1], valid: 1, ..Version::default() });
    fence(Ordering::Release);
    0
}
/// # Safety
/// Live records serialized by their owner. The actual bank copy has fenced.
pub unsafe fn copy_version(destination: *mut Version, source: *const Version) {
    ptr::write(destination, ptr::read(source));
    fence(Ordering::Release);
}
/// # Safety
/// The owner joined all producer fences. Items and token spans are live,
/// destinations exclusive and disjoint from inputs, and positions owner-built.
/// Validate device-returned counts/tokens for the entire batch before publishing.
pub unsafe fn commit_batch(items: *const Commit, count: u32) -> i32 {
    for i in 0..count {
        let item = &*items.add(i as usize);
        if item.keep > item.rows || (*item.version).valid > 1
            || (0..item.rows).any(|n| *item.tokens.add(n as usize) < 0)
        {
            return -22;
        }
    }
    for i in 0..count {
        let item = &*items.add(i as usize);
        let old = ptr::read(item.version);
        let history = match item.keep {
            0 => old.history,
            1 => [old.history[1], *item.tokens],
            n => [*item.tokens.add(n as usize - 2), *item.tokens.add(n as usize - 1)],
        };
        ptr::write(item.version, Version {
            position: item.position + u64::from(item.keep),
            history,
            valid: u32::from(old.valid != 0 && old.position == item.position),
            reserved: 0,
        });
    }
    fence(Ordering::Release);
    0
}
