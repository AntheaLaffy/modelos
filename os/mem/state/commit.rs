// SPDX-License-Identifier: MIT
//! CPU half of versioned Commit(n_keep). The owner invokes publication only
//! after the shadow-state GPU/CPU fences; emitted tokens are never inputs here.
//! A discontinuous physical-bank write loses prefix lineage instead of
//! manufacturing a reusable prefix. No allocation, transport or device code.
pub use super::abi::Version;
use super::checkpoint::{add, mul, overlap, storage};
use core::{
    mem::size_of,
    ptr,
    sync::atomic::{fence, Ordering},
};

#[repr(C)]
#[derive(Clone, Copy)]
/// One exclusive Version publication after all actual producers have fenced.
pub struct Commit {
    /// Original destination Version, never a sampled-output record.
    pub version: *mut Version,
    /// Immutable CONSUMED input tokens for this Step.
    pub tokens: *const i32,
    /// Number of inputs computed by the Step.
    pub rows: u32,
    /// Accepted prefix of those inputs; zero preserves prior consumed history.
    pub keep: u32,
    /// Consumed position at which this append started.
    pub position: u64,
}
impl Commit {
    /// Unpublished scratch record; never passed to commit_batch until filled.
    pub const EMPTY: Self = Self {
        version: ptr::null_mut(),
        tokens: ptr::null(),
        rows: 0,
        keep: 0,
        position: 0,
    };
}
impl Version {
    /// An immutable checkpoint may only name a fenced initialized/committed
    /// bank, with its consumed-input history and a real owner epoch.
    pub fn checkpoint(&self) -> Result<Self, i32> {
        checked(self)?;
        if self.valid != 1
            || self.epoch == 0
            || (self.position == 0 && self.history != [-1, -1])
            || (self.position != 0 && self.history[1] < 0)
            || (self.position > 1 && self.history[0] < 0)
        {
            return Err(-22);
        }
        Ok(*self)
    }
}
fn checked(v: &Version) -> Result<(), i32> {
    if v.valid > 1 || v.reserved != 0 || v.history.iter().any(|&t| t < -1) {
        return Err(-22);
    }
    Ok(())
}
/// # Safety
/// version is exclusive stable owner storage. Its device state has already
/// reached the initialized-version restore fence. No live snapshot borrows it.
pub unsafe fn initialize(version: *mut Version) -> i32 {
    if storage(version, 1).is_err() {
        return -22;
    }
    let old = ptr::read(version);
    if old.epoch == u64::MAX {
        return -75;
    }
    ptr::write(
        version,
        Version {
            epoch: old.epoch + 1,
            position: 0,
            history: [-1, -1],
            valid: 1,
            reserved: 0,
        },
    );
    fence(Ordering::Release);
    0
}
/// # Safety
/// Both records are live, disjoint (or identical), and serialized by the
/// owner. The actual bank copy/restore has completed before this metadata copy.
pub unsafe fn copy_version(destination: *mut Version, source: *const Version) -> i32 {
    if storage(destination, 1).is_err() || storage(source, 1).is_err() {
        return -22;
    }
    if core::ptr::eq(destination, source) {
        return 0;
    }
    if overlap(
        destination as usize as u64,
        size_of::<Version>() as u64,
        source as usize as u64,
        size_of::<Version>() as u64,
    ) {
        return -22;
    }
    let old = ptr::read(destination);
    let from = ptr::read(source);
    if let Err(rc) = checked(&from) {
        return rc;
    }
    if old.epoch == u64::MAX {
        return -75;
    }
    ptr::write(
        destination,
        Version {
            epoch: old.epoch + 1,
            ..from
        },
    );
    fence(Ordering::Release);
    0
}
pub(super) unsafe fn validate(items: *const Commit, count: u32) -> Result<(), i32> {
    storage(items, count as u64)?;
    for i in 0..count {
        let item = ptr::read(items.add(i as usize));
        storage(item.version, 1)?;
        storage(item.tokens, item.rows as u64)?;
        if item.rows == 0 || item.keep > item.rows {
            return Err(-22);
        }
        add(item.position, item.rows as u64)?;
        let old = ptr::read(item.version);
        checked(&old)?;
        if old.epoch == u64::MAX {
            return Err(-75);
        }
        for n in 0..item.rows {
            if ptr::read(item.tokens.add(n as usize)) < 0 {
                return Err(-22);
            }
        }
        let address = item.version as usize as u64;
        let bytes = size_of::<Version>() as u64;
        if overlap(
            address,
            bytes,
            items as usize as u64,
            mul(count as u64, size_of::<Commit>() as u64)?,
        ) {
            return Err(-22);
        }
        for k in 0..count {
            let other = ptr::read(items.add(k as usize));
            if k < i && overlap(address, bytes, other.version as usize as u64, bytes) {
                return Err(-22);
            }
            if overlap(
                address,
                bytes,
                other.tokens as usize as u64,
                mul(other.rows as u64, 4)?,
            ) {
                return Err(-22);
            }
        }
    }
    Ok(())
}
/// # Safety
/// The single owner joins ALL producing GPU, native and CPU fences before
/// calling. Items/tokens are immutable and all destinations are exclusive.
/// Whole validation precedes every write. Saving a prefix additionally requires
/// valid!=0, complete positional/draft backing and its actual restore fence.
pub unsafe fn commit_batch(items: *const Commit, count: u32) -> i32 {
    if let Err(rc) = validate(items, count) {
        return rc;
    }
    for i in 0..count {
        let item = ptr::read(items.add(i as usize));
        let old = ptr::read(item.version);
        let history = match item.keep {
            0 => old.history,
            1 => [old.history[1], ptr::read(item.tokens)],
            n => [
                ptr::read(item.tokens.add(n as usize - 2)),
                ptr::read(item.tokens.add(n as usize - 1)),
            ],
        };
        ptr::write(
            item.version,
            Version {
                epoch: old.epoch + 1,
                position: item.position + item.keep as u64,
                history,
                valid: u32::from(old.valid != 0 && old.position == item.position),
                reserved: 0,
            },
        );
    }
    fence(Ordering::Release);
    0
}
