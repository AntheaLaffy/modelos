// SPDX-License-Identifier: MIT
//! Shared resource values. No allocator, placement policy or device owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Invalid,
    Capacity,
    NoSpace,
    Stale,
    Busy,
    Uncertain,
}
pub type Result<T> = core::result::Result<T, Error>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Range {
    pub address: u64,
    pub bytes: u64,
}
impl Range {
    pub(crate) const EMPTY: Self = Self {
        address: 0,
        bytes: 0,
    };
    pub(crate) fn end(self) -> Result<u64> {
        if self.bytes == 0 {
            return Err(Error::Invalid);
        }
        self.address.checked_add(self.bytes).ok_or(Error::Invalid)
    }
    /// Whether `bytes` from `address` lie wholly inside this range.
    pub(crate) fn contains(self, address: u64, bytes: u64) -> bool {
        bytes != 0
            && address >= self.address
            && address.checked_add(bytes).is_some_and(|end| {
                self.address
                    .checked_add(self.bytes)
                    .is_some_and(|stop| end <= stop)
            })
    }
    pub(crate) fn overlaps(self, other: Self) -> bool {
        self.address < other.address + other.bytes && other.address < self.address + self.bytes
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct ObjectId {
    pub namespace: u64,
    pub slot: u32,
    pub generation: u32,
}

/// Generation-checked Request identity local to its owning Instance/pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Handle {
    /// Owner-assigned Request table index.
    pub slot: u32,
    /// Nonzero, non-wrapping capability generation at this index.
    pub generation: u32,
}

pub mod table;

/// Immutable logical bytes on one read-only source device. Shared by Image
/// admission and the existing disk extent queue, not a second transport.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct SourceExtent {
    pub logical: u64,
    pub physical: u64,
    pub bytes: u64,
}

/// Placement descriptions consumed by Memory and device mechanisms.
mod placement;
pub use placement::{Kind, Location, Move, Object, Tier, TIERS};
/// One shared contract for device work and its exact completion.
mod execution;
pub use execution::{
    Completion, Device, Frame, Op, Posted, Producer, Release, Rows, Status, Ticket, Work,
};
pub use execution::{Error as ExecutionError, Result as ExecutionResult};
