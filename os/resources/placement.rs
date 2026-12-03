// SPDX-License-Identifier: MIT
//! Shared placement descriptions, not an allocator or transaction owner.
use super::{ObjectId, Producer, Release};
use core::sync::atomic::{AtomicU32, Ordering};

/// Backing tier of the current Object placement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Tier {
    Ram = 0,
    Vram = 1,
    Disk = 2,
}
/// Number of physical backing tiers the Memory allocator accounts for.
pub const TIERS: usize = 3;
/// Logical allocation role, independent of its tier or device address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Kind {
    Tensor,
    KvBlock,
    Expert,
    Gradient,
    Program,
}
/// Physical or disk byte address within one backing tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Location {
    pub tier: Tier,
    pub address: u64,
}
/// A versioned placement description; possession alone grants no lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Object {
    pub id: ObjectId,
    pub kind: Kind,
    pub bytes: u64,
    pub location: Location,
    pub version: u64,
}
/// Copy/rebind is done by core/hw, not this metadata layer. A plan keeps BOTH
/// ranges owned until copying and GPU mapping updates are fenced. It is not Copy.
#[derive(Debug)]
pub struct Move {
    object: Object,
    destination: Location,
    producer: Producer,
    release: Release,
    list: (u64, AtomicU32),
}
impl Move {
    /// A stand-in with no backing, for a node slot a Step may not fill: the
    /// array a Step is built from is fixed-length, and only the first
    /// `len` entries reach it. Never posted, never drained.
    pub const EMPTY: Move = Move {
        object: Object {
            id: ObjectId {
                namespace: 0,
                slot: 0,
            },
            kind: Kind::Tensor,
            location: Location {
                tier: Tier::Ram,
                address: 0,
            },
            bytes: 0,
            version: 0,
        },
        destination: Location {
            tier: Tier::Ram,
            address: 0,
        },
        producer: Producer::NONE,
        release: Release::NONE,
        list: (0, AtomicU32::new(0)),
    };
    /// Only OS mechanisms construct a plan after retaining its backing. The
    /// Memory transaction still validates its exact pending Object/version.
    pub(crate) fn reserved(object: Object, destination: Location) -> Self {
        Self {
            object,
            destination,
            producer: Producer::NONE,
            release: Release::NONE,
            list: (0, AtomicU32::new(0)),
        }
    }
    /// Declared at recording: the copy posts once `producer` has reached its
    /// value, and publishes `release` when it completes.
    pub fn gated(mut self, producer: Producer, release: Release) -> Self {
        self.producer = producer;
        self.release = release;
        self
    }
    /// Declared at recording: exactly `count` operands at `list` (a CPU
    /// address). The producer writes operands and length before publishing.
    /// GPU Moves use this list; object/destination retain the Memory plan.
    pub fn listed(mut self, list: u64, count: u32) -> Self {
        self.list = (list, AtomicU32::new(count));
        self
    }
    /// The sole producer updates the length while no COPY reads the list,
    /// before publishing this Move's producer flag.
    pub fn set_list_len(&self, count: u32) {
        self.list.1.store(count, Ordering::Relaxed);
    }
    /// The producer-selected CPU operand list and its current length.
    pub fn list(&self) -> (u64, u32) {
        (self.list.0, self.list.1.load(Ordering::Relaxed))
    }
    pub(crate) fn flags(&self) -> (Producer, Release) {
        (self.producer, self.release)
    }
    /// Original retained Object/version described by this token.
    pub fn object(&self) -> Object {
        self.object
    }
    /// Reserved destination, not a publication or proof of copied bytes.
    pub fn destination(&self) -> Location {
        self.destination
    }
}
