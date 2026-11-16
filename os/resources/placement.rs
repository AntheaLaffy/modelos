// SPDX-License-Identifier: MIT
//! Shared placement descriptions, not an allocator or transaction owner.
use super::ObjectId;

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
}
impl Move {
    /// Only OS mechanisms construct a plan after retaining its backing. The
    /// Memory transaction still validates its exact pending Object/version.
    pub(crate) fn reserved(object: Object, destination: Location) -> Self {
        Self { object, destination }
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

