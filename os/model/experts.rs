// SPDX-License-Identifier: MIT
//! The C6 expert seam: the dependency a worker publishes and the requirement
//! C7 charges.
//!
//! An Expert's bytes come from one of three sources: a resident VRAM slot, a
//! RAM pool slot the GPU can map (Probe), or a CPU worker that reads it and
//! computes (Strata F1/F4). Whichever it is, it is a memory object with a
//! lease, a producer signal and a consumer release. These are the values
//! those three carry across the recorded Program.
//!
//! Nothing here selects a strategy, allocates a slot, posts a copy or
//! executes work. `memory::tier` owns pool slots; `resources::Op` carries
//! `Producer` and `Release`. This module is the value seam between them.
use crate::memory::tier::Sizing;
use crate::memory::ObjectId;
use crate::resources::{Producer, Release, Rows, Tier};
use crate::Result;

/// What a worker publishes so the GPU consumer in the same Program can
/// acquire it: exactly the dependency fields of `Op::Cpu`, plus the rows it
/// covered. Recording this is C2's job; interpreting it is C3's.
#[derive(Clone, Copy, Debug)]
pub struct ReadyDependency {
    pub producer: Producer,
    pub release: Release,
    pub rows: Rows,
}

/// One physical backing, charged once even when named more than once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Backing {
    pub tier: Tier,
    /// Bytes this backing holds once.
    pub bytes: u64,
    pub alignment: u64,
    /// The already charged Object, when the activation holds one; `None`
    /// for a requirement still to be reserved.
    pub object: Option<ObjectId>,
}

/// The expert geometry C7 charges before activation. C6 retains the actual
/// pool pins and owns assignment, victims, I/O and release.
///
/// `backings` is small and fixed (the pool's RAM and VRAM extents plus the
/// tables), so a slice keeps it copyable without an allocator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertRequirements<'a> {
    /// Staging slots the admitted shape may use (`staging_cap`).
    pub staging: u32,
    /// Pool slots the admitted shape may hold.
    pub slots: u32,
    /// Per-tier physical backings, each with any already charged Object.
    pub backings: &'a [Backing],
}

/// One pool's published geometry, owned so an admitted Model can keep it in
/// its charged frame and lend the requirement out for the grant's life.
///
/// The shape is the one adoption holds: each RAM chunk the pool takes (one
/// 2 MiB-aligned Object of whole slots) and the tables' own page-aligned
/// Object. C7 charges the same whole extents the allocator holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolGeometry {
    staging: u32,
    slots: u32,
    backings: [Backing; POOL_BACKINGS],
    len: usize,
}

/// One RAM chunk per pool chunk, plus the tables' own backing.
pub const POOL_BACKINGS: usize = crate::memory::tier::POOL_CHUNKS + 1;

impl PoolGeometry {
    /// The requirement an Image without an expert pool publishes.
    pub const NONE: Self = Self {
        staging: 0,
        slots: 0,
        backings: [Backing {
            tier: Tier::Ram,
            bytes: 0,
            alignment: 0,
            object: None,
        }; POOL_BACKINGS],
        len: 0,
    };
    /// Describe the pool `sizing` adopts from `room`: the chunks it takes and
    /// its tables, as separate Objects. Nothing is allocated; the value
    /// states the shape the activation will hold.
    pub fn new(staging: u32, sizing: &Sizing, room: u64) -> Result<Self> {
        let (backings, len) = sizing.chunks_at(room)?;
        Ok(Self {
            staging,
            slots: sizing.slots_at(room),
            backings,
            len,
        })
    }
    /// The requirement this geometry publishes. Its slices borrow this
    /// value, which the Model keeps charged for the grant's life.
    pub fn requirements(&self) -> ExpertRequirements<'_> {
        ExpertRequirements {
            staging: self.staging,
            slots: self.slots,
            backings: &self.backings[..self.len],
        }
    }
    /// Whether this geometry describes a pool at all.
    pub const fn is_pooled(&self) -> bool {
        self.len != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pool_publishes_its_real_chunk_floor_tables_and_capacity() {
        let sizing = Sizing { stride: 4096, layers: 4, experts: 8, minimum_slots: 16 };
        for (room, slots, chunks) in [(0, 16, 1), (600 * 4096, 600, 3)] {
            let pool = PoolGeometry::new(6, &sizing, room).unwrap();
            let req = pool.requirements();
            assert_eq!((req.slots, req.staging), (slots, 6));
            assert_eq!(req.backings.len(), chunks + 1);
            assert_eq!(req.backings[..chunks].iter().map(|b| b.bytes).sum::<u64>(),
                u64::from(slots) * 4096);
            assert!(req.backings[..chunks].iter().all(|b|
                b.tier == Tier::Ram && b.alignment == 2 << 20 && b.object.is_none()));
            let tables = req.backings.last().unwrap();
            assert!(tables.bytes > 0 && tables.bytes % 4096 == 0);
            assert_eq!(tables.alignment, 4096);
        }
        assert!(!PoolGeometry::NONE.is_pooled());
        assert!(PoolGeometry::NONE.requirements().backings.is_empty());
        assert_eq!(PoolGeometry::new(1, &Sizing { stride: 0, ..sizing }, 0),
            Err(crate::Error::Invalid));
        assert_eq!(Sizing { minimum_slots: u32::MAX, ..sizing }.slots(),
            crate::memory::tier::MAX_POOL as u32);
    }
}
