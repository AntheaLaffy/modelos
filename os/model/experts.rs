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
use crate::{Error, Result};

/// What a worker publishes so the GPU consumer in the same Program can
/// acquire it: exactly the dependency fields of `Op::Cpu`, plus the rows it
/// covered. Recording this is C2's job; interpreting it is C3's.
#[derive(Clone, Copy, Debug)]
pub struct ReadyDependency {
    pub producer: Producer,
    pub release: Release,
    pub rows: Rows,
}

impl ReadyDependency {
    /// A dependency with no producer (the fill starts at Step open) that
    /// publishes `release` when done: the shape a pre-Stage source has.
    pub const fn publishing(release: Release, rows: Rows) -> Self {
        Self {
            producer: Producer::NONE,
            release,
            rows,
        }
    }
    pub fn is_none(&self) -> bool {
        self.producer.is_none() && self.release.is_none()
    }
}

/// One physical backing and the logical regions that share it. A backing is
/// charged once; regions on it differ by offset, so a pool that maps one
/// extent twice does not pay for it twice (`docs/design.md`: "Logical regions
/// that share a backing identify their respective ranges").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Backing {
    pub tier: Tier,
    /// Bytes this backing holds once.
    pub bytes: u64,
    pub alignment: u64,
    /// The already charged Object, when the activation holds one; `None`
    /// for a requirement still to be reserved.
    pub object: Option<ObjectId>,
    /// The Object placement version the requirement was measured against.
    pub version: u64,
}

/// A logical expert region: one Image-declared area placed on a backing.
/// `offset` is into the backing, so several regions may name the same one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub backing: u32,
    pub offset: u64,
    pub bytes: u64,
}

/// The requirement C6 publishes to C7 before activation: a generation, the
/// admitted shape's staging slot count, and allocation asks by tier. It is a
/// value, not a reservation; C7 answers with the same generation's granted
/// capacity and C6 keeps assignment, victims, I/O and release.
///
/// `backings` is small and fixed (the pool's RAM and VRAM extents plus the
/// tables), so a slice keeps it copyable without an allocator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertRequirements<'a> {
    /// Requirement generation; a grant is usable only at this generation.
    pub generation: u64,
    /// Staging slots the admitted shape may use (`staging_cap`).
    pub staging: u32,
    /// Pool slots the admitted shape may hold.
    pub slots: u32,
    /// Per-tier physical backings, each with any already charged Object.
    pub backings: &'a [Backing],
    /// Logical regions and the backing offsets they occupy.
    pub regions: &'a [Region],
}

impl Default for ExpertRequirements<'static> {
    /// No expert demand and no backing, at generation 0: the value an Image
    /// without an expert pool publishes.
    fn default() -> Self {
        Self {
            generation: 0,
            staging: 0,
            slots: 0,
            backings: &[],
            regions: &[],
        }
    }
}
impl<'a> ExpertRequirements<'a> {
    /// Bytes requested per tier, counting each shared backing once.
    pub fn bytes(&self, tier: Tier) -> u64 {
        self.backings
            .iter()
            .filter(|b| b.tier == tier)
            .map(|b| b.bytes)
            .sum()
    }
    /// The geometry check C6 makes before publishing: every region names a
    /// backing whose extent covers it, and no backing is empty.
    pub fn check(&self) -> Result<u64> {
        let mut total = 0u64;
        for backing in self.backings {
            if backing.bytes == 0 || !backing.alignment.is_power_of_two() {
                return Err(Error::Invalid);
            }
            total = total.checked_add(backing.bytes).ok_or(Error::Capacity)?;
        }
        for region in self.regions {
            let Some(backing) = self.backings.get(region.backing as usize) else {
                return Err(Error::Invalid);
            };
            let end = region
                .offset
                .checked_add(region.bytes)
                .ok_or(Error::Capacity)?;
            if region.bytes == 0 || end > backing.bytes {
                return Err(Error::Capacity);
            }
        }
        Ok(total)
    }
}

/// One pool's published geometry, owned so an admitted Model can keep it in
/// its charged frame and lend the requirement out for the grant's life.
///
/// The pool is one RAM backing: the slot blobs, then the key/clock/usage
/// tables. Both ranges name that backing, so C7 charges it once and still
/// sees each range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolGeometry {
    generation: u64,
    staging: u32,
    slots: u32,
    /// `backing[0]` when `pooled`, the empty value otherwise.
    backing: Backing,
    regions: [Region; 2],
    pooled: bool,
}

impl Default for PoolGeometry {
    fn default() -> Self {
        Self::NONE
    }
}

impl PoolGeometry {
    /// The requirement an Image without an expert pool publishes.
    pub const NONE: Self = Self {
        generation: 0,
        staging: 0,
        slots: 0,
        backing: Backing {
            tier: Tier::Ram,
            bytes: 0,
            alignment: 0,
            object: None,
            version: 0,
        },
        regions: [
            Region {
                backing: 0,
                offset: 0,
                bytes: 0,
            },
            Region {
                backing: 0,
                offset: 0,
                bytes: 0,
            },
        ],
        pooled: false,
    };
    /// Describe the pool `sizing` adopts at `generation`: its slot blobs and
    /// its tables, one backing, two ranges. Nothing is allocated; the value
    /// states what the activation will take.
    pub fn new(generation: u64, staging: u32, sizing: &Sizing) -> Result<Self> {
        if generation == 0 {
            return Err(Error::Invalid);
        }
        let (backing, regions) = sizing.backing_and_regions()?;
        let pool = Self {
            generation,
            staging,
            slots: sizing.slots(),
            backing,
            regions,
            pooled: true,
        };
        pool.requirements().check()?;
        Ok(pool)
    }
    /// The requirement this geometry publishes. Its slices borrow this
    /// value, which the Model keeps charged for the grant's life.
    pub const fn requirements(&self) -> ExpertRequirements<'_> {
        if !self.pooled {
            return ExpertRequirements {
                generation: self.generation,
                staging: self.staging,
                slots: self.slots,
                backings: &[],
                regions: &[],
            };
        }
        ExpertRequirements {
            generation: self.generation,
            staging: self.staging,
            slots: self.slots,
            backings: core::slice::from_ref(&self.backing),
            regions: &self.regions,
        }
    }
    /// Whether this geometry describes a pool at all.
    pub const fn is_pooled(&self) -> bool {
        self.pooled
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::tier::Sizing;

    #[test]
    fn a_pool_geometry_publishes_one_backing_and_its_two_ranges() {
        let sizing = Sizing {
            stride: 4096,
            layers: 4,
            experts: 8,
            minimum_slots: 16,
        };
        let pool = PoolGeometry::new(7, 6, &sizing).unwrap();
        let requirements = pool.requirements();
        assert_eq!((requirements.generation, requirements.slots), (7, 16));
        assert_eq!(requirements.staging, 6);
        assert_eq!(requirements.backings.len(), 1);
        assert_eq!(requirements.regions.len(), 2);
        // Each range sits inside the one backing and they meet, not overlap.
        let backing = requirements.backings[0];
        let (blobs, tables) = (requirements.regions[0], requirements.regions[1]);
        assert_eq!((blobs.offset, tables.offset), (0, blobs.bytes));
        assert_eq!(blobs.bytes + tables.bytes, backing.bytes);
        assert_eq!(requirements.check().unwrap(), backing.bytes);
        assert_eq!(requirements.bytes(Tier::Ram), backing.bytes);
        assert_eq!(requirements.bytes(Tier::Vram), 0);
    }

    #[test]
    fn an_image_without_a_pool_publishes_the_empty_requirement() {
        let requirements = PoolGeometry::NONE.requirements();
        assert!(!PoolGeometry::NONE.is_pooled());
        assert_eq!(
            (
                requirements.generation,
                requirements.staging,
                requirements.slots
            ),
            (0, 0, 0)
        );
        assert!(requirements.backings.is_empty());
        assert!(requirements.regions.is_empty());
        assert_eq!(requirements.check().unwrap(), 0);
    }

    #[test]
    fn absent_geometry_is_refused_rather_than_published() {
        let sizing = Sizing {
            stride: 0,
            layers: 1,
            experts: 1,
            minimum_slots: 1,
        };
        assert_eq!(PoolGeometry::new(1, 1, &sizing), Err(Error::Invalid));
        let sizing = Sizing {
            stride: 4096,
            layers: 1,
            experts: 1,
            minimum_slots: 1,
        };
        assert_eq!(PoolGeometry::new(0, 1, &sizing), Err(Error::Invalid));
    }
}
