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
use crate::memory::{Object, ObjectId};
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
    /// backing whose extent covers it, no backing is empty, and two backings
    /// that name one Object agree on its size, tier and version (one physical
    /// backing is charged once), and an Object is stated with its version.
    pub fn check(&self) -> Result<u64> {
        let mut total = 0u64;
        for (index, backing) in self.backings.iter().enumerate() {
            if backing.bytes == 0 || !backing.alignment.is_power_of_two() {
                return Err(Error::Invalid);
            }
            // An Object and its version are stated together: one names the
            // other, and a version without an Object (or 0 with one) is a
            // half-known placement C7 would charge wrongly.
            if backing.object.is_some() != (backing.version != 0) {
                return Err(Error::Invalid);
            }
            if let Some(object) = backing.object {
                for earlier in &self.backings[..index] {
                    if earlier.object == Some(object)
                        && (earlier.bytes != backing.bytes
                            || earlier.tier != backing.tier
                            || earlier.version != backing.version)
                    {
                        return Err(Error::Invalid);
                    }
                }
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
/// The shape is the one adoption holds: each RAM chunk the pool takes (one
/// 2 MiB-aligned Object of whole slots) and the tables' own page-aligned
/// Object. One region names each backing's whole extent, so a reader that
/// wants a slot's range reads the same geometry the allocator used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolGeometry {
    generation: u64,
    staging: u32,
    slots: u32,
    backings: [Backing; POOL_BACKINGS],
    backings_len: usize,
    regions: [Region; POOL_BACKINGS],
    regions_len: usize,
    pooled: bool,
}

/// One RAM chunk per pool chunk, plus the tables' own backing.
pub const POOL_BACKINGS: usize = crate::memory::tier::POOL_CHUNKS + 1;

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
        backings: [Backing {
            tier: Tier::Ram,
            bytes: 0,
            alignment: 0,
            object: None,
            version: 0,
        }; POOL_BACKINGS],
        backings_len: 0,
        regions: [Region {
            backing: 0,
            offset: 0,
            bytes: 0,
        }; POOL_BACKINGS],
        regions_len: 0,
        pooled: false,
    };
    /// Describe the pool `sizing` adopts from `room`: the chunks it takes and
    /// its tables, as separate Objects. Nothing is allocated; the value
    /// states the shape the activation will hold.
    pub fn new(generation: u64, staging: u32, sizing: &Sizing, room: u64) -> Result<Self> {
        if generation == 0 {
            return Err(Error::Invalid);
        }
        let (backings, backings_len, regions, regions_len) = sizing.chunks_at(room)?;
        let pool = Self {
            generation,
            staging,
            slots: sizing.slots_at(room),
            backings,
            backings_len,
            regions,
            regions_len,
            pooled: true,
        };
        pool.requirements().check()?;
        Ok(pool)
    }
    /// State the Objects the pool already holds: each backing that names a
    /// chunk the tier holds takes that Object's identity and placement
    /// version, so C7 charges the real Object rather than a to-be-reserved
    /// shape. `held` is in `chunks_at` order; an unheld entry stays unnamed.
    ///
    /// An adopted pool's chunks form a prefix of the geometry, so a held
    /// chunk past an unheld one is a state this geometry cannot describe
    /// (`Stale`) rather than one to state.
    pub fn naming(mut self, held: &[Option<Object>]) -> Result<Self> {
        if self.backings_len == 0 {
            return Ok(self);
        }
        let chunks = self.backings_len - 1;
        if held[..chunks.min(held.len())]
            .iter()
            .skip_while(|entry| entry.is_some())
            .any(Option::is_some)
        {
            return Err(Error::Stale);
        }
        for (index, backing) in self.backings[..self.backings_len].iter_mut().enumerate() {
            let Some(object) = held.get(index).copied().flatten() else {
                continue;
            };
            if object.bytes != backing.bytes
                || object.location.tier != backing.tier
                || object.version == 0
            {
                return Err(Error::Stale);
            }
            backing.object = Some(object.id);
            backing.version = object.version;
        }
        Ok(self)
    }
    /// The requirement this geometry publishes. Its slices borrow this
    /// value, which the Model keeps charged for the grant's life.
    pub fn requirements(&self) -> ExpertRequirements<'_> {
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
            backings: &self.backings[..self.backings_len],
            regions: &self.regions[..self.regions_len],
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
    fn a_pool_geometry_publishes_the_chunks_and_tables_it_allocates() {
        let sizing = Sizing {
            stride: 4096,
            layers: 4,
            experts: 8,
            minimum_slots: 16,
        };
        // Room for exactly the floor: one chunk of 16 slots, no second.
        let pool = PoolGeometry::new(7, 6, &sizing, 16 * 4096).unwrap();
        let requirements = pool.requirements();
        assert_eq!((requirements.generation, requirements.slots), (7, 16));
        assert_eq!(requirements.staging, 6);
        assert_eq!(requirements.backings.len(), 2, "one chunk and the tables");
        assert_eq!(requirements.regions.len(), 2);
        let (chunk, tables) = (requirements.backings[0], requirements.backings[1]);
        assert_eq!(chunk.tier, Tier::Ram);
        assert_eq!(chunk.bytes, 16 * 4096);
        assert_eq!(chunk.alignment, 2 << 20);
        assert!(tables.bytes > 0 && tables.bytes % 4096 == 0);
        assert_eq!(tables.alignment, 4096);
        // Each region names its own backing's whole extent.
        for (index, region) in requirements.regions.iter().enumerate() {
            assert_eq!(region.backing as usize, index);
            assert_eq!(
                (region.offset, region.bytes),
                (0, requirements.backings[index].bytes)
            );
        }
        assert_eq!(requirements.check().unwrap(), chunk.bytes + tables.bytes);
        assert_eq!(requirements.bytes(Tier::Ram), chunk.bytes + tables.bytes);
        assert_eq!(requirements.bytes(Tier::Vram), 0);
    }

    #[test]
    fn room_beyond_the_floor_adds_whole_chunks_to_the_geometry() {
        let sizing = Sizing {
            stride: 4096,
            layers: 4,
            experts: 8,
            minimum_slots: 1,
        };
        let pool = PoolGeometry::new(1, 1, &sizing, 600 * 4096).unwrap();
        let requirements = pool.requirements();
        assert_eq!(requirements.slots, 600);
        assert_eq!(
            requirements.backings.len(),
            4,
            "256 + 256 + 88, then tables"
        );
        assert_eq!(requirements.backings[0].bytes, 256 * 4096);
        assert_eq!(requirements.backings[1].bytes, 256 * 4096);
        assert_eq!(requirements.backings[2].bytes, 88 * 4096);
        // Each chunk's range names its own backing, never a shared one.
        for (index, region) in requirements.regions.iter().enumerate() {
            assert_eq!(region.backing as usize, index);
            assert_eq!(region.bytes, requirements.backings[index].bytes);
        }
        requirements.check().unwrap();
    }

    #[test]
    fn a_named_backing_carries_the_pools_held_object_and_version() {
        let sizing = Sizing {
            stride: 4096,
            layers: 4,
            experts: 8,
            minimum_slots: 1,
        };
        let pool = PoolGeometry::new(1, 1, &sizing, 512 * 4096).unwrap();
        let id = ObjectId {
            namespace: 7,
            slot: 3,
            generation: 2,
        };
        let mut held = [None; super::POOL_BACKINGS];
        let first = pool.requirements().backings[0];
        held[0] = Some(Object {
            id,
            kind: crate::resources::Kind::Tensor,
            bytes: first.bytes,
            location: crate::resources::Location {
                tier: first.tier,
                address: 0x1000,
            },
            version: 41,
        });
        let named = pool.naming(&held).unwrap();
        let requirements = named.requirements();
        assert_eq!(requirements.backings[0].object, Some(id));
        assert_eq!(requirements.backings[0].version, 41);
        // An unheld chunk stays unnamed rather than borrowing its neighbour's
        // identity.
        assert_eq!(requirements.backings[1].object, None);
        assert_eq!(requirements.backings[1].version, 0);
        // A pool holding fewer chunks than the geometry names (after a
        // shrink) names the prefix it holds and leaves the rest to be
        // reserved, so C7 asks room for exactly those.
        let fewer = [held[0], None, None, None];
        let shorter = pool.naming(&fewer).unwrap();
        let named = shorter.requirements();
        assert_eq!(named.backings[0].object, Some(id));
        assert!(named.backings[1..].iter().all(|b| b.object.is_none()));
        // A hole before a held chunk is a state no adopted pool has.
        let mut gap = [None; super::POOL_BACKINGS];
        gap[1] = held[0];
        assert_eq!(pool.naming(&gap).unwrap_err(), Error::Stale);
        // A held Object of another size is a stale pool, not a new one.
        held[0] = Some(crate::memory::Object {
            bytes: first.bytes + 4096,
            ..held[0].unwrap()
        });
        assert_eq!(pool.naming(&held).unwrap_err(), Error::Stale);
        let mut zero = held[0].unwrap();
        zero.bytes = first.bytes;
        zero.version = 0;
        held[0] = Some(zero);
        assert_eq!(pool.naming(&held).unwrap_err(), Error::Stale);
    }
    #[test]
    fn one_object_named_at_two_extents_is_refused() {
        let sizing = Sizing {
            stride: 4096,
            layers: 4,
            experts: 8,
            minimum_slots: 1,
        };
        let pool = PoolGeometry::new(1, 1, &sizing, 300 * 4096).unwrap();
        let id = ObjectId {
            namespace: 7,
            slot: 3,
            generation: 2,
        };
        // Chunk 0 is 256 slots, chunk 1 the remaining 44.
        let bytes = pool.requirements().backings[0].bytes;
        assert_ne!(bytes, pool.requirements().backings[1].bytes);
        let mut held = [None; super::POOL_BACKINGS];
        for entry in held.iter_mut().take(2) {
            *entry = Some(Object {
                id,
                kind: crate::resources::Kind::Tensor,
                bytes,
                location: crate::resources::Location {
                    tier: Tier::Ram,
                    address: 0x1000,
                },
                version: 9,
            });
        }
        assert_eq!(
            pool.naming(&held).unwrap_err(),
            Error::Stale,
            "one Object cannot stand for two chunk extents"
        );
        // An Object without its version, or a version without an Object,
        // is a half-known placement.
        let one = [Backing {
            tier: Tier::Ram,
            bytes,
            alignment: 4096,
            object: Some(id),
            version: 0,
        }];
        assert_eq!(
            ExpertRequirements {
                generation: 1,
                staging: 1,
                slots: 300,
                backings: &one,
                regions: &[],
            }
            .check()
            .unwrap_err(),
            Error::Invalid
        );
        let version_only = [Backing {
            object: None,
            version: 9,
            ..one[0]
        }];
        assert_eq!(
            ExpertRequirements {
                backings: &version_only,
                ..ExpertRequirements {
                    generation: 1,
                    staging: 1,
                    slots: 300,
                    backings: &one,
                    regions: &[],
                }
            }
            .check()
            .unwrap_err(),
            Error::Invalid
        );
        // And a hand-built requirement that states it twice is refused too.
        let two = [
            Backing {
                tier: Tier::Ram,
                bytes,
                alignment: 4096,
                object: Some(id),
                version: 9,
            },
            Backing {
                tier: Tier::Ram,
                bytes: bytes - 4096,
                alignment: 4096,
                object: Some(id),
                version: 9,
            },
        ];
        let requirements = ExpertRequirements {
            generation: 1,
            staging: 1,
            slots: 300,
            backings: &two,
            regions: &[],
        };
        assert_eq!(requirements.check().unwrap_err(), Error::Invalid);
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
        assert_eq!(
            PoolGeometry::new(1, 1, &sizing, 1 << 20),
            Err(Error::Invalid)
        );
        let sizing = Sizing {
            stride: 4096,
            layers: 1,
            experts: 1,
            minimum_slots: 1,
        };
        assert_eq!(
            PoolGeometry::new(0, 1, &sizing, 1 << 20),
            Err(Error::Invalid)
        );
        // No room still gives the one-slot floor, never an empty pool.
        assert_eq!(
            PoolGeometry::new(1, 1, &sizing, 0)
                .unwrap()
                .requirements()
                .slots,
            1
        );
    }
}
