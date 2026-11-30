// SPDX-License-Identifier: MIT
//! The actual adopted expert pool, retained in C7's charged metadata.
use super::plan::RequirementIdentity;
use crate::{
    memory::{
        tier::{POOL_CHUNK, POOL_CHUNKS},
        Object, Tier,
    },
    model::experts::{Backing, ExpertRequirements, Region, POOL_BACKINGS},
    Error, Result,
};

// Unlike the Model's immutable cold floor, these records describe the pins
// adoption actually retained. Write once before exposing the first grant.
pub(super) struct HeldExperts {
    generation: u64,
    staging: u32,
    slots: u32,
    count: usize,
    backings: [Backing; POOL_BACKINGS],
    regions: [Region; POOL_BACKINGS],
}
impl HeldExperts {
    pub(super) fn read(
        floor: ExpertRequirements<'_>,
        generation: RequirementIdentity,
        mut held: impl FnMut(usize) -> Result<Option<Object>>,
    ) -> Result<Self> {
        floor.check()?;
        let first = floor.backings.first().ok_or(Error::Invalid)?;
        let table = floor.backings.last().ok_or(Error::Invalid)?;
        let first_slots = floor.slots.min(POOL_CHUNK as u32);
        if floor.backings.len() < 2 || first_slots == 0 || first.bytes % u64::from(first_slots) != 0
        {
            return Err(Error::Invalid);
        }
        let stride = first.bytes / u64::from(first_slots);
        let mut out = Self {
            generation: generation.get(),
            staging: floor.staging,
            slots: 0,
            count: 0,
            backings: [*first; POOL_BACKINGS],
            regions: [Region {
                backing: 0,
                offset: 0,
                bytes: 0,
            }; POOL_BACKINGS],
        };
        let mut gap = false;
        for index in 0..POOL_CHUNKS {
            let Some(object) = held(index)? else {
                gap = true;
                continue;
            };
            if gap || object.bytes % stride != 0 || object.bytes / stride > POOL_CHUNK as u64 {
                return Err(Error::Stale);
            }
            let slots = u32::try_from(object.bytes / stride).map_err(|_| Error::Capacity)?;
            out.slots = out.slots.checked_add(slots).ok_or(Error::Capacity)?;
            out.append(object, first.alignment)?;
        }
        if out.slots < floor.slots {
            return Err(Error::Capacity);
        }
        // RamTier's table lives at this fixed index, after all possible
        // chunks, not after the adopted prefix. Never name a chunk as tables.
        let tables = held(POOL_CHUNKS)?.ok_or(Error::State)?;
        if tables.bytes != table.bytes {
            return Err(Error::Stale);
        }
        out.append(tables, table.alignment)?;
        out.requirements().check()?;
        Ok(out)
    }
    fn append(&mut self, object: Object, alignment: u64) -> Result<()> {
        if object.location.tier != Tier::Ram
            || object.version == 0
            || object.bytes == 0
            || object.location.address & (alignment - 1) != 0
            || self.backings[..self.count]
                .iter()
                .any(|b| b.object == Some(object.id))
        {
            return Err(Error::Stale);
        }
        self.backings[self.count] = Backing {
            tier: Tier::Ram,
            bytes: object.bytes,
            alignment,
            object: Some(object.id),
            version: object.version,
        };
        self.regions[self.count] = Region {
            backing: self.count as u32,
            offset: 0,
            bytes: object.bytes,
        };
        self.count += 1;
        Ok(())
    }
    pub(super) fn requirements(&self) -> ExpertRequirements<'_> {
        ExpertRequirements {
            generation: self.generation,
            staging: self.staging,
            slots: self.slots,
            backings: &self.backings[..self.count],
            regions: &self.regions[..self.count],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        memory::{tier::Sizing, Kind, ObjectMemory, Range},
        model::experts::PoolGeometry,
    };

    #[test]
    fn actual_adoption_names_the_fixed_table_and_larger_chunk_without_changing_the_floor() {
        let mut memory = ObjectMemory::<8, 8>::new(97);
        memory
            .add_range(
                Tier::Ram,
                Range {
                    address: 2 << 20,
                    bytes: 8 << 20,
                },
            )
            .unwrap();
        let floor = PoolGeometry::new(
            17,
            2,
            &Sizing {
                stride: 4096,
                layers: 2,
                experts: 8,
                minimum_slots: 2,
            },
            0,
        )
        .unwrap();
        let cold = floor.requirements();
        let chunk = memory
            .allocate(Kind::Program, Tier::Ram, 4 * 4096, 2 << 20)
            .unwrap();
        let tables = memory
            .allocate(Kind::Program, Tier::Ram, cold.backings[1].bytes, 4096)
            .unwrap();
        let mut held = [None; POOL_BACKINGS];
        held[0] = Some(memory.get(chunk).unwrap());
        held[POOL_CHUNKS] = Some(memory.get(tables).unwrap());
        let actual = HeldExperts::read(cold, RequirementIdentity::new(31).unwrap(), |index| {
            Ok(held[index])
        })
        .unwrap();
        let exact = actual.requirements();
        assert_eq!((exact.generation, exact.slots, exact.staging), (31, 4, 2));
        assert_eq!(exact.backings[0].object, Some(chunk));
        assert_eq!(exact.backings[0].bytes, 4 * 4096);
        assert_eq!(exact.backings[1].object, Some(tables));
        assert_eq!(
            exact.backings[1].version,
            memory.get(tables).unwrap().version
        );
        assert_eq!(exact.regions[1].bytes, cold.backings[1].bytes);
        assert_eq!(cold.slots, 2);
        assert_eq!(
            cold.generation, 17,
            "the Model geometry is not an owner epoch"
        );
        assert!(cold.backings.iter().all(|b| b.object.is_none()));
        held[POOL_CHUNKS] = None;
        assert!(matches!(
            HeldExperts::read(cold, RequirementIdentity::new(31).unwrap(), |index| Ok(
                held[index]
            )),
            Err(Error::State)
        ));
        held[POOL_CHUNKS] = Some(memory.get(tables).unwrap());
        held[1] = held[0];
        held[0] = None;
        assert!(matches!(
            HeldExperts::read(cold, RequirementIdentity::new(31).unwrap(), |index| Ok(
                held[index]
            )),
            Err(Error::Stale)
        ));
    }
}
