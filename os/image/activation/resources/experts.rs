// SPDX-License-Identifier: MIT
//! The actual adopted expert pool, retained in C7's charged metadata.
use crate::{
    memory::{
        tier::{POOL_CHUNK, POOL_CHUNKS},
        Object, Tier,
    },
    model::experts::{Backing, ExpertRequirements, POOL_BACKINGS},
    Result,
};

// Unlike the Model's immutable cold floor, these records describe the pins
// adoption actually retained. Write once before exposing the first grant.
pub(super) struct HeldExperts {
    staging: u32,
    slots: u32,
    count: usize,
    backings: [Backing; POOL_BACKINGS],
}
impl HeldExperts {
    pub(super) fn read(
        floor: ExpertRequirements<'_>,
        mut held: impl FnMut(usize) -> Result<Option<Object>>,
    ) -> Result<Self> {
        let first = &floor.backings[0];
        let table = floor.backings.last().unwrap();
        let first_slots = floor.slots.min(POOL_CHUNK as u32);
        let stride = first.bytes / u64::from(first_slots);
        let mut out = Self {
            staging: floor.staging,
            slots: 0,
            count: 0,
            backings: [*first; POOL_BACKINGS],
        };
        for index in 0..POOL_CHUNKS {
            let Some(object) = held(index)? else { break };
            out.slots += (object.bytes / stride) as u32;
            out.append(object, first.alignment);
        }
        // RamTier's table lives at this fixed index, after all possible
        // chunks, not after the adopted prefix. Never name a chunk as tables.
        let tables = held(POOL_CHUNKS)?.unwrap();
        out.append(tables, table.alignment);
        Ok(out)
    }
    fn append(&mut self, object: Object, alignment: u64) {
        self.backings[self.count] = Backing {
            tier: Tier::Ram,
            bytes: object.bytes,
            alignment,
            object: Some(object.id),
        };
        self.count += 1;
    }
    pub(super) fn requirements(&self) -> ExpertRequirements<'_> {
        ExpertRequirements {
            staging: self.staging,
            slots: self.slots,
            backings: &self.backings[..self.count],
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
            2,
            &Sizing {
                blobs: [4096; crate::memory::tier::MAX_LAYERS],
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
        let actual = HeldExperts::read(cold, |index| {
            Ok(held[index])
        })
        .unwrap();
        let exact = actual.requirements();
        assert_eq!((exact.slots, exact.staging), (4, 2));
        assert_eq!(exact.backings[0].object, Some(chunk));
        assert_eq!(exact.backings[0].bytes, 4 * 4096);
        assert_eq!(exact.backings[1].object, Some(tables));
        assert_eq!(exact.backings[1].bytes, cold.backings[1].bytes);
        assert_eq!(cold.slots, 2);
        assert!(cold.backings.iter().all(|b| b.object.is_none()));
    }
}
