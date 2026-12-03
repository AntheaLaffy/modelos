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
//! `source` owns requests, the reader, seed and RAM tier; `resident` borrows
//! the activation's filled slot projection. `resources::Op` carries the
//! corresponding `Producer` and `Release` dependencies.
use crate::memory::tier::Sizing;
use crate::memory::ObjectId;
use crate::resources::Tier;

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

/// The expert geometry C7 reserves and passes to C6 with its original pins.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertRequirements {
    pub staging: u32,
    /// Addressable span; C6's clock owns usable slots, including partial tails.
    pub slots: u32,
    pub sizing: Sizing,
    pub(crate) backings: [Backing; POOL_BACKINGS],
    pub(crate) len: usize,
}

/// One RAM chunk per pool chunk, plus the tables' own backing.
pub const POOL_BACKINGS: usize = crate::memory::tier::POOL_CHUNKS + 1;

impl ExpertRequirements {
    pub fn backings(&self) -> &[Backing] {
        &self.backings[..self.len]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pool_publishes_its_real_chunk_floor_tables_and_capacity() {
        let sizing = Sizing { blobs: [4096; crate::memory::tier::MAX_LAYERS], layers: 4, experts: 8, minimum_slots: 16 };
        for (room, slots, chunks) in [(0, 16, 1), (600 * (4096 + 4096), 600, 3)] {
            let pool = ExpertRequirements::new(6, &sizing, room, None).unwrap();
            let req = &pool;
            assert_eq!((req.slots, req.staging), (slots, 6));
            assert_eq!(req.backings().len(), chunks + 1);
            assert_eq!(req.backings[..chunks].iter().map(|b| b.bytes).sum::<u64>(),
                u64::from(slots) * (4096 + 4096));
            assert!(req.backings[..chunks].iter().all(|b|
                b.tier == Tier::Ram && b.alignment == 2 << 20 && b.object.is_none()));
            let tables = req.backings().last().unwrap();
            assert!(tables.bytes > 0 && tables.bytes % 4096 == 0);
            assert_eq!(tables.alignment, 4096);
        }
        assert_eq!(ExpertRequirements::new(1, &Sizing { blobs: [0; crate::memory::tier::MAX_LAYERS], ..sizing }, 0, None),
            Err(crate::Error::Invalid));
    }
}

pub mod source;
pub mod resident;
