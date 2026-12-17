// SPDX-License-Identifier: MIT
//! Host-test construction of the retained table from its original residents.
use super::{Retained, Resident};
use alloc::vec::Vec;
impl Retained {
    pub(crate) fn evicted_fixture(mut slots: Vec<Resident>) -> Self {
        for owner in &mut slots {
            owner.unbound = owner.channel.is_none();
        }
        Self { slots, claims: Vec::new(), ram_shares: Vec::new(), faults: Default::default() }
    }
}
mod vram_footprint_tests {
    use super::super::native_vram_claim;
    use crate::engine::policy::budget::{self, Claim, Measured};
    use crate::image::activation::resources::owner::held_vram;
    use crate::memory::{self, Kind, Range, Tier};
    #[test]
    fn native_share_counts_fixed_code_and_split_local_objects_before_dividing_room() {
        const MIB: u64 = 1 << 20;
        let mut memory = memory::ObjectMemory::<32, 64>::new(615);
        for tier in [Tier::Ram, Tier::Vram] {
            memory
                .add_range(
                    tier,
                    Range {
                        address: 2 * MIB,
                        bytes: 64 * MIB,
                    },
                )
                .unwrap();
        }
        let weights = memory
            .allocate(Kind::Tensor, Tier::Vram, 16 * MIB, 2 * MIB)
            .unwrap();
        let rotary = memory
            .allocate(Kind::Tensor, Tier::Vram, 2 * MIB, 2 * MIB)
            .unwrap();
        let code = memory
            .allocate(Kind::Program, Tier::Vram, 2 * MIB, 2 * MIB)
            .unwrap();
        let local_a = memory
            .allocate(Kind::Program, Tier::Vram, 2 * MIB, 2 * MIB)
            .unwrap();
        let local_b = memory
            .allocate(Kind::Program, Tier::Vram, 2 * MIB, 2 * MIB)
            .unwrap();
        let kv_a = memory
            .allocate(Kind::KvBlock, Tier::Vram, 4 * MIB, 2 * MIB)
            .unwrap();
        let kv_b = memory
            .allocate(Kind::KvBlock, Tier::Vram, 4 * MIB, 2 * MIB)
            .unwrap();
        let metadata = memory
            .allocate(Kind::Program, Tier::Ram, 2 * MIB, 2 * MIB)
            .unwrap();
        // Original Resources format slots: local at1, first KV at4,
        // additional KV after MAPS, and additional locals after all KV slots.
        let maps = crate::model::activation::RESOURCE_MAPS;
        let mut slots = [None;
            crate::model::activation::RESOURCE_MAPS
                + memory::state::kv::KV_EXTENTS
                + crate::model::activation::LOCAL_EXTENTS
                - 1];
        slots[0] = Some(metadata);
        slots[1] = Some(local_a);
        slots[2] = Some(code); // Alias already present in the upstream mappings.
        slots[4] = Some(kv_a);
        slots[maps + 1] = Some(kv_b);
        slots[maps + memory::state::kv::KV_EXTENTS] = Some(local_b);
        let before = (
            memory.stats(Tier::Vram),
            memory.stats(Tier::Ram),
            memory.occupancy(),
        );
        let resident = held_vram(
            &memory,
            [weights, rotary, code, weights, metadata].into_iter()
                .chain(slots.into_iter().flatten().filter(|id| *id != kv_a && *id != kv_b)),
        );
        assert_eq!(
            resident,
            24 * MIB,
            "count both local extents and code/rotary, deduplicate aliases, exclude KV/RAM"
        );
        let measured = Measured {
            requests: 100,
            resident_ns: 1_000_000,
            wake_ns: 10_000,
            vram_bytes: 16 * MIB,
        };
        let layout = crate::model::StateLayout {
            kv_tokens: 8191, kv_bytes: 8 * MIB, kv_stride: 4 * MIB, kv_prefix: 0,
            input_bytes: 0, metadata_bytes: 0, metadata_source_bytes: 0, page_tokens: 1,
        };
        let state = Some((&layout, 8192));
        let claim = native_vram_claim(16 * MIB, resident, 2 * MIB, state, measured, None);
        assert_eq!(
            claim.floor,
            32 * MIB,
            "sparse startup heads must not replace the full Request KV floor"
        );
        assert_eq!(claim.value, budget::value(measured.holding(10 * MIB)));
        assert_eq!(native_vram_claim(16 * MIB, resident, 8 * MIB, state, measured, None).floor, claim.floor);
        assert_eq!(native_vram_claim(16 * MIB, resident, 0, Some((&layout, 4096)), measured, None).floor, 28 * MIB);
        assert_eq!(native_vram_claim(0x3d06da000, 0, 0, None, measured, None).floor, 0x3d0800000);
        // Existing divide formula: busy smaller peers compete for the rest,
        // but the large Instance keeps all mandatory objects plus one KV.
        let claims = [
            claim,
            Claim {
                floor: 8 * MIB,
                value: Some(u128::MAX / 8),
                fixed: None,
            },
            Claim {
                floor: 8 * MIB,
                value: Some(u128::MAX / 8),
                fixed: None,
            },
        ];
        let mut shares = [0; 3];
        budget::divide(64 * MIB, &claims, &mut shares);
        assert!(memory::tier::share_room(shares[0], resident) >= 8 * MIB);
        assert_eq!(shares.iter().sum::<u64>(), 64 * MIB);
        let explicit = native_vram_claim(16 * MIB, resident, 2 * MIB, state, measured, Some(5 * MIB));
        budget::divide(64 * MIB, &[explicit, claims[1]], &mut shares[..2]);
        assert_eq!(
            shares[0],
            5 * MIB,
            "an explicit operator share stays exactly as set"
        );
        assert_eq!(
            (
                memory.stats(Tier::Vram),
                memory.stats(Tier::Ram),
                memory.occupancy()
            ),
            before
        );
        // Each query resolves the current placement; no seen bits survive it.
        for (tier, expected) in [(Tier::Ram, 22 * MIB), (Tier::Vram, 24 * MIB)] {
            let movement = memory.begin_move(rotary, tier, 2 * MIB).unwrap();
            memory.commit_move(movement).unwrap();
            assert_eq!(held_vram(
                &memory,
                [weights, rotary, code, weights, metadata].into_iter()
                    .chain(slots.into_iter().flatten().filter(|id| *id != kv_a && *id != kv_b)),
            ), expected);
        }
    }
}
