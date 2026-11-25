// SPDX-License-Identifier: MIT
//! Activation's charged rank storage and its original source-target fences.
extern crate std;
use super::*;
use modelos_core::{image::FileRange, memory::tier::resident::SlotReads, platform::objects};
use std::{collections::VecDeque, vec, vec::Vec};

#[derive(Default)]
struct Reads {
    pending: VecDeque<(FileRange, *mut u8, u32)>,
    ready: bool,
    accepted: usize,
}
impl SlotReads for Reads {
    unsafe fn landed(&mut self) -> Result<Option<u32>> {
        if !self.ready {
            return Ok(None);
        }
        let Some((source, target, tag)) = self.pending.pop_back() else {
            return Ok(None);
        };
        // Only the source completion makes the real target bytes visible.
        core::ptr::write_bytes(target, 0x5a, source.bytes as usize);
        Ok(Some(tag))
    }
    fn free(&self) -> bool {
        self.pending.len() < 2
    }
    fn busy(&self) -> bool {
        !self.pending.is_empty()
    }
    unsafe fn read(&mut self, source: FileRange, to: *mut u8, tag: u32) -> Result<bool> {
        if !self.free() {
            return Ok(false);
        }
        self.pending.push_back((source, to, tag));
        self.accepted += 1;
        Ok(true)
    }
}

#[test]
fn activation_seeds_only_the_actual_gpu_complement_and_retires_rank_storage() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| unsafe {
            let input = crate::flash::runtime::tests::physical_parts_from(
                "/local-nvme/model-disks/flash-parts.raw",
            )
            .expect("Workspace native Flash parts");
            let model = super::super::Model::parse(&input).unwrap();
            let keys = (model.experts().layers() * model.experts().experts()) as usize;
            let mut ranked = vec![0; keys];
            let count = model.experts().profile_slots(&mut ranked).unwrap() as usize;
            assert_eq!(count, keys, "the published full profile is exercised");
            // Candidate slots may be much longer; only these two were filled.
            let resident = [ranked[0], ranked[2]];
            let expected: Vec<_> = ranked[..count]
                .iter()
                .copied()
                .filter(|key| !resident.contains(key))
                .collect();
            let filler = Filler::new();
            let _pool = filler.test_seed_pool(&model);
            let free = objects::free_bytes();
            filler.ram_keep.set(modelos_core::memory::tier::seed::WHOLE);
            filler.prepare_seed(&model, &resident).unwrap();
            let state = (*filler.seed.get()).as_ref().unwrap();
            let metadata = state.metadata.as_ref().unwrap();
            assert!(objects::free_bytes() < free, "rank metadata is charged");
            let actual = core::slice::from_raw_parts(metadata.pointer().cast::<u32>(), keys);
            assert_eq!(&actual[..expected.len()], expected);
            assert!(actual[expected.len()..].iter().all(|key| *key == u32::MAX));
            let mut reads = Reads::default();
            assert!(!filler.poll_seed(&model, &mut reads).unwrap());
            assert_eq!(reads.accepted, 2);
            assert!((*filler.seed.get()).as_ref().unwrap().metadata.is_some());
            reads.ready = true;
            assert!((0..16).any(|_| filler.poll_seed(&model, &mut reads).unwrap()));
            assert!((*filler.seed.get()).is_none());
            assert_eq!(objects::free_bytes(), free, "only rank storage retired");
            assert_eq!(
                reads.accepted, 6,
                "two kept slots leave the declared cold slot"
            );
            for &key in &expected[..2] {
                let slot = filler
                    .tier
                    .slot_of(
                        key / model.experts().experts(),
                        key % model.experts().experts(),
                    )
                    .unwrap();
                assert!(filler.tier.kept(slot));
                let pointer = filler.tier.slot_address(slot, &filler.addresses()).unwrap();
                assert_eq!(pointer.read(), 0x5a);
            }
            // A later cursor with no remaining keep budget still owns its
            // charged metadata until the activation drains it.
            filler.prepare_seed(&model, &[]).unwrap();
            let mut reads = Reads::default();
            assert!(filler.drain_seed(&mut reads).unwrap());
            assert_eq!(objects::free_bytes(), free);
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn cancellation_holds_rank_and_partial_target_until_source_fences() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| unsafe {
            let input = crate::flash::runtime::tests::physical_parts_from(
                "/local-nvme/model-disks/flash-parts.raw",
            )
            .expect("Workspace native Flash parts");
            let model = super::super::Model::parse(&input).unwrap();
            let filler = Filler::new();
            let _pool = filler.test_seed_pool(&model);
            let free = objects::free_bytes();
            filler.ram_keep.set(modelos_core::memory::tier::seed::WHOLE);
            filler.prepare_seed(&model, &[]).unwrap();
            let mut reads = Reads::default();
            assert!(!filler.poll_seed(&model, &mut reads).unwrap());
            let charged = objects::free_bytes();
            assert!(charged < free);
            assert_eq!(filler.tier.retire(), Err(Error::State));
            assert!(!filler.drain_seed(&mut reads).unwrap());
            assert_eq!(reads.accepted, 2);
            assert_eq!(objects::free_bytes(), charged);
            assert!((*filler.seed.get()).as_ref().unwrap().metadata.is_some());
            reads.ready = true;
            assert!(filler.drain_seed(&mut reads).unwrap());
            assert!(!reads.busy());
            assert_eq!(reads.accepted, 2, "cancellation starts no third part");
            assert!((*filler.seed.get()).is_none());
            assert_eq!(objects::free_bytes(), free);
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn a_smaller_table_share_returns_the_colder_kept_blob_to_the_clock() {
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| unsafe {
            let input = crate::flash::runtime::tests::physical_parts_from(
                "/local-nvme/model-disks/flash-parts.raw",
            )
            .expect("Workspace native Flash parts");
            let model = super::super::Model::parse(&input).unwrap();
            let experts = model.experts().experts();
            let keys = (model.experts().layers() * experts) as usize;
            let mut ranked = vec![0; keys];
            model.experts().profile_slots(&mut ranked).unwrap();
            let filler = Filler::new();
            let _pool = filler.test_seed_pool(&model);
            // The table at activation names the whole pool: two of its three
            // slots are kept, the Image's one-slot miss set is not.
            filler.ram_keep.set(modelos_core::memory::tier::seed::WHOLE);
            filler.prepare_seed(&model, &[]).unwrap();
            let mut reads = Reads {
                ready: true,
                ..Reads::default()
            };
            assert!((0..16).any(|_| filler.poll_seed(&model, &mut reads).unwrap()));
            let slot = |key: u32| filler.tier.slot_of(key / experts, key % experts).unwrap();
            let (hot, cold) = (slot(ranked[0]), slot(ranked[1]));
            assert!(filler.tier.kept(hot) && filler.tier.kept(cold));
            // A later table halves the share: one blob stays kept, and the
            // colder by the profile's rank goes back to the clock, its blob
            // still cached there.
            filler.set_placement(modelos_core::engine::policy::Placement {
                ram_keep: 128,
                ..Default::default()
            });
            assert_eq!(filler.hold_keep_share(&model), 1);
            assert!(filler.tier.kept(hot));
            assert!(!filler.tier.kept(cold));
            assert_eq!(slot(ranked[1]), cold);
            assert_eq!(filler.hold_keep_share(&model), 0, "the same share again");
            // A share of 0 gives back the last one.
            filler.set_placement(modelos_core::engine::policy::Placement::default());
            assert_eq!(filler.hold_keep_share(&model), 1);
            assert!(!filler.tier.kept(hot));
        })
        .unwrap()
        .join()
        .unwrap();
}
