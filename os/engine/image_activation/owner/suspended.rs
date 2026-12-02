// SPDX-License-Identifier: MIT
//! Quiet activation owners awaiting physical room, within the one Retained owner.
use super::{Owner, Stage};
use crate::{
    image::activation::resources::{resource_plan, ResourcePlan},
    memory::{Ask, Tier},
    Error, Result,
};
use alloc::vec::Vec;

/// Code cubins are inspected once to retain the exact allocation asks, never
/// parsed again by the retained-owner poll while a neighbour parks.
pub(crate) enum Room {
    Allocations {
        records: usize,
        asks: Vec<(Tier, Ask)>,
    },
    Changed {
        tier: Tier,
        stamp: (u64, u64, usize),
    },
}
impl Room {
    pub(crate) fn allocations(
        records: usize,
        asks: impl IntoIterator<Item = (Tier, Ask)>,
    ) -> Result<Self> {
        let mut saved = Vec::new();
        for ask in asks {
            saved.try_reserve(1).map_err(|_| Error::Capacity)?;
            saved.push(ask);
        }
        Ok(Self::Allocations {
            records,
            asks: saved,
        })
    }
    pub(super) fn changed(tier: Tier) -> Self {
        Self::Changed { tier, stamp: Self::stamp(tier) }
    }
    fn stamp(tier: Tier) -> (u64, u64, usize) {
        unsafe {
            crate::platform::objects::with_memory(|m| {
                let s = m.stats(tier);
                (s.free_bytes, s.largest_free, m.occupancy().1)
            })
        }
    }
    /// Use the original ordered plan for both wake readiness and reclaim.
    /// Upload alone excludes its own accepted owners from peer reclamation.
    /// Errors return to the original stage and its failure receipt.
    pub(crate) fn admission(&self, instance: Option<u64>) -> Result<ResourcePlan> {
        match self {
            Self::Allocations { records, asks } => {
                unsafe { crate::platform::objects::with_memory(|memory|
                    resource_plan(memory, *records, instance, asks.iter().copied(), None)) }
            }
            Self::Changed { tier, stamp } => Ok(if Self::stamp(*tier) != *stamp {
                ResourcePlan::Ready
            } else {
                ResourcePlan::NeedsRoom(*tier)
            }),
        }
    }
}
pub(crate) struct Suspension {
    pub(crate) stage: Stage,
    pub(crate) initial: bool,
    pub(crate) operation: Option<u64>,
    pub(super) stages: super::Stages,
    pub(crate) began: Option<u64>,
    pub(crate) room: Room,
}
impl Owner {
    /// Called only after all stage borrows end. Real accepted I/O must drain
    /// in the original pipeline; a wait never cancels or rebases its Step.
    pub(super) unsafe fn yield_room(&mut self) -> Result<bool> {
        let Some((stage, room)) = self.pending_room.take() else {
            return Ok(false);
        };
        if (!self.stages.has(Stage::Body) && stage != Stage::Body) || self.native_acceptance.is_some() {
            return Ok(false);
        }
        let Some(Ok(body)) = self.body.as_ref() else {
            return Ok(false);
        };
        if body.gpu.as_ref().is_some_and(|gpu| gpu.in_flight()) || body.disk_in_flight() {
            return Ok(false);
        }
        if self.native_upload.as_ref().is_some_and(|r| r.is_err())
            || self.native_code.as_ref().is_some_and(|r| r.is_err())
            || self.native_resources.as_ref().is_some_and(|r| r.is_err())
        {
            return Ok(false);
        }
        if self
            .native_resources
            .as_ref()
            .is_some_and(|r| r.as_ref().is_ok_and(|r| !r.admission_quiet()))
        {
            return Ok(false);
        }
        self.suspend(room, stage)
    }
    pub(super) unsafe fn suspend(
        &mut self,
        room: Room,
        stage: Stage,
    ) -> Result<bool> {
        // Partial alias placement cannot leave the pipeline before its
        // accepted MMU work drains. A pre-read Body owns no aliases yet.
        if self.body.as_ref().is_some_and(|body| body.as_ref().is_ok_and(|body| {
            !body.banks.is_empty() && !body.banks.residency.as_ref()
                .is_some_and(|r| r.as_ref().is_ok_and(|r| r.mappings().is_ok()))
        })) { return Ok(false); }
        if !matches!(self.native_image, Some(Ok(_))) { return Ok(false); }
        self.retain_stages(Some((room, stage)))?;
        Ok(true)
    }

}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_first_wait_and_its_saved_retry_use_the_same_room_and_record_count() {
        for stage in [Stage::ResourcesStarted, Stage::CodeStarted, Stage::UploadStarted] {
            unsafe {
                let _pool = crate::platform::objects::HostPool::new(16 << 20);
                let filler = crate::memory::MemoryRegion::allocate(4, 8 << 20, 4096).unwrap();
                let asks = [(Tier::Ram, Ask::from((12 << 20, 4096)))];
                let mut retained = crate::engine::image_activation::Retained::evicted_fixture(Vec::new());
                let mut pending = None;
                assert!(super::super::wait_room(Some(&mut retained), &mut pending,
                    stage, 3, Ok(asks.into_iter()), 1, None));
                let (saved_stage, room) = pending.take().unwrap();
                assert_eq!(saved_stage, stage);
                assert_eq!(room.admission(None).unwrap(), ResourcePlan::NeedsRoom(Tier::Ram));
                let Room::Allocations { records, asks: saved } = &room else { panic!("saved asks") };
                assert_eq!(*records, 3);
                assert_eq!(saved, &asks);
                if stage == Stage::UploadStarted {
                    assert_eq!(room.admission(Some(1)).unwrap(),
                        crate::platform::objects::with_memory(|memory|
                            resource_plan(memory, 3, Some(1), asks.into_iter(), None)).unwrap());
                }
                filler.retire().ok().unwrap();
                assert_eq!(room.admission(None).unwrap(), ResourcePlan::Ready);
                assert!(!super::super::wait_room(Some(&mut retained), &mut pending,
                    stage, 3, Ok(asks.into_iter()), 1, None));
                assert!(pending.is_none());
            }
        }
    }

    #[test]
    fn resources_consume_policy_and_physical_room_before_allocating() {
        unsafe {
            let _pool = crate::platform::objects::HostPool::new(16 << 20);
            let empty = Ask::from((0, 1));
            let mut ram = [empty; 6];
            ram[0] = Ask::from((12 << 20, 4096));
            let requirements = super::super::Requirements::new(ram, [empty; 3]);
            let mut budget = super::super::BudgetTable {
                ram_bytes: 8 << 20, vram_bytes: u64::MAX,
            };
            let mut pending = None;
            // Physical room alone cannot admit a demand over its policy limit.
            assert!(super::super::wait_room(None, &mut pending,
                Stage::ResourcesStarted, 0, Ok(requirements.room_asks()), 1,
                Some((&requirements, &budget))));
            assert!(pending.is_none());
            budget.ram_bytes = u64::MAX;
            assert!(!super::super::wait_room(None, &mut pending,
                Stage::ResourcesStarted, 0, Ok(requirements.room_asks()), 1,
                Some((&requirements, &budget))));
            let filler = crate::memory::MemoryRegion::allocate(4, 8 << 20, 4096).unwrap();
            assert!(super::super::wait_room(None, &mut pending,
                Stage::ResourcesStarted, 0, Ok(requirements.room_asks()), 1,
                Some((&requirements, &budget))));
            let (stage, room) = pending.take().unwrap();
            assert_eq!(stage, Stage::ResourcesStarted);
            assert_eq!(room.admission(None).unwrap(), ResourcePlan::NeedsRoom(Tier::Ram));
            filler.retire().ok().unwrap();
            assert_eq!(room.admission(None).unwrap(), ResourcePlan::Ready);
        }
    }

    #[test]
    fn a_saved_room_keeps_its_record_count_and_every_ask_in_order() {
        let asks = [
            (Tier::Vram, Ask::kv(4096, 4096)),
            (Tier::Ram, Ask::kv(8192, 4096)),
        ];
        let Ok(Room::Allocations { records, asks: saved }) = Room::allocations(3, asks) else {
            panic!("allocations are saved");
        };
        assert_eq!(records, 3);
        assert_eq!(saved, asks);
    }

    #[test]
    fn a_mapping_wait_retries_after_its_original_tier_changes() {
        unsafe {
            let _pool = crate::platform::objects::HostPool::new(16 << 20);
            let room = Room::changed(Tier::Ram);
            assert_eq!(room.admission(None).unwrap(), ResourcePlan::NeedsRoom(Tier::Ram));
            let filler = crate::memory::MemoryRegion::allocate(4, 8 << 20, 4096).unwrap();
            assert_eq!(room.admission(Some(1)).unwrap(), ResourcePlan::Ready);
            filler.retire().ok().unwrap();
        }
    }

    #[test]
    fn a_saved_plan_reclaims_the_tier_that_is_still_short() {
        unsafe {
            let _pool = crate::platform::objects::HostPool::new(16 << 20);
            let vram = crate::platform::objects::with_memory(|memory| {
                memory.add_range(Tier::Vram, crate::memory::Range {
                    address: 1 << 30, bytes: 16 << 20,
                }).unwrap();
                memory.allocate(crate::memory::Kind::Tensor, Tier::Vram, 8 << 20, 4096).unwrap()
            });
            let ram = crate::memory::MemoryRegion::allocate(4, 8 << 20, 4096).unwrap();
            let room = Room::allocations(0, [
                (Tier::Ram, Ask::from((12 << 20, 4096))),
                (Tier::Vram, Ask::from((12 << 20, 4096))),
            ]).unwrap();
            assert_eq!(room.admission(None).unwrap(), ResourcePlan::NeedsRoom(Tier::Ram));
            ram.retire().ok().unwrap();
            assert_eq!(room.admission(None).unwrap(), ResourcePlan::NeedsRoom(Tier::Vram));
            // System-owned backing cannot be reclaimed from peers.
            assert_eq!(room.admission(Some(1)).unwrap(), ResourcePlan::Retain(Tier::Vram));
            crate::platform::objects::with_memory(|memory| memory.free(vram)).unwrap();
            assert_eq!(room.admission(None).unwrap(), ResourcePlan::Ready);
        }
    }

    #[test]
    fn only_a_reclaimable_shortage_runs_the_reclaim() {
        assert!(ResourcePlan::NeedsRoom(Tier::Vram).reclaim(|tier| tier == Tier::Vram));
        assert!(!ResourcePlan::NeedsRoom(Tier::Vram).reclaim(|_| false));
        assert!(!ResourcePlan::Retain(Tier::Vram).reclaim(|_| panic!("a retained shortage is not reclaimed")));
        assert!(!ResourcePlan::Ready.reclaim(|_| panic!("a fit needs no reclaim")));
        assert!(!ResourcePlan::DeferredByBudget.reclaim(|_| panic!("a policy deferral needs no reclaim")));
    }

}
