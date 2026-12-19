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
                    resource_plan(memory, *records, instance, asks.iter().copied())) }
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
    pub(super) timing: Option<crate::image::activation::timing::Timing>,
    pub(crate) room: Room,
}
impl Suspension {
    /// Eviction returned the original reader. Preserve the wait, operation and
    /// timing, but rebuild every retired stage only after that room returns.
    pub(crate) fn restart_body(&mut self) {
        self.stage = Stage::Body;
        self.stages = super::Stages::default();
        self.stages.set(Stage::Image);
    }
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
        let instance = self.native_image.as_ref().and_then(|r| r.as_ref().ok()).unwrap().instance().unwrap();
        let (ram, vram, records) = crate::platform::objects::with_memory(|m|
            (m.stats(Tier::Ram).free_bytes, m.stats(Tier::Vram).free_bytes, m.occupancy().1));
        let (preceding_records, asks) = match &room {
            Room::Allocations { records, asks } => (*records, asks.as_slice()),
            Room::Changed { .. } => (0, &[][..]),
        };
        let need = |tier| asks.iter().filter(|(t, _)| *t == tier).map(|(_, ask)| ask.bytes).sum();
        crate::log::note(b"ROLE_IMAGE wait_room instance=", &[
            (b"", instance), (b" stage=", stage as u64), (b" records_free=", records as u64),
            (b" preceding_records=", preceding_records as u64), (b" asks=", asks.iter().filter(|(_, ask)| ask.bytes != 0).count() as u64),
            (b" ram_need=", need(Tier::Ram)), (b" vram_need=", need(Tier::Vram)),
            (b" ram_free=", ram), (b" vram_free=", vram),
            (b" deadline=", crate::engine::owner::registry::get(instance)?.waiting_deadline().unwrap_or(0)),
        ]);
        self.retain_stages(Some((room, stage)))?;
        Ok(true)
    }

}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_first_wait_and_its_saved_retry_use_the_same_room_and_record_count() {
        for stage in [Stage::ResourcesStarted, Stage::CodeStarted, Stage::UploadStarted, Stage::AcceptanceStarted] {
            unsafe {
                let _pool = crate::platform::objects::HostPool::new(16 << 20);
                let filler = crate::memory::MemoryRegion::allocate(crate::memory::Kind::Program, 8 << 20, 4096).unwrap();
                let asks = [(Tier::Ram, Ask::from((12 << 20, 4096)))];
                let mut retained = crate::engine::image_activation::Retained::evicted_fixture(Vec::new());
                let mut pending = None;
                assert!(super::super::wait_room(Some(&mut retained), &mut pending,
                    stage, 3, Ok(asks.into_iter()), 1));
                let (saved_stage, room) = pending.take().unwrap();
                assert_eq!(saved_stage, stage);
                assert_eq!(room.admission(None).unwrap(), ResourcePlan::NeedsRoom(Tier::Ram));
                let Room::Allocations { records, asks: saved } = &room else { panic!("saved asks") };
                assert_eq!(*records, 3);
                assert_eq!(saved, &asks);
                if stage == Stage::UploadStarted {
                    assert_eq!(room.admission(Some(1)).unwrap(),
                        crate::platform::objects::with_memory(|memory|
                            resource_plan(memory, 3, Some(1), asks.into_iter())).unwrap());
                }
                filler.retire().ok().unwrap();
                assert_eq!(room.admission(None).unwrap(), ResourcePlan::Ready);
                assert!(!super::super::wait_room(Some(&mut retained), &mut pending,
                    stage, 3, Ok(asks.into_iter()), 1));
                assert!(pending.is_none());
            }
        }
    }

    #[test]
    fn a_mapping_wait_retries_after_its_original_tier_changes() {
        unsafe {
            let _pool = crate::platform::objects::HostPool::new(16 << 20);
            let room = Room::changed(Tier::Ram);
            assert_eq!(room.admission(None).unwrap(), ResourcePlan::NeedsRoom(Tier::Ram));
            let filler = crate::memory::MemoryRegion::allocate(crate::memory::Kind::Program, 8 << 20, 4096).unwrap();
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
            let ram = crate::memory::MemoryRegion::allocate(crate::memory::Kind::Program, 8 << 20, 4096).unwrap();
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

}
