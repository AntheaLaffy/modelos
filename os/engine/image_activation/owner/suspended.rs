// SPDX-License-Identifier: MIT
//! Quiet activation owners awaiting physical room, within the one Retained owner.
use super::{Owner, Stage};
use crate::engine::image_activation::lifecycle::Resident;
use crate::image::activation::upload::Upload;
use crate::{
    memory::{Ask, Tier},
    Error, Result,
};
use alloc::vec::Vec;

/// The tier `asks` cannot be placed in now, after `preceding` Object records
/// other allocations of the same stage take first: the one room count every
/// wait site and its resume use (`ObjectMemory::short_tier`).
pub(crate) fn short_tier(
    preceding: usize,
    asks: impl Iterator<Item = (Tier, Ask)> + Clone,
) -> Result<Option<Tier>> {
    unsafe { crate::platform::objects::with_memory(|m| m.short_tier(preceding, asks.map(Ok))) }
        .map_err(|_| Error::Capacity)
}
/// Acceptance's prepare also takes metadata, descriptor source and
/// push/signal RAM records before its two VRAM arenas.
pub(crate) const ACCEPTANCE_RECORDS: usize = 3;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Site {
    Upload,
    Code,
    StateRam,
    Resources,
    Restore,
    Map,
    Acceptance,
    BodyRam,
}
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
    /// The original Upload plan, including RAM targets chosen by an explicit
    /// share. A suspended retry must not evict peers for an impossible copy.
    pub(crate) fn upload_admission(
        &self,
        instance: u64,
    ) -> Result<crate::image::activation::upload::Admission> {
        let Self::Allocations { asks, .. } = self else {
            return Err(Error::State);
        };
        Upload::admission(instance, asks.iter().copied())
    }
    fn ready(&self) -> Result<bool> {
        match self {
            Self::Allocations { records, asks } => {
                Ok(short_tier(*records, asks.iter().copied())?.is_none())
            }
            Self::Changed { tier, stamp } => Ok(Self::stamp(*tier) != *stamp),
        }
    }
}
pub(crate) struct Suspension {
    pub(crate) site: Site,
    pub(crate) tier: Tier,
    pub(crate) initial: bool,
    pub(crate) operation: Option<u64>,
    pub(super) stages: super::Stages,
    pub(super) resident_graph: bool,
    pub(crate) began: Option<u64>,
    pub(crate) room: Room,
}
impl Suspension {
    pub(crate) fn ready(&self) -> bool {
        // Invalid geometry must reach the original stage and its real failure
        // receipt; it must not be hidden forever as a capacity wait.
        self.room.ready().unwrap_or(true)
    }
}
impl Owner {
    /// Called only after all stage borrows end. Real accepted I/O must drain
    /// in the original pipeline; a wait never cancels or rebases its Step.
    pub(super) unsafe fn yield_room(&mut self) -> Result<bool> {
        let Some((site, tier, room)) = self.pending_room.take() else {
            return Ok(false);
        };
        if (!self.stages.has(Stage::Body) && site != Site::BodyRam) || self.native_acceptance.is_some() {
            return Ok(false);
        }
        let Some(Ok(body)) = self.body.as_ref() else {
            return Ok(false);
        };
        if body.gpu_in_flight() || body.disk_in_flight() {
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
        self.suspend_native(room, site, tier)
    }
    pub(super) unsafe fn suspend_native(
        &mut self,
        room: Room,
        site: Site,
        tier: Tier,
    ) -> Result<bool> {
        // A graph past residency owns the same quiet Code/Resources waits
        // as a native Image. Keep its original mappings and program frame
        // while the common pipeline wakes the neighbour holding its room.
        let graph_body_ram = self.graph_body() && site == Site::BodyRam
            && !self.stages.has(Stage::Residency) && self.graph.residency.is_none()
            && self.graph.programs.is_none() && self.graph.memory.is_empty();
        if self.graph_body() && !graph_body_ram
            && (!self.stages.has(Stage::Residency)
                || !matches!(self.graph.residency, Some(Ok(_)))
                || self.graph.programs.is_none())
        {
            return Ok(false);
        }
        let Some(Ok(image)) = self.native_image.as_ref() else {
            return Ok(false);
        };
        let instance = image.instance().ok_or(Error::State)?;
        let source = self.current_source.ok_or(Error::State)?;
        let retained = self.retained_activations.as_mut().ok_or(Error::State)?;
        retained.reserve()?;
        let initial = self.restoring.is_none();
        if !initial {
            crate::engine::owner::registry::get(instance)?.state = crate::InstanceState::Retained;
        }
        let pause = Suspension {
            site,
            tier,
            initial,
            operation: self.runtime_operation.take(),
            stages: self.stages,
            resident_graph: self.resident_graph,
            began: self.began.take(),
            room,
        };
        let Some(Ok(image)) = self.native_image.take() else {
            unreachable!()
        };
        let body = self.body.take().and_then(|r| r.ok());
        let wake = Resident {
            channel: self.restore_channel.take(),
            request: self.restoring.unwrap_or(crate::step::PlacementRequest {
                ticket: 0,
                resident: true,
            }),
            next: self.next_activation_step,
            state_tokens: self.restore_tokens,
            growth: self.restore_growth.take(),
            body,
            upload: self.native_upload.take().and_then(|r| r.ok()),
            code: self.native_code.take().and_then(|r| r.ok()),
            resources: self.native_resources.take().and_then(|r| r.ok()),
            graph: if self.graph_body() && !graph_body_ram {
                Some(core::mem::replace(&mut self.graph, super::super::lifecycle::Graph::EMPTY))
            } else {
                None
            },
            suspended: Some(pause),
            ..Resident::deferred(image, source, instance, 0, self.next_activation_step)
        };
        let retained = self.retained_activations.as_mut().unwrap();
        retained.waking.retain(|&(id, _)| id != instance);
        retained.slots.push(wake);
        self.restoring = None;
        self.current_source = None;
        self.restore_failed = false;
        self.reset_image_stages();
        if initial && !self.native_catalogue_done {
            self.start_next_image(self.next_activation_step + 1)?;
        }
        Ok(true)
    }

}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_first_wait_and_its_saved_retry_use_the_same_room_and_record_count() {
        unsafe {
            let _pool = crate::platform::objects::HostPool::new(16 << 20);
            let filler = crate::memory::MemoryRegion::allocate(4, 8 << 20, 4096).unwrap();
            let asks = [(Tier::Ram, Ask::from((12 << 20, 4096)))];
            let mut retained = crate::engine::image_activation::Retained::evicted_fixture(Vec::new());
            let mut pending = None;
            assert!(super::super::wait_room(Some(&mut retained), &mut pending,
                Site::Resources, 3, Ok(asks.into_iter()), 1));
            let (site, tier, room) = pending.take().unwrap();
            assert_eq!((site, tier), (Site::Resources, Tier::Ram));
            assert!(!room.ready().unwrap());
            let Room::Allocations { records, asks: saved } = &room else { panic!("saved asks") };
            assert_eq!(*records, 3);
            assert_eq!(saved, &asks);
            filler.retire().ok().unwrap();
            assert!(room.ready().unwrap());
            assert!(!super::super::wait_room(Some(&mut retained), &mut pending,
                site, 3, Ok(asks.into_iter()), 1));
            assert!(pending.is_none());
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
    fn only_a_saved_allocation_plan_can_be_admitted_as_an_upload() {
        let changed = Room::Changed {
            tier: Tier::Ram,
            stamp: (0, 0, 0),
        };
        assert_eq!(changed.upload_admission(1).err(), Some(Error::State));
    }
}
