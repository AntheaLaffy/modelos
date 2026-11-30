// SPDX-License-Identifier: MIT
//! Quiet activation owners awaiting physical room, within the one Retained owner.
use super::Owner;
use crate::engine::image_activation::lifecycle::Wake;
use crate::image::activation::{
    acceptance::Acceptance, code::Code, resources::Resources, upload::Upload,
};
use crate::{
    memory::{Ask, Tier},
    Error, Result,
};
use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Site {
    Upload,
    Code,
    StateRam,
    Resources,
    Restore,
    UploadMap,
    ResourcesMap,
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
    Resources,
    Restore,
    Acceptance,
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
        unsafe {
            crate::platform::objects::with_memory(|m| {
                Upload::admission_in(m, instance, asks.iter().copied())
            })
        }
    }
    /// Required additional physical VRAM, using the original asks. An
    /// alignment/record-only shortage still needs a neighbour's grant back.
    pub(crate) fn vram_shortfall(&self, wake: &Wake) -> Result<u64> {
        fn shortfall<I: Iterator<Item = (Tier, Ask)> + Clone>(asks: I) -> u64 {
            unsafe {
                crate::platform::objects::with_memory(|m| {
                    // Upload's wait tag may say VRAM while an explicit
                    // share put its weights target in RAM. Only actual VRAM
                    // requests, never that tag alone, drive live neighbour park.
                    if !m
                        .needs_room_for_tiered_asks(
                            0,
                            asks.clone().filter(|(tier, _)| *tier == Tier::Vram).map(Ok),
                        )
                        .unwrap_or(false)
                    {
                        return 0;
                    }
                    let (mut total, mut gap) = (0u64, 0u64);
                    for (tier, ask) in asks {
                        if tier != Tier::Vram || ask.bytes == 0 {
                            continue;
                        }
                        total = total.saturating_add(ask.bytes);
                        if !ask.pieces {
                            gap = gap.max(ask.bytes.saturating_sub(
                                m.largest_free_aligned(tier, ask.alignment).unwrap_or(0),
                            ));
                        }
                    }
                    if total == 0 {
                        0
                    } else {
                        total
                            .saturating_sub(m.stats(Tier::Vram).free_bytes)
                            .max(gap)
                            .max(1)
                    }
                })
            }
        }
        Ok(match self {
            Self::Allocations { asks, .. } => shortfall(asks.iter().copied()),
            Self::Resources => shortfall(
                Resources::room_requests(
                    wake.code.as_ref().ok_or(Error::State)?,
                    wake.state_tokens,
                    &wake.growth,
                )?
                .into_iter()
                .map(|a| (Tier::Vram, a)),
            ),
            Self::Restore => shortfall(
                wake.resources
                    .as_ref()
                    .ok_or(Error::State)?
                    .restore_room_requests()?,
            ),
            Self::Acceptance => shortfall(
                Acceptance::room_requests(wake.resources.as_ref().ok_or(Error::State)?)?
                    .into_iter()
                    .map(|a| (Tier::Vram, Ask::from(a))),
            ),
            Self::Changed { tier, .. } => u64::from(*tier == Tier::Vram),
        })
    }
    fn ready(&self, wake: &Wake) -> Result<bool> {
        match self {
            Self::Allocations { records, asks } => unsafe {
                crate::platform::objects::with_memory(|m| {
                    m.needs_room_for_tiered_asks(*records, asks.iter().copied().map(Ok))
                })
                .map(|short| !short)
                .map_err(|_| Error::Capacity)
            },
            Self::Resources => Ok(Resources::short_tier(
                wake.code.as_ref().ok_or(Error::State)?,
                wake.state_tokens,
                &wake.growth,
            )?
            .is_none()),
            Self::Restore => Ok(!wake
                .resources
                .as_ref()
                .ok_or(Error::State)?
                .restore_needs_room()?),
            Self::Acceptance => Ok(!Acceptance::needs_room(
                wake.resources.as_ref().ok_or(Error::State)?,
            )?),
            Self::Changed { tier, stamp } => Ok(Self::stamp(*tier) != *stamp),
        }
    }
}
pub(crate) struct Suspension {
    pub(crate) site: Site,
    pub(crate) tier: Tier,
    pub(crate) initial: bool,
    pub(crate) operation: Option<u64>,
    pub(crate) flags: u32,
    resident_graph: bool,
    graph_body: bool,
    pub(crate) timing: crate::image::activation::timing::Timing,
    pub(crate) room: Room,
}
impl Suspension {
    pub(crate) fn ready(&self, wake: &Wake) -> bool {
        // Invalid geometry must reach the original stage and its real failure
        // receipt; it must not be hidden forever as a capacity wait.
        self.room.ready(wake).unwrap_or(true)
    }
}
impl Owner {
    pub(crate) fn suspended_request(&self, instance: u64) -> Option<crate::step::PlacementRequest> {
        self.retained_activations
            .as_ref()?
            .suspended_request(instance)
    }
    /// Called only after all stage borrows end. Real accepted I/O must drain
    /// in the original pipeline; a wait never cancels or rebases its Step.
    pub(super) unsafe fn yield_room(&mut self) -> Result<bool> {
        let Some((site, tier)) = self.pending_room.take() else {
            return Ok(false);
        };
        if (!self.body_done && site != Site::BodyRam) || self.native_acceptance.is_some() {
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
        let room = match site {
            Site::BodyRam => Room::allocations(0, body.staging_room_asks()?)?,
            Site::Upload => Room::allocations(2, Upload::room_asks(body)?)?,
            Site::Code => Room::allocations(
                0,
                Code::room_asks(
                    body,
                    self.native_upload
                        .as_ref()
                        .and_then(|r| r.as_ref().ok())
                        .ok_or(Error::State)?,
                    self.models,
                )?,
            )?,
            Site::StateRam => {
                let code = self
                    .native_code
                    .as_ref()
                    .and_then(|r| r.as_ref().ok())
                    .ok_or(Error::State)?;
                let kv = crate::image::activation::resources::KvLayout::of(
                    code.model()?,
                    self.restore_tokens,
                )?;
                Room::allocations(0, [(Tier::Ram, Ask::kv(kv.backing()?, 2 << 20))])?
            }
            Site::Resources => Room::Resources,
            Site::Restore => Room::Restore,
            Site::Acceptance => Room::Acceptance,
            Site::UploadMap | Site::ResourcesMap => Room::Changed {
                tier,
                stamp: Room::stamp(tier),
            },
        };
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
        let graph_body_ram = self.graph_body && site == Site::BodyRam
            && !self.graph_residency_done && self.graph_residency.is_none()
            && self.graph_programs.is_none() && self.graph_vram.iter().all(Option::is_none)
            && self.graph_cache_vram.iter().all(Option::is_none)
            && self.graph_program_vram.is_none() && self.graph_pool.is_none();
        if self.graph_body && !graph_body_ram
            && (!self.graph_residency_done
                || !matches!(self.graph_residency, Some(Ok(_)))
                || self.graph_programs.is_none())
        {
            return Ok(false);
        }
        let Some(Ok(image)) = self.native_image.as_ref() else {
            return Ok(false);
        };
        let instance = image.instance().ok_or(Error::State)?;
        let source = self.current_source.ok_or(Error::State)?;
        let retained = self.retained_activations.as_mut().ok_or(Error::State)?;
        retained.reserve_suspended()?;
        let initial = self.restoring.is_none();
        crate::engine::owner::registry::get(instance)?
            .suspend_activation(self.restoring.map(|r| r.ticket))?;
        let pause = Suspension {
            site,
            tier,
            initial,
            operation: self.runtime_operation.take(),
            flags: self.progress(),
            resident_graph: self.resident_graph,
            graph_body: self.graph_body,
            timing: core::mem::take(&mut self.timing),
            room,
        };
        let Some(Ok(image)) = self.native_image.take() else {
            unreachable!()
        };
        let body = self.body.take().and_then(|r| r.ok());
        let wake = Wake {
            image,
            source,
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
            graph: if self.graph_body && !graph_body_ram {
                Some(crate::engine::image_activation::lifecycle::WakeGraph {
                    residency: self.graph_residency.take().unwrap().ok().unwrap(),
                    programs: self.graph_programs.take().unwrap(),
                    bindings: self.graph_code_bindings,
                    memory: super::super::GraphMemory {
                        banks: core::mem::replace(&mut self.graph_vram, [None; 16]),
                        cache: core::mem::replace(
                            &mut self.graph_cache_vram,
                            [None; crate::model::MAX_CACHE_CHUNKS],
                        ),
                        programs: self.graph_program_vram.take(),
                        pool: self.graph_pool.take(),
                        pool_published: core::mem::take(&mut self.graph_pool_published),
                        pool_settled: core::mem::take(&mut self.graph_pool_settled),
                    },
                })
            } else {
                None
            },
            suspended: Some(pause),
        };
        self.retained_activations.as_mut().unwrap().suspend(wake);
        self.restoring = None;
        self.current_source = None;
        self.restore_failed = false;
        self.reset_image_stages();
        if initial && !self.native_catalogue_done {
            self.start_next_image(
                self.next_activation_step
                    .checked_add(1)
                    .ok_or(Error::Capacity)?,
            )?;
        }
        crate::log::note(
            b"ROLE_IMAGE activation_room_deferred instance=",
            &[
                (b"", instance),
                (b" site=", site as u64),
                (
                    b" operation=",
                    self.retained_activations
                        .as_ref()
                        .and_then(|r| r.suspended_operation(instance))
                        .unwrap_or(0),
                ),
                (b" tier=", tier as u64),
            ],
        );
        Ok(true)
    }
    pub(super) fn resume_suspended(&mut self, mut wake: Wake) {
        let pause = wake.suspended.take().unwrap();
        let now = unsafe { crate::platform::envelope::role_now_ns() };
        self.current_source = Some(wake.source);
        self.runtime_operation = pause.operation;
        self.restoring = (!pause.initial).then_some(wake.request);
        self.restore_failed = false;
        self.restore_channel = wake.channel;
        self.restore_tokens = wake.state_tokens;
        self.restore_growth = wake.growth;
        self.next_activation_step = self.next_activation_step.max(wake.next);
        self.native_image = Some(Ok(wake.image));
        self.body = wake.body.map(Ok);
        if let Some(upload) = wake.upload.as_mut() {
            upload.resume_admission(now);
        }
        if let Some(resources) = wake.resources.as_mut() {
            resources.resume_admission(now);
        }
        self.native_upload = wake.upload.map(Ok);
        self.native_code = wake.code.map(Ok);
        self.native_resources = wake.resources.map(Ok);
        self.reset_image_stages();
        self.graph_body = pause.graph_body;
        self.resident_graph = pause.resident_graph;
        let f = |n| pause.flags & (1u32 << n) != 0u32;
        self.native_image_done = f(0);
        self.body_done = f(1);
        self.body_admitted = pause.site != Site::BodyRam;
        self.graph_residency_done = f(2);
        self.native_upload_started = f(3);
        self.native_upload_done = f(4);
        self.native_code_started = f(5);
        self.native_code_done = f(6);
        self.native_resources_started = f(7);
        self.native_resources_done = f(8);
        self.native_acceptance_started = f(9);
        self.native_acceptance_done = f(10);
        if let Some(graph) = wake.graph {
            self.graph_body = true;
            self.graph_residency = Some(Ok(graph.residency));
            self.graph_programs = Some(graph.programs);
            self.graph_code_bindings = graph.bindings;
            self.graph_vram = graph.memory.banks;
            self.graph_cache_vram = graph.memory.cache;
            self.graph_program_vram = graph.memory.programs;
            self.graph_pool = graph.memory.pool;
            self.graph_pool_published = graph.memory.pool_published;
            self.graph_pool_settled = graph.memory.pool_settled;
            self.resident_graph = pause.resident_graph;
        }
        self.timing = pause.timing;
        crate::log::note(
            b"ROLE_IMAGE activation_room_resumed instance=",
            &[
                (
                    b"",
                    self.native_image
                        .as_ref()
                        .and_then(|r| r.as_ref().ok())
                        .and_then(|i| i.instance())
                        .unwrap_or(0),
                ),
                (b" site=", pause.site as u64),
                (b" operation=", pause.operation.unwrap_or(0)),
                (b" ticket=", wake.request.ticket),
            ],
        );
    }
}
