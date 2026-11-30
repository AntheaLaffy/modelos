// SPDX-License-Identifier: MIT
//! Image activation's single stage machine, for startup and runtime creation.
//! Original stage owners stay here through binding and transfer to Retained;
//! the engine boot adapter supplies only disk/System/GPU startup handoffs.
use crate::{image, platform::envelope};
mod copies;
pub(crate) mod copy_probe;
mod graph;
mod prefix;
pub(crate) mod suspended;
pub(in crate::engine) use prefix::PrefixCache;

use crate::log::puts;

const STAGES: [unsafe fn(&mut Owner); 11] = [
    Owner::native_image,
    Owner::body_step,
    Owner::graph_residency,
    Owner::native_upload_start,
    Owner::native_upload,
    Owner::native_code_start,
    Owner::native_code,
    Owner::native_resources_start,
    Owner::native_resources,
    Owner::native_acceptance_start,
    Owner::native_acceptance,
];

fn positions(flags: &[bool]) -> u32 {
    flags
        .iter()
        .enumerate()
        .fold(0u32, |bits, (bit, moved)| bits | (u32::from(*moved) << bit))
}

pub(crate) struct Owner {
    pending_room: Option<(suspended::Site, crate::memory::Tier)>,
    wake_wait: Option<(u64, u64, bool, Option<(u64, u64)>)>,
    blocked_wake: Option<(u64, u64)>,
    schedule_table: crate::engine::policy::schedule::Table,
    models: &'static dyn crate::model::activation::Factory,
    boot: crate::platform::boot::Boot,
    /// Non-owning view of the driver's one pinned System; no copied catalogue.
    system_ptr: *mut crate::platform::system::System<crate::disk::nvme_device::Disk>,
    gpu_settled: bool,
    gpu_space: Option<
        core::result::Result<
            crate::gpu::device::space::Space<'static>,
            (
                crate::resources::Error,
                Option<crate::gpu::device::space::Space<'static>>,
            ),
        >,
    >,
    native_channels: Option<
        core::result::Result<
            crate::gpu::device::channels::Channels<'static>,
            (
                crate::gpu::Error,
                Option<crate::gpu::device::channels::Channels<'static>>,
            ),
        >,
    >,
    native_sources: image::loading::NativeSources,
    current_source: Option<u64>,
    source_publication: Option<crate::image::activation::registration::Source>,
    runtime_operation: Option<u64>,
    restoring: Option<crate::step::PlacementRequest>,
    restore_failed: bool,
    restore_channel: Option<crate::gpu::device::channels::Taken<'static>>,
    restore_tokens: u32,
    restore_growth: Option<crate::image::activation::resources::ReservedState>,
    next_activation_step: u64,
    retained_activations: Option<crate::engine::image_activation::Retained>,
    cache_probed: bool,
    refused_activation: Option<crate::engine::image_activation::Completed>,
    native_catalogue_done: bool,
    native_image: Option<
        core::result::Result<
            image::activation::Activation,
            (
                crate::engine::objects::Error,
                Option<image::activation::Activation>,
            ),
        >,
    >,
    native_image_done: bool,
    native_tokenizer: Option<&'static [u8]>,
    /// The Image's loaded parts, whichever format it named itself in: both
    /// read the same plan through the same reader and Step.
    body: Option<
        core::result::Result<
            image::activation::body::Body,
            (crate::engine::objects::Error, image::activation::body::Body),
        >,
    >,
    body_done: bool,
    /// Whether a first activation's body had its RAM admitted
    /// (`policy::budget::admit_ram`) before its first read.
    body_admitted: bool,
    /// Whether that body was a graph Image's, which the residency and
    /// programs stages below belong to.
    graph_body: bool,
    /// The last step graph_code_start reached, beside its refusal.
    graph_code_site: u8,
    /// The Image's kernel bindings the graph form bound, for its log line.
    graph_code_bindings: usize,
    /// The graph body's tensor and control arenas, mapped for the GPU in
    /// place; they stand where a native Image's uploaded parts stand.
    graph_residency:
        Option<core::result::Result<image::activation::residency::Residency, crate::Error>>,
    graph_residency_done: bool,
    /// How many remaining device requests residency found, once an
    /// activation; they stay in `graph_programs` at the layout's `requests`.
    /// Finding them parses every program's cubin and lays out Acceptance,
    /// and residency runs every owner pass while a neighbour parks one map
    /// Step a pass: recomputed, they slowed each pass (R11's park, 626 s).
    graph_remaining: Option<usize>,
    /// The VRAM that holds a graph Image's VRAM-tier banks (`vram_groups`).
    graph_vram: [Option<crate::memory::ObjectId>; 16],
    /// The cache's chunks the activation placed in VRAM, in slot order.
    graph_cache_vram: [Option<crate::memory::ObjectId>; crate::model::MAX_CACHE_CHUNKS],
    /// The program banks' VRAM copy, the program arena's layout.
    graph_program_vram: Option<crate::memory::ObjectId>,
    /// The program list the graph model binds, in charged RAM that
    /// outlives the Code reading it.
    graph_programs: Option<crate::platform::objects::RamBuffer>,
    /// The copy-engine probe, once the control plane asked for it.
    copy_probe: Option<copy_probe::CopyProbe>,
    copies: copies::Copies,
    native_upload: Option<
        core::result::Result<
            image::activation::upload::Upload<'static>,
            (
                crate::engine::objects::Error,
                Option<image::activation::upload::Upload<'static>>,
                Option<crate::gpu::device::channels::Taken<'static>>,
            ),
        >,
    >,
    native_upload_started: bool,
    upload_wait: Option<(u64, [u64; 2], bool, image::activation::upload::Admission)>,
    native_upload_done: bool,
    native_code: Option<
        core::result::Result<
            image::activation::code::Code<'static>,
            (
                crate::engine::objects::Error,
                Option<image::activation::code::Code<'static>>,
            ),
        >,
    >,
    native_code_started: bool,
    native_code_done: bool,
    native_resources: Option<
        core::result::Result<
            image::activation::resources::Resources<'static>,
            (
                crate::engine::objects::Error,
                Option<image::activation::resources::Resources<'static>>,
            ),
        >,
    >,
    native_resources_started: bool,
    /// Last Resources admission site/demand reported for this activation.
    code_wait: Option<(u64, u64, u64, u64)>,
    resources_wait: Option<(u64, u8, u64, u64, u8, bool)>,
    native_resources_done: bool,
    native_acceptance: Option<
        core::result::Result<
            image::activation::acceptance::Acceptance,
            (
                crate::engine::objects::Error,
                Option<image::activation::acceptance::Acceptance>,
            ),
        >,
    >,
    native_acceptance_started: bool,
    native_acceptance_done: bool,
    /// A wake's stage boundaries on the wall clock.
    timing: crate::image::activation::timing::Timing,
    /// A woken graph Image's cache and banks stayed in VRAM through its park.
    resident_graph: bool,
    /// A parked graph Image's RAM tier pool maps, carried from its wake to
    /// its next retained entry (`GraphMemory::pool`).
    graph_pool: Option<crate::image::activation::residency::Residency>,
    graph_pool_published: bool,
    graph_pool_settled: bool,
    /// Whether the GPU event rings' refusal was reported.
    events_refused: bool,
}

/// These are sequential owner wall intervals, including scheduling gaps and
/// earlier-stage re-polls. Upload includes the body's streaming read work;
/// they are not CPU-only counters or an extra activation Step.
fn activation_stage(
    timing: &mut crate::image::activation::timing::Timing,
    stage: crate::image::activation::timing::Stage,
    instance: u64,
    ticket: u64,
) {
    unsafe {
        let Some(row) = timing.enter(stage, envelope::role_now_ns()) else {
            return;
        };
        use crate::log::{role_hex, write_str};
        write_str(c"ROLE_IMAGE activation_stage instance=".as_ptr().cast());
        role_hex(instance);
        write_str(c" ticket=".as_ptr().cast());
        role_hex(ticket);
        write_str(c" stage=".as_ptr().cast());
        write_str(row.stage.name().as_ptr().cast());
        write_str(c" start_ns=".as_ptr().cast());
        role_hex(row.start);
        write_str(c" end_ns=".as_ptr().cast());
        role_hex(row.end);
        write_str(c" elapsed_ns=".as_ptr().cast());
        role_hex(row.elapsed);
        write_str(c" step_elapsed_ns=".as_ptr().cast());
        role_hex(row.total);
        write_str(
            c"; owner_wall_interval_includes_poll_gaps\n"
                .as_ptr()
                .cast(),
        );
        if row.ready {
            // The wake's measured time is what waking this Instance again
            // costs, and it opens the window its demand is counted over
            // (`policy::budget::value`).
            if let Ok(registered) = crate::engine::owner::registry::get(instance) {
                registered.observe_wake(row.total, row.end);
            }
            write_str(c"ROLE_IMAGE activation_total instance=".as_ptr().cast());
            role_hex(instance);
            write_str(c" ticket=".as_ptr().cast());
            role_hex(ticket);
            write_str(c" elapsed_ns=".as_ptr().cast());
            role_hex(row.total);
            write_str(c"; prepare_through_ready_owner_wall\n".as_ptr().cast());
        }
    }
}

/// The tier a native activation's KV is reserved in first: RAM when its
/// Instance's VRAM share (`registry::vram_share`, design.md 6, quote 186),
/// less what the activation already holds in VRAM, cannot hold it.
fn native_kv_tier(
    code: &image::activation::code::Code<'static>,
    layout: image::activation::resources::KvLayout,
) -> crate::memory::Tier {
    let share = unsafe { crate::engine::owner::registry::vram_share(code.instance()) }.unwrap_or(0);
    match image::activation::resources::Resources::kv_over_share(code, layout, share) {
        Ok(true) => crate::memory::Tier::Ram,
        _ => crate::memory::Tier::Vram,
    }
}

/// Name the admission boundary before Resources owns a Step. The ordinary
/// Resources watchdog cannot describe a wait that precedes construction.
/// Observe the original ledger; this neither allocates nor changes admission.
unsafe fn resources_wait(
    last: &mut Option<(u64, u8, u64, u64, u8, bool)>,
    instance: u64,
    site: u8,
    tokens: u64,
    bytes: u64,
    tier: crate::memory::Tier,
    reclaiming: bool,
) {
    let key = (instance, site, tokens, bytes, tier as u8, reclaiming);
    if *last == Some(key) {
        return;
    }
    *last = Some(key);
    #[cfg(all(target_os = "none", not(test)))]
    {
        puts(if site >= 5 {
            c"ROLE_NATIVE_RESOURCES progress instance="
        } else if site == 4 {
            c"ROLE_NATIVE_RESOURCES admission instance="
        } else {
            c"ROLE_NATIVE_RESOURCES_WAIT instance="
        });
        envelope::role_hex(instance);
        puts(c" site=");
        puts(match site {
            0 => c"parked_restore",
            1 => c"cold_state",
            2 => c"initial_state",
            4 => c"cold_growth_declined",
            5 => c"construct",
            6 => c"prepared",
            _ => c"device_arenas",
        });
        for (name, value) in [
            (c" tokens=", tokens),
            (c" bytes=", bytes),
            (
                if site >= 5 {
                    c" device_tier="
                } else {
                    c" first_tier="
                },
                tier as u64,
            ),
            (c" reclaiming=", u64::from(reclaiming)),
        ] {
            puts(name);
            envelope::role_hex(value);
        }
        let share = crate::engine::owner::registry::vram_share(instance).unwrap_or(0);
        puts(c" vram_share=");
        envelope::role_hex(share);
        puts(c" pending_tokens=");
        envelope::role_hex(
            crate::engine::owner::registry::get(instance)
                .map_or(0, |instance| instance.pending_state_tokens()),
        );
        crate::platform::objects::with_memory(|memory| {
            for (tier, free, largest) in [
                (crate::memory::Tier::Ram, c" ram_free=", c" ram_largest="),
                (crate::memory::Tier::Vram, c" vram_free=", c" vram_largest="),
            ] {
                let stats = memory.stats(tier);
                puts(free);
                envelope::role_hex(stats.free_bytes);
                puts(largest);
                envelope::role_hex(stats.largest_free);
                puts(if tier == crate::memory::Tier::Ram {
                    c" own_ram="
                } else {
                    c" own_vram="
                });
                envelope::role_hex(memory.owned(instance, tier).1);
            }
            puts(c" free_records=");
            envelope::role_hex(memory.occupancy().1 as u64);
            puts(c" ram_held=");
            envelope::role_hex(memory.held());
        });
        puts(if site == 4 {
            c"; original_capacity_continues_live_growth_path_unchanged\n"
        } else if site >= 5 {
            c"; original_resources_construction_boundary\n"
        } else {
            c"; original_owners_retained_before_resources_start\n"
        });
    }
}

/// Only a cold Resources construction may choose a different capacity: a
/// retained state or an already reserved growth extent keeps its own layout.
fn pending_cold_state(
    previous: u32,
    pending: u64,
    query: impl FnOnce(u32) -> crate::Result<crate::model::StateLayout>,
) -> crate::Result<Option<crate::model::StateLayout>> {
    let wanted = pending.min(u64::from(u32::MAX)) as u32;
    if wanted <= previous {
        return Ok(None);
    }
    match query(wanted) {
        Ok(layout) if layout.kv_tokens > previous => Ok(Some(layout)),
        Ok(_) | Err(crate::Error::Capacity) => Ok(None),
        Err(error) => Err(error),
    }
}

/// A cold Image has no live KV to copy. Pending aggregate demand may prefer
/// a larger initial pool, but that is optional: refusing that larger backing
/// must not block reconstruction of its already retained capacity. Otherwise
/// the one pipeline can park every neighbour for an oversized queued pool.
/// The normal live growth/admission path still serves the queued demand.
enum ColdState<T> {
    Original,
    Expanded(T),
}
fn reserve_cold_state<T>(
    previous: u32,
    pending: u64,
    query: impl FnOnce(u32) -> crate::Result<crate::model::StateLayout>,
    reserve: impl FnOnce(crate::model::StateLayout) -> crate::Result<Option<T>>,
) -> crate::Result<ColdState<T>> {
    let Some(layout) = pending_cold_state(previous, pending, query)? else {
        return Ok(ColdState::Original);
    };
    match reserve(layout)? {
        Some(state) => Ok(ColdState::Expanded(state)),
        None => Ok(ColdState::Original),
    }
}

#[cfg(test)]
mod pending_state_tests {
    use super::pending_cold_state;
    use crate::{model::StateLayout, Error};

    #[test]
    fn cold_capacity_uses_buffered_demand_before_allocating_the_first_pool() {
        let selected = pending_cold_state(8192, 34793, |tokens| {
            assert_eq!(tokens, 34793);
            Ok(StateLayout {
                kv_tokens: tokens,
                kv_stride: 4096,
                kv_bytes: 2 << 20,
                input_bytes: 4096,
                metadata_bytes: 4096,
                metadata_source_bytes: 4096,
                page_tokens: 1,
            })
        })
        .unwrap()
        .unwrap();
        assert_eq!(selected.kv_tokens, 34793);
        assert_eq!(selected.kv_bytes, 2 << 20);
        for pending in [0, 8191, 8192] {
            assert!(
                pending_cold_state(8192, pending, |_| panic!("no new layout needed"))
                    .unwrap()
                    .is_none()
            );
        }
    }

    #[test]
    fn cold_query_preserves_fixed_models_and_reports_actual_layout_errors() {
        assert!(pending_cold_state(8192, 34793, |_| Err(Error::Capacity))
            .unwrap()
            .is_none());
        assert!(matches!(
            pending_cold_state(8192, 34793, |_| Err(Error::Invalid)),
            Err(Error::Invalid)
        ));
        assert!(pending_cold_state(8192, u64::MAX, |tokens| {
            assert_eq!(tokens, u32::MAX);
            Err(Error::Capacity)
        })
        .unwrap()
        .is_none());
    }
}

impl Owner {
    /// The one Image pipeline, fed by startup and runtime catalogue requests.
    pub(crate) unsafe fn new(
        system_ptr: *mut crate::platform::system::System<crate::disk::nvme_device::Disk>,
        models: &'static dyn crate::model::activation::Factory,
    ) -> Self {
        Self {
            schedule_table: crate::engine::policy::schedule::Table::configured(),
            models,
            boot: crate::platform::boot::Boot::new(envelope::role_now_ns()),
            system_ptr,
            gpu_settled: false,
            gpu_space: None,
            native_channels: None,
            native_sources: image::loading::NativeSources::new(),
            current_source: None,
            source_publication: None,
            runtime_operation: None,
            restoring: None,
            restore_failed: false,
            restore_channel: None,
            restore_tokens: 0,
            restore_growth: None,
            next_activation_step: 1,
            retained_activations: None,
            cache_probed: false,
            refused_activation: None,
            native_catalogue_done: false,
            native_image: None,
            native_image_done: false,
            native_tokenizer: None,
            body: None,
            body_done: false,
            body_admitted: false,
            graph_body: false,
            graph_code_site: 0,
            graph_code_bindings: 0,
            graph_residency: None,
            graph_residency_done: false,
            graph_remaining: None,
            graph_vram: [None; 16],
            graph_cache_vram: [None; crate::model::MAX_CACHE_CHUNKS],
            graph_program_vram: None,
            graph_programs: None,
            copy_probe: None,
            copies: copies::Copies::new(),
            native_upload: None,
            pending_room: None,
            wake_wait: None,
            blocked_wake: None,
            native_upload_started: false,
            upload_wait: None,
            native_upload_done: false,
            native_code: None,
            native_code_started: false,
            native_code_done: false,
            native_resources: None,
            native_resources_started: false,
            code_wait: None,
            resources_wait: None,
            native_resources_done: false,
            native_acceptance: None,
            native_acceptance_started: false,
            native_acceptance_done: false,
            timing: Default::default(),
            resident_graph: false,
            graph_pool: None,
            graph_pool_published: false,
            graph_pool_settled: false,
            events_refused: false,
        }
    }

    pub(crate) const STAGE_COUNT: usize = STAGES.len();
    /// Shared startup timing only; this carries no activation completion proof.
    pub(crate) fn startup(&mut self) -> &mut crate::platform::boot::Boot {
        &mut self.boot
    }
    pub(crate) unsafe fn start_catalogue(
        &mut self,
        tokenizer: Option<&'static [u8]>,
        free_step: u64,
    ) {
        self.native_tokenizer = tokenizer;
        let start = (|| {
            let catalogue = (&*self.system_ptr)
                .catalogue()
                .map_err(|_| crate::Error::Invalid)?;
            self.retained_activations = Some(super::Retained::new(&catalogue)?);
            self.start_next_image(free_step.checked_add(1).ok_or(crate::Error::Capacity)?)
        })();
        if let Err(code) = start {
            self.native_image_done = true;
            self.boot.fail(envelope::role_now_ns());
            puts(c"ROLE_NATIVE_IMAGE source_error code=");
            envelope::role_hex(code as u64);
            puts(c"; owners_retained\n");
        }
    }
    pub(crate) unsafe fn poll_stage(&mut self, index: usize, gpu_settled: bool) {
        self.gpu_settled = gpu_settled;
        if index == 0 {
            self.pending_room = None;
        }
        // What a stage allocates belongs to the Instance it activates.
        let instance = self
            .native_image
            .as_ref()
            .and_then(|r| r.as_ref().ok())
            .and_then(|i| i.instance())
            .unwrap_or(0);
        let previous = crate::platform::objects::act_for(instance);
        STAGES[index](self);
        crate::platform::objects::act_for(previous);
    }
    pub(crate) unsafe fn finish_pass(&mut self) -> bool {
        if let Err(error) = self.yield_room() {
            crate::log::note(
                b"ROLE_IMAGE activation_defer_refused code=",
                &[(b"", error as u64)],
            );
        }
        self.mark_stages();
        if let (Some(Ok(channels)), Some(Ok(space))) =
            (self.native_channels.as_mut(), self.gpu_space.as_mut())
        {
            self.copies.collect(channels, space);
        }
        if let Err(code) = self.copies.bind_instances() {
            puts(c"ROLE_COPY_POOL bind_refused code=");
            envelope::role_hex(code as u64);
            puts(c"; owners_retained\n");
        }
        self.service_copy_probe();
        self.service_counter_clear();
        // The GPU's fault ring and access counters, every pass: a fault is
        // reported as it lands, not only by the Step deadline it stalls.
        // With `demand-faults` each fault of a bound channel then goes to
        // the KV tail its Instance declared (`Retained::serve_faults`).
        if let Some(Ok(space)) = self.gpu_space.as_mut() {
            let retained = &mut self.retained_activations;
            #[cfg(feature = "demand-faults")]
            let mut faults = [None; crate::gpu::device::events::PER_PASS];
            #[cfg(feature = "demand-faults")]
            let mut drained = 0;
            let serviced = space.service_events_with(
                |event, binding, configuration, epoch| {
                    if let Some(images) = retained.as_mut() {
                        images.observe_access(event, &binding, configuration, epoch);
                    }
                },
                |_fault, _binding| {
                    #[cfg(feature = "demand-faults")]
                    if let Some(slot) = faults.get_mut(drained) {
                        *slot = Some((_fault, _binding));
                        drained += 1;
                    }
                },
            );
            if let Err(code) = serviced {
                if !self.events_refused {
                    self.events_refused = true;
                    puts(c"ROLE_GPU_EVENTS start_refused code=");
                    envelope::role_hex(code as u64);
                    puts(c"\n");
                }
            }
            #[cfg(feature = "demand-faults")]
            if let Some(images) = self.retained_activations.as_mut() {
                images.serve_faults(space, &faults[..drained]);
            }
        }
        let placed = match (self.retained_activations.as_mut(), self.gpu_space.as_mut()) {
            (Some(images), Some(Ok(space))) => match self.copies.prefix(images, space) {
                Ok(progress) => progress,
                Err(code) => {
                    puts(c"ROLE_COPY_POOL prefix_refused code=");
                    envelope::role_hex(code as u64);
                    puts(c"; owners_retained\n");
                    false
                }
            },
            _ => false,
        };
        placed
    }
    pub(crate) fn set_copy_table(&self, table: crate::gpu::copy::Table) {
        self.copies.set_table(table);
    }
    pub(crate) fn set_schedule_table(&mut self, table: crate::engine::policy::schedule::Table) {
        self.schedule_table = table;
    }

    /// One original idle copy channel services counter epochs; the prefix
    /// copy engine keeps its own accepted work and failure ownership.
    unsafe fn service_counter_clear(&mut self) {
        let Some(Ok(space)) = self.gpu_space.as_mut() else {
            return;
        };
        if let Err(code) = self.copies.counter(space) {
            puts(c"ROLE_GPU_EVENTS clear_step_refused code=");
            envelope::role_hex(code as u64);
            puts(c"; owners_retained\n");
        }
    }

    /// Every stage's position, as one number: which stages have started,
    /// which have finished. A pass that leaves it unchanged moved nothing,
    /// so the driver spins instead of re-polling devices that are idle.
    pub(crate) fn progress(&self) -> u32 {
        positions(
            [
                self.native_image_done,
                self.body_done,
                self.graph_residency_done,
                self.native_upload_started,
                self.native_upload_done,
                self.native_code_started,
                self.native_code_done,
                self.native_resources_started,
                self.native_resources_done,
                self.native_acceptance_started,
                self.native_acceptance_done,
            ]
            .as_slice(),
        )
    }

    /// Consume the original restored GPU's Space/channel ports exactly once.
    pub(crate) unsafe fn attach_gpu(
        &mut self,
        gpu: &mut crate::gpu::device::Restore<'static, crate::disk::nvme_device::Disk>,
    ) {
        self.gpu_space = Some(crate::gpu::device::space::Space::new(gpu));
        if matches!(self.gpu_space, Some(Ok(_))) {
            puts(c"ROLE_NATIVE_RESOURCES private_space_ready; model_image_pending\n");
            // Number 10's ModelOS side, a record and not a gate:
            // what each tier holds once the OS and the GPU are
            // up, before any model activates.
            let (vram, ram) = crate::platform::objects::with_memory(|m| {
                (
                    m.stats(crate::memory::Tier::Vram),
                    m.stats(crate::memory::Tier::Ram),
                )
            });
            puts(c"ROLE_MEMORY before_models vram_total=");
            envelope::role_hex(vram.total_bytes);
            puts(c" vram_free=");
            envelope::role_hex(vram.free_bytes);
            puts(c" ram_total=");
            envelope::role_hex(ram.total_bytes);
            puts(c" ram_free=");
            envelope::role_hex(ram.free_bytes);
            puts(c"\n");
            self.native_channels = Some(gpu.take_channels());
            match self.native_channels.as_mut().unwrap() {
                Ok(channels) => {
                    // One copy context moves prompt checkpoints' shadows to
                    // RAM beside compute (`memory::tier::prefix`), once the
                    // probe has seen it copy inside the owner's Space.
                    copy_probe::request();
                    puts(c"ROLE_NATIVE_RESOURCES channels_ready count=");
                    envelope::role_hex(channels.len() as u64);
                    // The same selected reader opened
                    // before the GPU is the one the
                    // activation consumes; a second
                    // open would claim the function
                    // twice.
                    puts(c"; model_image_pending\n");
                    // The source cursor was started by the sealed
                    // payload stage. Never open a second reader
                    // for that source as a GPU fallback.
                }
                Err((code, _)) => {
                    self.boot.fail(envelope::role_now_ns());
                    puts(c"ROLE_NATIVE_RESOURCES channels_error code=");
                    envelope::role_hex(*code as u64);
                    puts(c"; owners_retained\n");
                }
            }
        } else {
            self.boot.fail(envelope::role_now_ns());
            puts(c"ROLE_NATIVE_RESOURCES private_space_error; owners_retained code=");
            if let Some(Err((code, _))) = self.gpu_space.as_ref() {
                envelope::role_hex(*code as u64);
            }
            puts(c"\n");
        }
    }

    pub(crate) fn parked_instances(&self) -> impl Iterator<Item = u64> + '_ {
        self.retained_activations
            .iter()
            .flat_map(|retained| retained.parked_instances())
    }
    /// Accept Engine's actual Instance/ticket, preserving wake priority
    /// and every original Image/channel/grown-capacity owner.
    pub(crate) fn wake(
        &mut self,
        instance: u64,
        request: crate::step::PlacementRequest,
    ) -> crate::Result<()> {
        if !matches!(
            self.creation_state(),
            crate::image::activation::registration::CreationState::Vacant
        ) {
            return Err(crate::Error::State);
        }
        let wake = self
            .retained_activations
            .as_mut()
            .ok_or(crate::Error::State)?
            .take_wake(instance, request)?;
        self.resume_wake(wake);
        Ok(())
    }
    /// The RAM `instance`'s wake needs back (`Retained::wake_need`).
    pub(crate) unsafe fn note_wake_wait(
        &mut self,
        instance: u64,
        need: u64,
        free: u64,
        reclaiming: bool,
    ) {
        let peer = self
            .retained_activations
            .as_ref()
            .and_then(|r| r.reclaim_wait(instance));
        let key = (instance, need, reclaiming, peer);
        if self.wake_wait != Some(key) {
            self.wake_wait = Some(key);
            crate::log::note(
                b"ROLE_IMAGE wake_wait instance=",
                &[
                    (b"", instance),
                    (b" site=", 0),
                    (b" ram_need=", need),
                    (b" ram_free=", free),
                    (b" reclaiming=", u64::from(reclaiming)),
                    (b" settling_instance=", peer.map_or(0, |p| p.0)),
                    (b" settling_flags=", peer.map_or(0, |p| p.1)),
                ],
            );
        }
    }
    pub(crate) fn clear_wake_wait(&mut self) {
        self.wake_wait = None;
    }
    pub(crate) unsafe fn note_blocked_wake(&mut self) {
        let blocked = self
            .retained_activations
            .as_ref()
            .and_then(|r| r.blocked_wake());
        if blocked != self.blocked_wake {
            self.blocked_wake = blocked;
            if let Some((id, flags)) = blocked {
                crate::log::note(
                    b"ROLE_IMAGE retained_wake_wait instance=",
                    &[(b"", id), (b" flags=", flags)],
                );
            }
        }
    }
    pub(crate) fn wake_need(&self, instance: u64) -> u64 {
        self.retained_activations
            .as_ref()
            .and_then(|images| images.wake_need(instance))
            .unwrap_or(0)
    }
    /// Ask the other Instances for RAM on `asker`'s behalf
    /// (`Retained::request_room`); false: nothing is reclaimable.
    /// # Safety
    /// The serialized owner, as `request_room`.
    pub(crate) unsafe fn request_room_ram(&mut self, asker: u64) -> bool {
        self.retained_activations
            .as_mut()
            .is_some_and(|images| images.request_room(crate::memory::Tier::Ram, asker))
    }
    /// Refuse `instance`'s wake for RAM (`Retained::refuse_wake`).
    /// # Safety
    /// The serialized owner and registry.
    pub(crate) unsafe fn refuse_wake(
        &mut self,
        instance: u64,
        request: crate::step::PlacementRequest,
        need: u64,
        free: u64,
    ) -> crate::Result<()> {
        self.retained_activations
            .as_mut()
            .ok_or(crate::Error::State)?
            .refuse_wake(instance, request, need, free)
    }
    pub(crate) fn creation_state(&self) -> crate::image::activation::registration::CreationState {
        use crate::image::activation::registration::CreationState;
        if !self.native_catalogue_done {
            CreationState::Catalogue
        } else if self.runtime_operation.is_some() || self.native_image.is_some() {
            CreationState::Occupied(self.runtime_operation)
        } else {
            CreationState::Vacant
        }
    }
    /// Accept exactly one Engine-selected operation, using this retained
    /// Image source. Partial failure retains its original stage owner.
    pub(crate) unsafe fn create(&mut self, source: u64, operation: u64) -> crate::Result<()> {
        if !matches!(
            self.creation_state(),
            crate::image::activation::registration::CreationState::Vacant
        ) {
            return Err(crate::Error::State);
        }
        let retained = self
            .retained_activations
            .as_ref()
            .ok_or(crate::Error::State)?;
        let image =
            retained.fork_source(source, self.next_activation_step, envelope::role_now_ns());
        if let Err((error, None)) = &image {
            return Err(*error);
        }
        self.current_source = Some(source);
        self.runtime_operation = Some(operation);
        self.restore_failed = false;
        self.native_image = Some(image);
        self.reset_image_stages();
        // A created Instance's first activation is timed as a wake is.
        self.timing.begin(envelope::role_now_ns());
        Ok(())
    }
    pub(crate) fn source_publication(
        &mut self,
    ) -> Option<crate::image::activation::registration::Source> {
        // Enumeration promises copies/post can name this source. register()
        // publishes its key/name before take_parts associates the Instance;
        // start_next_image has only begun reading that metadata. RQ1-large
        // count-2 posted in that gap and routed Flash to an unregistered id.
        self.native_image.as_ref()?.as_ref().ok()?.instance()?;
        self.source_publication.take()
    }
    /// The same owner already retained every fenced stage. Engine verifies
    /// its Instance and marks the operation Ready before this input is cleared.
    pub(crate) fn completed_creation(&self) -> Option<u64> {
        self.runtime_operation.filter(|_| {
            !self.restore_failed && self.native_acceptance_done && self.native_image.is_none()
        })
    }
    pub(crate) fn creation_completed(&mut self, result: crate::Result<()>) {
        match result {
            Ok(()) => self.runtime_operation = None,
            Err(error) => {
                self.restore_failed = true;
                self.boot.fail(unsafe { envelope::role_now_ns() });
                puts(c"ROLE_IMAGE_LOAD_RESULT_ERROR code=");
                unsafe { envelope::role_hex(error as u64) };
                puts(c"; completed_owners_retained\n");
            }
        }
    }

    /// Move the original retained owners into the already vacant pipeline:
    /// a fully evicted Image starts from its reader, a parked one from what
    /// its park retained (its body, its parked Code and state, a graph
    /// Image's residency). The same stages run either way, as on first
    /// activation. wake checks that vacancy before taking another wake.
    fn resume_wake(&mut self, wake: super::lifecycle::Wake) {
        if wake.suspended.is_some() {
            self.resume_suspended(wake);
            return;
        }
        let now = unsafe { envelope::role_now_ns() };
        self.current_source = Some(wake.source);
        self.restoring = Some(wake.request);
        self.restore_failed = false;
        // A deferred first activation has no channel: Upload takes a fresh
        // one for it, as for a first activation.
        self.restore_channel = wake.channel;
        self.restore_tokens = wake.state_tokens;
        self.restore_growth = wake.growth;
        self.next_activation_step = self
            .next_activation_step
            .max(wake.next)
            .max(wake.request.ticket);
        self.native_image = Some(Ok(wake.image));
        self.reset_image_stages();
        self.timing.begin(now);
        if let Some(mut body) = wake.body {
            // Admitted at first activation: its parts are the body's.
            self.native_image_done = true;
            self.graph_body = !body.is_native();
            let resumed = if body.is_native() {
                body.resume_ram(self.next_activation_step, now)
            } else {
                Ok(())
            };
            self.body = Some(match resumed {
                Ok(()) => Ok(body),
                Err(error) => Err((error, body)),
            });
        }
        // A growth kept its weights mapped, whether its body kept their RAM
        // copy or dropped it: nothing is copied, and the engine joins the body's
        // fresh Step over them (`Upload::rejoin`), where Code and Resources
        // follow as on any wake.
        if let Some(mut upload) = wake.upload {
            self.native_upload_started = true;
            let joined = match (self.body.as_mut(), self.restore_channel.take()) {
                (Some(Ok(body)), Some(channel)) => unsafe { upload.rejoin(body, channel) },
                (_, channel) => Err((crate::Error::State, channel)),
            };
            match joined {
                Ok(()) => {
                    self.native_upload_done = true;
                    self.native_upload = Some(Ok(upload));
                }
                Err((error, channel)) => {
                    self.restore_channel = channel;
                    self.native_upload = Some(Err((error, Some(upload), None)));
                }
            }
        }
        if let Some(graph) = wake.graph {
            self.graph_residency = Some(Ok(graph.residency));
            self.graph_programs = Some(graph.programs);
            self.graph_code_bindings = graph.bindings;
            self.graph_vram = graph.memory.banks;
            self.graph_cache_vram = graph.memory.cache;
            self.graph_program_vram = graph.memory.programs;
            self.graph_pool = graph.memory.pool;
            self.graph_pool_published = graph.memory.pool_published;
            self.graph_pool_settled = graph.memory.pool_settled;
            self.graph_residency_done = true;
            self.resident_graph = true;
        }
        self.native_code = wake.code.map(Ok);
        self.native_resources = wake.resources.map(Ok);
    }
    /// A wake's stage boundary, read from the stage flags once a pass.
    fn mark_stages(&mut self) {
        use crate::image::activation::timing::Stage;
        let Some(request) = self.restoring else {
            return;
        };
        let bind = self
            .native_acceptance
            .as_ref()
            .is_some_and(|a| a.as_ref().is_ok_and(|a| a.is_prepared() && a.has_binding()));
        let stage = if bind {
            Stage::Bind
        } else if self.native_acceptance_started {
            Stage::Acceptance
        } else if self.native_resources_started {
            Stage::State
        } else if self.native_code_started {
            Stage::Code
        } else if self.native_upload_started {
            Stage::Upload
        } else {
            return;
        };
        let instance = match self.body.as_ref() {
            Some(Ok(body)) => body.instance(),
            Some(Err((_, body))) => body.instance(),
            None => 0,
        };
        activation_stage(&mut self.timing, stage, instance, request.ticket);
    }

    /// A failed cold native activation does not own the serving pipeline
    /// forever. Move its original partial owners to Retained without retiring
    /// accepted work, then let another Image wake. Boot failures before Serving
    /// and graph/resource owners are not claimed by this native early-stage path.
    pub(crate) unsafe fn retain_failed_native(&mut self) -> crate::Result<bool> {
        if !self.restore_failed
            || self.restoring.is_none()
            || self.runtime_operation.is_some()
            || self.graph_body
            || self.native_resources.is_some()
            || self.native_acceptance.is_some()
            || self.boot.stage != Some(crate::platform::boot::Stage::Serving)
        {
            return Ok(false);
        }
        let Some(Ok(image)) = self.native_image.as_ref() else {
            return Ok(false);
        };
        if image.graph().is_some() {
            return Ok(false);
        }
        let instance = image.instance().ok_or(crate::Error::State)?;
        let source = self.current_source.ok_or(crate::Error::State)?;
        // There is exactly one free channel capability: still in restore,
        // or returned by a refused Upload constructor. An Upload may itself
        // retain its accepted channel and cannot be dismantled here.
        if self.restore_channel.is_some()
            && self
                .native_upload
                .as_ref()
                .is_some_and(|upload| matches!(upload, Err((_, _, Some(_)))))
        {
            return Err(crate::Error::State);
        }
        let error = self
            .body
            .as_ref()
            .and_then(|body| match body {
                Ok(body) => body.failed_error(),
                Err((error, _)) => Some(*error),
            })
            .or_else(|| {
                self.native_upload
                    .as_ref()
                    .and_then(|u| u.as_ref().err())
                    .map(|(e, _, _)| *e)
            })
            .or_else(|| {
                self.native_code
                    .as_ref()
                    .and_then(|c| c.as_ref().err())
                    .map(|(e, _)| *e)
            });
        let Some(error) = error else { return Ok(false) };
        let retained = self
            .retained_activations
            .as_mut()
            .ok_or(crate::Error::State)?;
        retained.reserve()?;
        let Some(Ok(image)) = self.native_image.take() else {
            unreachable!()
        };
        let body = self.body.take().map(|body| match body {
            Ok(body) | Err((_, body)) => body,
        });
        let mut channel = self.restore_channel.take();
        let upload = self.native_upload.take().and_then(|upload| match upload {
            Ok(upload) => Some(upload),
            Err((_, upload, returned)) => {
                if returned.is_some() {
                    channel = returned;
                }
                upload
            }
        });
        let code = self.native_code.take().and_then(|code| match code {
            Ok(code) => Some(code),
            Err((_, code)) => code,
        });
        retained.keep_failed_native(
            image,
            source,
            instance,
            body,
            upload,
            code,
            channel,
            self.restore_growth.take(),
            self.next_activation_step,
            error,
        );
        self.restoring = None;
        self.restore_failed = false;
        self.current_source = None;
        // The per-Image error remains in its failed retained entry and raw
        // receipt. Do not poison a different Image's registration after boot
        // already reached Serving; the boot origin/stage are unchanged.
        self.boot.failed = None;
        self.reset_image_stages();
        #[cfg(all(target_os = "none", not(test)))]
        {
            puts(c"ROLE_IMAGE failed_native_retained instance=");
            envelope::role_hex(instance);
            puts(c" code=");
            envelope::role_hex(error as u64);
            puts(c"; original_partial_owners_retained_pipeline_vacant\n");
        }
        Ok(true)
    }
    /// A constructor Capacity refusal accepted no Code work. Withdraw the
    /// wake placement, retain all original owners for asynchronous drainage,
    /// and leave this same Instance eligible for a later wake.
    unsafe fn defer_code_capacity(&mut self) -> crate::Result<bool> {
        let Some(request) = self.restoring else {
            return Ok(false);
        };
        if self.runtime_operation.is_some()
            || self.graph_body
            || self.native_resources.is_some()
            || self.native_acceptance.is_some()
            || !matches!(self.body, Some(Ok(_)))
            || !matches!(self.native_upload, Some(Ok(_)))
            || !self.native_code.as_ref().is_some_and(|code| {
                matches!(code,
                Err((crate::Error::Capacity, Some(code))) if code.unposted_capacity())
            })
        {
            return Ok(false);
        }
        let Some(Ok(image)) = self.native_image.as_ref() else {
            return Ok(false);
        };
        let instance = image.instance().ok_or(crate::Error::State)?;
        let source = self.current_source.ok_or(crate::Error::State)?;
        let retained = self
            .retained_activations
            .as_mut()
            .ok_or(crate::Error::State)?;
        retained.reserve()?;
        crate::engine::owner::registry::get(instance)?.refuse_wake(request.ticket)?;
        let Some(Ok(image)) = self.native_image.take() else {
            unreachable!()
        };
        let body = self.body.take().map(|owner| match owner {
            Ok(owner) | Err((_, owner)) => owner,
        });
        let Some(Ok(upload)) = self.native_upload.take() else {
            unreachable!()
        };
        let Some(Err((_, Some(code)))) = self.native_code.take() else {
            unreachable!()
        };
        retained.keep_retry_native(
            image,
            source,
            instance,
            body,
            Some(upload),
            Some(code),
            self.restore_channel.take(),
            self.restore_growth.take(),
            self.restore_tokens,
            self.next_activation_step,
        );
        self.restoring = None;
        self.current_source = None;
        self.restore_failed = false;
        self.boot.failed = None;
        self.reset_image_stages();
        crate::log::note(
            b"ROLE_IMAGE capacity_deferred instance=",
            &[(b"", instance), (b" ticket=", request.ticket)],
        );
        Ok(true)
    }
    /// Return a stage refusal once; no control table is written by Image.
    pub(crate) fn creation_failure(
        &mut self,
    ) -> Option<crate::image::activation::registration::Failure> {
        if self.restore_failed || (self.runtime_operation.is_none() && self.restoring.is_none()) {
            return None;
        }
        let error = self
            .native_image
            .as_ref()
            .and_then(|r| r.as_ref().err())
            .map(|(e, _)| *e)
            .or_else(|| {
                self.body
                    .as_ref()
                    .and_then(|r| r.as_ref().err())
                    .map(|(e, _)| *e)
            })
            .or_else(|| {
                self.native_upload
                    .as_ref()
                    .and_then(|r| r.as_ref().err())
                    .map(|(e, _, _)| *e)
            })
            .or_else(|| {
                self.native_code
                    .as_ref()
                    .and_then(|r| r.as_ref().err())
                    .map(|(e, _)| *e)
            })
            .or_else(|| {
                self.native_resources
                    .as_ref()
                    .and_then(|r| r.as_ref().err())
                    .map(|(e, _)| *e)
            })
            .or_else(|| {
                self.native_acceptance
                    .as_ref()
                    .and_then(|r| r.as_ref().err())
                    .map(|(e, _)| *e)
            })
            .or_else(|| self.boot.stopped().map(|_| crate::Error::State));
        let error = error?;
        if error == crate::Error::Capacity && unsafe { self.defer_code_capacity() }.unwrap_or(false)
        {
            return None;
        }
        self.restore_failed = true;
        Some(crate::image::activation::registration::Failure {
            operation: self.runtime_operation,
            instance: self
                .native_image
                .as_ref()
                .and_then(|r| r.as_ref().ok())
                .and_then(|i| i.instance()),
            error,
        })
    }

    fn reset_image_stages(&mut self) {
        self.pending_room = None;
        self.native_image_done = false;
        self.body_done = false;
        self.body_admitted = false;
        self.native_upload_started = false;
        self.upload_wait = None;
        self.native_upload_done = false;
        self.native_code_started = false;
        self.native_code_done = false;
        self.native_resources_started = false;
        self.resources_wait = None;
        self.code_wait = None;
        self.native_resources_done = false;
        self.native_acceptance_started = false;
        self.native_acceptance_done = false;
        self.graph_body = false;
        self.graph_residency_done = false;
        self.graph_remaining = None;
        self.resident_graph = false;
    }

    /// Start the next catalogue source with the same reader/stage pipeline.
    /// A fresh VA lease has no accepted users; earlier mappings and actual
    /// compiler/channel owners remain retained independently.
    unsafe fn start_next_image(&mut self, first_step: u64) -> crate::Result<()> {
        let catalogue = (&*self.system_ptr)
            .catalogue()
            .map_err(|_| crate::Error::Invalid)?;
        match self.native_sources.next(&catalogue)? {
            Some((index, source)) => {
                self.current_source = Some(u64::from(index) + 1);
                puts(c"ROLE_NATIVE_CATALOGUE source_index=");
                envelope::role_hex(index as u64);
                puts(c"; same_activation_owner\n");
                // Publish this source so the control plane can name it: a
                // copy request names `slot + 1`, and the row carries the
                // device and the admission the request will need.
                let (device, bytes) = match source {
                    image::ModelSource::Native { image } => (image.device, image.bytes),
                    image::ModelSource::Graph { initializer, .. } => {
                        (initializer.device, initializer.bytes)
                    }
                };
                self.source_publication = Some(crate::image::activation::registration::Source {
                    slot: u64::from(index),
                    device: u64::from(device),
                    bytes,
                });
                self.native_image = Some(image::activation::Activation::open(
                    source,
                    first_step,
                    envelope::role_now_ns(),
                    self.models,
                ));
                // A first activation is timed from here to ready, as a wake
                // is (`policy::budget::value`).
                self.timing.begin(envelope::role_now_ns());
            }
            None => {
                self.native_catalogue_done = true;
                puts(c"ROLE_NATIVE_CATALOGUE exhausted loaded=");
                envelope::role_hex(self.retained_activations.as_ref().map_or(0, |r| r.len()) as u64);
                puts(c"; unsupported_formats_unbound\n");
            }
        }
        Ok(())
    }

    /// Preserve every completed owner before progressing another Image. Static
    /// views target each owner's charged immovable frame, not these handles.
    unsafe fn continue_images(&mut self) -> crate::Result<()> {
        // A graph Image's loaded parts are its body and in-place residency;
        // a native Image's are its body and upload. Code, Resources and
        // Acceptance are the same owners either way.
        let graph = self.graph_residency_done;
        let loaded = if graph {
            matches!(self.body, Some(Ok(_)))
                && matches!(self.graph_residency, Some(Ok(_)))
                && self.graph_programs.is_some()
        } else {
            matches!(self.body, Some(Ok(_))) && matches!(self.native_upload, Some(Ok(_)))
        };
        if self.retained_activations.is_none()
            || !loaded
            || !matches!(self.native_image, Some(Ok(_)))
            || !matches!(self.native_code, Some(Ok(_)))
            || !matches!(self.native_resources, Some(Ok(_)))
            || !matches!(self.native_acceptance, Some(Ok(_)))
        {
            return Err(crate::Error::State);
        }
        let first_step = self
            .native_resources
            .as_ref()
            .and_then(|r| r.as_ref().ok())
            .ok_or(crate::Error::State)?
            .completed_id()?
            .checked_add(1)
            .ok_or(crate::Error::Capacity)?;
        let image = self
            .native_image
            .take()
            .ok_or(crate::Error::State)?
            .ok()
            .ok_or(crate::Error::State)?;
        let code = self
            .native_code
            .take()
            .ok_or(crate::Error::State)?
            .ok()
            .ok_or(crate::Error::State)?;
        let resources = self
            .native_resources
            .take()
            .ok_or(crate::Error::State)?
            .ok()
            .ok_or(crate::Error::State)?;
        let acceptance = self
            .native_acceptance
            .take()
            .ok_or(crate::Error::State)?
            .ok()
            .ok_or(crate::Error::State)?;
        // A graph Image retains its residency and the bank its programs are
        // read from; a native one retains the upload that staged it.
        let body = self
            .body
            .take()
            .ok_or(crate::Error::State)?
            .ok()
            .ok_or(crate::Error::State)?;
        let (upload, residency) = if graph {
            let residency = self
                .graph_residency
                .take()
                .ok_or(crate::Error::State)?
                .ok()
                .ok_or(crate::Error::State)?;
            let programs = self.graph_programs.take().ok_or(crate::Error::State)?;
            let memory = super::GraphMemory {
                banks: core::mem::replace(&mut self.graph_vram, [None; 16]),
                cache: core::mem::replace(
                    &mut self.graph_cache_vram,
                    [None; crate::model::MAX_CACHE_CHUNKS],
                ),
                programs: self.graph_program_vram.take(),
                pool: self.graph_pool.take(),
                pool_published: core::mem::take(&mut self.graph_pool_published),
                pool_settled: core::mem::take(&mut self.graph_pool_settled),
            };
            let upload = match self.native_upload.take() {
                Some(Ok(upload)) => Some(upload),
                None => None,
                Some(failed) => {
                    self.native_upload = Some(failed);
                    return Err(crate::Error::State);
                }
            };
            (upload, Some((residency, programs, memory)))
        } else {
            let upload = self
                .native_upload
                .take()
                .ok_or(crate::Error::State)?
                .ok()
                .ok_or(crate::Error::State)?;
            (Some(upload), None)
        };
        let held = crate::engine::image_activation::Completed::new(
            image, body, upload, code, resources, acceptance, residency,
        )
        .from_source(self.current_source.ok_or(crate::Error::State)?);
        match self
            .retained_activations
            .as_mut()
            .ok_or(crate::Error::State)?
            .push(held)
        {
            Ok(()) => {}
            Err((e, held)) => {
                self.refused_activation = Some(held);
                return Err(e);
            }
        }
        self.next_activation_step = first_step;
        if self.runtime_operation.is_some() {
            // Engine consumes the completed outcome and checks actual Ready.
            return Ok(());
        }
        if self.restoring.take().is_some() {
            self.restore_tokens = 0;
            return Ok(());
        }
        // The cursor, not a model/default ordinal, decides whether to continue.
        self.start_next_image(first_step)?;
        if !self.native_catalogue_done {
            self.reset_image_stages();
        }
        Ok(())
    }

    /// Read the selected Native Image and bind its tokenizer.
    unsafe fn native_image(&mut self) {
        if !self.native_image_done {
            match self.native_image.as_mut() {
                Some(Ok(image)) => match image.poll(envelope::role_now_ns()) {
                    Ok(true) => {
                        // Metadata can overlap firmware. Returning registration
                        // facts waits for the same original GPU startup seam.
                        if !self.gpu_settled {
                            return;
                        }
                        self.native_image_done = true;
                    }
                    Ok(false) => {}
                    Err(code) => {
                        self.native_image_done = true;
                        self.boot.fail(envelope::role_now_ns());
                        puts(c"ROLE_NATIVE_IMAGE_ERROR phase=");
                        for byte in image.phase().bytes() {
                            envelope::write_byte(byte);
                        }
                        puts(c" code=");
                        envelope::role_hex(code as u64);
                        // The disk's own check, then its class, then the
                        // queue's: a poll error names only "quarantined".
                        // A deadline below 10 s with nothing refused means
                        // the read itself stalled, so name its progress.
                        let (remaining, flight) = image.progress();
                        puts(c" remaining=");
                        envelope::role_hex(remaining);
                        puts(c" in_flight=");
                        envelope::role_hex(flight as u64);
                        let (site, cause, queue) = image.refusal();
                        puts(c" site=");
                        envelope::role_hex(site as u64);
                        puts(c" cause=");
                        envelope::role_hex(cause as u64);
                        puts(c" queue_site=");
                        envelope::role_hex(queue as u64);
                        puts(c"; owners_retained\n");
                    }
                },
                Some(Err((code, _))) => {
                    self.native_image_done = true;
                    self.boot.fail(envelope::role_now_ns());
                    puts(c"ROLE_NATIVE_IMAGE_ERROR prepare_code=");
                    envelope::role_hex(*code as u64);
                    puts(c"; owners_retained\n");
                }
                None => {}
            }
        }
    }

    /// Return original parsed Image facts; Engine owns publication, text and
    /// Instance registration. No body may consume the reader before its reply.
    pub(crate) unsafe fn registration(
        &mut self,
    ) -> Option<crate::Result<crate::image::activation::registration::Registration>> {
        if !self.native_image_done || self.body.is_some() || self.boot.stopped().is_some() {
            return None;
        }
        let image = self.native_image.as_mut()?.as_mut().ok()?;
        Some((|| {
            use crate::image::activation::registration::{Description, Registration};
            let (description, name, weights, tokenizer) = if let Some(directory) = image.graph() {
                let facts = directory.description();
                let tokenizer = directory
                    .part(crate::image::Part::Tokenizer)
                    .map_err(crate::Error::from)?
                    .or(self.native_tokenizer)
                    .ok_or(crate::Error::State)?;
                (
                    Description::Graph(image.graph_model()?.facts()),
                    facts.name,
                    image.graph_bytes()?,
                    tokenizer,
                )
            } else {
                let directory = image.directory()?;
                (
                    Description::Native(directory.envelope().map_err(|_| crate::Error::Invalid)?),
                    directory.name().map_err(|_| crate::Error::Invalid)?,
                    image.header()?.weights().bytes,
                    self.native_tokenizer.ok_or(crate::Error::State)?,
                )
            };
            puts(if description.native() {
                c"ROLE_NATIVE_IMAGE admitted key="
            } else {
                c"ROLE_NATIVE_IMAGE graph_admitted key="
            });
            envelope::role_hex(description.key());
            puts(c" directory_bytes=");
            if let Some(directory) = image.graph() {
                envelope::role_hex(directory.initializer_bytes());
                puts(c" context=");
                envelope::role_hex(directory.description().context);
                puts(c" vocab=");
                envelope::role_hex(u64::from(directory.description().vocab));
            } else {
                envelope::role_hex(image.header()?.directory().bytes);
            }
            puts(c"; activation_pending\n");
            Ok(Registration {
                source: self.current_source.ok_or(crate::Error::State)?,
                operation: self.runtime_operation,
                instance: image.instance(),
                description,
                name,
                weights,
                tokenizer,
            })
        })())
    }
    /// Continue this same admitted Image with Engine's registered identity.
    /// Registration is not Ready; Body/Code/Resources/Acceptance must fence.
    pub(crate) unsafe fn registered(&mut self, result: crate::Result<u64>) {
        let parts = (|| {
            let instance = result?;
            let image = self
                .native_image
                .as_mut()
                .and_then(|r| r.as_mut().ok())
                .ok_or(crate::Error::State)?;
            self.graph_body = image.graph().is_some();
            if self.graph_body {
                image.take_graph(instance)
            } else {
                image.take_parts(instance)
            }
        })();
        match parts {
            Ok(parts) => {
                puts(if self.graph_body {
                    c"ROLE_GRAPH_INSTANCE registered id="
                } else {
                    c"ROLE_NATIVE_INSTANCE registered id="
                });
                envelope::role_hex(parts.instance);
                puts(c"; activating\n");
                self.body = Some(image::activation::body::Body::new(
                    parts,
                    envelope::role_now_ns(),
                ));
                // A constructor failure can reach creation_failure before
                // body_step polls it. Name this boundary permanently too.
                if let Some(Err((error, body))) = self.body.as_ref() {
                    crate::log::note(
                        b"ROLE_NATIVE_BODY_ERROR prepare_code=",
                        &[(b"", *error as u64), (b" instance=", body.instance())],
                    );
                }
            }
            Err(error) => {
                self.body_done = true;
                self.boot.fail(envelope::role_now_ns());
                puts(c"ROLE_IMAGE_REGISTRATION_ERROR code=");
                envelope::role_hex(error as u64);
                puts(c"; original_metadata_and_reader_retained\n");
            }
        }
    }

    /// Pre-I/O graph RAM pressure uses the same retained room queue as Code
    /// and Resources. A room wait never runs the device watchdog or accepts I/O.
    unsafe fn graph_body_ram_wait(&mut self, now: u64) -> bool {
        if !self.graph_body {
            return false;
        }
        let Some(Ok(body)) = self.body.as_ref() else {
            return false;
        };
        if body.failed_error().is_some() || body.ram_demand().is_none() {
            return false;
        }
        let short = match body.graph_ram_needs_room() {
            Ok(short) => short,
            Err(crate::Error::Capacity) => true,
            // Malformed geometry still reaches Body's original error receipt.
            Err(_) => return false,
        };
        if !short {
            if let Some(Ok(body)) = self.body.as_mut() {
                body.admitted(now);
            }
            return false;
        }
        let instance = body.instance();
        if !self.request_room_ram(instance) {
            self.pending_room = Some((suspended::Site::BodyRam, crate::memory::Tier::Ram));
        }
        true
    }

    /// One Body stage for every source projection. Alias placement waits
    /// before the same read lifecycle; allocation pressure and failures are
    /// handled once and retain the original Body and any accepted Step.
    unsafe fn body_step(&mut self) {
        if self.body_done {
            return;
        }
        if self.graph_body_ram_wait(envelope::role_now_ns()) {
            return;
        }
        if let Some(Ok(body)) = self.body.as_ref() {
            if self.graph_body
                && body.failed_error().is_none()
                && self.retained_activations.as_mut().is_some_and(|images| {
                    images.request_graph_aliases(body.instance(), &body.directory())
                })
            {
                if let Some(Ok(body)) = self.body.as_mut() {
                    body.wait_for_aliases(envelope::role_now_ns());
                }
                return;
            }
        }
        // A catalogue Image's first activation reads its whole native body
        // into RAM. That need is admitted before the first read, by the rule
        // a wake's is (`policy::budget::admit_ram`): it starts when it fits,
        // waits while lower-value RAM is reclaimed for it, held out of the
        // RAM caches meanwhile (`Retained::hold_activation`), and, when
        // nothing is reclaimable, the Instance is deferred
        // (`defer_activation`) instead of waiting out its 120 s admission in
        // the one pipeline, which no wake could then use (rq1-count-2's
        // fourth Image, `ROLE_NATIVE_BODY_ERROR code=5 phase=ram_admission`).
        if !self.body_admitted && self.restoring.is_none() && self.runtime_operation.is_none() {
            if let Some(Ok(body)) = self.body.as_ref() {
                if let (Some(need), None) = (body.ram_need(), body.failed_error()) {
                    use crate::engine::policy::budget::{admit_ram, RamAdmission};
                    let instance = body.instance();
                    let free = crate::platform::objects::free_bytes();
                    if let Some(images) = self.retained_activations.as_mut() {
                        images.hold_activation(instance, need);
                    }
                    match admit_ram(need, free, || self.request_room_ram(instance)) {
                        RamAdmission::Start => {}
                        RamAdmission::Wait => return,
                        RamAdmission::Refuse => {
                            self.defer_activation(instance, need, free);
                            return;
                        }
                    }
                    if let Some(Ok(body)) = self.body.as_mut() {
                        body.admitted(envelope::role_now_ns());
                    }
                }
            }
            if let Some(Ok(body)) = self.body.as_ref() {
                self.body_admitted = !body.is_native();
            }
        }
        // Admit the actual native backing geometry before the first disk
        // read, for a cold wake as well as a first activation. A query/hold
        // alone cannot keep another Instance's growth out of those extents.
        if !self.body_admitted {
            let admission = match self.body.as_mut() {
                Some(Ok(body)) if body.is_native() => Some((
                    body.instance(),
                    body.ram_need().unwrap_or(0),
                    body.reserve_native_ram(),
                )),
                _ => None,
            };
            if let Some((instance, need, admission)) = admission {
                match admission {
                    Ok(true) => {
                        if let Some(Ok(body)) = self.body.as_mut() {
                            body.admitted(envelope::role_now_ns());
                        }
                        self.body_admitted = true;
                    }
                    Ok(false) => {
                        if !self.request_room_ram(instance) {
                            let free = crate::platform::objects::free_bytes();
                            let first = self.retained_activations.as_mut().is_some_and(|images| {
                                images.refusal(c"native_staging", instance, need, free)
                            });
                            if first {
                                if let Some(observation) = self
                                    .body
                                    .as_ref()
                                    .and_then(|body| body.as_ref().ok())
                                    .and_then(|body| body.staging_refusal())
                                {
                                    puts(c"ROLE_NATIVE_STAGING_REFUSED instance=");
                                    envelope::role_hex(instance);
                                    for (name, value) in [
                                        (c" demand_bytes=", observation.0),
                                        (c" demand_alignment=", observation.1),
                                        (c" free_at_refusal=", observation.2),
                                        (c" largest_aligned=", observation.3),
                                        (c" free_records=", observation.4),
                                        (c" unposted_pieces=", observation.5),
                                    ] {
                                        puts(name);
                                        envelope::role_hex(value);
                                    }
                                    puts(c"; before_unposted_rollback_no_io_accepted\n");
                                }
                            }
                            if self.restoring.is_some() {
                                let _ = self.defer_cold_staging(need, free);
                            } else if self.runtime_operation.is_none() {
                                self.defer_activation(instance, need, free);
                            } else {
                                // Nothing was read: retain this same Body and
                                // control operation in the ordinary room queue.
                                self.pending_room =
                                    Some((suspended::Site::BodyRam, crate::memory::Tier::Ram));
                            }
                        }
                        return;
                    }
                    Err(error) => {
                        if let Some(Ok(body)) = self.body.take() {
                            self.body = Some(Err((error, body)));
                        }
                    }
                }
            }
        }
        let Some(result) = self.body.as_mut() else {
            return;
        };
        let (body, result, prepared) = match result {
            Ok(body) => {
                let result = body.poll(envelope::role_now_ns());
                (body, result, true)
            }
            Err((error, body)) => (body, Err(*error), false),
        };
        match result {
            Ok(true) => {
                self.body_done = true;
                if self.graph_body {
                    Self::report_graph_body(body);
                } else {
                    puts(c"ROLE_NATIVE_BODY disk_steps_complete; original_modules_parsed weights_bytes=");
                    envelope::role_hex(body.source(image::NativePart::Weights).bytes);
                    puts(c" rotary_bytes=");
                    envelope::role_hex(body.source(image::NativePart::Rotary).bytes);
                    puts(c" programs_bytes=");
                    envelope::role_hex(body.source(image::NativePart::Programs).bytes);
                    puts(c"; gpu_upload_pending\n");
                }
            }
            Ok(false) => {
                if body.ram_demand().is_some() {
                    if let Some(images) = self.retained_activations.as_mut() {
                        images.request_room(crate::memory::Tier::Ram, body.instance());
                    }
                }
            }
            Err(error) => {
                self.body_done = true;
                self.boot.fail(envelope::role_now_ns());
                puts(if self.graph_body {
                    c"ROLE_GRAPH_BODY_ERROR "
                } else {
                    c"ROLE_NATIVE_BODY_ERROR "
                });
                puts(if prepared { c"code=" } else { c"prepare_code=" });
                envelope::role_hex(error as u64);
                puts(c" phase=");
                for byte in body.phase().bytes() {
                    envelope::write_byte(byte);
                }
                puts(c" site=");
                envelope::role_hex(body.site() as u64);
                puts(c" detail=");
                envelope::role_hex(body.diagnostic());
                puts(c" span=");
                envelope::role_hex(body.span());
                puts(c" extent_bytes=");
                envelope::role_hex(body.extent_bytes());
                if let Some(demand) = body.ram_demand() {
                    puts(c" demand_bytes=");
                    envelope::role_hex(demand.size() as u64);
                    puts(c" demand_alignment=");
                    envelope::role_hex(demand.align() as u64);
                    puts(c" largest_aligned=");
                    envelope::role_hex(crate::platform::objects::with_memory(|m| {
                        m.largest_free_aligned(crate::memory::Tier::Ram, demand.align() as u64)
                            .unwrap_or(0)
                    }));
                }
                puts(c" ram_objects=");
                envelope::role_hex(crate::platform::objects::with_memory(|m| {
                    m.objects()
                        .filter(|o| o.location.tier == crate::memory::Tier::Ram)
                        .count()
                }) as u64);
                puts(c" objects=");
                envelope::role_hex(
                    crate::platform::objects::with_memory(|m| m.objects().count()) as u64,
                );
                puts(c" object_capacity=");
                envelope::role_hex(crate::platform::objects::OBJECTS as u64);
                puts(c"; owners_retained\n");
            }
        }
    }

    /// Return a cold wake whose unposted staging reservation was refused.
    unsafe fn defer_cold_staging(&mut self, need: u64, free: u64) -> crate::Result<()> {
        if !matches!(self.native_image, Some(Ok(_))) || self.native_upload_started {
            return Err(crate::Error::State);
        }
        self.retained_activations
            .as_mut()
            .ok_or(crate::Error::State)?
            .reserve()?;
        let mut body = match self.body.take() {
            Some(Ok(body)) => body,
            other => {
                self.body = other;
                return Err(crate::Error::State);
            }
        };
        let next = match body.next_step_id() {
            Ok(next) => next.max(self.next_activation_step),
            Err(error) => {
                self.body = Some(Ok(body));
                return Err(error);
            }
        };
        match body.retire() {
            Ok(true) => {}
            Ok(false) => {
                self.body = Some(Ok(body));
                return Err(crate::Error::State);
            }
            Err(error) => {
                self.body = Some(Ok(body));
                return Err(error);
            }
        }
        let parts = match body.into_parts(next) {
            Ok(parts) => parts,
            Err((error, body)) => {
                self.body = Some(Ok(body));
                return Err(error);
            }
        };
        let Some(Ok(image)) = self.native_image.as_mut() else {
            unreachable!()
        };
        match image.return_parts(parts) {
            Ok(()) => {}
            Err((error, parts)) => {
                self.body = Some(image::activation::body::Body::new(
                    parts,
                    envelope::role_now_ns(),
                ));
                return Err(error);
            }
        }
        self.next_activation_step = next;
        self.return_unread_wake(need, free)
    }
    /// No Body, Upload or GPU work may remain when a wake returns to the
    /// retained table. A later request takes the same Image/channel again.
    unsafe fn return_unread_wake(&mut self, need: u64, free: u64) -> crate::Result<()> {
        if self.body.is_some()
            || self.native_upload_started
            || self.native_upload.is_some()
            || self.native_code.is_some()
            || self.native_resources.is_some()
            || self.native_acceptance.is_some()
        {
            return Err(crate::Error::State);
        }
        let instance = self
            .native_image
            .as_ref()
            .and_then(|r| r.as_ref().ok())
            .and_then(|image| image.instance())
            .ok_or(crate::Error::State)?;
        let request = self.restoring.ok_or(crate::Error::State)?;
        let source = self.current_source.ok_or(crate::Error::State)?;
        let retained = self
            .retained_activations
            .as_mut()
            .ok_or(crate::Error::State)?;
        retained.reserve()?;
        super::super::owner::registry::get(instance)?.refuse_wake(request.ticket)?;
        let Some(Ok(image)) = self.native_image.take() else {
            unreachable!()
        };
        retained.return_unread_wake(
            image,
            source,
            instance,
            self.restore_channel.take(),
            self.restore_tokens,
            self.restore_growth.take(),
            need,
            self.next_activation_step,
        );
        let _ = retained.refusal(c"wake_staging", instance, need, free);
        self.restoring = None;
        self.restore_failed = false;
        self.current_source = None;
        self.reset_image_stages();
        Ok(())
    }

    /// A catalogue Image's first activation whose RAM nothing reclaimable
    /// can provide: no read was posted, so its body gives its reader back
    /// to the Image, the Instance is held as a fully evicted one with its
    /// need as its hold (`Retained::defer`, `Instance::defer_activation`),
    /// and the catalogue goes on. Its first request wakes it through the one
    /// pipeline once RAM frees. One `ROLE_RAM_REFUSED what=activation` line
    /// names it; a deferral refused before its body was given back leaves
    /// the activation waiting, as before.
    unsafe fn defer_activation(&mut self, instance: u64, need: u64, free: u64) {
        let deferred = (|| -> crate::Result<()> {
            let registered = super::super::owner::registry::get(instance)?;
            if registered.state() != crate::InstanceState::Activating
                || registered.holds_requests()
                || !matches!(self.native_image, Some(Ok(_)))
            {
                return Err(crate::Error::State);
            }
            let source = self.current_source.ok_or(crate::Error::State)?;
            self.retained_activations
                .as_mut()
                .ok_or(crate::Error::State)?
                .reserve()?;
            let mut body = match self.body.take() {
                Some(Ok(body)) => body,
                other => {
                    self.body = other;
                    return Err(crate::Error::State);
                }
            };
            // Nothing was read: only its read table goes, then the reader.
            let next = match body.next_step_id() {
                Ok(next) => next.max(self.next_activation_step),
                Err(error) => {
                    self.body = Some(Ok(body));
                    return Err(error);
                }
            };
            match body.retire() {
                Ok(true) => {}
                Ok(false) => {
                    self.body = Some(Err((crate::Error::State, body)));
                    return Err(crate::Error::State);
                }
                Err(error) => {
                    self.body = Some(Err((error, body)));
                    return Err(error);
                }
            }
            let parts = match body.into_parts(next) {
                Ok(parts) => parts,
                Err((error, body)) => {
                    self.body = Some(Err((error, body)));
                    return Err(error);
                }
            };
            let Some(Ok(image)) = self.native_image.as_mut() else {
                return Err(crate::Error::State);
            };
            if let Err((error, parts)) = image.return_parts(parts) {
                // The reader cannot go back: keep it, posted nothing, unused.
                core::mem::forget(parts);
                self.body_done = true;
                self.boot.fail(envelope::role_now_ns());
                return Err(error);
            }
            registered.defer_activation()?;
            let Some(Ok(image)) = self.native_image.take() else {
                return Err(crate::Error::State);
            };
            let images = self
                .retained_activations
                .as_mut()
                .ok_or(crate::Error::State)?;
            images.defer(image, source, instance, need, next);
            let _ = images.refusal(c"activation", instance, need, free);
            self.next_activation_step = self.next_activation_step.max(next);
            self.start_next_image(
                self.next_activation_step
                    .checked_add(1)
                    .ok_or(crate::Error::Capacity)?,
            )?;
            if !self.native_catalogue_done {
                self.reset_image_stages();
            }
            Ok(())
        })();
        if let Err(code) = deferred {
            let named = self
                .retained_activations
                .as_mut()
                .is_some_and(|images| images.refusal(c"activation_kept", instance, need, free));
            if named {
                puts(c"ROLE_IMAGE activation_defer_refused code=");
                envelope::role_hex(code as u64);
                puts(c"\n");
            }
        }
    }

    unsafe fn native_upload_start(&mut self) {
        if !self.native_upload_started {
            if let (Some(Ok(body)), Some(Ok(space)), Some(Ok(channels))) = (
                self.body.as_mut(),
                self.gpu_space.as_mut(),
                self.native_channels.as_mut(),
            ) {
                if body.is_native() && !self.body_admitted {
                    return;
                }
                if !body.is_native() {
                    if !self.graph_residency_done || !self.body_done {
                        return;
                    }
                    if !self
                        .graph_residency
                        .as_ref()
                        .is_some_and(|r| r.as_ref().is_ok_and(|r| r.mappings().is_ok()))
                    {
                        return;
                    }
                }
                let admission = body
                    .is_native()
                    .then(|| image::activation::upload::Upload::admission(body).ok())
                    .flatten();
                if let Some((admission, tier)) =
                    admission.and_then(|a| a.tier().map(|tier| (a, tier)))
                {
                    let reclaiming = admission.reclaim(|tier| {
                        self.retained_activations
                            .as_mut()
                            .is_some_and(|images| images.request_room(tier, body.instance()))
                    });
                    let bytes =
                        image::activation::upload::Upload::device_bytes(body).unwrap_or([0; 2]);
                    let key = (body.instance(), bytes, reclaiming, admission);
                    if self.upload_wait != Some(key) {
                        self.upload_wait = Some(key);
                        puts(c"ROLE_NATIVE_UPLOAD_WAIT instance=");
                        envelope::role_hex(body.instance());
                        puts(c" weights_bytes=");
                        envelope::role_hex(bytes[0]);
                        puts(c" rotary_bytes=");
                        envelope::role_hex(bytes[1]);
                        puts(c" reclaiming=");
                        envelope::role_hex(u64::from(reclaiming));
                        puts(c" tier=");
                        envelope::role_hex(tier as u64);
                        puts(c" reclaim_possible=");
                        envelope::role_hex(u64::from(admission.possible()));
                        crate::platform::objects::with_memory(|memory| {
                            for (tier, free, largest) in [
                                (crate::memory::Tier::Vram, c" vram_free=", c" vram_largest="),
                                (crate::memory::Tier::Ram, c" ram_free=", c" ram_largest="),
                            ] {
                                puts(free);
                                envelope::role_hex(memory.stats(tier).free_bytes);
                                puts(largest);
                                envelope::role_hex(
                                    memory.largest_free_aligned(tier, 2 << 20).unwrap_or(0),
                                );
                            }
                            puts(c" free_records=");
                            envelope::role_hex(memory.occupancy().1 as u64);
                        });
                        puts(c"; original_upload_target_admission\n");
                    }
                    if !reclaiming {
                        self.pending_room = Some((suspended::Site::Upload, tier));
                    }
                    return;
                }
                self.native_upload_started = true;
                let channel = match self.restore_channel.take() {
                    Some(channel) => Ok(channel),
                    None => super::super::owner::registry::workload_class(body.instance())
                        .map_err(|_| crate::gpu::Error::Missing)
                        .and_then(|class| {
                            channels.take_compute_for(self.schedule_table.priority(class))
                        }),
                };
                match channel {
                    Ok(channel) => {
                        self.native_upload = Some(if body.is_native() {
                            image::activation::upload::Upload::new(
                                body,
                                channel,
                                space,
                                envelope::role_now_ns(),
                            )
                        } else {
                            let mappings = self
                                .graph_residency
                                .as_ref()
                                .and_then(|r| r.as_ref().ok())
                                .and_then(|r| r.mappings().ok())
                                .expect("drained graph residency checked above");
                            image::activation::upload::Upload::new_cache(
                                body,
                                mappings,
                                channel,
                                space,
                                envelope::role_now_ns(),
                                self.resident_graph,
                            )
                        })
                    }
                    Err(code) => {
                        self.native_upload_done = true;
                        self.boot.fail(envelope::role_now_ns());
                        puts(c"ROLE_NATIVE_UPLOAD_ERROR channel_code=");
                        envelope::role_hex(code as u64);
                        puts(c"; owners_retained\n");
                    }
                }
            }
        }
    }

    /// Poll the upload to its fence, or its error.
    unsafe fn native_upload(&mut self) {
        if !self.native_upload_done {
            if let (Some(upload), Some(Ok(body)), Some(Ok(space))) = (
                self.native_upload.as_mut(),
                self.body.as_mut(),
                self.gpu_space.as_mut(),
            ) {
                match upload {
                    Ok(upload) => match if body.is_native() {
                        upload.poll(body, space, envelope::role_now_ns())
                    } else {
                        upload.poll_cache(body, space, envelope::role_now_ns())
                    } {
                        Ok(true) => {
                            self.native_upload_done = true;
                            if !body.is_native() {
                                puts(c"ROLE_GRAPH_CACHE_UPLOAD fenced chunks=");
                                envelope::role_hex(body.cache_chunks() as u64);
                                puts(c" banks=");
                                envelope::role_hex(upload.banks_copied() as u64);
                                puts(c" vram_chunks=");
                                envelope::role_hex(body.cache_vram_chunks() as u64);
                                if let Ok([tier1, mapped, vram, va]) = upload.bank_census(body) {
                                    puts(c" tier1_banks=");
                                    envelope::role_hex(tier1);
                                    puts(c" mapped=");
                                    envelope::role_hex(mapped);
                                    puts(c" in_vram=");
                                    envelope::role_hex(vram);
                                    puts(c" first_va=");
                                    envelope::role_hex(va);
                                }
                                puts(c"; one_reused_staging_original_channel\n");
                                return;
                            }
                            puts(c"ROLE_NATIVE_UPLOAD tensors_fenced queue=");
                            envelope::role_hex(upload.queue_id() as u64);
                            let parts = upload.tensor_parts().unwrap();
                            puts(c" weights_bytes=");
                            envelope::role_hex(parts[0].source.bytes);
                            puts(c" rotary_bytes=");
                            envelope::role_hex(parts[1].source.bytes);
                            puts(c" weights_extents=");
                            envelope::role_hex((1 + parts[0].more.len()) as u64);
                            puts(c" rotary_extents=");
                            envelope::role_hex((1 + parts[1].more.len()) as u64);
                            puts(c"; code_kv_binding_pending\n");
                        }
                        Ok(false) => {
                            if let Some(tier) = upload.map_waiting() {
                                let reclaiming =
                                    self.retained_activations.as_mut().is_some_and(|images| {
                                        images.request_room(tier, body.instance())
                                    });
                                if !reclaiming {
                                    self.pending_room = Some((suspended::Site::UploadMap, tier));
                                }
                            }
                        }
                        Err(code) => {
                            self.native_upload_done = true;
                            self.boot.fail(envelope::role_now_ns());
                            puts(c"ROLE_NATIVE_UPLOAD_ERROR code=");
                            envelope::role_hex(code as u64);
                            puts(c" map_index=");
                            envelope::role_hex(upload.map_index() as u64);
                            if let Some(e) = upload.mmu_error() {
                                puts(c" mmu_code=");
                                envelope::role_hex(e as u64);
                            }
                            puts(c"; owners_retained\n");
                        }
                    },
                    Err((code, upload, _channel)) => {
                        self.native_upload_done = true;
                        self.boot.fail(envelope::role_now_ns());
                        puts(c"ROLE_NATIVE_UPLOAD_ERROR prepare_code=");
                        envelope::role_hex(*code as u64);
                        if let Some(u) = upload {
                            if let Some(e) = u.mmu_error() {
                                puts(c" mmu_code=");
                                envelope::role_hex(e as u64);
                            }
                        }
                        puts(c"; owners_retained\n");
                    }
                }
            }
        }
    }

    /// Start code once the upload fenced.
    unsafe fn native_code_start(&mut self) {
        if self.graph_residency_done && !self.native_code_started {
            if !self.native_upload_done {
                return;
            }
            if matches!(self.graph_residency, Some(Ok(_))) {
                self.native_code_started = true;
                if let Err(code) = self.graph_code_start() {
                    self.native_code_done = true;
                    self.boot.fail(envelope::role_now_ns());
                    puts(c"ROLE_GRAPH_CODE_ERROR start_code=");
                    envelope::role_hex(code as u64);
                    puts(c" site=");
                    envelope::role_hex(self.graph_code_site as u64);
                    let ram = crate::platform::objects::with_memory(|m| {
                        m.stats(crate::memory::Tier::Ram)
                    });
                    puts(c" objects=");
                    envelope::role_hex(crate::platform::objects::with_memory(|m| {
                        m.objects().count()
                    }) as u64);
                    puts(c" ram_objects=");
                    envelope::role_hex(ram.allocations as u64);
                    puts(c" ram_free=");
                    envelope::role_hex(ram.free_bytes);
                    puts(c" ram_largest=");
                    envelope::role_hex(ram.largest_free);
                    puts(c"; owners_retained\n");
                } else {
                    // The graph form's answer to `graph_code_pending`: its
                    // bindings and programs came from the Image's kernel list,
                    // through the same Code the native form uses.
                    puts(c"ROLE_GRAPH_CODE graph_bound bindings=");
                    envelope::role_hex(self.graph_code_bindings as u64);
                    puts(c"; graph_acceptance_pending\n");
                }
            }
            return;
        }
        // A parked native Code kept its modules in VRAM: it resumes over the
        // new pieces, joined to the same Step (`Code::resume_native`).
        if self.body_done
            && self.native_upload_done
            && !self.native_code_started
            && self
                .native_code
                .as_ref()
                .is_some_and(|code| code.as_ref().is_ok_and(|code| code.parked()))
        {
            let (Some(Ok(body)), Some(Ok(tensors))) =
                (self.body.as_mut(), self.native_upload.as_mut())
            else {
                return;
            };
            let Some(Ok(mut code)) = self.native_code.take() else {
                return;
            };
            self.native_code_started = true;
            self.native_code = Some(match code.resume_native(body, tensors) {
                Ok(()) => Ok(code),
                Err(error) => Err((error, Some(code))),
            });
            return;
        }
        if self.body_done && self.native_upload_done && !self.native_code_started {
            if let (Some(Ok(body)), Some(Ok(tensors)), Some(Ok(space))) = (
                self.body.as_ref(),
                self.native_upload.as_mut(),
                self.gpu_space.as_mut(),
            ) {
                if !body.is_native() {
                    return;
                };
                if let Ok(Some(tier)) =
                    image::activation::code::Code::room(body, tensors, self.models)
                {
                    let key = crate::platform::objects::with_memory(|memory| {
                        let stats = memory.stats(tier);
                        (
                            tier as u64,
                            stats.free_bytes,
                            stats.largest_free,
                            memory.occupancy().1 as u64,
                        )
                    });
                    if self.code_wait != Some(key) {
                        self.code_wait = Some(key);
                        crate::log::note(
                            b"ROLE_NATIVE_CODE_WAIT instance=",
                            &[
                                (b"", body.instance()),
                                (b" tier=", key.0),
                                (b" free=", key.1),
                                (b" largest=", key.2),
                                (b" records=", key.3),
                            ],
                        );
                    }
                    let reclaiming = self
                        .retained_activations
                        .as_mut()
                        .is_some_and(|images| images.request_room(tier, body.instance()));
                    if !reclaiming {
                        self.pending_room = Some((suspended::Site::Code, tier));
                    }
                    return;
                }
                self.native_code_started = true;
                self.native_code = Some(image::activation::code::Code::new(
                    body,
                    tensors,
                    space,
                    envelope::role_now_ns(),
                    self.models,
                ));
            }
        }
    }

    /// Poll code to its fence, or its error.
    unsafe fn native_code(&mut self) {
        // Retained modules still carry their old completion. The current
        // wake must rebind them after its new tensor upload before polling.
        if self.native_code_started && !self.native_code_done {
            if let (Some(code), Some(Ok(space))) =
                (self.native_code.as_mut(), self.gpu_space.as_mut())
            {
                let body = match self.body.as_mut() {
                    Some(Ok(body)) => Some(body),
                    _ => None,
                };
                match code {
                    Ok(code) => match code.poll(body, space, envelope::role_now_ns()) {
                        Ok(true) => {
                            self.native_code_done = true;
                            let layout = code.layout();
                            puts(c"ROLE_NATIVE_CODE modules_fenced count=");
                            envelope::role_hex(layout.modules as u64);
                            puts(c" entries=");
                            envelope::role_hex(layout.entries as u64);
                            puts(c" functions=");
                            envelope::role_hex(layout.functions as u64);
                            puts(c" staging_bytes=");
                            envelope::role_hex(layout.staging_bytes as u64);
                            puts(c"; kv_inputs_binding_pending\n");
                        }
                        Ok(false) => {}
                        Err(error) => {
                            self.native_code_done = true;
                            self.boot.fail(envelope::role_now_ns());
                            puts(c"ROLE_NATIVE_CODE_ERROR code=");
                            envelope::role_hex(error as u64);
                            puts(c" map_index=");
                            envelope::role_hex(code.map_index() as u64);
                            let (mmu, module) = code.errors();
                            if let Some(e) = mmu {
                                puts(c" mmu_code=");
                                envelope::role_hex(e as u64);
                            }
                            if let Some(e) = module {
                                puts(c" module_code=");
                                envelope::role_hex(e as u64);
                            }
                            puts(c"; owners_retained\n");
                        }
                    },
                    Err((error, code)) => {
                        self.native_code_done = true;
                        self.boot.fail(envelope::role_now_ns());
                        puts(c"ROLE_NATIVE_CODE_ERROR prepare_code=");
                        envelope::role_hex(*error as u64);
                        if let Some(code) = code {
                            let (mmu, module) = code.errors();
                            if let Some(e) = mmu {
                                puts(c" mmu_code=");
                                envelope::role_hex(e as u64);
                            }
                            if let Some(e) = module {
                                puts(c" module_code=");
                                envelope::role_hex(e as u64);
                            }
                        }
                        puts(c"; owners_retained\n");
                    }
                }
            }
        }
    }

    /// Start resources once code fenced.
    unsafe fn native_resources_start(&mut self) {
        // A parked state restores into the same Step (`Resources::resume_state`).
        if self.native_code_done
            && !self.native_resources_started
            && self
                .native_resources
                .as_ref()
                .is_some_and(|r| r.as_ref().is_ok_and(|r| r.parked_state()))
        {
            let result = match (
                self.native_code.as_mut(),
                self.native_resources.as_mut(),
                self.gpu_space.as_mut(),
            ) {
                (Some(Ok(code)), Some(Ok(resources)), Some(Ok(space))) => {
                    if resources.restore_needs_room().unwrap_or(false) {
                        let reclaiming = self.retained_activations.as_mut().is_some_and(|images| {
                            images.request_room(crate::memory::Tier::Vram, code.instance())
                        });
                        resources_wait(
                            &mut self.resources_wait,
                            code.instance(),
                            0,
                            u64::from(resources.kv_tokens()),
                            resources.kv_bytes(),
                            crate::memory::Tier::Vram,
                            reclaiming,
                        );
                        if !reclaiming {
                            self.pending_room =
                                Some((suspended::Site::Restore, crate::memory::Tier::Vram));
                        }
                        return;
                    }
                    self.native_resources_started = true;
                    resources.resume_state(code, space, envelope::role_now_ns())
                }
                _ => return,
            };
            if let Err(error) = result {
                if let Some(Ok(resources)) = self.native_resources.take() {
                    self.native_resources = Some(Err((error, Some(resources))));
                }
            }
            return;
        }
        if self.native_code_done && !self.native_resources_started {
            if let (Some(Ok(code)), Some(Ok(space))) =
                (self.native_code.as_mut(), self.gpu_space.as_mut())
            {
                if self.restoring.is_some()
                    && !self.graph_body
                    && self.native_resources.is_none()
                    && self.restore_growth.is_none()
                {
                    let pending = crate::engine::owner::registry::get(code.instance())
                        .map(|instance| instance.pending_state_tokens())
                        .unwrap_or(0);
                    let mut attempted = None;
                    let reservation = code.model().and_then(|model| {
                        reserve_cold_state(
                            self.restore_tokens,
                            pending,
                            |tokens| image::activation::resources::KvLayout::backed(model, tokens),
                            |state| {
                                let layout =
                                    image::activation::resources::KvLayout::over(model, state)?;
                                let first = native_kv_tier(code, layout);
                                attempted = Some((
                                    u64::from(layout.state.kv_tokens),
                                    layout.backing()?,
                                    first,
                                ));
                                image::activation::resources::Resources::reserve_state_layout_in(
                                    model.facts().key,
                                    layout,
                                    None,
                                    first,
                                )
                            },
                        )
                    });
                    match reservation {
                        Ok(ColdState::Expanded(state)) => {
                            self.restore_tokens = state.tokens();
                            self.restore_growth = Some(state);
                        }
                        Ok(ColdState::Original) => {
                            if let Some((tokens, bytes, tier)) = attempted {
                                resources_wait(
                                    &mut self.resources_wait,
                                    code.instance(),
                                    4,
                                    tokens,
                                    bytes,
                                    tier,
                                    false,
                                );
                            }
                            // Keep the parked capacity and continue below. No
                            // channel, original state or waiting Request was
                            // surrendered to the declined optional growth.
                        }
                        Err(error) => {
                            self.native_resources_started = true;
                            self.native_resources = Some(Err((error, None)));
                            return;
                        }
                    }
                }
                // A first activation's KV that the Instance's VRAM share
                // cannot hold beside its weights, rotary table and code is
                // reserved in RAM before Resources start (design.md 6).
                if !self.graph_body
                    && self.native_resources.is_none()
                    && self.restore_growth.is_none()
                {
                    let tokens = self.restore_tokens;
                    let chosen = code.model().and_then(|model| {
                        Ok((
                            model.facts().key,
                            image::activation::resources::KvLayout::of(model, tokens)?,
                        ))
                    });
                    if let Ok((key, layout)) = chosen {
                        if native_kv_tier(code, layout) == crate::memory::Tier::Ram {
                            match image::activation::resources::Resources::reserve_state_layout_in(
                                key,
                                layout,
                                None,
                                crate::memory::Tier::Ram,
                            ) {
                                Ok(Some(state)) => self.restore_growth = Some(state),
                                Ok(None) => {
                                    let reclaiming =
                                        self.retained_activations.as_mut().is_some_and(|images| {
                                            images.request_room(
                                                crate::memory::Tier::Ram,
                                                code.instance(),
                                            )
                                        });
                                    resources_wait(
                                        &mut self.resources_wait,
                                        code.instance(),
                                        2,
                                        u64::from(layout.state.kv_tokens),
                                        layout.backing().unwrap_or(0),
                                        crate::memory::Tier::Ram,
                                        reclaiming,
                                    );
                                    if !reclaiming {
                                        self.pending_room = Some((
                                            suspended::Site::StateRam,
                                            crate::memory::Tier::Ram,
                                        ));
                                    }
                                    return;
                                }
                                Err(error) => {
                                    self.native_resources_started = true;
                                    self.native_resources = Some(Err((error, None)));
                                    return;
                                }
                            }
                        }
                    }
                }
                // The tier preparation cannot place now (RAM for its
                // buffers, else VRAM) is asked for room before the channel
                // is taken; a refusal there is a wait, never a failure.
                if let Some(tier) = image::activation::resources::Resources::short_tier(
                    code,
                    self.restore_tokens,
                    &self.restore_growth,
                )
                .unwrap_or(None)
                {
                    let reclaiming = self
                        .retained_activations
                        .as_mut()
                        .is_some_and(|images| images.request_room(tier, code.instance()));
                    resources_wait(
                        &mut self.resources_wait,
                        code.instance(),
                        3,
                        u64::from(self.restore_tokens),
                        self.restore_growth
                            .as_ref()
                            .map_or(0, |state| state.bytes()),
                        tier,
                        reclaiming,
                    );
                    if !reclaiming {
                        self.pending_room = Some((suspended::Site::Resources, tier));
                    }
                    return;
                }
                self.native_resources_started = true;
                resources_wait(
                    &mut self.resources_wait,
                    code.instance(),
                    5,
                    u64::from(self.restore_tokens),
                    self.restore_growth
                        .as_ref()
                        .map_or(0, |state| state.bytes()),
                    crate::memory::Tier::Vram,
                    false,
                );
                self.native_resources =
                    Some(image::activation::resources::Resources::new_for_tokens(
                        code,
                        space,
                        envelope::role_now_ns(),
                        self.restore_tokens,
                        &mut self.restore_growth,
                    ));
                if let Some(Ok(resources)) = self.native_resources.as_ref() {
                    resources_wait(
                        &mut self.resources_wait,
                        resources.instance(),
                        6,
                        u64::from(resources.kv_tokens()),
                        resources.kv_bytes(),
                        crate::memory::Tier::Vram,
                        false,
                    );
                }
            }
        }
    }

    /// Poll resources to their fence, or their error.
    unsafe fn native_resources(&mut self) {
        // Parked Resources also remain owned here before resume_state starts.
        if self.native_resources_started && !self.native_resources_done {
            if let (Some(resources), Some(Ok(space))) =
                (self.native_resources.as_mut(), self.gpu_space.as_mut())
            {
                match resources {
                    Ok(resources) => match resources.poll(
                        match self.body.as_mut() {
                            Some(Ok(body)) => Some(body),
                            _ => None,
                        },
                        space,
                        envelope::role_now_ns(),
                    ) {
                        Ok(true) => {
                            self.native_resources_done = true;
                            let registry = resources.registry().unwrap();
                            let windows = resources.windows().unwrap();
                            puts(c"ROLE_NATIVE_RESOURCES entries_local_fenced instance=");
                            envelope::role_hex(resources.instance());
                            puts(c" entries=");
                            envelope::role_hex(registry.entries.len() as u64);
                            puts(c" functions=");
                            envelope::role_hex(registry.functions.len() as u64);
                            puts(c" local_bytes=");
                            envelope::role_hex(resources.local_bytes());
                            puts(c" local_window=");
                            envelope::role_hex(windows.local);
                            puts(c" shared_window=");
                            envelope::role_hex(windows.shared);
                            puts(c" kv_bytes=");
                            envelope::role_hex(resources.kv_bytes());
                            puts(c" kv_slots=");
                            envelope::role_hex(u64::from(resources.kv_slots()));
                            puts(c"; context_binding_pending\n");
                            puts(c"ROLE_NATIVE_INPUTS pool_inputs_fenced instance=");
                            envelope::role_hex(resources.instance());
                            puts(c"; binding_pending\n");
                        }
                        Ok(false) => {
                            if let Some(tier) = resources.map_waiting() {
                                let reclaiming =
                                    self.retained_activations.as_mut().is_some_and(|images| {
                                        images.request_room(tier, resources.instance())
                                    });
                                if !reclaiming {
                                    self.pending_room = Some((suspended::Site::ResourcesMap, tier));
                                }
                            }
                        }
                        Err(error) => {
                            self.native_resources_done = true;
                            self.boot.fail(envelope::role_now_ns());
                            puts(c"ROLE_NATIVE_RESOURCES init_error code=");
                            envelope::role_hex(error as u64);
                            let (index, mmu, entry) = resources.errors();
                            puts(c" map_index=");
                            envelope::role_hex(index as u64);
                            if let Some(e) = mmu {
                                puts(c" mmu_code=");
                                envelope::role_hex(e as u64);
                            }
                            if let Some(e) = entry {
                                puts(c" entry_code=");
                                envelope::role_hex(e as u64);
                            }
                            puts(c"; owners_retained\n");
                        }
                    },
                    Err((error, resources)) => {
                        self.native_resources_done = true;
                        self.boot.fail(envelope::role_now_ns());
                        puts(c"ROLE_NATIVE_RESOURCES init_error prepare_code=");
                        envelope::role_hex(*error as u64);
                        if let Some(resources) = resources {
                            let (_, mmu, entry) = resources.errors();
                            if let Some(e) = mmu {
                                puts(c" mmu_code=");
                                envelope::role_hex(e as u64);
                            }
                            if let Some(e) = entry {
                                puts(c" entry_code=");
                                envelope::role_hex(e as u64);
                            }
                            // Every size it computed, at once, so one boot
                            // names which allocation was too large.
                            let names: [&core::ffi::CStr; 7] = [
                                c" kv_bytes=",
                                c" kv_tokens=",
                                c" local_bytes=",
                                c" local_thread=",
                                c" templates_bytes=",
                                c" input_bytes=",
                                c" native_bytes=",
                            ];
                            for (name, value) in names.iter().zip(resources.sizes()) {
                                puts(name);
                                envelope::role_hex(value);
                            }
                        } else {
                            puts(c" owner=none");
                        }
                        puts(c"; owners_retained\n");
                    }
                }
            }
        }
    }

    /// Start acceptance once resources fenced.
    unsafe fn native_acceptance_start(&mut self) {
        if self.native_resources_done && !self.native_acceptance_started {
            if let (Some(Ok(resources)), Some(Ok(space))) =
                (self.native_resources.as_ref(), self.gpu_space.as_mut())
            {
                if resources.completed_step().is_ok() {
                    if image::activation::acceptance::Acceptance::needs_room(resources)
                        .unwrap_or(false)
                    {
                        let reclaiming = self.retained_activations.as_mut().is_some_and(|images| {
                            images.request_room(crate::memory::Tier::Vram, resources.instance())
                        });
                        if !reclaiming {
                            self.pending_room =
                                Some((suspended::Site::Acceptance, crate::memory::Tier::Vram));
                        }
                        return;
                    }
                    let image_object = match self.native_image.as_ref() {
                        Some(Ok(image)) => image.metadata_object(),
                        _ => return,
                    };
                    let instance_object = match crate::engine::owner::registry::object(
                        resources.instance(),
                    ) {
                        Ok(object) => object,
                        Err(error) => {
                            self.native_acceptance_started = true;
                            self.native_acceptance = Some(Err((error, None)));
                            return;
                        }
                    };
                    self.native_acceptance_started = true;
                    self.native_acceptance = Some(image::activation::acceptance::Acceptance::new(
                        resources,
                        space,
                        image_object,
                        instance_object,
                        envelope::role_now_ns(),
                    ));
                    // Mandatory argument/command storage is charged before a
                    // model sizes its optional RAM expert pool. Resources'
                    // Step already left Body; the reader still transfers
                    // before Acceptance can bind execution or publish Ready.
                    if self.native_acceptance.as_ref().is_some_and(|a| a.is_ok()) {
                        if let Some(Ok(body)) = self.body.as_mut() {
                            if !body.is_native() {
                                // The model's own reads follow the Instance's
                                // placement table: Flash's ranked seed keeps
                                // the share it names (`Placement::ram_keep`).
                                let table =
                                    crate::engine::owner::registry::get(resources.instance())
                                        .map(|instance| instance.policy_table())
                                        .unwrap_or_default();
                                match body.hand_over_weights(table) {
                                    Ok(adopted) => {
                                        puts(c"ROLE_GRAPH_WEIGHTS adopted=");
                                        envelope::role_hex(adopted as u64);
                                        puts(c"\n");
                                    }
                                    Err(code) => {
                                        if let Some(Ok(acceptance)) = self.native_acceptance.take()
                                        {
                                            self.native_acceptance =
                                                Some(Err((code, Some(acceptance))));
                                        }
                                        self.boot.fail(envelope::role_now_ns());
                                        puts(c"ROLE_GRAPH_WEIGHTS_ERROR code=");
                                        envelope::role_hex(code as u64);
                                        puts(c"; owners_retained\n");
                                        return;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Poll acceptance to its real fence. Engine consumes the prepared
    /// Binding; this stage alone cannot make its Instance Ready.
    unsafe fn native_acceptance(&mut self) {
        let error = match (
            self.native_acceptance.as_mut(),
            self.native_resources.as_mut(),
            self.gpu_space.as_mut(),
        ) {
            (Some(Ok(acceptance)), Some(Ok(resources)), _) if self.native_acceptance_done => {
                if self.restore_channel.is_none() && acceptance.instance() == resources.instance() {
                    self.restore_channel = acceptance
                        .detach_refused_binding()
                        .map(|channel| resources.original_channel(channel));
                }
                None
            }
            _ if self.native_acceptance_done => None,
            (Some(Ok(acceptance)), Some(Ok(resources)), Some(Ok(space))) => acceptance
                .poll(resources, space, envelope::role_now_ns())
                .err(),
            (Some(Err((error, retained))), _, _) => {
                self.native_acceptance_done = true;
                self.boot.fail(envelope::role_now_ns());
                puts(c"ROLE_NATIVE_ACCEPTANCE prepare_error code=");
                envelope::role_hex(*error as u64);
                if let Some(a) = retained.as_ref() {
                    if let Some(m) = a.errors().1 {
                        puts(c" mmu_code=");
                        envelope::role_hex(m as u64);
                    }
                }
                puts(c"; owners_retained\n");
                None
            }
            _ => None,
        };
        if let Some(error) = error {
            self.acceptance_failed(error);
        }
    }
    unsafe fn acceptance_failed(&mut self, error: crate::Error) {
        self.native_acceptance_done = true;
        self.boot.fail(envelope::role_now_ns());
        puts(c"ROLE_NATIVE_ACCEPTANCE bind_error code=");
        envelope::role_hex(error as u64);
        if let Some(Ok(a)) = self.native_acceptance.as_ref() {
            let (index, mmu) = a.errors();
            puts(c" step=");
            puts(a.bind_step());
            puts(c" instance=");
            envelope::role_hex(a.instance());
            puts(c" map_index=");
            envelope::role_hex(index as u64);
            if let Some(error) = mmu {
                puts(c" mmu_code=");
                envelope::role_hex(error as u64);
            }
        }
        puts(c"; owners_retained\n");
    }
    pub(crate) fn prepared_binding(
        &mut self,
    ) -> Option<(
        u64,
        crate::Result<crate::image::activation::registration::PreparedBinding<'_>>,
    )> {
        if !self.native_acceptance_done {
            if let Some(Ok(acceptance)) = self.native_acceptance.as_mut() {
                if acceptance.is_prepared() && acceptance.has_binding() {
                    let instance = acceptance.instance();
                    let result = match self.native_resources.as_ref() {
                        Some(Ok(resources)) => {
                            crate::image::activation::registration::PreparedBinding::new(
                                acceptance,
                                resources,
                                self.restoring.map(|r| r.ticket),
                            )
                        }
                        _ => Err(crate::Error::State),
                    };
                    return Some((instance, result));
                }
            }
        }
        None
    }
    pub(crate) unsafe fn binding_completed(
        &mut self,
        instance: u64,
        result: crate::Result<()>,
    ) -> crate::Result<()> {
        let current = !self.native_acceptance_done
            && self
                .native_acceptance
                .as_ref()
                .is_some_and(|a| a.as_ref().is_ok_and(|a| a.instance() == instance));
        if !current {
            return Err(crate::Error::Stale);
        }
        if let Err(error) = result {
            self.acceptance_failed(error);
            return Err(error);
        }
        let a = self
            .native_acceptance
            .as_ref()
            .and_then(|a| a.as_ref().ok())
            .ok_or(crate::Error::State)?;
        self.native_acceptance_done = true;
        puts(c"ROLE_NATIVE_ACCEPTANCE bound instance=");
        envelope::role_hex(a.instance());
        puts(c" descriptor_bytes=");
        envelope::role_hex(a.layout().descriptors as u64);
        puts(c" push_words=");
        envelope::role_hex(a.layout().push_words as u64);
        puts(c"; context_and_model_execution_pending\n");
        if self.graph_residency_done {
            puts(c"ROLE_GRAPH_ACCEPTANCE bound instance=");
            envelope::role_hex(a.instance());
            puts(c"; graph_execution_pending\n");
        }
        puts(c"ROLE_NATIVE_ROUNDS work_data_ready instance=");
        envelope::role_hex(a.instance());
        puts(c" image=");
        envelope::role_hex(a.image_key());
        puts(c" workspace_bytes=");
        envelope::role_hex(a.workspace_bytes());
        puts(c" compute_units=");
        envelope::role_hex(a.compute_units() as u64);
        puts(c"; model_execution_pending\n");
        // The boot ends here: the owner loop serves what
        // this pass bound. `Stage::` has had these two
        // names since the C boot log and nothing entered
        // them, so a reader could not see serving begin.
        let now = envelope::role_now_ns();
        if let Some(request) = self.restoring {
            activation_stage(
                &mut self.timing,
                crate::image::activation::timing::Stage::Ready,
                instance,
                request.ticket,
            );
        } else if let Some(row) = self
            .timing
            .enter(crate::image::activation::timing::Stage::Ready, now)
        {
            // A first activation's prepare-to-ready time is what waking this
            // Instance costs until its first wake measures one, and it opens
            // the window its demand is counted over (`policy::budget::value`).
            if let Ok(registered) = crate::engine::owner::registry::get(instance) {
                registered.observe_wake(row.total, row.end);
            }
        }
        let _ = self
            .boot
            .enter(crate::platform::boot::Stage::TextOwner, now);
        let _ = self.boot.enter(crate::platform::boot::Stage::Serving, now);
        if let Err(code) = self.continue_images() {
            self.native_catalogue_done = true;
            self.boot.fail(envelope::role_now_ns());
            puts(c"ROLE_NATIVE_IMAGE source_error continuation_code=");
            envelope::role_hex(code as u64);
            puts(c"; owners_retained\n");
            return Err(code);
        }
        Ok(())
    }
}

#[cfg(test)]
mod cold_tests {
    extern crate std;
    use super::*;
    use crate::{
        engine::image_activation::lifecycle::Wake,
        engine::objects::{ActivationState, ActivationStep, Engine, Image},
        gpu::{
            channel::{Aliases, Channel, Pending, Table},
            device::channels::Taken,
        },
    };
    use std::{boxed::Box, vec};
    struct Factory;
    impl crate::model::activation::Factory for Factory {
        fn native_layout(
            &self,
            _: &crate::image::NativeDirectory<'_>,
        ) -> crate::Result<core::alloc::Layout> {
            panic!("handoff must not construct another model")
        }
        unsafe fn bind_native<'a>(
            &self,
            _: crate::image::NativeBinding<'a>,
            _: &'a mut [u8],
        ) -> crate::Result<&'a dyn crate::model::Model<'a>> {
            panic!("handoff is not Ready")
        }
    }
    static FACTORY: Factory = Factory;
    struct Fence;
    impl ActivationStep for Fence {
        fn activation_id(&self) -> u64 {
            100
        }
        fn activation_batch_empty(&self) -> bool {
            true
        }
        fn activation_state(&self) -> ActivationState {
            ActivationState::Complete
        }
    }
    struct Entries(std::vec::Vec<u64>);
    impl Drop for Entries {
        fn drop(&mut self) {
            for id in &self.0 {
                unsafe {
                    let _ = crate::engine::owner::registry::discard_unbound_fixture(*id);
                }
            }
        }
    }
    unsafe fn wake(source: u64, tokens: u32, entries: &mut Entries) -> Wake {
        fixture(source, tokens, entries, Stage::Waking)
    }
    /// How far a fixture's Instance gets: registered only (`Activating`),
    /// `Ready`, or parked with its wake posted (`Restoring`).
    #[derive(Clone, Copy, PartialEq)]
    enum Stage {
        Registered,
        Ready,
        Waking,
    }
    /// A registered Instance of Image `source` and the retained owner a
    /// table holds for it: its charged Image frame and a fenced channel.
    unsafe fn fixture(source: u64, tokens: u32, entries: &mut Entries, stage: Stage) -> Wake {
        use crate::engine::owner::registry;
        let id = registry::prepare(source, crate::Policy::Deadline, |engine| {
            let identity = crate::Identity {
                weights: [1; 32],
                code: [2; 32],
                layout: source,
                platform: 1,
                adapter: 0,
            };
            let bounds = crate::Envelope {
                host: 2590,
                device: 2590,
                weights_host: 20,
                weights_device: 20,
                request_host: 10,
                request_device: 10,
                max_prompt: 32768,
                max_output: 32768,
                max_sequence: 65536,
                vocab: 100,
                max_batch: 4,
                prefill_quantum: 16,
            };
            let mut image = Image::candidate(identity, bounds);
            image.validate(identity)?;
            engine.load(&image)?;
            Ok((source, image))
        })
        .unwrap();
        entries.0.push(id);
        let instance = registry::get(id).unwrap();
        let mut request = crate::step::PlacementRequest {
            ticket: 0,
            resident: false,
        };
        if stage != Stage::Registered {
            instance.complete_activation(&Fence).unwrap();
        }
        if stage == Stage::Waking {
            instance.quiesce().unwrap();
            instance.retain().unwrap();
            instance.activate().unwrap();
            request = instance.placement_request().unwrap();
            assert_eq!(instance.state(), crate::InstanceState::Restoring);
        }
        let image = match crate::image::activation::Activation::frame(1000 + source, 0, &FACTORY) {
            Ok(image) => image,
            Err(_) => panic!("real charged Image frame"),
        };
        image.done_fixture(id);
        assert!(
            image.graph().is_none(),
            "native cold wake was formerly excluded"
        );
        let fifo = Box::leak(Box::new([0u64; 8]));
        let userd = Box::leak(Box::new([0u32; 0x90 / 4]));
        let doorbell = Box::leak(Box::new([0u32; 0x94 / 4]));
        let pending = Box::leak(Box::new([Pending::FREE; 7]));
        let channel = Channel::inherit_fenced(
            Aliases {
                fifo: fifo.as_mut_ptr(),
                entries: 8,
                userd: userd.as_mut_ptr(),
                userd_bytes: 0x90,
                doorbell: doorbell.as_mut_ptr(),
                doorbell_bytes: 0x94,
                token: source as u32,
            },
            Table::from_raw_parts(pending.as_mut_ptr(), 7),
        )
        .unwrap();
        Wake {
            suspended: None,
            image,
            source,
            channel: Some(Taken {
                id: source as u32,
                rm_handle: 77,
                compute: None,
                channel,
            }),
            request,
            next: 2000 + source,
            state_tokens: tokens,
            growth: None,
            upload: None,
            body: None,
            code: None,
            resources: None,
            graph: None,
        }
    }
    #[test]
    fn a_catalogue_source_is_enumerated_only_after_its_copy_metadata_is_registered() {
        use crate::engine::owner::loading::Queue;
        unsafe {
            let _pool = crate::platform::objects::HostPool::new(64 << 20);
            let mut owner = Owner::new(core::ptr::null_mut(), &FACTORY);
            owner.native_image = Some(Ok(crate::image::activation::Activation::frame(
                9001, 0, &FACTORY,
            )
            .ok()
            .unwrap()));
            owner.source_publication = Some(crate::image::activation::registration::Source {
                slot: 1,
                device: 3,
                bytes: 302149632,
            });
            let mut queue = Queue::new();
            assert_eq!(
                queue.copy_configured(
                    Some(2),
                    crate::engine::policy::schedule::Class::default(),
                    None
                ),
                Err(crate::Error::Stale)
            );
            // RQ1-large count-2 advertised source 2 before register() had
            // published its key/name. copies/post/2 then returned Stale and
            // all five Flash requests went to /generate/unregistered-1.
            assert!(owner.source_publication().is_none());
            assert!(
                owner.source_publication.is_some(),
                "keep the pending source"
            );
            // The real registration publishes key/name before take_parts
            // associates the Instance. Readiness still waits for all stages.
            queue.publish(2, 17, b"flash").unwrap();
            owner
                .native_image
                .as_ref()
                .unwrap()
                .as_ref()
                .ok()
                .unwrap()
                .done_fixture(2);
            let source = owner.source_publication().unwrap();
            assert_eq!(
                (source.slot, source.device, source.bytes),
                (1, 3, 302149632)
            );
            let copy = queue
                .copy_configured(
                    Some(source.slot + 1),
                    crate::engine::policy::schedule::Class::default(),
                    None,
                )
                .unwrap();
            assert_eq!(copy.source, 2);
            assert_eq!(copy.state, crate::engine::owner::loading::State::Queued);
            assert_eq!(copy.instance, 0, "metadata registration is not Ready");
            assert!(owner.source_publication().is_none(), "publish once");
        }
    }

    #[test]
    fn a_ready_peer_keeps_getting_rounds_while_a_wake_is_deferred_for_room() {
        use super::suspended::{Room, Site};
        use crate::engine::{
            owner::registry,
            owner_loop::{self, Candidate},
        };
        use crate::memory::{Ask, Tier};
        unsafe {
            let _pool = crate::platform::objects::HostPool::new(64 << 20);
            let mut entries = Entries(vec![]);
            let cold = wake(2901, 32768, &mut entries);
            let peer = fixture(2902, 8192, &mut entries, Stage::Ready);
            let cold_id = cold.image.instance().unwrap();
            let peer_id = peer.image.instance().unwrap();
            let request = cold.request;
            let mut owner = Owner::new(core::ptr::null_mut(), &FACTORY);
            owner.native_catalogue_done = true;
            owner.retained_activations = Some(super::super::Retained::evicted_fixture(vec![]));
            owner.resume_wake(cold);
            owner.native_image_done = true;
            owner.body_done = true;
            assert!(owner
                .suspend_native(
                    Room::allocations(2, [(Tier::Vram, Ask::kv(21 << 30, 2 << 20))]).unwrap(),
                    Site::Upload,
                    Tier::Vram,
                )
                .unwrap());
            let mut cursor = 0;
            let mut rounds = 0;
            for _ in 0..3 {
                assert!(!crate::engine::image_activation::service_creation(
                    &mut owner
                ));
                for stage in 0..Owner::STAGE_COUNT {
                    owner.poll_stage(stage, true);
                }
                owner.finish_pass();
                assert_eq!(
                    registry::get(cold_id).unwrap().placement_request(),
                    Some(request)
                );
                let mut candidates = [cold_id, peer_id].map(|id| {
                    let instance = registry::get(id).unwrap();
                    Candidate {
                        id,
                        state: registry::state_code(instance.state()) as u8,
                        channel: instance.engine.channel(),
                        in_flight: u32::from(instance.step_in_flight()),
                    }
                });
                // The production ranked post chooses the round; no test
                // invents model execution, DMA completion or a GPU fence.
                assert_eq!(
                    owner_loop::post_ranked(
                        &mut candidates,
                        &mut cursor,
                        |_| None,
                        |_| 0,
                        |_, _| false,
                        |id| {
                            assert_eq!(id, peer_id);
                            rounds += 1;
                            Ok(1)
                        },
                    )
                    .unwrap(),
                    1
                );
                assert_eq!(
                    registry::get(peer_id).unwrap().state(),
                    crate::InstanceState::Ready
                );
            }
            assert_eq!(rounds, 3);
            drop(owner);
            drop(peer);
            drop(entries);
        }
    }

    #[test]
    fn a_graph_room_wait_yields_the_pipeline_to_a_growth_wake_and_keeps_its_owners() {
        use super::suspended::{Room, Site};
        use crate::engine::owner::registry;
        use crate::image::activation::residency::{Part, Residency};
        use crate::memory::{Ask, Kind, Range, Tier};
        unsafe {
            let _pool = crate::platform::objects::HostPool::new(64 << 20);
            let mut entries = Entries(vec![]);
            let growth = wake(2911, 32768, &mut entries);
            let graph = fixture(2912, 8192, &mut entries, Stage::Registered);
            let growth_id = growth.image.instance().unwrap();
            let graph_id = graph.image.instance().unwrap();
            // These are real charged objects, not a claimed GPU map/fence.
            // The fixture's quiet metadata stands at the same handoff as
            // graph Code waiting for its unposted Resources allocation.
            crate::platform::objects::with_memory(|m| {
                m.add_range(
                    Tier::Vram,
                    Range {
                        address: 2 << 20,
                        bytes: 8 << 20,
                    },
                )
            })
            .unwrap();
            let bank = crate::platform::objects::with_memory(|m| {
                m.allocate(Kind::Tensor, Tier::Vram, 4 << 20, 2 << 20)
            })
            .unwrap();
            let backing = crate::platform::objects::RamBuffer::allocate(4, 4096, 4096).unwrap();
            let programs = crate::platform::objects::RamBuffer::allocate(4, 4096, 4096).unwrap();
            let program_object = programs.object();
            let residency = Residency::new(1, |_| {
                Ok(Part {
                    object: backing.object(),
                    offset: 0,
                    bytes: 4096,
                    va: 0,
                })
            })
            .unwrap();
            let mut owner = Owner::new(core::ptr::null_mut(), &FACTORY);
            owner.native_catalogue_done = true;
            owner.retained_activations =
                Some(super::super::Retained::evicted_fixture(vec![growth]));
            owner.current_source = Some(graph.source);
            owner.native_image = Some(Ok(graph.image));
            owner.restore_channel = graph.channel;
            owner.native_image_done = true;
            owner.body_done = true;
            owner.body_admitted = true;
            owner.graph_body = true;
            owner.graph_residency_done = true;
            owner.graph_residency = Some(Ok(residency));
            owner.graph_programs = Some(programs);
            owner.graph_code_bindings = 528;
            owner.graph_vram[0] = Some(bank);
            owner.native_code_started = true;
            owner.native_code_done = true;
            assert!(matches!(
                owner.creation_state(),
                crate::image::activation::registration::CreationState::Occupied(None)
            ));
            assert!(owner
                .suspend_native(
                    Room::allocations(1, [(Tier::Vram, Ask::kv(6 << 20, 2 << 20))]).unwrap(),
                    Site::Resources,
                    Tier::Vram,
                )
                .unwrap());
            assert!(
                owner.graph_residency.is_none(),
                "suspension owns the graph residency"
            );
            assert!(owner.graph_programs.is_none());
            assert!(owner.graph_vram.iter().all(Option::is_none));
            assert_eq!(
                registry::get(graph_id).unwrap().state(),
                crate::InstanceState::Activating
            );
            assert!(!owner.parked_instances().any(|id| id == graph_id));
            assert!(crate::engine::image_activation::service_creation(
                &mut owner
            ));
            assert_eq!(
                owner
                    .native_image
                    .as_ref()
                    .unwrap()
                    .as_ref()
                    .ok()
                    .unwrap()
                    .instance(),
                Some(growth_id)
            );
            // The growth has the pipeline without parking/destroying graph
            // owners. After it returns room, retry the original graph input.
            let growth_image = owner.native_image.take();
            let growth_channel = owner.restore_channel.take();
            owner.restoring = None;
            owner.current_source = None;
            owner.reset_image_stages();
            crate::platform::objects::with_memory(|m| {
                m.add_range(
                    Tier::Vram,
                    Range {
                        address: 16 << 20,
                        bytes: 8 << 20,
                    },
                )
            })
            .unwrap();
            assert!(crate::engine::image_activation::service_creation(
                &mut owner
            ));
            assert_eq!(
                owner
                    .native_image
                    .as_ref()
                    .unwrap()
                    .as_ref()
                    .ok()
                    .unwrap()
                    .instance(),
                Some(graph_id)
            );
            assert!(owner.graph_body && owner.graph_residency_done && owner.native_code_done);
            assert!(!owner.native_resources_started);
            assert!(!owner.resident_graph, "keep the initial activation path");
            assert!(
                owner.restoring.is_none(),
                "first binding has no reactivation ticket"
            );
            assert_eq!(owner.graph_code_bindings, 528);
            assert_eq!(
                owner.graph_programs.as_ref().unwrap().object(),
                program_object
            );
            assert_eq!(owner.graph_vram[0], Some(bank));
            assert_eq!(
                owner
                    .graph_residency
                    .as_ref()
                    .unwrap()
                    .as_ref()
                    .ok()
                    .unwrap()
                    .progress(),
                0
            );
            drop(owner);
            drop(growth_image);
            drop(growth_channel);
            backing.retire().ok().unwrap();
            crate::platform::objects::with_memory(|m| m.free(bank)).unwrap();
            drop(entries);
        }
    }

    #[test]
    fn a_graph_body_ram_wait_yields_before_io_and_resumes_the_same_ticket_after_the_watchdog_interval()
    {
        use crate::engine::owner::registry;
        use crate::image::{
            activation::{body::Body, ParsedParts, Parts},
            NativeHeader,
        };
        use crate::platform::objects::{self, RamBuffer};
        use std::io::{Read, Seek, SeekFrom};
        mod paths {
            extern crate std;
            include!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../tests/support/paths.rs"
            ));
        }
        unsafe {
            let _pool = objects::HostPool::new(128 << 20);
            let mut entries = Entries(vec![]);
            let graph = wake(2981, 8192, &mut entries);
            let small = wake(2982, 8192, &mut entries);
            let id = graph.image.instance().unwrap();
            let small_id = small.image.instance().unwrap();
            let ticket = graph.request;
            let mut file = std::fs::File::open(paths::present(paths::native_image("8b"))).unwrap();
            let bytes = file.metadata().unwrap().len();
            let mut page = [0; 4096];
            file.read_exact(&mut page).unwrap();
            let header = NativeHeader::parse(&page, bytes).unwrap();
            let mut directory = vec![0; header.directory().bytes as usize];
            file.seek(SeekFrom::Start(header.directory().offset))
                .unwrap();
            file.read_exact(&mut directory).unwrap();
            let directory = header
                .bind(Box::leak(directory.into_boxed_slice()))
                .unwrap();
            let source = RamBuffer::allocate(4, 4096, 4096).unwrap();
            let source_id = source.object();
            let pin = Box::into_raw(Box::new(
                objects::with_memory(|m| m.pin(source_id)).unwrap(),
            ));
            let body = Body::graph_ram_fixture(
                Parts {
                    disk: crate::disk::weights::SourceDisk::without_io_fixture(bytes),
                    source: &*pin,
                    directory: ParsedParts::Native(header, directory),
                    graph: None,
                    next_step: graph.next,
                    instance: id,
                },
                [0, 48 << 20, 0],
                16,
            );
            let expected = body.staging_room_asks().unwrap();
            let mut owner = Owner::new(core::ptr::null_mut(), &FACTORY);
            owner.native_catalogue_done = true;
            owner.current_source = Some(graph.source);
            owner.native_image = Some(Ok(graph.image));
            owner.restore_channel = graph.channel;
            owner.restoring = Some(ticket);
            owner.next_activation_step = graph.next;
            owner.restore_tokens = graph.state_tokens;
            owner.native_image_done = true;
            owner.graph_body = true;
            owner.body = Some(Ok(body));
            owner.retained_activations = Some(super::super::Retained::evicted_fixture(vec![small]));
            let held = RamBuffer::allocate(4, 80 << 20, 4096).unwrap();
            let later = 130_000_000_000;
            assert!(
                owner.graph_body_ram_wait(later),
                "unstarted graph admission must wait past the device watchdog interval"
            );
            assert_eq!(
                owner.pending_room,
                Some((suspended::Site::BodyRam, crate::memory::Tier::Ram))
            );
            assert!(
                owner.yield_room().unwrap(),
                "graph RAM wait gives the pipeline back before residency exists"
            );
            assert!(owner.body.is_none() && owner.native_image.is_none());
            assert!(
                objects::with_memory(|m| m.get(source_id)).is_ok(),
                "the original source remains retained"
            );
            assert!(crate::engine::image_activation::service_creation(
                &mut owner
            ));
            assert_eq!(
                owner
                    .native_image
                    .as_ref()
                    .unwrap()
                    .as_ref()
                    .ok()
                    .unwrap()
                    .instance(),
                Some(small_id)
            );
            let other = owner.native_image.take();
            let other_channel = owner.restore_channel.take();
            owner.restoring = None;
            owner.current_source = None;
            owner.reset_image_stages();
            held.retire().ok().unwrap();
            assert!(crate::engine::image_activation::service_creation(
                &mut owner
            ));
            assert!(
                owner.graph_body,
                "the same pre-residency graph kind survives suspension"
            );
            assert!(!owner.body_done && !owner.body_admitted);
            assert_eq!(owner.restoring, Some(ticket));
            assert_eq!(
                owner
                    .body
                    .as_ref()
                    .unwrap()
                    .as_ref()
                    .ok()
                    .unwrap()
                    .staging_room_asks()
                    .unwrap(),
                expected
            );
            assert!(!owner.graph_body_ram_wait(later));
            let body = owner.body.as_mut().unwrap().as_mut().ok().unwrap();
            assert_eq!(
                body.poll(later),
                Ok(false),
                "room returns before the original device watchdog starts"
            );
            assert!(body.failed_error().is_none());
            assert_eq!(body.source_object_fixture(), source_id);
            assert_eq!(
                registry::get(id).unwrap().state(),
                crate::InstanceState::Restoring
            );
            drop(owner);
            drop(other);
            drop(other_channel);
            drop(entries);
            objects::with_memory(|m| m.unpin(*Box::from_raw(pin))).unwrap();
            source.retire().ok().unwrap();
        }
    }

    #[test]
    fn a_runtime_copy_wait_keeps_its_control_operation_while_another_image_wakes() {
        use super::suspended::{Room, Site};
        use crate::engine::owner::{
            loading::{Queue, State},
            registry, Header,
        };
        use crate::memory::{Ask, Tier};
        unsafe {
            let _pool = crate::platform::objects::HostPool::new(64 << 20);
            let mut entries = Entries(vec![]);
            let mut queue = Queue::new();
            let header = crate::image::Envelope {
                key: 17,
                bytes: 1 << 20,
                layers: 8,
                hidden: 512,
                kv_heads: 2,
                vocab: 1000,
                family: 1,
                programs: 12,
                sequence: 32,
                output: 16,
                batch: 2,
                rows: 4,
            };
            queue.publish(2797, 17, b"runtime-image").unwrap();
            for site in [
                Site::BodyRam,
                Site::Upload,
                Site::Code,
                Site::Resources,
                Site::Acceptance,
            ] {
                let op = queue
                    .copy_configured(
                        Some(2797),
                        crate::engine::policy::schedule::Class::default(),
                        None,
                    )
                    .unwrap();
                queue.begin(op.operation).unwrap();
                let id = queue
                    .register(
                        op.operation,
                        Header::Native(&header),
                        b"runtime-image",
                        1 << 18,
                        crate::Policy::Deadline,
                    )
                    .unwrap();
                entries.0.push(id);
                let image =
                    crate::image::activation::Activation::frame(9000 + op.operation, 0, &FACTORY)
                        .ok()
                        .unwrap();
                image.done_fixture(id);
                let small = wake(2900 + op.operation, 8192, &mut entries);
                let small_id = small.image.instance().unwrap();
                let mut owner = Owner::new(core::ptr::null_mut(), &FACTORY);
                owner.native_catalogue_done = true;
                owner.native_image = Some(Ok(image));
                owner.current_source = Some(2797);
                owner.runtime_operation = Some(op.operation);
                owner.native_image_done = true;
                owner.body_done = site != Site::BodyRam;
                owner.body_admitted = site != Site::BodyRam;
                owner.retained_activations =
                    Some(super::super::Retained::evicted_fixture(vec![small]));
                let filler =
                    crate::platform::objects::RamBuffer::allocate(4, 32 << 20, 4096).unwrap();
                assert!(owner
                    .suspend_native(
                        Room::allocations(0, [(Tier::Ram, Ask::from((48 << 20, 4096)))]).unwrap(),
                        site,
                        Tier::Ram
                    )
                    .unwrap());
                assert!(
                    matches!(
                        owner.creation_state(),
                        crate::image::activation::registration::CreationState::Vacant
                    ),
                    "a deferred copy must return the common pipeline"
                );
                assert_eq!(owner.runtime_operation, None);
                assert_eq!(queue.get(op.operation).unwrap().state, State::Loading);
                assert_eq!(queue.get(op.operation).unwrap().instance, id);
                assert_eq!(
                    queue.complete(op.operation),
                    Err(crate::Error::State),
                    "registration is not a Ready receipt"
                );
                assert!(crate::engine::image_activation::service_creation(
                    &mut owner
                ));
                assert_eq!(
                    owner
                        .native_image
                        .as_ref()
                        .unwrap()
                        .as_ref()
                        .ok()
                        .unwrap()
                        .instance(),
                    Some(small_id)
                );
                let other = owner.native_image.take();
                let other_channel = owner.restore_channel.take();
                owner.restoring = None;
                owner.reset_image_stages();
                filler.retire().ok().unwrap();
                assert!(crate::engine::image_activation::service_creation(
                    &mut owner
                ));
                assert_eq!(owner.runtime_operation, Some(op.operation));
                assert_eq!(
                    owner
                        .native_image
                        .as_ref()
                        .unwrap()
                        .as_ref()
                        .ok()
                        .unwrap()
                        .instance(),
                    Some(id)
                );
                assert_eq!(
                    owner.restoring, None,
                    "the copy keeps its original first-binding path"
                );
                assert_eq!(owner.body_admitted, site != Site::BodyRam);
                assert_eq!(owner.body_done, site != Site::BodyRam);
                assert!(owner.completed_creation().is_none());
                assert_eq!(queue.get(op.operation).unwrap().status, 0);
                assert_eq!(
                    registry::get(id).unwrap().state(),
                    crate::InstanceState::Activating
                );
                drop(owner);
                drop(other);
                drop(other_channel);
            }
            drop(entries);
        }
    }
    #[test]
    fn an_unreclaimable_large_upload_yields_the_pipeline_to_a_small_image_and_resumes_its_original_ticket(
    ) {
        unsafe {
            suspended_geometry(Stage::Waking, 1941);
        }
    }
    #[test]
    fn a_first_activation_wait_preserves_its_original_no_ticket_binding_path() {
        unsafe {
            suspended_geometry(Stage::Registered, 1951);
        }
    }
    unsafe fn suspended_geometry(stage: Stage, source: u64) {
        use super::suspended::{Room, Site};
        use crate::engine::owner::registry;
        use crate::memory::{Ask, Kind, Range, Tier};
        let _pool = crate::platform::objects::HostPool::new(64 << 20);
        let mut entries = Entries(vec![]);
        // Count-six's actual free/large/weight geometry. These are charged
        // ObjectMemory byte ranges, not simulated readiness or GPU fences.
        const FREE: u64 = 0x3491e2000;
        const LARGE: u64 = 0x137200000;
        const WEIGHTS: u64 = 0x3d0800000;
        let neighbour = crate::platform::objects::with_memory(|m| {
            for (address, bytes) in [
                (2 << 20, LARGE),
                (0x2000000000, LARGE),
                (0x3000000000, FREE - 2 * LARGE),
                (0x4000000000, 4 << 30),
            ] {
                m.add_range(Tier::Vram, Range { address, bytes }).unwrap();
            }
            let id = m
                .allocate(Kind::Tensor, Tier::Vram, 4 << 30, 2 << 20)
                .unwrap();
            assert_eq!(m.stats(Tier::Vram).free_bytes, FREE);
            assert_eq!(m.stats(Tier::Vram).largest_free, LARGE);
            id
        });
        let mut big = fixture(source, 32768, &mut entries, stage);
        let original_cursor = big.image.resume_steps(1).unwrap();
        let small = wake(source + 1, 8192, &mut entries);
        let big_id = big.image.instance().unwrap();
        let small_id = small.image.instance().unwrap();
        let request = big.request;
        let channel = big.channel.as_ref().unwrap().id;
        let next = big.next;
        let mut owner = Owner::new(core::ptr::null_mut(), &FACTORY);
        owner.native_catalogue_done = true;
        owner.retained_activations = Some(
            crate::engine::image_activation::Retained::evicted_fixture(vec![small]),
        );
        owner.resume_wake(big);
        if stage == Stage::Registered {
            owner.restoring = None;
        }
        let original = registry::get(big_id).unwrap().placement_request();
        // A zero-I/O frame stands at the same ownership handoff as a quiet
        // completed Body. Actual Body I/O/Step tests remain separate: this
        // test publishes no model, mapping, DMA completion or Ready state.
        owner.native_image_done = true;
        owner.body_done = true;
        owner.body_admitted = true;
        let asks = [(Tier::Vram, Ask::kv(WEIGHTS, 2 << 20))];
        assert!(owner
            .suspend_native(
                Room::allocations(2, asks).unwrap(),
                Site::Upload,
                Tier::Vram
            )
            .unwrap());
        assert!(matches!(
            owner.creation_state(),
            crate::image::activation::registration::CreationState::Vacant
        ));
        assert_eq!(registry::get(big_id).unwrap().placement_request(), original);
        if stage == Stage::Waking {
            assert_eq!(
                registry::get(big_id).unwrap().state(),
                crate::InstanceState::Retained
            );
            assert_eq!(
                registry::get(big_id).unwrap().activate(),
                Err(crate::Error::State),
                "a request cannot replace a suspended ticket"
            );
        }
        assert!(
            !owner
                .retained_activations
                .as_mut()
                .unwrap()
                .reclaim_suspended(),
            "there is no idle neighbour or reclaim operation yet"
        );
        assert!(
            !owner.parked_instances().any(|id| id == big_id),
            "unchanged shortage cannot monopolize wake_next"
        );
        assert!(crate::engine::image_activation::service_creation(
            &mut owner
        ));
        assert_eq!(
            owner
                .native_image
                .as_ref()
                .unwrap()
                .as_ref()
                .ok()
                .unwrap()
                .instance(),
            Some(small_id)
        );
        // Retain the small frame outside the pipeline, with a later room ask,
        // then release exactly the neighbour's charged object as retirement
        // does after a real park fence. No fixture invents that GPU fence.
        assert!(owner
            .suspend_native(
                Room::allocations(0, [(Tier::Vram, Ask::kv(64 << 30, 2 << 20))]).unwrap(),
                Site::Resources,
                Tier::Vram
            )
            .unwrap());
        crate::platform::objects::with_memory(|m| m.free(neighbour).unwrap());
        assert!(owner.parked_instances().any(|id| id == big_id));
        assert!(crate::engine::image_activation::service_creation(
            &mut owner
        ));
        assert_eq!(
            owner
                .native_image
                .as_ref()
                .unwrap()
                .as_ref()
                .ok()
                .unwrap()
                .instance(),
            Some(big_id)
        );
        assert_eq!(owner.restore_channel.as_ref().unwrap().id, channel);
        assert_eq!(owner.restore_tokens, 32768);
        assert!(owner.next_activation_step >= next);
        assert_eq!(
            owner
                .native_image
                .as_mut()
                .unwrap()
                .as_mut()
                .ok()
                .unwrap()
                .resume_steps(1)
                .unwrap(),
            original_cursor,
            "the suspended reader was not rebased to the other Image's cursor"
        );
        assert!(owner.native_image_done && owner.body_done && owner.body_admitted);
        assert_eq!(owner.restoring, (stage == Stage::Waking).then_some(request));
        assert_eq!(registry::get(big_id).unwrap().placement_request(), original);
        assert_eq!(
            registry::get(big_id).unwrap().state(),
            if stage == Stage::Waking {
                crate::InstanceState::Restoring
            } else {
                crate::InstanceState::Activating
            }
        );
        drop(owner);
        drop(entries);
    }
    #[test]
    fn code_and_resource_room_waits_preserve_their_stage_flags_without_rebasing() {
        use super::suspended::{Room, Site};
        unsafe {
            let _pool = crate::platform::objects::HostPool::new(64 << 20);
            let mut entries = Entries(vec![]);
            for (index, site) in [
                Site::Code,
                Site::StateRam,
                Site::Resources,
                Site::Restore,
                Site::UploadMap,
                Site::ResourcesMap,
                Site::Acceptance,
            ]
            .into_iter()
            .enumerate()
            {
                let cold = wake(1961 + index as u64, 16384, &mut entries);
                let id = cold.image.instance().unwrap();
                let ticket = cold.request;
                let mut owner = Owner::new(core::ptr::null_mut(), &FACTORY);
                owner.native_catalogue_done = true;
                owner.retained_activations = Some(
                    crate::engine::image_activation::Retained::evicted_fixture(vec![]),
                );
                owner.resume_wake(cold);
                owner.native_image_done = true;
                owner.body_done = true;
                owner.body_admitted = true;
                owner.native_upload_started = true;
                owner.native_upload_done = site != Site::UploadMap;
                owner.native_code_started = site != Site::Code && site != Site::UploadMap;
                owner.native_code_done = owner.native_code_started;
                owner.native_resources_started =
                    site == Site::ResourcesMap || site == Site::Acceptance;
                owner.native_resources_done = site == Site::Acceptance;
                let flags = owner.progress();
                assert!(owner
                    .suspend_native(
                        Room::allocations(0, []).unwrap(),
                        site,
                        crate::memory::Tier::Ram
                    )
                    .unwrap());
                assert!(crate::engine::image_activation::service_creation(
                    &mut owner
                ));
                assert_eq!(owner.progress(), flags, "{site:?}");
                assert_eq!(owner.restoring, Some(ticket));
                assert_eq!(
                    crate::engine::owner::registry::get(id)
                        .unwrap()
                        .placement_request(),
                    Some(ticket)
                );
                drop(owner);
            }
            drop(entries);
        }
    }
    #[test]
    fn yielded_neighbours_do_not_retake_room_before_the_head_wake_has_the_pipeline() {
        use super::suspended::{Room, Site};
        unsafe {
            let _pool = crate::platform::objects::HostPool::new(64 << 20);
            let mut entries = Entries(vec![]);
            let big = wake(1981, 32768, &mut entries);
            let a = wake(1982, 8192, &mut entries);
            let b = wake(1983, 8192, &mut entries);
            let head = big.image.instance().unwrap();
            let peers = [a.image.instance().unwrap(), b.image.instance().unwrap()];
            let tickets = [a.request, b.request];
            let request = big.request;
            let mut owner = Owner::new(core::ptr::null_mut(), &FACTORY);
            owner.native_catalogue_done = true;
            owner.retained_activations = Some(
                crate::engine::image_activation::Retained::evicted_fixture(vec![a, b]),
            );
            owner.resume_wake(big);
            owner
                .suspend_native(
                    Room::allocations(0, []).unwrap(),
                    Site::Upload,
                    crate::memory::Tier::Vram,
                )
                .unwrap();
            for peer in peers {
                owner
                    .retained_activations
                    .as_mut()
                    .unwrap()
                    .yield_reservation_fixture(peer, head);
            }
            assert_eq!(
                owner.parked_instances().collect::<alloc::vec::Vec<_>>(),
                vec![head]
            );
            assert!(crate::engine::image_activation::service_creation(
                &mut owner
            ));
            assert_eq!(owner.restoring, Some(request));
            assert_eq!(
                owner
                    .native_image
                    .as_ref()
                    .unwrap()
                    .as_ref()
                    .ok()
                    .unwrap()
                    .instance(),
                Some(head)
            );
            assert_eq!(
                owner.parked_instances().collect::<alloc::vec::Vec<_>>(),
                peers.to_vec()
            );
            for (id, ticket) in peers.into_iter().zip(tickets) {
                assert_eq!(
                    crate::engine::owner::registry::get(id)
                        .unwrap()
                        .placement_request(),
                    Some(ticket)
                );
            }
            drop(owner);
            drop(entries);
        }
    }
    #[test]
    fn a_settled_cover_that_still_leaves_the_head_short_lets_its_neighbours_wake() {
        use super::suspended::{Room, Site};
        use crate::memory::{Ask, Range, Tier};
        unsafe {
            let _pool = crate::platform::objects::HostPool::new(64 << 20);
            let mut entries = Entries(vec![]);
            // RQ1 count-6 on ffc11fa7e: the cover was chosen while the
            // resident 8B re-placed its grown KV, so the parked neighbours
            // left the 8B short. Here no return can fit the head's Upload:
            // the tier holds 64 MiB and the head asks 1 GiB.
            crate::platform::objects::with_memory(|m| {
                m.add_range(
                    Tier::Vram,
                    Range {
                        address: 2 << 20,
                        bytes: 64 << 20,
                    },
                )
                .unwrap()
            });
            let big = wake(1984, 32768, &mut entries);
            let a = wake(1985, 8192, &mut entries);
            let b = wake(1986, 8192, &mut entries);
            let head = big.image.instance().unwrap();
            let request = big.request;
            let peers = [a.image.instance().unwrap(), b.image.instance().unwrap()];
            let mut owner = Owner::new(core::ptr::null_mut(), &FACTORY);
            owner.native_catalogue_done = true;
            owner.retained_activations = Some(
                crate::engine::image_activation::Retained::evicted_fixture(vec![a, b]),
            );
            owner.resume_wake(big);
            assert!(owner
                .suspend_native(
                    Room::allocations(0, [(Tier::Vram, Ask::kv(1 << 30, 2 << 20))]).unwrap(),
                    Site::Upload,
                    Tier::Vram,
                )
                .unwrap());
            for peer in peers {
                owner
                    .retained_activations
                    .as_mut()
                    .unwrap()
                    .yield_reservation_fixture(peer, head);
            }
            assert_eq!(
                owner.parked_instances().count(),
                0,
                "the reservation holds the neighbours and the head does not fit"
            );
            assert!(owner
                .retained_activations
                .as_mut()
                .unwrap()
                .release_unhelpful_rooms());
            assert_eq!(
                owner.parked_instances().collect::<alloc::vec::Vec<_>>(),
                peers.to_vec(),
                "the neighbours go back to the wake order"
            );
            assert_eq!(
                owner.suspended_request(head),
                Some(request),
                "the head keeps waiting with its request"
            );
            assert!(!owner
                .retained_activations
                .as_mut()
                .unwrap()
                .release_unhelpful_rooms());
            drop(owner);
            drop(entries);
        }
    }
    #[test]
    fn a_head_that_fits_or_a_neighbour_still_settling_keeps_the_reservation() {
        use super::suspended::{Room, Site};
        use crate::memory::{Ask, Range, Tier};
        unsafe {
            let _pool = crate::platform::objects::HostPool::new(64 << 20);
            let mut entries = Entries(vec![]);
            let big = wake(1987, 32768, &mut entries);
            let a = wake(1988, 8192, &mut entries);
            let head = big.image.instance().unwrap();
            let peer = a.image.instance().unwrap();
            let mut owner = Owner::new(core::ptr::null_mut(), &FACTORY);
            owner.native_catalogue_done = true;
            owner.retained_activations = Some(
                crate::engine::image_activation::Retained::evicted_fixture(vec![a]),
            );
            owner.resume_wake(big);
            owner
                .suspend_native(Room::allocations(0, []).unwrap(), Site::Upload, Tier::Vram)
                .unwrap();
            let retained = owner.retained_activations.as_mut().unwrap();
            retained.yield_reservation_fixture(peer, head);
            assert!(
                !retained.release_unhelpful_rooms(),
                "a head that fits takes the pipeline before its neighbours wake"
            );
            assert_eq!(
                owner.parked_instances().collect::<alloc::vec::Vec<_>>(),
                vec![head]
            );
            drop(owner);
            drop(entries);
            let mut entries = Entries(vec![]);
            crate::platform::objects::with_memory(|m| {
                m.add_range(
                    Tier::Vram,
                    Range {
                        address: 2 << 20,
                        bytes: 64 << 20,
                    },
                )
                .unwrap()
            });
            let big = wake(1989, 32768, &mut entries);
            let a = wake(1990, 8192, &mut entries);
            let head = big.image.instance().unwrap();
            let peer = a.image.instance().unwrap();
            let mut owner = Owner::new(core::ptr::null_mut(), &FACTORY);
            owner.native_catalogue_done = true;
            owner.retained_activations = Some(
                crate::engine::image_activation::Retained::evicted_fixture(vec![a]),
            );
            owner.resume_wake(big);
            owner
                .suspend_native(
                    Room::allocations(0, [(Tier::Vram, Ask::kv(1 << 30, 2 << 20))]).unwrap(),
                    Site::Upload,
                    Tier::Vram,
                )
                .unwrap();
            let retained = owner.retained_activations.as_mut().unwrap();
            retained.yield_reservation_fixture(peer, head);
            retained.pressure_fixture(peer);
            assert!(
                !retained.release_unhelpful_rooms(),
                "its park or RAM eviction is still under way"
            );
            assert_eq!(owner.parked_instances().count(), 0);
            drop(owner);
            drop(entries);
        }
    }
    #[test]
    fn ram_only_upload_pressure_does_not_create_a_live_neighbour_vram_shortfall() {
        use super::suspended::Room;
        use crate::memory::{Ask, Range, Tier};
        unsafe {
            let _pool = crate::platform::objects::HostPool::new(64 << 20);
            let mut entries = Entries(vec![]);
            let cold = wake(1991, 8192, &mut entries);
            crate::platform::objects::with_memory(|m| {
                m.add_range(
                    Tier::Vram,
                    Range {
                        address: 2 << 20,
                        bytes: 32 << 30,
                    },
                )
                .unwrap()
            });
            // Fixed count-four: explicit share puts the large weights target
            // in RAM; its small rotary target fits the abundant free VRAM.
            let asks = [
                (Tier::Ram, Ask::kv(0x3d0800000, 2 << 20)),
                (Tier::Vram, Ask::kv(0x1400000, 2 << 20)),
            ];
            assert!(crate::platform::objects::with_memory(|m| m
                .needs_room_for_tiered_asks(2, asks.into_iter().map(Ok))
                .unwrap()));
            let room = Room::allocations(2, asks).unwrap();
            assert_eq!(
                room.vram_shortfall(&cold),
                Ok(0),
                "a RAM refusal must not quiesce live neighbours under the VRAM policy"
            );
            drop(cold);
            drop(entries);
        }
    }
    #[test]
    fn a_capacity_refused_wake_keeps_its_original_instance_channel_and_capacity() {
        use crate::engine::owner::registry;
        unsafe {
            let _pool = crate::platform::objects::HostPool::new(64 << 20);
            let mut entries = Entries(vec![]);
            let cold = wake(1791, 32768, &mut entries);
            let peer = wake(1792, 16384, &mut entries);
            let id = cold.image.instance().unwrap();
            let channel = cold.channel.as_ref().unwrap().id;
            let peer_id = peer.image.instance().unwrap();
            registry::get(peer_id)
                .unwrap()
                .refuse_wake(peer.request.ticket)
                .unwrap();
            let mut retained = super::super::Retained::evicted_fixture(vec![peer]);
            retained.reserve().unwrap();
            registry::get(id)
                .unwrap()
                .refuse_wake(cold.request.ticket)
                .unwrap();
            // Empty partial owners represent the boundary AFTER real drainage.
            // The allocation regression covers rollback before that boundary;
            // this fixture makes no claim about a GPU upload/MMU completion.
            retained.keep_retry_native(
                cold.image,
                cold.source,
                id,
                None,
                None,
                None,
                cold.channel,
                cold.growth,
                cold.state_tokens,
                cold.next,
            );
            assert_eq!(
                registry::get(id).unwrap().state(),
                crate::InstanceState::Retained
            );
            assert_eq!(retained.wake_need(id), Some(0));
            assert_eq!(
                registry::get(peer_id).unwrap().state(),
                crate::InstanceState::Retained
            );
            let mut owner = Owner::new(core::ptr::null_mut(), &FACTORY);
            owner.native_catalogue_done = true;
            owner.retained_activations = Some(retained);
            registry::get(id).unwrap().activate().unwrap();
            let request = registry::get(id).unwrap().placement_request().unwrap();
            owner.wake(id, request).unwrap();
            assert_eq!(owner.restore_tokens, 32768);
            assert_eq!(owner.restore_channel.as_ref().unwrap().id, channel);
            assert_eq!(owner.restoring, Some(request));
            assert_eq!(
                registry::get(id).unwrap().state(),
                crate::InstanceState::Restoring
            );
            assert_eq!(
                owner
                    .native_image
                    .as_ref()
                    .unwrap()
                    .as_ref()
                    .ok()
                    .unwrap()
                    .instance(),
                Some(id)
            );
            drop(owner);
            drop(entries);
        }
    }
    #[test]
    fn a_cold_wake_keeps_its_capacity_when_queued_growth_has_no_ram() {
        use crate::engine::owner::registry;
        use crate::image::activation::resources::{KvLayout, Resources};
        use crate::memory::{Kind, ObjectMemory, Range, Tier};
        unsafe {
            let _pool = crate::platform::objects::HostPool::new(64 << 20);
            let mut entries = Entries(vec![]);
            // The stopped count-four wake: Image key5 / Instance3 retained
            // 0xd47c tokens. The other Images are parked/RAM-evicted.
            let cold = wake(1751, 0xd47c, &mut entries);
            let id = cold.image.instance().unwrap();
            let channel = cold.channel.as_ref().unwrap().id;
            let peers = [
                wake(1752, 32768, &mut entries),
                wake(1753, 37750, &mut entries),
            ];
            let peer_ids = peers.each_ref().map(|peer| peer.image.instance().unwrap());
            for peer in &peers {
                registry::get(peer.image.instance().unwrap())
                    .unwrap()
                    .refuse_wake(peer.request.ticket)
                    .unwrap();
            }
            let mut owner = Owner::new(core::ptr::null_mut(), &FACTORY);
            owner.native_catalogue_done = true;
            owner.retained_activations = Some(super::super::Retained::evicted_fixture(
                peers.into_iter().chain(core::iter::once(cold)).collect(),
            ));
            let request = registry::get(id).unwrap().placement_request().unwrap();
            owner.wake(id, request).unwrap();
            // CPU fixture marks the Code boundary; no GPU fence or executable
            // upload is invented. It drives the same post-Code capacity rule
            // used by native_resources_start over real allocation geometry.
            owner.native_code_done = true;
            let original = owner.restore_tokens;
            assert_eq!(original, 0xd47c);
            let mut memory = ObjectMemory::<64, 128>::new(173);
            for (tier, bytes) in [(Tier::Ram, 8u64 << 30), (Tier::Vram, 32u64 << 30)] {
                memory
                    .add_range(
                        tier,
                        Range {
                            address: 2 << 20,
                            bytes,
                        },
                    )
                    .unwrap();
            }
            // RAM remains short of the enlarged aggregate pool even though
            // the old capacity fits its VRAM share beside its own weights.
            let retained = memory
                .allocate(Kind::Tensor, Tier::Ram, 4 << 30, 2 << 20)
                .unwrap();
            let weights = memory
                .allocate(Kind::Tensor, Tier::Vram, 0x48000000, 2 << 20)
                .unwrap();
            let shape = |tokens| crate::model::StateLayout {
                kv_tokens: tokens,
                kv_stride: 0x1c000,
                kv_bytes: u64::from(tokens + 1) * 0x1c000,
                input_bytes: 4096,
                metadata_bytes: 4096,
                metadata_source_bytes: 4096,
                page_tokens: 1,
            };
            let before = (memory.stats(Tier::Ram), memory.occupancy());
            let choice = reserve_cold_state(
                original,
                98304,
                |tokens| Ok(shape(tokens)),
                |state| {
                    let layout: KvLayout = state.into();
                    match Resources::reserve_state(
                        &mut memory,
                        layout.backing()?,
                        state.kv_tokens,
                        state.page_tokens,
                        Tier::Ram,
                    ) {
                        Ok(state) => Ok(Some(state)),
                        Err(crate::memory::Error::NoSpace | crate::memory::Error::Capacity) => {
                            Ok(None)
                        }
                        Err(_) => Err(crate::Error::Engine),
                    }
                },
            )
            .unwrap();
            assert!(
                matches!(choice, ColdState::Original),
                "optional pending growth cannot occupy the one pipeline"
            );
            assert_eq!(
                (memory.stats(Tier::Ram), memory.occupancy()),
                before,
                "all unposted enlarged pieces go back, other Images keep their RAM"
            );
            // Continue the exact old-capacity Resources backing admission,
            // without reclaiming a neighbour for the optional larger pool.
            let layout: KvLayout = shape(original).into();
            let state = Resources::reserve_state(
                &mut memory,
                layout.backing().unwrap(),
                original,
                1,
                Tier::Vram,
            )
            .unwrap();
            assert_eq!(state.tier(), Tier::Vram);
            assert_eq!(owner.restore_tokens, original);
            assert_eq!(owner.restore_channel.as_ref().unwrap().id, channel);
            assert_eq!(owner.restoring, Some(request));
            for peer in peer_ids {
                assert_eq!(
                    registry::get(peer).unwrap().state(),
                    crate::InstanceState::Retained
                );
                assert!(owner.parked_instances().any(|id| id == peer));
            }
            state.retire(&mut memory).ok().unwrap();
            memory.free(weights).unwrap();
            memory.free(retained).unwrap();
            // Real reservation errors remain errors. This is only a NoSpace
            // refusal of a pool that was never posted, not error suppression.
            assert!(matches!(
                reserve_cold_state::<()>(
                    original,
                    98304,
                    |tokens| Ok(shape(tokens)),
                    |_| Err(crate::Error::State)
                ),
                Err(crate::Error::State)
            ));
            let expanded = reserve_cold_state(
                original,
                98304,
                |tokens| Ok(shape(tokens)),
                |_| Ok(Some(77)),
            )
            .unwrap();
            assert!(matches!(expanded, ColdState::Expanded(77)));
            drop(owner);
            drop(entries);
        }
    }

    #[test]
    fn an_unread_cold_wake_returns_its_channel_capacity_and_pipeline_on_staging_refusal() {
        unsafe {
            let _pool = crate::platform::objects::HostPool::new(64 << 20);
            let mut entries = Entries(vec![]);
            let cold = wake(1591, 16384, &mut entries);
            let id = cold.image.instance().unwrap();
            let channel = cold.channel.as_ref().unwrap().id;
            let mut owner = Owner::new(core::ptr::null_mut(), &FACTORY);
            owner.native_catalogue_done = true;
            owner.retained_activations = Some(
                crate::engine::image_activation::Retained::evicted_fixture(vec![]),
            );
            owner.resume_wake(cold);
            // An accepted stage must never use this unposted rollback path.
            owner.native_upload_started = true;
            assert_eq!(
                owner.return_unread_wake(12 * MIB, 4 * MIB),
                Err(crate::Error::State)
            );
            assert!(owner.native_image.is_some());
            assert_eq!(owner.restore_channel.as_ref().unwrap().id, channel);
            owner.native_upload_started = false;
            owner.return_unread_wake(12 * MIB, 4 * MIB).unwrap();
            assert!(matches!(
                owner.creation_state(),
                crate::image::activation::registration::CreationState::Vacant
            ));
            assert!(owner.restoring.is_none() && owner.restore_channel.is_none());
            let instance = crate::engine::owner::registry::get(id).unwrap();
            assert_eq!(instance.state(), crate::InstanceState::Retained);
            assert_eq!(owner.wake_need(id), 12 * MIB);
            instance.activate().unwrap();
            assert!(crate::engine::image_activation::service_creation(
                &mut owner
            ));
            assert_eq!(owner.restore_tokens, 16384);
            assert_eq!(owner.restore_channel.as_ref().unwrap().id, channel);
            assert_eq!(
                owner
                    .native_image
                    .as_ref()
                    .unwrap()
                    .as_ref()
                    .ok()
                    .unwrap()
                    .instance(),
                Some(id)
            );
            drop(owner);
            drop(entries);
        }
    }
    #[test]
    fn a_failed_cold_native_activation_retains_its_channel_and_another_evicted_image_wakes() {
        unsafe {
            let _pool = crate::platform::objects::HostPool::new(64 << 20);
            let mut entries = Entries(vec![]);
            let failed = wake(1592, 32768, &mut entries);
            let other = wake(1593, 16384, &mut entries);
            let failed_id = failed.image.instance().unwrap();
            let other_id = other.image.instance().unwrap();
            let channel = failed.channel.as_ref().unwrap().id;
            let mut owner = Owner::new(core::ptr::null_mut(), &FACTORY);
            owner.native_catalogue_done = true;
            owner.retained_activations = Some(
                crate::engine::image_activation::Retained::evicted_fixture(vec![other]),
            );
            owner.resume_wake(failed);
            owner.boot.stage = Some(crate::platform::boot::Stage::Serving);
            owner.boot.fail(50);
            owner.native_code = Some(Err((crate::Error::Quarantined, None)));
            // The same failure handoff consume performs, without pulling
            // unrelated C text-registration entry points into this host case.
            let failure = owner.creation_failure().unwrap();
            assert_eq!(failure.instance, Some(failed_id));
            crate::engine::owner::registry::get(failed_id)
                .unwrap()
                .fail_model_placement(failure.error);
            assert!(owner.restore_failed);
            assert!(matches!(
                owner.creation_state(),
                crate::image::activation::registration::CreationState::Occupied(_)
            ));
            // A boot failure before Serving cannot be reopened by this
            // per-Image recovery path.
            owner.boot.stage = Some(crate::platform::boot::Stage::GpuBootRestore);
            assert!(!owner.retain_failed_native().unwrap());
            assert!(owner.native_image.is_some() && owner.boot.stopped().is_some());
            owner.boot.stage = Some(crate::platform::boot::Stage::Serving);
            // First pass shelves the failed owner without releasing its
            // channel or treating an uncertain operation as complete.
            assert!(crate::engine::image_activation::service_creation(
                &mut owner
            ));
            assert!(matches!(
                owner.creation_state(),
                crate::image::activation::registration::CreationState::Vacant
            ));
            assert_eq!(
                owner
                    .retained_activations
                    .as_ref()
                    .unwrap()
                    .failed_channel(failed_id),
                Some(channel)
            );
            assert!(owner.boot.stopped().is_none());
            // The next pass selects the OTHER Image and keeps its capacity.
            assert!(crate::engine::image_activation::service_creation(
                &mut owner
            ));
            assert_eq!(
                owner
                    .native_image
                    .as_ref()
                    .unwrap()
                    .as_ref()
                    .ok()
                    .unwrap()
                    .instance(),
                Some(other_id)
            );
            assert_eq!(owner.restore_tokens, 16384);
            assert_eq!(owner.restore_channel.as_ref().unwrap().id, 1593);
            assert_eq!(
                owner
                    .retained_activations
                    .as_ref()
                    .unwrap()
                    .failed_channel(failed_id),
                Some(channel)
            );
            drop(owner);
            drop(entries);
        }
    }
    /// Exercise the original registry park/refuse/wake handoff with a
    /// placement serial newer than the evicted Image and its reader.
    unsafe fn delayed_wake_cursor(source: u64, tokens: u32, serial: u64) {
        use crate::engine::owner::registry;
        let _pool = crate::platform::objects::HostPool::new(32 << 20);
        let mut entries = Entries(vec![]);
        let mut waking = wake(source, tokens, &mut entries);
        let id = waking.image.instance().unwrap();
        let first = waking.request;
        let instance = registry::get(id).unwrap();
        // Same refusal as an evicted body whose RAM cannot be admitted:
        // the Image stays retained while a later request advances the ticket.
        instance.refuse_wake(first.ticket).unwrap();
        instance.engine.serial = serial;
        instance.activate().unwrap();
        waking.request = instance.placement_request().unwrap();
        assert!(waking.request.ticket > waking.next);
        let request = waking.request;
        let mut owner = Owner::new(core::ptr::null_mut(), &FACTORY);
        owner.native_catalogue_done = true;
        owner.retained_activations = Some(
            crate::engine::image_activation::Retained::evicted_fixture(vec![waking]),
        );
        assert!(crate::engine::image_activation::service_creation(
            &mut owner
        ));
        assert_eq!(owner.restoring, Some(request));
        assert_eq!(owner.restore_tokens, tokens);
        assert_eq!(owner.restore_channel.as_ref().unwrap().id, source as u32);
        let image = owner.native_image.as_mut().unwrap().as_mut().ok().unwrap();
        // This is the cursor take_parts/take_graph hand to Body. Looking at
        // Owner.next_activation_step alone missed the failed cold rebind.
        assert!(image.resume_steps(1).unwrap() >= request.ticket);
        assert_eq!(
            registry::get(id).unwrap().state(),
            crate::InstanceState::Restoring
        );
        drop(owner);
        drop(entries);
    }
    #[test]
    fn an_evicted_ram_refused_wake_advances_the_returned_reader_past_its_new_ticket() {
        unsafe { delayed_wake_cursor(971, 8192, 0x1333) }
    }
    #[test]
    fn a_growth_wake_passes_a_ram_waiting_deadline_head_without_withdrawing_its_ticket() {
        unsafe {
            let _pool = crate::platform::objects::HostPool::new(32 << 20);
            let mut entries = Entries(vec![]);
            let head = wake(2791, 8192, &mut entries);
            let mut growth = wake(2792, 16384, &mut entries);
            growth.growth =
                crate::image::activation::resources::Resources::reserve_state_layout_in(
                    2792,
                    crate::model::StateLayout {
                        kv_tokens: 16384,
                        kv_stride: 64,
                        kv_bytes: 2 << 20,
                        input_bytes: 4096,
                        metadata_bytes: 4096,
                        metadata_source_bytes: 4096,
                        page_tokens: 1,
                    }
                    .into(),
                    None,
                    crate::memory::Tier::Ram,
                )
                .unwrap();
            assert_eq!(growth.growth.as_ref().unwrap().tokens(), 16384);
            let growth_bytes = growth.growth.as_ref().unwrap().bytes();
            let settling = fixture(2793, 8192, &mut entries, Stage::Ready);
            let head_id = head.image.instance().unwrap();
            let growth_id = growth.image.instance().unwrap();
            let settling_id = settling.image.instance().unwrap();
            let head_ticket = head.request;
            let growth_ticket = growth.request;
            let growth_channel = growth.channel.as_ref().unwrap().id;
            crate::engine::owner::registry::get(head_id)
                .unwrap()
                .note_waiting_deadline(1);
            crate::engine::owner::registry::get(growth_id)
                .unwrap()
                .note_waiting_deadline(2);
            let filler = crate::platform::objects::RamBuffer::allocate(4, 16 << 20, 4096).unwrap();
            let mut retained = crate::engine::image_activation::Retained::evicted_fixture(vec![
                head, growth, settling,
            ]);
            retained.hold_fixture(head_id, 24 << 20);
            retained.pressure_fixture(settling_id);
            let mut owner = Owner::new(core::ptr::null_mut(), &FACTORY);
            owner.native_catalogue_done = true;
            owner.retained_activations = Some(retained);
            assert!(crate::engine::image_activation::service_creation(
                &mut owner
            ));
            assert_eq!(
                owner.restoring,
                Some(growth_ticket),
                "a RAM wait before Body cannot hold the pipeline"
            );
            assert_eq!(owner.restore_tokens, 16384);
            assert_eq!(owner.restore_growth.as_ref().unwrap().bytes(), growth_bytes);
            assert_eq!(owner.restore_growth.as_ref().unwrap().tokens(), 16384);
            assert_eq!(owner.restore_channel.as_ref().unwrap().id, growth_channel);
            assert_eq!(
                crate::engine::owner::registry::get(head_id)
                    .unwrap()
                    .placement_request(),
                Some(head_ticket)
            );
            assert_eq!(
                owner.wake_wait.map(|k| (k.0, k.1, k.2)),
                Some((head_id, 24 << 20, true))
            );
            assert_eq!(owner.wake_wait.unwrap().3.unwrap().0, settling_id);
            // End this host-only handoff, without claiming a model/GPU bind.
            let selected = owner.native_image.take();
            let channel = owner.restore_channel.take();
            owner.restoring = None;
            owner.reset_image_stages();
            filler.retire().ok().unwrap();
            assert!(crate::engine::image_activation::service_creation(
                &mut owner
            ));
            assert_eq!(
                owner.restoring,
                Some(head_ticket),
                "the original head wakes once room returns"
            );
            assert_eq!(owner.wake_wait, None);
            drop(owner);
            drop(selected);
            drop(channel);
            drop(entries);
        }
    }
    #[test]
    fn an_in_place_growth_rejoins_kept_weights_and_reaches_ready_with_its_copy_policy() {
        use crate::engine::owner::registry;
        use crate::gpu::{
            device::space::Mapped,
            page_tables::{PageTables, Quiescent},
            simulated::Mmu,
        };
        use crate::image::{
            activation::{
                body::Body, resources::ReservedState, upload::Upload, ParsedParts, Parts,
            },
            NativeHeader, NativePart,
        };
        use crate::memory::{
            state::kv::{KvBacking, KvPool},
            AddressReservations, Location, Range, Tier,
        };
        use crate::platform::objects::{self, RamBuffer};
        use std::io::{Read, Seek, SeekFrom};
        mod paths {
            extern crate std;
            include!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../tests/support/paths.rs"
            ));
        }
        unsafe {
            let _host = objects::HostPool::new(128 << 20);
            // Production rejoin, adopted pool, zero Moves and restore proof;
            // disk/MMU/CE completion is simulated, not model execution.
            for keep_copy in [true, false] {
                let mut entries = Entries(vec![]);
                let mut waking = fixture(
                    2971 + u64::from(keep_copy),
                    16384,
                    &mut entries,
                    Stage::Ready,
                );
                let id = waking.image.instance().unwrap();
                let instance = registry::get(id).unwrap();
                instance.quiesce().unwrap();
                instance.retain().unwrap();
                waking.request = crate::step::PlacementRequest {
                    ticket: waking.next,
                    resident: true,
                };
                let mut file =
                    std::fs::File::open(paths::present(paths::native_image("8b"))).unwrap();
                let disk_bytes = file.metadata().unwrap().len();
                let mut page = [0; 4096];
                file.read_exact(&mut page).unwrap();
                let header = NativeHeader::parse(&page, disk_bytes).unwrap();
                let mut directory = vec![0; header.directory().bytes as usize];
                file.seek(SeekFrom::Start(header.directory().offset))
                    .unwrap();
                file.read_exact(&mut directory).unwrap();
                let directory = header
                    .bind(Box::leak(directory.into_boxed_slice()))
                    .unwrap();
                let source = RamBuffer::allocate(4, 4096, 4096).unwrap();
                let pin = Box::leak(Box::new(
                    objects::with_memory(|m| m.pin(source.object())).unwrap(),
                ));
                let mut body = Body::parked_piece_fixture(Parts {
                    disk: crate::disk::weights::SourceDisk::without_io_fixture(disk_bytes),
                    source: pin,
                    directory: ParsedParts::Native(header, directory),
                    graph: None,
                    next_step: waking.next,
                    instance: id,
                });
                let copy = body.part_at(NativePart::Weights, 0).unwrap().object();
                let copy_bytes = body.copy_bytes();
                assert!(copy_bytes > 0);
                if !keep_copy {
                    assert_eq!(body.drop_copy().unwrap(), copy_bytes);
                }
                let command = RamBuffer::allocate(4, 4096, 4096).unwrap();
                let signal = command.pointer().add(4092).cast::<u32>();
                let weights = RamBuffer::allocate(4, 4096, 4096).unwrap();
                let rotary = RamBuffer::allocate(4, 4096, 4096).unwrap();
                let zero = RamBuffer::allocate(4, 2 << 20, 2 << 20).unwrap();
                core::ptr::write_bytes(zero.pointer(), 0, 2 << 20);
                let old = objects::with_memory(|m| {
                    KvBacking::reserve(m, Tier::Ram, 2 << 20, 2 << 20, 8192, 1)
                })
                .unwrap();
                let held: alloc::vec::Vec<_> = old.extents().iter().map(|e| e.id).collect();
                let extra = objects::with_memory(|m| {
                    KvBacking::reserve_extension(m, Tier::Ram, 2 << 20, 2 << 20, held.len())
                })
                .unwrap();
                let mut growth = ReservedState::extension_fixture(
                    1,
                    crate::model::StateLayout {
                        kv_tokens: 16384,
                        kv_stride: 256,
                        kv_bytes: 4 << 20,
                        input_bytes: 4096,
                        metadata_bytes: 4096,
                        metadata_source_bytes: 4096,
                        page_tokens: 1,
                    },
                    extra,
                    held.len(),
                );
                assert!(growth.extends() && growth.in_place());
                growth.adopt(&held).unwrap();
                assert!(!growth.extends() && growth.in_place());
                assert_eq!(growth.bytes(), 4 << 20);
                let managed = Range {
                    address: 1 << 30,
                    bytes: 1 << 30,
                };
                let mut addresses = AddressReservations::<128>::new(managed).unwrap();
                let root = Location {
                    tier: Tier::Ram,
                    address: 0x1000,
                };
                let mut tables = PageTables::<128>::new_in(root, managed, Tier::Ram).unwrap();
                let mut mmu = Mmu::default();
                let quiet = Quiescent::after_work_fence();
                let mut map = |object| {
                    let bytes = objects::with_memory(|m| m.get(object)).unwrap().bytes;
                    let lease = addresses.reserve(bytes, 4096).unwrap();
                    let mapping = objects::with_memory(|m| {
                        tables.map(m, &mut mmu, object, lease.range.address, &quiet)
                    })
                    .unwrap()
                    .finish(&mut tables, &mut mmu)
                    .ok()
                    .unwrap();
                    Mapped::fenced_fixture(mapping, lease)
                };
                let mut mappings = vec![
                    map(weights.object()),
                    map(rotary.object()),
                    map(command.object()),
                ];
                if keep_copy {
                    mappings.push(map(copy));
                }
                let upload = Upload::parked_fixture(
                    &body,
                    mappings,
                    command,
                    waking.channel.as_ref().unwrap().id,
                    waking.channel.as_ref().unwrap().channel.depth(),
                );
                assert_eq!(upload.sources_mapped(), keep_copy);
                if keep_copy {
                    assert_eq!(
                        objects::with_memory(|m| m.free(copy)),
                        Err(crate::memory::Error::Busy)
                    );
                }
                waking.body = Some(body);
                waking.upload = Some(upload);
                waking.growth = Some(growth);
                let mut owner = Owner::new(core::ptr::null_mut(), &FACTORY);
                owner.resume_wake(waking);
                assert!(
                    owner.native_upload.as_ref().unwrap().is_ok(),
                    "kept-copy growth must rejoin"
                );
                assert!(owner.native_upload_done);
                assert!(owner.restore_channel.is_none());
                let body = owner.body.as_mut().unwrap().as_mut().ok().unwrap();
                assert!(body.gpu_attached());
                assert_eq!(body.copy_dropped(), !keep_copy);
                assert_eq!(body.copy_bytes(), if keep_copy { copy_bytes } else { 0 });
                let reserved = owner.restore_growth.as_mut().unwrap();
                assert!(reserved.in_place() && !reserved.extends());
                // Same backing-to-pool handoff as Resources::prepare.
                let pool = objects::with_memory(|m| {
                    KvPool::<{ objects::RANGES }>::from_backing(m, reserved.take_backing_fixture())
                })
                .ok()
                .unwrap();
                assert_eq!(pool.extents()[0].id, held[0]);
                assert_eq!(pool.token_stats().total_bytes, 16384);
                let mut extra_maps = vec![map(zero.object())];
                for extent in pool.extents() {
                    core::ptr::write_bytes(
                        extent.location.address as *mut u8,
                        0x5a,
                        extent.bytes as usize,
                    );
                    extra_maps.push(map(extent.id));
                }
                let extra_maps = Box::leak(extra_maps.into_boxed_slice());
                let extra_refs = Box::leak(
                    extra_maps
                        .iter()
                        .map(|m| &*(m.mapping() as *const _))
                        .collect::<alloc::vec::Vec<_>>()
                        .into_boxed_slice(),
                );
                body.set_gpu_extra(extra_refs).unwrap();
                let mut nodes = vec![];
                for extent in pool.extents() {
                    let movement = objects::with_memory(|m| {
                        let from = m.pin(zero.object()).unwrap();
                        let to = m.pin(extent.id).unwrap();
                        let movement = m.copy_range(&from, &to, 0, 0, extent.bytes).unwrap();
                        m.unpin(from).unwrap();
                        m.unpin(to).unwrap();
                        movement
                    });
                    let movement: &'static crate::memory::Move = Box::leak(Box::new(movement));
                    nodes.push((body.append_gpu(movement).unwrap(), movement));
                }
                body.seal_gpu().unwrap();
                instance
                    .begin_restore(body.activation_step().unwrap())
                    .unwrap();
                assert!(!instance
                    .poll_restore(body.activation_step().unwrap())
                    .unwrap());
                for (node, movement) in nodes {
                    body.gpu_pass_fixture().unwrap();
                    assert!(!body.gpu_node_done(node));
                    core::ptr::copy_nonoverlapping(
                        movement.object().location.address as *const u8,
                        movement.destination().address as *mut u8,
                        movement.object().bytes as usize,
                    );
                    core::ptr::write_volatile(signal, 1);
                    body.gpu_pass_fixture().unwrap();
                    assert!(body.gpu_node_done(node));
                    assert!(core::slice::from_raw_parts(
                        movement.destination().address as *const u8,
                        movement.object().bytes as usize
                    )
                    .iter()
                    .all(|&byte| byte == 0));
                }
                assert!(instance
                    .poll_restore(body.activation_step().unwrap())
                    .unwrap());
                assert_eq!(instance.state(), crate::InstanceState::Ready);
                assert_eq!(body.copy_bytes(), if keep_copy { copy_bytes } else { 0 });
                drop(owner);
                drop(entries);
            }
        }
    }
    #[test]
    fn a_parked_growth_wakes_with_its_capacity_and_new_placement_serial() {
        unsafe { delayed_wake_cursor(972, 16384, 0x4000) }
    }
    #[test]
    fn native_cold_wakes_share_one_pipeline_without_losing_instance_channel_or_grown_capacity() {
        unsafe {
            let _serial = crate::platform::objects::SERIAL
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            // Valid host backing, retained for this process just like registry tests;
            // no numerical fake RAM can escape into another test's allocations.
            let ram = Box::leak(vec![0u64; (32 << 20) / 8].into_boxed_slice());
            crate::platform::objects::add_ram(crate::memory::Range {
                address: ram.as_mut_ptr() as u64,
                bytes: 32 << 20,
            })
            .unwrap();
            let before = crate::engine::owner::registry::next(0)
                .unwrap()
                .map(|info| info.id);
            let mut entries = Entries(vec![]);
            let first = wake(901, 32768, &mut entries);
            let second = wake(902, 16384, &mut entries);
            let ids = [
                first.image.instance().unwrap(),
                second.image.instance().unwrap(),
            ];
            let tickets = [first.request, second.request];
            let mut owner = Owner::new(core::ptr::null_mut(), &FACTORY);
            owner.native_catalogue_done = true;
            owner.retained_activations = Some(
                crate::engine::image_activation::Retained::evicted_fixture(vec![first, second]),
            );
            let nonresident = crate::step::PlacementRequest {
                ticket: tickets[0].ticket,
                resident: false,
            };
            assert_eq!(owner.wake(ids[0], nonresident), Err(crate::Error::State));
            assert_eq!(owner.wake(u64::MAX, tickets[0]), Err(crate::Error::Stale));
            assert_eq!(
                owner.retained_activations.as_ref().unwrap().len(),
                2,
                "refused Engine inputs leave both original Frames and channels retained"
            );
            assert!(owner.native_image.is_none());
            assert!(crate::engine::image_activation::service_creation(
                &mut owner
            ));
            assert_eq!(
                owner
                    .native_image
                    .as_ref()
                    .unwrap()
                    .as_ref()
                    .ok()
                    .unwrap()
                    .instance(),
                Some(ids[0])
            );
            assert_eq!(owner.restoring, Some(tickets[0]));
            assert_eq!(owner.restore_tokens, 32768);
            assert_eq!(owner.restore_channel.as_ref().unwrap().id, 901);
            assert_eq!(owner.retained_activations.as_ref().unwrap().len(), 1);
            assert_eq!(
                owner.wake(ids[1], tickets[1]),
                Err(crate::Error::State),
                "an occupied pipeline refuses without taking the second cold owner"
            );
            assert_eq!(owner.progress(), 0);
            assert!(
                !crate::engine::image_activation::service_creation(&mut owner),
                "busy cold pipeline cannot consume a second Image"
            );
            assert_eq!(owner.retained_activations.as_ref().unwrap().len(), 1);
            for id in ids {
                assert_eq!(
                    crate::engine::owner::registry::get(id).unwrap().state(),
                    crate::InstanceState::Restoring
                );
            }
            // Remove only the handoff, without pretending the GPU stages completed.
            // Keep every original owner for the fixture's failure/recovery lifetime.
            let held = (
                owner.native_image.take(),
                owner.restore_channel.take(),
                owner.restoring.take(),
            );
            assert!(crate::engine::image_activation::service_creation(
                &mut owner
            ));
            assert_eq!(
                owner
                    .native_image
                    .as_ref()
                    .unwrap()
                    .as_ref()
                    .ok()
                    .unwrap()
                    .instance(),
                Some(ids[1])
            );
            assert_eq!(owner.restoring, Some(tickets[1]));
            assert_eq!(owner.restore_tokens, 16384);
            assert_eq!(owner.restore_channel.as_ref().unwrap().id, 902);
            assert!(owner.next_activation_step >= 2902);
            assert_eq!(owner.progress(), 0);
            assert_eq!(
                held.0.as_ref().unwrap().as_ref().ok().unwrap().instance(),
                Some(ids[0])
            );
            // Image must report a stage failure even when its operation identifier
            // belongs to an external Engine queue. It must not consult that queue
            // or release the original Image/channel while reporting the refusal.
            owner.runtime_operation = Some(u64::MAX);
            owner.native_acceptance = Some(Err((crate::Error::Capacity, None)));
            let failure = owner
                .creation_failure()
                .expect("stage refusal is an Image result");
            assert_eq!(failure.operation, Some(u64::MAX));
            assert_eq!(failure.instance, Some(ids[1]));
            assert_eq!(failure.error, crate::Error::Capacity);
            assert!(
                owner.creation_failure().is_none(),
                "one refusal outcome per activation"
            );
            assert!(
                owner.completed_creation().is_none(),
                "a refusal cannot publish Ready"
            );
            assert_eq!(
                owner
                    .native_image
                    .as_ref()
                    .unwrap()
                    .as_ref()
                    .ok()
                    .unwrap()
                    .instance(),
                Some(ids[1])
            );
            assert_eq!(owner.restore_channel.as_ref().unwrap().id, 902);
            assert_eq!(owner.restore_tokens, 16384);
            for id in ids {
                assert_eq!(
                    crate::engine::owner::registry::get(id).unwrap().state(),
                    crate::InstanceState::Restoring
                );
            }
            drop(owner);
            drop(held);
            drop(entries);
            assert_eq!(
                crate::engine::owner::registry::next(0)
                    .unwrap()
                    .map(|info| info.id),
                before
            );
        }
    }

    // The RAM budget across Instances (design.md 6: "each Instance has its
    // own VRAM and RAM budget"), on a host pool of each test's own: the
    // shares the retained table writes, the prefix stores they bound, and a
    // wake's RAM admission (rq1-count-2: four Images in 32 GiB, prefix
    // stores sized from all free RAM, and a body that waited out its 120 s).
    const MIB: u64 = 1 << 20;
    /// Take the free RAM down to `left` bytes, as the other models' RAM
    /// would.
    unsafe fn fill_to(left: u64) -> crate::platform::objects::RamBuffer {
        let free = crate::platform::objects::free_bytes();
        crate::platform::objects::RamBuffer::allocate(4, (free - left) & !4095, 4096).unwrap()
    }
    unsafe fn registry_head() -> Option<u64> {
        crate::engine::owner::registry::next(0)
            .unwrap()
            .map(|info| info.id)
    }
    #[test]
    fn the_ram_budget_writes_shares_and_each_prefix_store_stays_within_its_own() {
        use crate::engine::owner::registry;
        unsafe {
            let pool = crate::platform::objects::HostPool::new(64 << 20);
            let before = registry_head();
            let mut entries = Entries(vec![]);
            let a = fixture(961, 8192, &mut entries, Stage::Ready);
            let b = fixture(962, 8192, &mut entries, Stage::Ready);
            let ids = [a.image.instance().unwrap(), b.image.instance().unwrap()];
            // A saved twelve prefixes and B four, each in its own RAM.
            for (&id, count) in ids.iter().zip([12u32, 4]) {
                let store = &mut registry::get(id).unwrap().engine.prefix;
                for n in 0..count {
                    store.saved_fixture(id, 10 + 2 * n, MIB).unwrap();
                }
            }
            let held = ids.map(|id| registry::get(id).unwrap().engine.prefix.ram_bytes());
            let filler = fill_to(MIB / 2);
            // Neither has a measured value, so the RAM no Instance holds for
            // itself (the free RAM and the prefixes) goes half to each.
            let retained = crate::engine::image_activation::Retained::evicted_fixture(vec![a, b]);
            retained.write_ram_shares();
            let shares =
                ids.map(|id| crate::platform::objects::with_memory(|m| m.ram_share(id)).unwrap());
            assert_eq!(shares[0], shares[1]);
            assert!(shares[0] < held[0] && shares[1] > held[1]);
            // Each Store holds only what its own share covers: A gives back
            // its least recently used prefixes, B keeps all of its own, and
            // neither took the other's part or the free RAM.
            let mut cache = PrefixCache::new();
            for &id in &ids {
                cache.fit_share(id, registry::get(id).unwrap());
                let (share, owned) = crate::platform::objects::with_memory(|m| {
                    (
                        m.ram_share(id).unwrap(),
                        m.owned(id, crate::memory::Tier::Ram).1,
                    )
                });
                assert!(owned <= share, "{id} holds {owned} past its share {share}");
            }
            assert!(registry::get(ids[0]).unwrap().engine.prefix.ram_bytes() < held[0]);
            assert_eq!(
                registry::get(ids[1]).unwrap().engine.prefix.ram_bytes(),
                held[1]
            );
            // With no share written a Store may hold nothing.
            crate::platform::objects::with_memory(|m| m.clear_ram_shares());
            cache.fit_share(ids[1], registry::get(ids[1]).unwrap());
            assert_eq!(registry::get(ids[1]).unwrap().engine.prefix.ram_bytes(), 0);
            drop(retained);
            filler.retire().ok().unwrap();
            drop(entries);
            assert_eq!(registry_head(), before);
            drop(pool);
        }
    }
    #[test]
    fn a_wake_takes_back_a_neighbours_saved_prefixes_first_and_then_starts() {
        use crate::engine::owner::registry;
        unsafe {
            let pool = crate::platform::objects::HostPool::new(64 << 20);
            let before = registry_head();
            let mut entries = Entries(vec![]);
            let a = fixture(931, 8192, &mut entries, Stage::Waking);
            let b = fixture(932, 8192, &mut entries, Stage::Ready);
            let ids = [a.image.instance().unwrap(), b.image.instance().unwrap()];
            let request = a.request;
            // B, Ready beside A, holds six saved prefixes.
            let neighbour = registry::get(ids[1]).unwrap();
            let mut saved = 0;
            for n in 0..6 {
                saved += neighbour
                    .engine
                    .prefix
                    .saved_fixture(ids[1], 10 + 2 * n, MIB)
                    .unwrap();
            }
            // The rest of the RAM is taken; A was evicted, and its wake needs
            // 2 MiB more than is free.
            let filler = fill_to(4 * MIB);
            let need = crate::platform::objects::free_bytes() + 2 * MIB;
            assert!(saved > 2 * MIB);
            let mut owner = Owner::new(core::ptr::null_mut(), &FACTORY);
            owner.native_catalogue_done = true;
            let mut retained =
                crate::engine::image_activation::Retained::evicted_fixture(vec![a, b]);
            retained.hold_fixture(ids[0], need);
            owner.retained_activations = Some(retained);
            assert_eq!(owner.wake_need(ids[0]), need);
            // The wake waits while the lowest-value RAM comes back: B's idle
            // saved prefixes, before B is parked or anything else goes.
            assert!(crate::engine::image_activation::service_creation(
                &mut owner
            ));
            assert!(owner.native_image.is_none(), "the wake waits");
            assert_eq!(neighbour.engine.prefix.ram_bytes(), 0);
            assert_eq!(neighbour.state(), crate::InstanceState::Ready);
            assert!(crate::platform::objects::free_bytes() >= need);
            assert_eq!(
                registry::get(ids[0]).unwrap().state(),
                crate::InstanceState::Restoring
            );
            // Now it fits: the one pipeline takes the wake.
            assert!(crate::engine::image_activation::service_creation(
                &mut owner
            ));
            assert_eq!(
                owner
                    .native_image
                    .as_ref()
                    .and_then(|image| image.as_ref().ok())
                    .and_then(|image| image.instance()),
                Some(ids[0])
            );
            assert_eq!(owner.restoring, Some(request));
            assert_eq!(owner.restore_channel.as_ref().unwrap().id, 931);
            drop(owner);
            filler.retire().ok().unwrap();
            drop(entries);
            assert_eq!(registry_head(), before);
            drop(pool);
        }
    }
    #[test]
    fn a_wake_nothing_can_make_room_for_is_refused_and_a_later_one_starts() {
        use crate::engine::owner::registry;
        unsafe {
            let pool = crate::platform::objects::HostPool::new(32 << 20);
            let before = registry_head();
            let mut entries = Entries(vec![]);
            let a = fixture(941, 8192, &mut entries, Stage::Waking);
            let id = a.image.instance().unwrap();
            let filler = fill_to(4 * MIB);
            let need = crate::platform::objects::free_bytes() + 2 * MIB;
            let mut owner = Owner::new(core::ptr::null_mut(), &FACTORY);
            owner.native_catalogue_done = true;
            let mut retained = crate::engine::image_activation::Retained::evicted_fixture(vec![a]);
            retained.hold_fixture(id, need);
            owner.retained_activations = Some(retained);
            // No other Instance holds RAM that could come back: the wake is
            // refused at once, not left to wait out a body's 120 s in the
            // one pipeline, and the Instance stays Retained, not Failed.
            assert!(crate::engine::image_activation::service_creation(
                &mut owner
            ));
            assert!(owner.native_image.is_none());
            let instance = registry::get(id).unwrap();
            assert_eq!(instance.state(), crate::InstanceState::Retained);
            assert!(instance.placement_request().is_none());
            assert!(owner.parked_instances().any(|parked| parked == id));
            assert_eq!(owner.wake_need(id), need, "its hold stays");
            // RAM frees; its next request posts a wake, which starts.
            filler.retire().ok().unwrap();
            instance.activate().unwrap();
            let request = instance.placement_request().unwrap();
            assert!(crate::engine::image_activation::service_creation(
                &mut owner
            ));
            assert_eq!(
                owner
                    .native_image
                    .as_ref()
                    .and_then(|image| image.as_ref().ok())
                    .and_then(|image| image.instance()),
                Some(id)
            );
            assert_eq!(owner.restoring, Some(request));
            drop(owner);
            drop(entries);
            assert_eq!(registry_head(), before);
            drop(pool);
        }
    }
    #[test]
    fn a_deferred_first_activation_wakes_later_with_a_fresh_channel() {
        use crate::engine::owner::registry;
        unsafe {
            let pool = crate::platform::objects::HostPool::new(32 << 20);
            let before = registry_head();
            let mut entries = Entries(vec![]);
            let first = fixture(951, 8192, &mut entries, Stage::Registered);
            let id = first.image.instance().unwrap();
            let instance = registry::get(id).unwrap();
            assert_eq!(instance.state(), crate::InstanceState::Activating);
            // Nothing could make room for its body: the Instance is held as a
            // fully evicted one, its body's need as its hold, no channel taken.
            instance.defer_activation().unwrap();
            assert_eq!(instance.state(), crate::InstanceState::Retained);
            assert_eq!(instance.accounting().host, 0);
            let mut retained = crate::engine::image_activation::Retained::evicted_fixture(vec![]);
            retained.reserve().unwrap();
            retained.defer(first.image, first.source, id, 2 * MIB, first.next);
            assert_eq!(retained.wake_need(id), Some(2 * MIB));
            let mut owner = Owner::new(core::ptr::null_mut(), &FACTORY);
            owner.native_catalogue_done = true;
            owner.retained_activations = Some(retained);
            assert!(owner.parked_instances().any(|parked| parked == id));
            // Its first request wakes it through the one pipeline; Upload
            // takes a fresh channel for it, as for a first activation.
            instance.activate().unwrap();
            let request = instance.placement_request().unwrap();
            assert!(crate::engine::image_activation::service_creation(
                &mut owner
            ));
            assert_eq!(
                owner
                    .native_image
                    .as_ref()
                    .and_then(|image| image.as_ref().ok())
                    .and_then(|image| image.instance()),
                Some(id)
            );
            assert_eq!(owner.restoring, Some(request));
            assert!(owner.restore_channel.is_none());
            drop(owner);
            drop(entries);
            assert_eq!(registry_head(), before);
            drop(pool);
        }
    }

    // A live Instance's KV growth through the one reclaim path
    // (`Retained::grow_room`, `request_room` in `RAM_RECLAIM`'s order).
    // agentx-27b-modelos's 27B asked for 262,144 tokens (17 GB) with 3.3 GB
    // of VRAM and 9.5 GB of RAM free while its body kept a 21 GB copy of its
    // weights for a fast wake, and waited for good.
    #[test]
    fn a_growth_takes_back_its_own_body_copy_and_its_next_wake_reads_the_body_from_disk() {
        use crate::engine::owner::registry;
        unsafe {
            let pool = crate::platform::objects::HostPool::new(64 << 20);
            let before = registry_head();
            let mut entries = Entries(vec![]);
            let a = fixture(971, 8192, &mut entries, Stage::Ready);
            let b = fixture(972, 8192, &mut entries, Stage::Ready);
            let ids = [a.image.instance().unwrap(), b.image.instance().unwrap()];
            // B, Ready beside A, holds two idle saved prefixes.
            let neighbour = registry::get(ids[1]).unwrap();
            for n in 0..2 {
                neighbour
                    .engine
                    .prefix
                    .saved_fixture(ids[1], 10 + 2 * n, MIB)
                    .unwrap();
            }
            let saved = neighbour.engine.prefix.ram_bytes();
            // A's body keeps a 16 MiB copy of its weights; its whole body
            // reads 20 MiB. The rest of the RAM is taken but 4 MiB.
            let copy = crate::platform::objects::RamBuffer::allocate(4, 16 * MIB, 2 * MIB).unwrap();
            let filler = fill_to(4 * MIB);
            let free = crate::platform::objects::free_bytes();
            // A's growth lacks 12 MiB: more than the free RAM and B's
            // prefixes, less than with A's own copy.
            let need = 12 * MIB;
            assert!(free + saved < need && free + saved + 16 * MIB >= need);
            let mut retained =
                crate::engine::image_activation::Retained::evicted_fixture(vec![a, b]);
            retained.copy_fixture(ids[0], copy, 20 * MIB);
            retained.growth_fixture(ids[0], 12288, need);
            // The lowest value first: B's idle saved prefixes; A's copy stays.
            assert!(retained.grow_room(ids[0]));
            assert_eq!(neighbour.engine.prefix.ram_bytes(), 0);
            assert_eq!(retained.copy_held(ids[0]), 16 * MIB);
            // Then A's own copy, which makes the growth fit. Both keep serving.
            assert!(retained.grow_room(ids[0]));
            assert_eq!(retained.copy_held(ids[0]), 0);
            assert!(crate::platform::objects::free_bytes() >= need);
            for id in ids {
                assert_eq!(
                    registry::get(id).unwrap().state(),
                    crate::InstanceState::Ready
                );
            }
            // The growth's retry reserves its KV backing, as reserve_growth does.
            let kv = crate::platform::objects::with_memory(|m| {
                crate::image::activation::resources::Resources::reserve_state(
                    m,
                    need,
                    12288,
                    1,
                    crate::memory::Tier::Ram,
                )
            })
            .unwrap();
            assert_eq!(kv.bytes(), need);
            assert!(!registry::get(ids[0]).unwrap().state_refused());
            assert!(crate::platform::objects::with_memory(|m| kv.retire(m)).is_ok());
            filler.retire().ok().unwrap();
            // A's next park evicts it: its wake holds and reads the whole body.
            let instance = registry::get(ids[0]).unwrap();
            instance.quiesce().unwrap();
            instance.retain().unwrap();
            assert!(retained.park_fixture(ids[0]));
            assert_eq!(retained.wake_need(ids[0]), Some(20 * MIB));
            instance.activate().unwrap();
            let request = instance.placement_request().unwrap();
            let mut owner = Owner::new(core::ptr::null_mut(), &FACTORY);
            owner.native_catalogue_done = true;
            owner.retained_activations = Some(retained);
            assert!(crate::engine::image_activation::service_creation(
                &mut owner
            ));
            assert_eq!(
                owner
                    .native_image
                    .as_ref()
                    .and_then(|image| image.as_ref().ok())
                    .and_then(|image| image.instance()),
                Some(ids[0])
            );
            assert_eq!(owner.restoring, Some(request));
            // No body came with the wake: the pipeline reads it from the Image.
            assert!(owner.body.is_none() && !owner.native_image_done);
            drop(owner);
            drop(entries);
            assert_eq!(registry_head(), before);
            drop(pool);
        }
    }
    #[test]
    fn a_growth_nothing_can_make_room_for_ends_its_largest_waiting_request_with_an_error() {
        use crate::engine::owner::registry;
        use crate::server::stage::{Connection, Phase};
        unsafe {
            let pool = crate::platform::objects::HostPool::new(32 << 20);
            let before = registry_head();
            let mut entries = Entries(vec![]);
            let a = fixture(981, 8192, &mut entries, Stage::Ready);
            let id = a.image.instance().unwrap();
            let filler = fill_to(4 * MIB);
            let mut retained = crate::engine::image_activation::Retained::evicted_fixture(vec![a]);
            // Its growth lacks 8 MiB, and no RAM anywhere can come back for it.
            retained.growth_fixture(id, 98304, 8 * MIB);
            assert!(!retained.grow_room(id), "refused, not left waiting");
            let instance = registry::get(id).unwrap();
            assert!(instance.state_refused());
            assert_eq!(instance.state(), crate::InstanceState::Ready);
            assert!(!retained.grow_room(id), "one refusal an attempt");
            // Two requests wait for it: the larger ends with an explicit
            // error, and its demand leaves the Instance's.
            let mut connections = [Connection::EMPTY; 3];
            for (c, tokens) in connections.iter_mut().zip([40_000u32, 90_000, 0]) {
                c.used = true;
                c.phase = Phase::Adopt;
                c.instance = id;
                c.state_tokens = tokens;
            }
            assert_eq!(crate::server::stage::end_refused(&mut connections), 1);
            assert_eq!(
                connections[1].refusal,
                Some(crate::server::stage::Refusal::KvState {
                    instance: id,
                    tokens: 90_000
                })
            );
            assert_eq!(connections[1].state_tokens, 0);
            assert!(connections[0].refusal.is_none() && connections[2].refusal.is_none());
            assert_eq!(
                crate::server::stage::pending_state_tokens(&connections, id),
                40_000
            );
            assert!(!instance.state_refused());
            assert_eq!(
                crate::server::stage::end_refused(&mut connections),
                0,
                "one request a refusal"
            );
            drop(retained);
            filler.retire().ok().unwrap();
            drop(entries);
            assert_eq!(registry_head(), before);
            drop(pool);
        }
    }
    #[test]
    fn a_growth_never_takes_another_instances_live_state_or_body_copy() {
        use crate::engine::owner::registry;
        unsafe {
            let pool = crate::platform::objects::HostPool::new(64 << 20);
            let before = registry_head();
            let mut entries = Entries(vec![]);
            let a = fixture(991, 8192, &mut entries, Stage::Ready);
            let b = fixture(992, 8192, &mut entries, Stage::Ready);
            let ids = [a.image.instance().unwrap(), b.image.instance().unwrap()];
            // B serves: its KV state lives in RAM it holds in the ledger, and
            // its body keeps a copy of its weights.
            let previous = crate::platform::objects::with_memory(|m| m.act_for(ids[1]));
            let state =
                crate::platform::objects::RamBuffer::allocate(4, 16 * MIB, 2 * MIB).unwrap();
            let copy = crate::platform::objects::RamBuffer::allocate(4, 16 * MIB, 2 * MIB).unwrap();
            crate::platform::objects::with_memory(|m| m.act_for(previous));
            let held = crate::platform::objects::with_memory(|m| {
                m.owned(ids[1], crate::memory::Tier::Ram).1
            });
            assert!(held >= 32 * MIB);
            let filler = fill_to(4 * MIB);
            let mut retained =
                crate::engine::image_activation::Retained::evicted_fixture(vec![a, b]);
            retained.copy_fixture(ids[1], copy, 20 * MIB);
            // A's growth lacks 12 MiB, which only B's state or copy could cover.
            retained.growth_fixture(ids[0], 12288, 12 * MIB);
            let free = crate::platform::objects::free_bytes();
            assert!(!retained.grow_room(ids[0]));
            assert_eq!(crate::platform::objects::free_bytes(), free);
            assert_eq!(
                crate::platform::objects::with_memory(|m| {
                    m.owned(ids[1], crate::memory::Tier::Ram).1
                }),
                held
            );
            assert_eq!(retained.copy_held(ids[1]), 16 * MIB);
            assert_eq!(
                registry::get(ids[1]).unwrap().state(),
                crate::InstanceState::Ready
            );
            assert!(registry::get(ids[0]).unwrap().state_refused());
            drop(retained);
            state.retire().ok().unwrap();
            filler.retire().ok().unwrap();
            drop(entries);
            assert_eq!(registry_head(), before);
            drop(pool);
        }
    }

    // rq1-count-2 after the RAM shares: Instance 3 evicted and Instance 4's
    // deferred first activation held 17.9 GB of RAM back for wakes no
    // request had asked for, while Instances 1 and 2 had requests waiting;
    // their RAM shares were their floors and their prefix stores got none.
    /// An idle Retained Instance: registered, deferred with `need` held
    /// back for its wake, and no request behind it.
    unsafe fn idle_hold(
        source: u64,
        need: u64,
        entries: &mut Entries,
        retained: &mut crate::engine::image_activation::Retained,
    ) -> u64 {
        let idle = fixture(source, 8192, entries, Stage::Registered);
        let id = idle.image.instance().unwrap();
        crate::engine::owner::registry::get(id)
            .unwrap()
            .defer_activation()
            .unwrap();
        retained.reserve().unwrap();
        retained.defer(idle.image, idle.source, id, need, idle.next);
        id
    }
    unsafe fn held_for(id: u64) -> u64 {
        crate::platform::objects::with_memory(|m| m.held_for(id))
    }
    #[test]
    fn an_idle_retained_instances_hold_yields_to_a_waiting_activation() {
        use crate::engine::owner::registry;
        unsafe {
            let pool = crate::platform::objects::HostPool::new(32 << 20);
            let before = registry_head();
            let mut entries = Entries(vec![]);
            // C was evicted and a request now waits for its wake.
            let waking = fixture(1181, 8192, &mut entries, Stage::Waking);
            let c = waking.image.instance().unwrap();
            let mut retained =
                crate::engine::image_activation::Retained::evicted_fixture(vec![waking]);
            retained.hold_fixture(c, 3 * MIB);
            // A and B hold RAM back for wakes nobody asked for.
            let a = idle_hold(1182, 8 * MIB, &mut entries, &mut retained);
            let b = idle_hold(1183, 6 * MIB, &mut entries, &mut retained);
            retained.write_holds();
            assert_eq!(
                (held_for(a), held_for(b), held_for(c)),
                (8 * MIB, 6 * MIB, 3 * MIB)
            );
            // C's wake asks for RAM: an idle hold is the first row of the
            // table, one hold a call, the least valuable first.
            assert_eq!(
                crate::engine::policy::budget::RAM_RECLAIM[0],
                crate::engine::policy::budget::Reclaim::IdleHolds
            );
            assert!(retained.request_room(crate::memory::Tier::Ram, c));
            retained.write_holds();
            assert_eq!((held_for(a), held_for(b)), (0, 6 * MIB));
            assert!(retained.request_room(crate::memory::Tier::Ram, c));
            retained.write_holds();
            assert_eq!((held_for(a), held_for(b)), (0, 0));
            // The waiting wake's own hold stands, and the yielded wakes still
            // know what they need back.
            assert_eq!(held_for(c), 3 * MIB);
            assert_eq!(retained.wake_need(a), Some(8 * MIB));
            // Nothing else here is reclaimable.
            assert!(!retained.request_room(crate::memory::Tier::Ram, c));
            for id in [a, b, c] {
                assert_ne!(
                    registry::get(id).unwrap().state(),
                    crate::InstanceState::Failed
                );
            }
            drop(retained);
            drop(entries);
            assert_eq!(registry_head(), before);
            drop(pool);
        }
    }
    #[test]
    fn a_yielded_hold_returns_when_its_instance_gets_a_request() {
        use crate::engine::owner::registry;
        unsafe {
            let pool = crate::platform::objects::HostPool::new(32 << 20);
            let before = registry_head();
            let mut entries = Entries(vec![]);
            let waking = fixture(1191, 8192, &mut entries, Stage::Waking);
            let c = waking.image.instance().unwrap();
            let mut retained =
                crate::engine::image_activation::Retained::evicted_fixture(vec![waking]);
            let a = idle_hold(1192, 8 * MIB, &mut entries, &mut retained);
            assert!(retained.request_room(crate::memory::Tier::Ram, c));
            retained.write_holds();
            assert_eq!(held_for(a), 0);
            // A request waits for A: its demand takes the hold back.
            let idle = registry::get(a).unwrap();
            idle.set_pending_state_tokens(421);
            retained.write_holds();
            assert_eq!(held_for(a), 8 * MIB);
            // While it waits, the hold does not yield again.
            assert!(!retained.request_room(crate::memory::Tier::Ram, c));
            retained.write_holds();
            assert_eq!(held_for(a), 8 * MIB);
            // The request left; the hold yields again, and A's wake, posted
            // for its next request, takes it back.
            idle.set_pending_state_tokens(0);
            assert!(retained.request_room(crate::memory::Tier::Ram, c));
            retained.write_holds();
            assert_eq!(held_for(a), 0);
            idle.activate().unwrap();
            retained.write_holds();
            assert_eq!(held_for(a), 8 * MIB);
            assert_eq!(retained.wake_need(a), Some(8 * MIB));
            drop(retained);
            drop(entries);
            assert_eq!(registry_head(), before);
            drop(pool);
        }
    }
}
