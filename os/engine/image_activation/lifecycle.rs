// SPDX-License-Identifier: MIT
//! Image-owned completed stages, park and final retirement. A wake hands
//! what the park retained to the one activation pipeline (`owner`), which
//! runs the same stages as first activation.
//! The same serialized owner pass progresses their original Steps; Engine
//! receives the fenced Binding while these exact Image/resource pins stay here.
use crate::image::activation::{
    acceptance::Acceptance,
    body::Body,
    code::Code,
    residency::Residency,
    resources::{Growth, ReservedState, Resources},
    upload::Upload,
    Activation, Parts,
};
use crate::{
    image::{loading::NativeSources, BootCatalogue},
    Error, Result,
};
use alloc::vec::Vec;

/// Same budget table and measured value; account for the native activation's
/// fixed objects as well as its Image weights. Program/local allocations are
/// mandatory even when the KV is in RAM, so another Instance cannot receive
/// their bytes as divisible room.
fn native_vram_claim(
    weights: u64,
    resident: u64,
    kv_vram: u64,
    one_request: u64,
    measured: crate::engine::policy::budget::Measured,
    fixed: Option<u64>,
) -> crate::engine::policy::budget::Claim {
    use crate::engine::policy::budget;
    budget::Claim {
        floor: weights.max(resident).saturating_add(one_request),
        value: budget::value(
            measured.holding(kv_vram.saturating_add(resident.saturating_sub(weights))),
        ),
        fixed,
    }
}

/// All original stage owners after binding. Their references target pinned
/// charged frames, never the address of this movable collection of handles.
/// Free Object records below which the VRAM floor yields (`yield_idle`):
/// about two Images' code, one record per module.
const RECORD_RESERVE: usize = 64;

#[must_use = "Retain all source, payload, mapping and compiler pins through final users or reset"]
pub struct Completed {
    image: Activation,
    source: u64,
    body: Option<Body>,
    upload: Option<Upload<'static>>,
    code: Option<Code<'static>>,
    graph: Option<Graph>,
    resources: Option<Resources<'static>>,
    acceptance: Option<Acceptance>,
    channel: Option<crate::gpu::device::channels::Taken<'static>>,
    returned: Option<Parts>,
    evicting_ram: bool,
    /// RAM the stages held when pressure evicted them: what this Image's
    /// wake needs back, held out of other models' RAM caches until it is
    /// resident again (`Retained::write_holds`). Zero while resident.
    wake_ram: u64,
    /// Whether that hold yielded to another Instance's need while no demand
    /// stood behind it (`Reclaim::IdleHolds`): it is written as no hold
    /// until this Instance has demand again (`Retained::write_holds`); its
    /// wake still needs `wake_ram` back.
    hold_yielded: bool,
    /// A live pool giving chunks back (`shrink_pool`): the chunks it keeps,
    /// and whether the tier has stopped naming the rest.
    shrinking: Option<(usize, bool)>,
    pressure: bool,
    /// Keep the room for this waiting Image until it takes the pipeline.
    yielded_for: Option<u64>,
    /// Admission closed; original live Requests still own their state.
    yield_draining: bool,
    retiring: bool,
    /// Channel metadata the retired stages held, for the rebuild after an
    /// `unload`, whose detached channel is bare (`Gpu::released`).
    released_meta: Option<(u32, u32, Option<crate::gpu::bootstrap::topology::Compute>)>,
    /// A first activation the RAM budget deferred (`Retained::defer`): no
    /// stage ever ran and no channel was taken; its wake takes a fresh one,
    /// as a first activation does.
    unbound: bool,
    growth: Option<ReservedState>,
    growing: bool,
    state_tokens: u32,
    growth_attempt: Option<(u64, u64, u64, u64, u64)>,
    /// A growth whose KV found no backing: the tokens and bytes it asks
    /// the one reclaim path for (`Retained::grow_room`) until a retry,
    /// once the free memory or the demand changed, reserves it.
    growth_wait: Option<(u32, u64)>,
    /// Its own body copy goes for its growth (`Reclaim::OwnBodyCopy`): its
    /// Upload's copy-source mappings retire first, one a pass
    /// (`shed_copy`), then the body frees the copy (`drop_copy`).
    shedding: bool,
    /// A host test's stand-in for a native body's weights copy, and the
    /// RAM its whole body reads into.
    #[cfg(test)]
    copy_fixture: Option<(Option<crate::platform::objects::RamBuffer>, u64)>,
    operation: Option<crate::step::PlacementRequest>,
    last: Option<crate::image::activation::retirement::Retirement>,
    next: u64,
    instance: u64,
    failed: Option<Error>,
}
/// A graph Image's loaded parts: its body, its arenas mapped for the GPU in
/// place, and the program list its Code reads. They stand where a native
/// Image's Body and Upload stand. It parks and re-activates over them: its
/// fast park retains its mapped banks. Pressure retires those aliases and
/// backings, then the shared activation owner reconstructs them on demand.
pub(crate) struct GraphMemory {
    pub banks: [Option<crate::memory::ObjectId>; 16],
    pub cache: [Option<crate::memory::ObjectId>; crate::model::MAX_CACHE_CHUNKS],
    pub programs: Option<crate::memory::ObjectId>,
    /// The model's RAM tier pool, mapped for the GPU in place once the
    /// Instance is retained (`map_pool`), and whether its addresses are
    /// the model's: the walk's PCIe share reads missed Experts there
    /// (`docs/algorithms.md` F4). A fast park keeps both, as it keeps the
    /// pool; pressure takes the addresses back and retires the maps before
    /// the body releases the model's reader, which retires the pool.
    pub pool: Option<Residency>,
    pub pool_published: bool,
    pub pool_settled: bool,
}
struct Graph {
    residency: Option<Residency>,
    _programs: Option<crate::platform::objects::RamBuffer>,
    programs: crate::image::Programs<'static>,
    memory: GraphMemory,
}
impl Graph {
    unsafe fn retire(
        &mut self,
        space: &mut crate::gpu::device::space::Space<'_>,
        next: &mut u64,
        last: &mut Option<crate::image::activation::retirement::Retirement>,
    ) -> Result<bool> {
        if let Some(pool) = self.memory.pool.as_mut() {
            if self.memory.pool_published {
                return Err(Error::State);
            }
            if !pool.retire(space, next, last)? {
                return Ok(false);
            }
            self.memory.pool = None;
        }
        if let Some(residency) = self.residency.as_mut() {
            if !residency.retire(space, next, last)? {
                return Ok(false);
            }
            self.residency = None;
        }
        for slot in self
            .memory
            .banks
            .iter_mut()
            .chain(self.memory.cache.iter_mut())
            .chain(core::iter::once(&mut self.memory.programs))
        {
            if let Some(object) = *slot {
                space.free(object).map_err(|_| Error::Engine)?;
                *slot = None;
                return Ok(false);
            }
        }
        crate::image::activation::retirement::buffer(&mut self._programs)?;
        Ok(true)
    }
}
impl Completed {
    pub fn from_source(mut self, source: u64) -> Self {
        self.source = source;
        self
    }
    /// Parked or fully evicted with nothing in flight: the one activation
    /// pipeline wakes it over whatever its park retained (`take_wake`).
    fn wakeable(&self) -> bool {
        self.yielded_for.is_none() && self.wakeable_but_for_room()
    }
    /// `wakeable` but for a waiting Image's room reservation (`yielded_for`):
    /// parked and settled, it waits for that Image alone.
    fn wakeable_but_for_room(&self) -> bool {
        self.failed.is_none()
            && !self.yield_draining
            && self.shrinking.is_none()
            && !self.evicting_ram
            && !self.pressure
            && !self.retiring
            && self.operation.is_none()
            && self.returned.is_none()
            && self.acceptance.is_none()
            // A growth that keeps the weights mapped wakes over them
            // (`growth_keeps_weights`, `Upload::rejoin`).
            && (self.upload.is_none() || self.growth_keeps_weights())
            && self.code.as_ref().is_none_or(|code| code.parked())
            && self
                .resources
                .as_ref()
                .is_none_or(|resources| resources.parked_state())
            && (self.channel.is_some() || self.released_meta.is_some() || self.unbound)
    }
    /// Acceptance hands its Binding to the Engine on normal activation too.
    /// Only the Engine releasing that binding makes those stages recyclable.
    pub(crate) fn recycled_acceptance(
        acceptance: &Acceptance,
        engine: &crate::engine::ModelGpu<'_>,
    ) -> bool {
        engine.native.is_none() && acceptance.is_prepared() && !acceptance.has_binding()
    }
    /// End model-private borrows once before the original asynchronous stage
    /// retirement. Later passes can run after Code has already been retired.
    pub(crate) fn begin_retirement(retiring: &mut bool, retire_views: impl FnOnce()) {
        if !*retiring {
            retire_views();
            *retiring = true;
        }
    }
    /// Retain the same original owners, without copying or reconstructing
    /// them. A native Image retains its tensor Upload; a graph Image retains
    /// its residency, programs and optional deferred cache Upload.
    pub(crate) fn new(
        image: Activation,
        body: Body,
        upload: Option<Upload<'static>>,
        code: Code<'static>,
        resources: Resources<'static>,
        acceptance: Acceptance,
        residency: Option<(Residency, crate::platform::objects::RamBuffer, GraphMemory)>,
    ) -> Self {
        let instance = body.instance();
        let state_tokens = resources.kv_tokens();
        let graph = residency.map(|(residency, _programs, memory)| Graph {
            residency: Some(residency),
            _programs: Some(_programs),
            programs: code.programs(),
            memory,
        });
        Self {
            image,
            source: 0,
            body: Some(body),
            upload,
            code: Some(code),
            graph,
            resources: Some(resources),
            acceptance: Some(acceptance),
            channel: None,
            returned: None,
            evicting_ram: false,
            wake_ram: 0,
            hold_yielded: false,
            shrinking: None,
            pressure: false,
            yielded_for: None,
            yield_draining: false,
            retiring: false,
            released_meta: None,
            unbound: false,
            growth: None,
            growing: false,
            state_tokens,
            growth_attempt: None,
            growth_wait: None,
            shedding: false,
            #[cfg(test)]
            copy_fixture: None,
            operation: None,
            last: None,
            next: 0,
            instance,
            failed: None,
        }
    }
    /// A first activation the RAM budget could not admit, held as a fully
    /// evicted Image is: its Image with the reader returned, no stage, no
    /// channel (`unbound`), and `need`, the RAM its body reads into, held
    /// back for its wake (`Retained::write_holds`).
    fn deferred(image: Activation, source: u64, instance: u64, need: u64, next: u64) -> Self {
        Self {
            image,
            source,
            body: None,
            upload: None,
            code: None,
            graph: None,
            resources: None,
            acceptance: None,
            channel: None,
            returned: None,
            evicting_ram: false,
            wake_ram: need,
            hold_yielded: false,
            shrinking: None,
            pressure: false,
            yielded_for: None,
            yield_draining: false,
            retiring: false,
            released_meta: None,
            unbound: true,
            growth: None,
            growing: false,
            state_tokens: 0,
            growth_attempt: None,
            growth_wait: None,
            shedding: false,
            #[cfg(test)]
            copy_fixture: None,
            operation: None,
            last: None,
            next,
            instance,
            failed: None,
        }
    }
    /// The RAM this owner holds back for its wake in the ledger now: its
    /// wake's need, or nothing while that hold has yielded.
    fn hold(&self) -> u64 {
        if self.hold_yielded {
            0
        } else {
            self.wake_ram
        }
    }
    fn validate(&self) -> Result<()> {
        let code = self.code.as_ref().ok_or(Error::State)?;
        let resources = self.resources.as_ref().ok_or(Error::State)?;
        let acceptance = self.acceptance.as_ref().ok_or(Error::State)?;
        // The loaded parts: a native body read from this Image and its
        // completed upload, or a graph body and its mapped residency.
        let loaded = match self.body.as_ref() {
            Some(body) if body.is_native() => {
                body.instance() == self.instance
                    && self.image.directory()?.metadata().key
                        == body.native_directory()?.metadata().key
                    && self
                        .upload
                        .as_ref()
                        .ok_or(Error::State)?
                        .completed_step()
                        .is_ok()
            }
            Some(body) => {
                body.instance() == self.instance
                    && self
                        .graph
                        .as_ref()
                        .is_some_and(|g| g.residency.as_ref().is_some_and(|r| r.count() != 0))
            }
            None => false,
        };
        if self.instance == 0
            || !loaded
            || code.instance() != self.instance
            || resources.instance() != self.instance
            || acceptance.instance() != self.instance
            || !acceptance.is_prepared()
            || !core::ptr::eq(resources.model(), code.model()?)
            || code.completed_step().is_err()
            || resources.completed_step().is_err()
        {
            return Err(Error::State);
        }
        Ok(())
    }
    fn park_needs_ram(&self) -> bool {
        if self.failed.is_some()
            || self.pressure
            || self.growing
            || self.acceptance.is_some()
            || !self.operation.is_some_and(|request| !request.resident)
            || self.body.is_none()
        {
            return false;
        }
        self.resources
            .as_ref()
            .is_some_and(Resources::park_needs_ram)
    }
    /// A Ready Instance's growth that found no backing and waits for RAM.
    fn growth_waits(&self) -> bool {
        self.growth_wait.is_some()
            && self.failed.is_none()
            && !self.growing
            && self.operation.is_none()
            && !self.pressure
            && !self.evicting_ram
            && !self.retiring
    }
    /// Whether its park evicts it: its body dropped the weights' copy
    /// (`drop_copy`), so a wake cannot copy them back, and no growth keeps
    /// them mapped.
    fn park_evicts(&self) -> bool {
        self.copy_dropped() && !self.growing
    }
    /// Whether a growth keeps the weights mapped for its wake
    /// (`Upload::rejoin`): over a body that dropped their copy, or when it
    /// extends the held KV in place (`ReservedState::in_place`), whose grown
    /// state was reserved beside them. A park that drops them lets another
    /// Instance take that VRAM first: RQ1-large count-2 on 0a24aac82 extended
    /// the 27B's 8.2 GB state by 0.68 GB in VRAM, parked it, and its wake then
    /// waited for room for 21 GB of weights with 2.5 GB of VRAM free beside
    /// Flash (ROLE_NATIVE_UPLOAD_WAIT, activation_room_deferred,
    /// bench-rq1-large-count-2-modelos-sample20-1795878738867071223).
    fn growth_keeps_weights(&self) -> bool {
        self.growing
            && (self.copy_dropped() || self.growth.as_ref().is_some_and(ReservedState::in_place))
    }
    /// Whether its body dropped the weights' copy (`Body::copy_dropped`).
    fn copy_dropped(&self) -> bool {
        #[cfg(test)]
        if let Some((copy, _)) = self.copy_fixture.as_ref() {
            return copy.is_none();
        }
        self.body.as_ref().is_some_and(Body::copy_dropped)
    }
    /// The weights' copy its native body keeps in RAM only so a wake after
    /// a park copies them instead of reading the weight disk
    /// (`Body::copy_bytes`): while it serves, its own RAM of least value.
    fn copy_bytes(&self) -> u64 {
        #[cfg(test)]
        if let Some((copy, _)) = self.copy_fixture.as_ref() {
            return copy.as_ref().map_or(0, |copy| copy.physical().bytes);
        }
        self.body.as_ref().map_or(0, Body::copy_bytes)
    }
    /// The RAM its whole body reads into when a wake reads it again.
    fn body_need(&self) -> u64 {
        #[cfg(test)]
        if let Some((_, need)) = self.copy_fixture.as_ref() {
            return *need;
        }
        self.body.as_ref().and_then(Body::ram_need).unwrap_or(0)
    }
    /// Drop its own body copy for its growth once nothing maps it: its
    /// Upload's copy-source mappings retired (`shed_copy`), the body frees
    /// the weights' staging through the ledger, which refuses a free under
    /// a live mapping (`Busy`), so nothing a GPU reader maps goes.
    /// `Ok(None)` while a mapping still names it. One
    /// `ROLE_RAM_RECLAIM body_copy` line.
    fn drop_copy(&mut self) -> Result<Option<u64>> {
        if self
            .upload
            .as_ref()
            .is_some_and(|upload| upload.sources_mapped())
        {
            return Ok(None);
        }
        let mut bytes = 0;
        #[cfg(test)]
        if let Some((copy, _)) = self.copy_fixture.as_mut() {
            bytes += copy.as_ref().map_or(0, |copy| copy.physical().bytes);
            // SAFETY: a host test's buffer, which nothing maps.
            unsafe { crate::platform::objects::retire_buffer(copy) }.map_err(|_| Error::Engine)?;
        }
        if let Some(body) = self.body.as_mut() {
            // SAFETY: no Step reads the weights' staging, nothing maps it.
            bytes += unsafe { body.drop_copy() }?;
        }
        self.shedding = false;
        // The serial line is the guest's; a host test has none.
        #[cfg(all(target_os = "none", not(test)))]
        unsafe {
            use crate::log::{puts, role_hex};
            puts(c"ROLE_RAM_RECLAIM body_copy instance=");
            role_hex(self.instance);
            puts(c" bytes=");
            role_hex(bytes);
            puts(c" ram_free=");
            role_hex(crate::platform::objects::with_memory(|m| {
                m.stats(crate::memory::Tier::Ram).free_bytes
            }));
            puts(c"; next_wake_reads_the_body_from_disk\n");
        }
        Ok(Some(bytes))
    }
    /// Advance the drop of its own body copy one step a pass: retire the
    /// next copy-source mapping its Upload holds, or, with none left, free
    /// the copy (`drop_copy`).
    unsafe fn shed_copy(
        &mut self,
        space: &mut crate::gpu::device::space::Space<'_>,
        serial: u64,
    ) -> Result<()> {
        if let Some(upload) = self
            .upload
            .as_mut()
            .filter(|upload| upload.sources_mapped())
        {
            // Retirement serials build on the engine's own, as unload's do.
            self.next = self.next.max(serial).max(1);
            upload.release_source(space, &mut self.next, &mut self.last)?;
            return Ok(());
        }
        self.drop_copy().map(|_| ())
    }
    /// The original owner progresses this Image's placement once per pass.
    /// # Safety
    /// Serialized with the registry/model owner and the same GPU Space. All
    /// returned/refused backing stays in this charged table through recovery.
    unsafe fn poll(
        &mut self,
        space: &mut crate::gpu::device::space::Space<'_>,
        copy: &mut crate::memory::tier::CopyEngine,
    ) -> Result<bool> {
        if self.failed.is_some() {
            // A failed owner settles nothing further; the copy engine its
            // Store holds lent goes back once the accepted Move fences, so
            // the other Instances' saves go on.
            let Ok(instance) = crate::engine::owner::registry::get(self.instance) else {
                return Ok(false);
            };
            return Ok(instance.engine.return_prefix_copy(copy));
        }
        let instance = crate::engine::owner::registry::get(self.instance)?;
        // Same Image Space, same resource mappings, and the original model
        // Device service one prefix transfer between other owner Steps.
        let maps = match self.resources.as_ref() {
            Some(r) => r.mappings().unwrap_or(&[]),
            None => &[],
        };
        let prefix_progress = match instance.engine.service_prefix(
            space,
            maps,
            crate::engine::owner::registry::object(self.instance)?,
            self.pressure || instance.state() == crate::InstanceState::Retired,
            copy,
        ) {
            Ok(progress) => progress,
            Err(error) => {
                self.log(c"ROLE_IMAGE prefix_service_failed", space);
                return Err(error);
            }
        };
        if self.yield_draining {
            if instance.state() == crate::InstanceState::Drained
                && !instance.holds_requests()
                && !instance.step_in_flight()
            {
                crate::engine::owner::registry::publish_resource_facts(self.instance, None)?;
                instance.park()?;
                self.pressure = true;
                self.yield_draining = false;
            } else if matches!(
                instance.state(),
                crate::InstanceState::Failed | crate::InstanceState::Retired
            ) {
                self.yield_draining = false;
                self.yielded_for = None;
            }
        }
        if !self.evicting_ram && !self.pressure && !self.retiring {
            self.map_pool(space);
            if self.operation.is_none() && !self.growing {
                let boundary = at_step_boundary(instance.step_in_flight(), instance.state());
                self.shrink_pool(space, boundary, instance.engine.serial)?;
            }
        }
        // Its own body copy goes for its growth while it keeps serving: no
        // Step reads the staging, and nothing frees it while a mapping names
        // it. A park or a growth begun meanwhile ends the drop.
        if self.shedding {
            if self.operation.is_some()
                || self.growing
                || self.evicting_ram
                || self.pressure
                || self.retiring
                || instance.state() != crate::InstanceState::Ready
            {
                self.shedding = false;
            } else {
                self.shed_copy(space, instance.engine.serial)?;
            }
        }
        if self.evicting_ram {
            if instance.engine.prefix.enabled() {
                // RQ1 count-6 on a143576a1: a parked copy (Instance 5) stayed
                // here from 237 s to the end of the run, and an 8B's wake
                // waited on it (settling_flags 0xd). One line each time what
                // holds its Store changes.
                let wait = (self.instance << 8) | instance.engine.prefix_wait();
                if PREFIX_WAIT.swap(wait, core::sync::atomic::Ordering::Relaxed) != wait {
                    crate::log::note(
                        b"ROLE_IMAGE eviction_waits_prefix instance=",
                        &[
                            (b"", self.instance),
                            (b" held_step=", wait & 1),
                            (b" pending=", (wait >> 1) & 1),
                            (b" draining=", (wait >> 2) & 1),
                            (b" disk=", (wait >> 3) & 1),
                        ],
                    );
                }
                return Ok(true);
            }
            return self.evict_ram(space);
        }
        // Demand is data from retained wires. Reserve the physical budget
        // before stopping admission; accepted Requests continue to drain.
        if !self.growing
            && self.operation.is_none()
            && instance.state() == crate::InstanceState::Ready
        {
            let pending = instance.pending_state_tokens();
            let (stats, ram) = crate::platform::objects::with_memory(|m| {
                (
                    m.stats(crate::memory::Tier::Vram),
                    m.stats(crate::memory::Tier::Ram),
                )
            });
            let stamp = (
                pending,
                stats.free_bytes,
                stats.largest_free,
                ram.free_bytes,
                ram.largest_free,
            );
            if pending == 0 {
                self.growth_attempt = None;
                self.growth_wait = None;
            }
            if pending != 0 && self.growth_attempt != Some(stamp) {
                self.growth_attempt = Some(stamp);
                self.growth_wait = None;
                if let Some(resources) = self.resources.as_ref() {
                    match resources.reserve_growth(
                        instance.reserved_state_tokens(resources.kv_page_tokens())?,
                        pending,
                        instance.largest_pending_state_tokens(),
                    )? {
                        Growth::Reserved(growth) => {
                            crate::engine::owner::registry::publish_resource_facts(
                                self.instance,
                                None,
                            )?;
                            self.state_tokens = growth.tokens();
                            // A growth that extends the held KV takes its
                            // extents when the park retires this pool
                            // (`Resources::keep_kv`, `settle_kept_kv`).
                            let extends = growth.extends();
                            self.growth = Some(growth);
                            self.growing = true;
                            if extends {
                                self.resources.as_mut().ok_or(Error::State)?.keep_kv()?;
                            }
                            instance.quiesce()?;
                            self.log(c"ROLE_IMAGE state_growth_reserved", space);
                        }
                        // `Retained::grow_room` asks for what it lacks.
                        Growth::Lacking { tokens, bytes } => {
                            self.growth_wait = Some((tokens, bytes));
                        }
                        Growth::Unneeded => {}
                    }
                }
            }
        } else {
            self.growth_wait = None;
        }
        if self.growing {
            if instance.state() == crate::InstanceState::Drained {
                instance.park()?;
            }
            if instance.state() == crate::InstanceState::Retained {
                instance.activate()?;
            }
        }
        // An `unload` retires the Instance and drops the engine's binding,
        // but this owner's four stages outlive an Instance's state: a
        // completed Acceptance has already handed its binding to the model
        // whose engine `unload` released. Re-activation then finds that
        // stage, passes its `poll` (it is `done`), and the binding handoff fails on
        // the missing binding - `code=3` at `phase=acceptance` in job
        // `bench-activation-modelos-qwen-1795062281490111971`, after the
        // earlier "Model never registered" was fixed. Tear down the same
        // stages a park tears down, so `activate` rebuilds them.
        // A successful binding handoff also takes Acceptance's binding, while
        // the Engine still owns it. Only an actually released Engine binding
        // makes those stages recyclable; otherwise retirement unmaps live
        // command storage beneath the first submitted model Step.
        // A retirement spans passes: each stage's own allocation cursor
        // retires one map Step per pass. Recomputing the admission on every
        // pass lost it halfway: `Acceptance::retire` clears that stage's
        // `done` on entry, which makes `recycled` false at once, and the
        // scene's `load` moves the Instance out of `Retired` before the
        // remaining stages are done. The rebuild then reused a `Resources`
        // whose channel the old `Acceptance` had already taken (`take_channel`
        // -> `State`), which is `code=3 phase=resources` /
        // `code=3 phase=acceptance` in the activation runs. Latch the actual
        // admission, so an admitted retirement runs to completion.
        if self.retiring
            || (self.operation.is_none()
                && (self
                    .acceptance
                    .as_ref()
                    .is_some_and(|a| Self::recycled_acceptance(a, &instance.engine))
                    || instance.state() == crate::InstanceState::Retired))
        {
            crate::engine::owner::registry::publish_resource_facts(self.instance, None)?;
            // Retirement allocates its own MMU/VA serials above `next`, and
            // `Allocation::retire` refuses a zero one. Nothing has set
            // `next` on this path: an `unload` posts no placement of its
            // own, and this pass runs before the scene's `load`. Build on
            // the engine's own last serial, which every earlier activation
            // used, so no retirement step reuses a submitted id.
            Self::begin_retirement(&mut self.retiring, || {
                // Parked Code already ended these views. A live Code must
                // release them before Resources unmaps their actual backing.
                if let Some(model) = self.code.as_ref().and_then(|code| code.model().ok()) {
                    model.retire();
                }
            });
            // The four stages know this Instance's queue id, RM handle and
            // compute geometry; the engine's own detached channel does not.
            // Capture them here, while the stages are still whole, for the
            // rebuild that follows an unload.
            if self.released_meta.is_none() && instance.engine.released.is_some() {
                if let Some(code) = self.code.as_ref() {
                    self.released_meta = Some(code.channel_metadata());
                }
            }
            self.next = self.next.max(instance.engine.serial).max(1);
            if !self.retire_stages(space, false)? {
                return Ok(true);
            }
            self.retiring = false;
            // An unloaded Image holds no RAM back for a wake.
            self.wake_ram = 0;
        }
        let Some(request) = instance.placement_request() else {
            return Ok(prefix_progress);
        };
        // A resident request goes to the one activation pipeline, which wakes
        // this Image over what its park retained (`Retained::take_wake`).
        if request.resident && self.operation.is_none() {
            return Ok(prefix_progress);
        }
        if self.operation.is_none() {
            crate::engine::owner::registry::publish_resource_facts(self.instance, None)?;
            self.operation = Some(request);
            self.next = request.ticket;
            self.last = None;
            self.validate()?;
            let (id, rm_handle, compute) =
                self.code.as_ref().ok_or(Error::State)?.channel_metadata();
            let channel = instance.detach_placement_channel(request.ticket)?;
            self.channel = Some(crate::gpu::device::channels::Taken {
                id,
                rm_handle,
                compute,
                channel,
            });
            self.code.as_ref().ok_or(Error::State)?.model()?.retire();
            // A body that dropped its weights' copy cannot wake by copying
            // them: its park evicts it, as pressure does, and its wake reads
            // the body from the weight disk. A growth keeps them mapped.
            if self.park_evicts() {
                self.pressure = true;
            }
            self.log(c"ROLE_IMAGE park_begin", space);
        }
        if self.operation != Some(request) {
            return Err(Error::Stale);
        }
        if !self.retire_stages(space, !self.pressure)? {
            return Ok(true);
        }
        // These immutable backings are already charged and pinned in
        // RAM. Parking releases GPU state, never spends the retained RAM
        // again, and sheds it only after actual allocation pressure.
        if let Some(body) = self.body.as_ref() {
            body.retained_ram()?;
        }
        instance.complete_model_park(
            request.ticket,
            self.last.as_ref().ok_or(Error::State)?.completed_step()?,
        )?;
        self.operation = None;
        self.evicting_ram = self.pressure;
        self.log(c"ROLE_IMAGE parked", space);
        Ok(true)
    }
    /// Map the model's RAM tier pool for the GPU in place, one MMU step a
    /// pass, and give the model each chunk's address once every map
    /// fenced. A refusal leaves the share over PCIe off; the CPU workers
    /// still compute every miss.
    unsafe fn map_pool(&mut self, space: &mut crate::gpu::device::space::Space<'_>) {
        let (Some(graph), Some(body)) = (self.graph.as_mut(), self.body.as_ref()) else {
            return;
        };
        let memory = &mut graph.memory;
        if memory.pool_settled {
            return;
        }
        if memory.pool.is_none() {
            match unsafe { body.ram_tier_residency() } {
                Ok(Some(pool)) => memory.pool = Some(pool),
                Ok(None) => {
                    memory.pool_settled = true;
                    return;
                }
                Err(error) => {
                    memory.pool_settled = true;
                    crate::log::puts(c"ROLE_GRAPH_RAM_TIER_MAP refused=");
                    crate::platform::envelope::role_hex(error as u64);
                    crate::log::puts(c"\n");
                    return;
                }
            }
        }
        let Some(pool) = memory.pool.as_mut() else {
            return;
        };
        match pool.poll(space) {
            Ok(true) => {
                let Ok(mappings) = pool.mappings() else {
                    return;
                };
                for (index, mapping) in mappings.iter().enumerate() {
                    body.publish_ram_tier(index, mapping.virtual_address());
                }
                body.publish_ram_tier_mappings(mappings);
                memory.pool_published = true;
                memory.pool_settled = true;
                crate::log::puts(c"ROLE_GRAPH_RAM_TIER_MAP chunks=");
                crate::platform::envelope::role_hex(pool.count() as u64);
                crate::log::puts(c"\n");
            }
            Ok(false) => {}
            Err(error) => {
                memory.pool_settled = true;
                crate::log::puts(c"ROLE_GRAPH_RAM_TIER_MAP failed=");
                crate::platform::envelope::role_hex(error as u64);
                crate::log::puts(c"\n");
            }
        }
    }
    /// Begin giving back a live pool's chunks past its share of RAM now
    /// (`RamTier::surplus`), once its maps settled; true when one began.
    fn start_shrink(&mut self) -> bool {
        if self.shrinking.is_some()
            || self.failed.is_some()
            || self.pressure
            || self.evicting_ram
            || self.retiring
            || self.growing
            || self.operation.is_some()
        {
            return false;
        }
        let (Some(graph), Some(body)) = (self.graph.as_ref(), self.body.as_ref()) else {
            return false;
        };
        if !graph.memory.pool_settled
            || graph
                .memory
                .pool
                .as_ref()
                .is_some_and(|pool| pool.mmu_error().is_some())
        {
            return false;
        }
        let Some(keep) = body.ram_tier_surplus() else {
            return false;
        };
        self.shrinking = Some((keep, false));
        true
    }
    /// Give a live pool's chunks back while its Instance keeps running: the
    /// tier stops naming them at the Instance's Step boundary (`boundary`,
    /// `at_step_boundary`), so no Step compiled later reads them; each
    /// chunk's GPU mapping is retired and fenced; only then is its RAM freed
    /// (`memory::tier::shrink_step`). Memory the GPU may still read is never
    /// freed.
    unsafe fn shrink_pool(
        &mut self,
        space: &mut crate::gpu::device::space::Space<'_>,
        boundary: bool,
        serial: u64,
    ) -> Result<()> {
        use crate::memory::tier::{shrink_step, Shrink};
        let Some((keep, detached)) = self.shrinking else {
            return Ok(());
        };
        let (Some(graph), Some(body)) = (self.graph.as_mut(), self.body.as_ref()) else {
            self.shrinking = None;
            return Ok(());
        };
        let memory = &mut graph.memory;
        let mapped = memory.pool.as_ref().map_or(0, Residency::progress);
        match shrink_step(keep, detached, mapped, body.ram_tier_chunks()) {
            Shrink::Detach => {
                if !boundary {
                    return Ok(());
                }
                if !unsafe { body.detach_ram_tier(keep) } {
                    self.shrinking = None;
                    return Ok(());
                }
                // Steps compiled from here on see only the kept mappings.
                if memory.pool_published {
                    if let Some(Ok(mappings)) = memory.pool.as_ref().map(Residency::mappings) {
                        unsafe {
                            body.publish_ram_tier_mappings(&mappings[..keep.min(mappings.len())])
                        };
                    }
                }
                self.shrinking = Some((keep, true));
            }
            Shrink::Unmap(_) => {
                // Retirement serials build on the engine's own, as unload's do.
                self.next = self.next.max(serial).max(1);
                let pool = memory.pool.as_mut().ok_or(Error::State)?;
                unsafe { pool.retire_to(keep, space, &mut self.next, &mut self.last) }?;
            }
            Shrink::Free(index) => unsafe { body.give_back_ram_tier(index) }?,
            Shrink::Done => {
                self.shrinking = None;
                crate::log::puts(c"ROLE_GRAPH_RAM_TIER_SHRUNK chunks=");
                crate::platform::envelope::role_hex(keep as u64);
                crate::log::puts(c"\n");
            }
        }
        Ok(())
    }
    /// The walk is drained: take the pool's addresses back from the model
    /// before its maps retire (with no body, no model holds them).
    fn take_pool_addresses(&mut self) {
        let Some(graph) = self.graph.as_mut() else {
            return;
        };
        if !graph.memory.pool_published {
            return;
        }
        if let (Some(pool), Some(body)) = (graph.memory.pool.as_ref(), self.body.as_ref()) {
            unsafe { body.publish_ram_tier_mappings(&[]) };
            for index in 0..pool.count() {
                body.publish_ram_tier(index, 0);
            }
        }
        graph.memory.pool_published = false;
    }
    /// RAM the stages hold now: the body's retained staging, the saved state
    /// of Resources and Code's resident modules.
    fn ram_held(&self) -> u64 {
        // A body that dropped its weights' copy reads all of it again.
        let body = if self.copy_dropped() {
            self.body_need()
        } else {
            self.body
                .as_ref()
                .and_then(|body| body.retained_ram().ok())
                .map_or(0, |(_, bytes)| bytes)
        };
        let state = self
            .resources
            .as_ref()
            .map_or(0, |resources| resources.retained_state_bytes());
        // SAFETY: the serialized owner reads its own pinned Code, as `log` does.
        let code = self
            .code
            .as_ref()
            .and_then(|code| unsafe { code.resident_modules() }.ok())
            .map_or(0, |(_, bytes)| bytes);
        body.saturating_add(state).saturating_add(code)
    }
    /// Shed only an already-drained parked body's immutable staging. A new
    /// activation may queue meanwhile; it waits for this same retirement and
    /// then uses the returned original reader, never a partly freed body.
    unsafe fn evict_ram(
        &mut self,
        space: &mut crate::gpu::device::space::Space<'_>,
    ) -> Result<bool> {
        // What the wake will need back, measured before the first stage
        // sheds anything; an eviction spans passes.
        if self.wake_ram == 0 {
            self.wake_ram = self.ram_held();
        }
        // A refused cold Code constructor left the original joined Body
        // Step open. Drain that exact work before retiring any tensor or RAM.
        if let Some(code) = self.code.as_mut().filter(|code| code.unposted_capacity()) {
            if self.channel.is_none() {
                let body = self.body.as_mut().ok_or(Error::State)?;
                let Some(channel) = code.drain_refused(body)? else {
                    note_eviction_wait(self.instance, 1);
                    return Ok(true);
                };
                self.channel = Some(channel);
                self.next = self.next.max(code.retry_next_step_id()?);
            }
        }
        // A parked native body can shed its retained modules on real RAM
        // pressure too. Their payload borrows end before Body returns parts.
        if let Some(resources) = self.resources.as_mut() {
            if !resources.retire(space, &mut self.next, &mut self.last)? {
                note_eviction_wait(self.instance, 2);
                return Ok(true);
            }
            settle_kept_kv(&mut self.growth, resources)?;
            self.resources = None;
        }
        if let Some(code) = self.code.as_mut() {
            if !code.retire(space, &mut self.next, &mut self.last)? {
                note_eviction_wait(self.instance, 3);
                return Ok(true);
            }
            self.code = None;
        }
        // Weights a growth kept mapped (`Upload::rejoin`) go as a park's do.
        if let Some(upload) = self.upload.as_mut() {
            if !upload.retire(space, &mut self.next, &mut self.last)? {
                note_eviction_wait(self.instance, 4);
                return Ok(true);
            }
            self.upload = None;
        }
        self.take_pool_addresses();
        if let Some(graph) = self.graph.as_mut() {
            if !graph.retire(space, &mut self.next, &mut self.last)? {
                note_eviction_wait(self.instance, 5);
                return Ok(true);
            }
            self.graph = None;
            self.shrinking = None;
        }
        if let Some(body) = self.body.as_mut() {
            if !body.retire()? {
                note_eviction_wait(self.instance, 6);
                return Ok(true);
            }
            let body = self.body.take().unwrap();
            match body.into_parts(self.next) {
                Ok(parts) => self.returned = Some(parts),
                Err((error, body)) => {
                    self.body = Some(body);
                    return Err(error);
                }
            }
        }
        if let Some(parts) = self.returned.take() {
            if let Err((error, parts)) = self.image.return_parts(parts) {
                self.returned = Some(parts);
                return Err(error);
            }
        }
        if self.image.graph().is_some() {
            self.image.retire_graph_context()?;
        }
        crate::engine::owner::registry::get(self.instance)?.release_prefix_ram()?;
        self.evicting_ram = false;
        self.pressure = false;
        self.log(c"ROLE_IMAGE ram_evicted", space);
        Ok(true)
    }
    /// Retire the four stage owners over the Image, newest first, each
    /// reporting `true` only after every selected retirement fenced. A park
    /// of either Image kind keeps the uploaded modules and moves the state to
    /// RAM; unload and pressure/body eviction retire code and state as well.
    /// Private model views always end before tensors are unmapped.
    unsafe fn retire_stages(
        &mut self,
        space: &mut crate::gpu::device::space::Space<'_>,
        keep_code: bool,
    ) -> Result<bool> {
        if let Some(owner) = self.acceptance.as_mut() {
            match owner.retire(space, &mut self.next, &mut self.last) {
                Ok(false) => return Ok(false),
                Ok(true) => {}
                Err(error) => {
                    self.log(c"ROLE_IMAGE retire_commands_failed", space);
                    return Err(error);
                }
            }
            self.acceptance = None;
        }
        if keep_code && !self.growing {
            if !self.resources.as_mut().ok_or(Error::State)?.park_state(
                space,
                &mut self.channel,
                &mut self.next,
                &mut self.last,
                crate::platform::envelope::role_now_ns(),
            )? {
                return Ok(false);
            }
        } else if let Some(owner) = self.resources.as_mut() {
            match owner.retire(space, &mut self.next, &mut self.last) {
                Ok(false) => return Ok(false),
                Ok(true) => {}
                Err(error) => {
                    self.log(c"ROLE_IMAGE retire_state_failed", space);
                    return Err(error);
                }
            }
            if let Some(owner) = self.resources.as_mut() {
                settle_kept_kv(&mut self.growth, owner)?;
            }
            self.resources = None;
        }
        if keep_code {
            self.code.as_mut().ok_or(Error::State)?.park()?;
        } else if let Some(owner) = self.code.as_mut() {
            match owner.retire(space, &mut self.next, &mut self.last) {
                Ok(false) => return Ok(false),
                Ok(true) => {}
                Err(error) => {
                    self.log(c"ROLE_IMAGE retire_code_failed", space);
                    return Err(error);
                }
            }
            self.code = None;
        }
        // A growth that keeps the weights mapped (`growth_keeps_weights`):
        // its wake rejoins them (`Upload::rejoin`).
        let keep_weights = keep_code && self.growth_keeps_weights();
        if let Some(owner) = self.upload.as_mut().filter(|_| !keep_weights) {
            match owner.retire(space, &mut self.next, &mut self.last) {
                Ok(false) => return Ok(false),
                Ok(true) => {}
                Err(error) => {
                    self.log(c"ROLE_IMAGE retire_tensors_failed", space);
                    return Err(error);
                }
            }
            self.upload = None;
        }
        if self.pressure {
            self.take_pool_addresses();
            if let Some(graph) = self.graph.as_mut() {
                if !graph.retire(space, &mut self.next, &mut self.last)? {
                    return Ok(false);
                }
                self.graph = None;
                self.shrinking = None;
            }
        }
        Ok(true)
    }
    fn log(&self, label: &core::ffi::CStr, _space: &crate::gpu::device::space::Space<'_>) {
        unsafe {
            use crate::log::{role_hex, write_str};
            write_str(label.as_ptr().cast());
            write_str(c" instance=".as_ptr().cast());
            role_hex(self.instance);
            if let Some(error) = self.failed {
                write_str(c" code=".as_ptr().cast());
                role_hex(error as u64);
            }
            write_str(c" next_step=".as_ptr().cast());
            role_hex(self.next);
            write_str(c" state_tokens=".as_ptr().cast());
            role_hex(u64::from(self.state_tokens));
            write_str(c" pressure=".as_ptr().cast());
            role_hex(u64::from(self.pressure));
            if let Some(growth) = self.growth.as_ref() {
                write_str(c" reserved_state_bytes=".as_ptr().cast());
                role_hex(growth.bytes());
            }
            let phase = if self.operation.is_some_and(|r| r.resident) {
                if self.acceptance.is_some() {
                    c"acceptance"
                } else if self.resources.is_some() {
                    c"resources"
                } else if self.code.is_some() {
                    c"code"
                } else if self.upload.is_some() {
                    c"upload"
                } else {
                    c"body"
                }
            } else {
                if self.acceptance.is_some() {
                    c"commands"
                } else if self.resources.is_some() {
                    c"state"
                } else if self.code.is_some() {
                    c"code"
                } else if self.upload.is_some() {
                    c"tensors"
                } else if self.body.is_some() {
                    c"source"
                } else {
                    c"reader"
                }
            };
            write_str(c" phase=".as_ptr().cast());
            write_str(phase.as_ptr().cast());
            for (tier, name) in [
                (crate::memory::Tier::Vram, c" vram_free="),
                (crate::memory::Tier::Ram, c" ram_free="),
            ] {
                let free = crate::platform::objects::with_memory(|m| m.stats(tier).free_bytes);
                write_str(name.as_ptr().cast());
                role_hex(free);
            }
            if let Some(upload) = self.upload.as_ref() {
                if let Some(error) = upload.mmu_error() {
                    write_str(c" upload_memory_error=".as_ptr().cast());
                    role_hex(error as u64);
                }
            }
            write_str(c" objects=".as_ptr().cast());
            role_hex(crate::platform::objects::with_memory(|m| m.objects().count()) as u64);
            if let Some(resources) = self.resources.as_ref() {
                let bytes = resources.retained_state_bytes();
                if bytes != 0 {
                    write_str(c" retained_state_ram_bytes=".as_ptr().cast());
                    role_hex(bytes);
                }
            }
            if let Some(code) = self.code.as_ref() {
                if let Ok((objects, bytes)) = code.resident_modules() {
                    write_str(c" resident_code_objects=".as_ptr().cast());
                    role_hex(objects as u64);
                    write_str(c" resident_code_bytes=".as_ptr().cast());
                    role_hex(bytes);
                }
            }
            if let Some(body) = self.body.as_ref() {
                if let Ok((objects, bytes)) = body.retained_ram() {
                    write_str(c" retained_ram_objects=".as_ptr().cast());
                    role_hex(objects as u64);
                    write_str(c" retained_ram_bytes=".as_ptr().cast());
                    role_hex(bytes);
                }
            }
            write_str(c"; original_image_and_instance\n".as_ptr().cast());
        }
    }
}
/// Exclusive handoff of a parked or fully evicted Instance to the one
/// activation pipeline. Owns its original Image, channel and any already
/// reserved state, and whatever its park retained: the body, a parked
/// native Code and state, a graph Image's residency. No new queue, registry
/// identity, model selection or device completion is manufactured.
pub(crate) struct Wake {
    pub(crate) suspended: Option<super::owner::suspended::Suspension>,
    pub image: Activation,
    pub source: u64,
    /// Its channel; none for a deferred first activation, whose wake takes
    /// a fresh one at Upload as a first activation does.
    pub channel: Option<crate::gpu::device::channels::Taken<'static>>,
    pub request: crate::step::PlacementRequest,
    pub next: u64,
    pub state_tokens: u32,
    pub growth: Option<ReservedState>,
    /// Weights a growth kept mapped (`Upload::rejoin`, `growth_keeps_weights`):
    /// its body dropped their copy, or it extended its KV in place; None on
    /// every other wake, whose Upload copies.
    pub upload: Option<Upload<'static>>,
    pub body: Option<Body>,
    pub code: Option<Code<'static>>,
    pub resources: Option<Resources<'static>>,
    pub graph: Option<WakeGraph>,
}
/// A parked graph Image's mapped banks, its program table and their objects.
pub(crate) struct WakeGraph {
    pub residency: Residency,
    pub programs: crate::platform::objects::RamBuffer,
    pub bindings: usize,
    pub memory: GraphMemory,
}

/// One exact charged table keeps the original completed stage owners alive.
/// No second object registry, allocation policy, model cache or device loop.
#[must_use = "Keep completed activations until all original users drain or actual reset"]
pub struct Retained {
    suspended: Vec<Wake>,
    slots: Vec<Completed>,
    /// Evicted Images taken for a wake, with the RAM they need back: held
    /// out of the RAM caches until the woken Image returns here (`push`).
    waking: Vec<(u64, u64)>,
    /// The last RAM refusal named (Instance, need), so a refusal repeated
    /// pass after pass is one line until it changes or the wake goes.
    refused: Option<(u64, u64)>,
}
impl Retained {
    /// # Safety
    /// The serialized owner; every handle points into its own pinned frame.
    pub unsafe fn new(catalogue: &BootCatalogue<'_>) -> Result<Self> {
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(NativeSources::count(catalogue)?)
            .map_err(|_| Error::Capacity)?;
        Ok(Self {
            slots,
            suspended: Vec::new(),
            waking: Vec::new(),
            refused: None,
        })
    }
    /// Admit table growth before transferring any original stage owner.
    pub fn push(&mut self, completed: Completed) -> core::result::Result<(), (Error, Completed)> {
        if let Err(error) = completed
            .validate()
            .and_then(|()| self.slots.try_reserve(1).map_err(|_| Error::Capacity))
        {
            return Err((error, completed));
        }
        // A woken Image is resident again: its RAM is its own, not held back.
        self.waking
            .retain(|&(instance, _)| instance != completed.instance);
        // Its Instance learns the most KV its model lays out, which bounds
        // every request it admits (`Instance::state_ceiling`).
        if completed.graph.is_none() {
            if let Some(resources) = completed.resources.as_ref() {
                // SAFETY: the serialized owner, as every registry read here.
                if let Ok(instance) =
                    unsafe { crate::engine::owner::registry::get(completed.instance) }
                {
                    instance.note_state_ceiling(u64::from(resources.state_ceiling()));
                }
            }
        }
        self.slots.push(completed);
        Ok(())
    }
    /// RAM held back for evicted Images and for wakes in flight, each as its
    /// Instance's hold in the one ledger (`ObjectMemory::hold`): the RAM side
    /// of one budget across models. The RAM tier sizes its pool from the free
    /// RAM less every hold. Written each pass, between Steps. A hold that
    /// yielded (`Reclaim::IdleHolds`) is taken again here as soon as its
    /// Instance has demand: a placement request, or a request waiting.
    /// # Safety
    /// The serialized owner, as every `objects::with_memory` call.
    pub unsafe fn write_holds(&mut self) {
        for owner in self.slots.iter_mut().filter(|owner| owner.hold_yielded) {
            if has_demand(owner.instance) {
                owner.hold_yielded = false;
            }
        }
        let slots = &self.slots;
        let waking = &self.waking;
        crate::platform::objects::with_memory(|memory| {
            memory.release_holds();
            let evicted = slots.iter().map(|owner| (owner.instance, owner.hold()));
            for (instance, bytes) in evicted.chain(waking.iter().copied()) {
                let _ = memory.hold(instance, bytes);
            }
        });
    }
    /// Whether a neighbour's pressure park or its RAM eviction is still
    /// under way. Its VRAM and RAM come back only once it finishes, so a
    /// placement decided before then sees a part of what it frees.
    pub fn settling(&self, exclude: u64) -> bool {
        neighbour_settling(
            self.slots.iter().map(|owner| {
                (
                    owner.instance,
                    owner.pressure || owner.yield_draining,
                    owner.evicting_ram,
                    owner.failed.is_some(),
                )
            }),
            exclude,
        )
    }
    #[cfg(test)]
    pub(crate) fn evicted_fixture(wakes: Vec<Wake>) -> Self {
        Self {
            slots: wakes
                .into_iter()
                .map(|wake| Completed {
                    instance: wake.image.instance().unwrap(),
                    image: wake.image,
                    source: wake.source,
                    body: None,
                    upload: wake.upload,
                    code: None,
                    graph: None,
                    resources: None,
                    acceptance: None,
                    unbound: wake.channel.is_none(),
                    channel: wake.channel,
                    returned: None,
                    evicting_ram: false,
                    wake_ram: 0,
                    hold_yielded: false,
                    shrinking: None,
                    pressure: false,
                    yielded_for: None,
                    yield_draining: false,
                    retiring: false,
                    released_meta: None,
                    growth: wake.growth,
                    growing: false,
                    state_tokens: wake.state_tokens,
                    growth_attempt: None,
                    growth_wait: None,
                    shedding: false,
                    #[cfg(test)]
                    copy_fixture: None,
                    operation: None,
                    last: None,
                    next: wake.next,
                    failed: None,
                })
                .collect(),
            suspended: Vec::new(),
            waking: Vec::new(),
            refused: None,
        }
    }
    /// The RAM an evicted owner's wake needs back, as `evict_ram` measures
    /// it, for the RAM budget's host tests.
    #[cfg(test)]
    pub(crate) fn pressure_fixture(&mut self, instance: u64) {
        self.slots
            .iter_mut()
            .find(|o| o.instance == instance)
            .unwrap()
            .pressure = true;
    }
    #[cfg(test)]
    pub(crate) fn hold_fixture(&mut self, instance: u64, bytes: u64) {
        for owner in self.slots.iter_mut().filter(|o| o.instance == instance) {
            owner.wake_ram = bytes;
        }
    }
    /// A host test's native body copy for `instance`: `copy` stands for
    /// the weights' staging its body keeps, `need` for the RAM its whole
    /// body reads into.
    #[cfg(test)]
    pub(crate) fn copy_fixture(
        &mut self,
        instance: u64,
        copy: crate::platform::objects::RamBuffer,
        need: u64,
    ) {
        if let Some(owner) = self.slots.iter_mut().find(|o| o.instance == instance) {
            owner.copy_fixture = Some((Some(copy), need));
        }
    }
    /// The body copy `instance` still holds (`Completed::copy_bytes`).
    #[cfg(test)]
    pub(crate) fn copy_held(&self, instance: u64) -> u64 {
        self.slots
            .iter()
            .find(|o| o.instance == instance)
            .map_or(0, Completed::copy_bytes)
    }
    /// A host test's growth of `instance` that found no backing for
    /// `tokens` and `bytes`, as `Completed::poll` records one.
    #[cfg(test)]
    pub(crate) fn growth_fixture(&mut self, instance: u64, tokens: u32, bytes: u64) {
        for owner in self.slots.iter_mut().filter(|o| o.instance == instance) {
            owner.growth_wait = Some((tokens, bytes));
        }
    }
    /// A host test's park of `instance`, with no stage to retire: whether
    /// it evicts (`park_evicts`), and then what the eviction measures its
    /// wake needs back (`evict_ram`), the copy going with the body.
    #[cfg(test)]
    pub(crate) fn park_fixture(&mut self, instance: u64) -> bool {
        let Some(owner) = self.slots.iter_mut().find(|o| o.instance == instance) else {
            return false;
        };
        if !owner.park_evicts() {
            return false;
        }
        owner.wake_ram = owner.ram_held();
        owner.copy_fixture = None;
        true
    }
    /// Source tokens follow catalogue slots, never the registry list head.
    pub unsafe fn fork_source(
        &self,
        source: u64,
        next: u64,
        now: u64,
    ) -> core::result::Result<Activation, (Error, Option<Activation>)> {
        self.slots
            .iter()
            .find(|owner| owner.source == source)
            .ok_or((Error::Stale, None))?
            .image
            .fork(next, now)
    }
    /// The same owner pass services park and retirement for retained Images.
    /// # Safety
    /// Original single owner, registry and GPU Space are serialized here.
    pub unsafe fn poll(
        &mut self,
        space: &mut crate::gpu::device::space::Space<'_>,
        copy: &mut crate::memory::tier::CopyEngine,
    ) -> bool {
        let mut moved = false;
        for i in 0..self.slots.len() {
            let exclude = (*self.slots.as_ptr().add(i)).instance;
            // What this owner's stages allocate is its Instance's (the ledger).
            let previous = crate::platform::objects::act_for(exclude);
            let (waiting_save, growth_wait) = {
                let owner = &mut *self.slots.as_mut_ptr().add(i);
                match owner.poll(space, copy) {
                    Ok(progress) => moved |= progress,
                    Err(error) => {
                        let _ = crate::engine::owner::registry::publish_resource_facts(
                            owner.instance,
                            None,
                        );
                        owner.failed = Some(error);
                        if let Ok(instance) = crate::engine::owner::registry::get(owner.instance) {
                            instance.fail_model_placement(error);
                        }
                        owner.log(c"ROLE_IMAGE placement_failed", space);
                    }
                }
                (owner.park_needs_ram(), owner.growth_waits())
            };
            crate::platform::objects::act_for(previous);
            // Saving retained state has the same real RAM admission as a
            // Body. Keep this Image's original state/channel while an OTHER
            // Image yields RAM; a still-activating neighbour may become that
            // victim on a later pass. Prefix/device work keeps progressing.
            if waiting_save {
                moved |= self.request_room(crate::memory::Tier::Ram, exclude);
            }
            // A growth that found no backing asks the same way.
            if growth_wait {
                moved |= self.grow_room(exclude);
            }
        }
        for owner in &mut self.slots {
            if let Some(waiter) = owner.yielded_for {
                let waiting = self
                    .suspended
                    .iter()
                    .any(|w| w.image.instance() == Some(waiter));
                let viable = crate::engine::owner::registry::get(waiter).is_ok_and(|i| {
                    !matches!(
                        i.state(),
                        crate::InstanceState::Failed | crate::InstanceState::Retired
                    )
                });
                if !waiting || !viable {
                    owner.yielded_for = None;
                }
            }
        }
        moved |= self.release_unhelpful_rooms();
        moved |= self.reclaim_suspended();
        self.write_holds();
        self.write_ram_shares();
        self.write_vram_shares();
        moved
    }
    /// The RAM share table (design.md 6, quote 186: "each Instance has its
    /// own VRAM and RAM budget"), divided as the VRAM one is
    /// (`policy::budget::divide`) and written into the one ledger
    /// (`ObjectMemory::set_ram_share`) each pass. Each Instance of this
    /// table claims as its floor the RAM it holds besides its saved
    /// prefixes, plus, while it is evicted, the RAM its wake needs back
    /// (its hold, unless that yielded, `Reclaim::IdleHolds`). The rest,
    /// which is the free RAM less every hold plus what the prefix stores
    /// hold, goes in proportion to the value of each
    /// Instance's RAM per byte (`policy::budget::value` over the RAM it
    /// holds). Every RAM cache sizes by it (`ObjectMemory::cache_room`): a
    /// prefix store holds at most its Instance's part, a RAM tier pool grows
    /// only within it. A share that moved by more than an eighth is one
    /// `ROLE_RAM_SHARE` line.
    /// # Safety
    /// Same serialized owner, registry and retained-stage table as poll.
    pub unsafe fn write_ram_shares(&self) {
        use crate::engine::{owner::registry, policy::budget};
        use crate::platform::objects;
        let now = crate::platform::envelope::role_now_ns();
        let mut ids = [0u64; 32];
        let mut claims = [budget::Claim {
            floor: 0,
            value: None,
            fixed: None,
        }; 32];
        let mut found = 0usize;
        let mut owned = 0u64;
        for owner in &self.slots {
            if found == claims.len() {
                break;
            }
            if owner.failed.is_some() || owner.retiring {
                continue;
            }
            let Ok(instance) = registry::get(owner.instance) else {
                continue;
            };
            let held =
                objects::with_memory(|m| m.owned(owner.instance, crate::memory::Tier::Ram).1);
            let prefixes = instance.engine.prefix.ram_bytes();
            ids[found] = owner.instance;
            claims[found] = budget::Claim {
                floor: held.saturating_sub(prefixes).saturating_add(owner.hold()),
                value: budget::value(instance.budget_measured(now).in_ram(held)),
                fixed: None,
            };
            owned = owned.saturating_add(held);
            found += 1;
        }
        let waking = self
            .waking
            .iter()
            .fold(0u64, |sum, &(_, bytes)| sum.saturating_add(bytes));
        let divisible = objects::with_memory(|m| m.stats(crate::memory::Tier::Ram).free_bytes)
            .saturating_add(owned)
            .saturating_sub(waking);
        let mut shares = [0u64; 32];
        budget::divide(divisible, &claims[..found], &mut shares[..found]);
        let mut before = [None; 32];
        objects::with_memory(|m| {
            for (old, &id) in before.iter_mut().zip(&ids[..found]) {
                *old = m.ram_share(id);
            }
            m.clear_ram_shares();
            for (&id, &share) in ids[..found].iter().zip(&shares[..found]) {
                let _ = m.set_ram_share(id, share);
            }
        });
        for index in 0..found {
            let share = shares[index];
            if before[index].is_some_and(|old| old.abs_diff(share) <= old / 8) {
                continue;
            }
            // The serial line is the guest's; a host test has none.
            #[cfg(all(target_os = "none", not(test)))]
            {
                use crate::log::{puts, role_hex};
                puts(c"ROLE_RAM_SHARE instance=");
                role_hex(ids[index]);
                puts(c" share=");
                role_hex(share);
                puts(c" floor=");
                role_hex(claims[index].floor);
                puts(c" divisible=");
                role_hex(divisible);
                puts(c"; ledger_cache_room\n");
            }
        }
    }
    /// Preserve a failed cold native activation's partial owners. They may
    /// contain accepted/uncertain work, so they are retained, never freed or
    /// admitted as another wake. The caller reserved the table slot first.
    pub(crate) fn keep_failed_native(
        &mut self,
        image: Activation,
        source: u64,
        instance: u64,
        body: Option<Body>,
        upload: Option<Upload<'static>>,
        code: Option<Code<'static>>,
        channel: Option<crate::gpu::device::channels::Taken<'static>>,
        growth: Option<ReservedState>,
        next: u64,
        error: Error,
    ) {
        let mut owner = Completed::deferred(image, source, instance, 0, next);
        owner.body = body;
        owner.upload = upload;
        owner.code = code;
        owner.channel = channel;
        owner.growth = growth;
        owner.failed = Some(error);
        self.waking.retain(|&(id, _)| id != instance);
        self.slots.push(owner);
    }
    /// A transient refusal retains original partial owners until their real
    /// upload and MMU retirements finish. It never marks the Instance Failed.
    pub(crate) fn keep_retry_native(
        &mut self,
        image: Activation,
        source: u64,
        instance: u64,
        body: Option<Body>,
        upload: Option<Upload<'static>>,
        code: Option<Code<'static>>,
        channel: Option<crate::gpu::device::channels::Taken<'static>>,
        growth: Option<ReservedState>,
        tokens: u32,
        next: u64,
    ) {
        let mut owner = Completed::deferred(image, source, instance, 0, next);
        owner.evicting_ram = body.is_some() || upload.is_some() || code.is_some();
        owner.body = body;
        owner.upload = upload;
        owner.code = code;
        owner.channel = channel;
        owner.growth = growth;
        owner.state_tokens = tokens;
        self.waking.retain(|&(id, _)| id != instance);
        self.slots.push(owner);
    }
    #[cfg(test)]
    pub(crate) fn failed_channel(&self, instance: u64) -> Option<u32> {
        self.slots
            .iter()
            .find(|owner| owner.instance == instance && owner.failed.is_some())
            .and_then(|owner| owner.channel.as_ref())
            .map(|channel| channel.id)
    }
    /// The RAM a parked Instance's wake needs back now: what its stages
    /// held when pressure evicted them (its hold); 0 while its park kept
    /// them in RAM. `None`: no wakeable owner of that Instance here.
    pub(crate) fn wake_need(&self, instance: u64) -> Option<u64> {
        if self
            .suspended
            .iter()
            .any(|w| w.image.instance() == Some(instance))
        {
            return Some(0);
        }
        self.slots
            .iter()
            .find(|owner| owner.instance == instance && owner.wakeable())
            .map(|owner| owner.wake_ram)
    }
    /// A wake the RAM budget refused (`policy::budget::admit_ram`: its need
    /// is past the free RAM and nothing is reclaimable): its resident
    /// placement is withdrawn and the Instance stays here, Retained and
    /// wakeable with its hold (`Instance::refuse_wake`), so a later request
    /// wakes it once RAM frees. One line names it (`refusal`).
    /// # Safety
    /// Same serialized owner and registry as poll.
    pub(crate) unsafe fn refuse_wake(
        &mut self,
        instance: u64,
        request: crate::step::PlacementRequest,
        need: u64,
        free: u64,
    ) -> Result<()> {
        crate::engine::owner::registry::get(instance)?.refuse_wake(request.ticket)?;
        let _ = self.refusal(c"wake", instance, need, free);
        Ok(())
    }
    /// One `ROLE_RAM_REFUSED` line for a wake or a first activation whose
    /// RAM need nothing reclaimable can meet; the same refusal repeated
    /// pass after pass stays one line. Whether this call wrote it.
    pub(crate) fn refusal(
        &mut self,
        what: &core::ffi::CStr,
        instance: u64,
        need: u64,
        free: u64,
    ) -> bool {
        if self.refused == Some((instance, need)) {
            return false;
        }
        self.refused = Some((instance, need));
        // The serial line is the guest's; a host test has none.
        #[cfg(not(all(target_os = "none", not(test))))]
        let _ = (what, free);
        // SAFETY: the serialized owner, as every log line of this table.
        #[cfg(all(target_os = "none", not(test)))]
        unsafe {
            use crate::log::{puts, role_hex};
            puts(c"ROLE_RAM_REFUSED what=");
            puts(what);
            puts(c" instance=");
            role_hex(instance);
            puts(c" need=");
            role_hex(need);
            puts(c" free=");
            role_hex(free);
            puts(c" held=");
            role_hex(crate::platform::objects::with_memory(|m| m.held()));
            puts(c"; nothing_reclaimable_instance_stays_retained_and_wakes_later\n");
        }
        true
    }
    /// Room for one more owner, asked before a first activation is deferred
    /// so the deferral cannot fail once its body is given back.
    pub(crate) fn reserve(&mut self) -> Result<()> {
        self.slots.try_reserve(1).map_err(|_| Error::Capacity)
    }
    /// Hold `need`, the RAM a first activation's body reads into, out of the
    /// RAM caches while its admission waits and its body reads, as a wake's
    /// is (`write_holds`), until it returns here (`push`, `defer`).
    pub(crate) fn hold_activation(&mut self, instance: u64, need: u64) {
        if need != 0
            && !self.waking.iter().any(|&(id, _)| id == instance)
            && self.waking.try_reserve(1).is_ok()
        {
            self.waking.push((instance, need));
        }
    }
    /// Hold a first activation the RAM budget could not admit as a fully
    /// evicted Image (`Completed::deferred`): its Image with the reader
    /// returned and its need as its hold. Its first request wakes it
    /// through the one pipeline, which takes a fresh channel for it.
    /// `reserve` came first, so this cannot fail.
    pub(crate) fn defer(
        &mut self,
        image: Activation,
        source: u64,
        instance: u64,
        need: u64,
        next: u64,
    ) {
        self.waking.retain(|&(id, _)| id != instance);
        self.slots
            .push(Completed::deferred(image, source, instance, need, next));
    }
    /// Put back a cold wake before its first body read. The caller reserved
    /// this table slot first and returned the original reader; no accepted
    /// stage or transfer is discarded. Keep its channel and grown capacity.
    pub(crate) fn return_unread_wake(
        &mut self,
        image: Activation,
        source: u64,
        instance: u64,
        channel: Option<crate::gpu::device::channels::Taken<'static>>,
        tokens: u32,
        growth: Option<ReservedState>,
        need: u64,
        next: u64,
    ) {
        let mut owner = Completed::deferred(image, source, instance, need, next);
        owner.unbound = channel.is_none();
        owner.channel = channel;
        owner.state_tokens = tokens;
        owner.growth = growth;
        self.waking.retain(|&(id, _)| id != instance);
        self.slots.push(owner);
    }
    /// The VRAM share table (experiments.md RQ1, `policy::budget::divide`):
    /// the device's VRAM divided among the Instances whose state is active
    /// in VRAM, each from its floor (fixed resident Objects plus one
    /// full-sequence Request's KV) and its VRAM's value per byte, and written into
    /// `registry::vram_share` unless the operator set that share. Written
    /// each pass of this table, between Steps, so it follows activations,
    /// wakes, parks and demand; an Instance in the activation pipeline
    /// keeps the share it had until it is retained here again.
    /// # Safety
    /// Same serialized owner, registry and retained-stage table as poll.
    pub unsafe fn write_vram_shares(&self) {
        use crate::engine::{owner::registry, policy::budget};
        let now = crate::platform::envelope::role_now_ns();
        let mut ids = [0u64; 32];
        let mut claims = [budget::Claim {
            floor: 0,
            value: None,
            fixed: None,
        }; 32];
        let mut found = 0usize;
        for owner in &self.slots {
            if found == claims.len() {
                break;
            }
            if owner.failed.is_some() || owner.retiring {
                continue;
            }
            let Some(resources) = owner.resources.as_ref().filter(|r| !r.parked_state()) else {
                continue;
            };
            let (Ok(instance), Ok(fixed)) = (
                registry::get(owner.instance),
                registry::explicit_vram_share(owner.instance),
            ) else {
                continue;
            };
            let bounds = instance.image().bounds();
            let kv = resources.kv_bytes();
            let one_request = (kv / u64::from(resources.kv_slots().max(1)))
                .saturating_mul(u64::from(bounds.max_sequence))
                .min(kv);
            ids[found] = owner.instance;
            claims[found] = native_vram_claim(
                bounds.weights_device,
                resources.fixed_vram_bytes(),
                resources.kv_vram_bytes(),
                one_request,
                instance.budget_measured(now),
                fixed,
            );
            found += 1;
        }
        if found == 0 {
            return;
        }
        let device = crate::platform::objects::with_memory(|m| {
            m.stats(crate::memory::Tier::Vram).total_bytes
        });
        let mut shares = [0u64; 32];
        budget::divide(device, &claims[..found], &mut shares[..found]);
        for (&id, &bytes) in ids[..found].iter().zip(&shares[..found]) {
            let _ = registry::write_policy_vram_share(id, bytes);
        }
    }
    /// Serve the faults the GPU's ring drained this pass (`demand-faults`):
    /// each goes to the Instance whose channel its binding names, whose
    /// Resources place it in the KV tail they declared, owned by that
    /// Instance in the memory ledger; then every declared tail's replay
    /// advances one step. Each placement and each refusal is one line.
    /// # Safety
    /// Same serialized owner, Space and retained-stage table as poll.
    #[cfg(feature = "demand-faults")]
    pub(crate) unsafe fn serve_faults(
        &mut self,
        space: &mut crate::gpu::device::space::Space<'_>,
        faults: &[Option<(crate::gpu::fault::Fault, crate::gpu::fault::Binding)>],
    ) {
        use crate::log::{puts, role_hex};
        for (fault, binding) in faults.iter().flatten() {
            for owner in &mut self.slots {
                let Some(resources) = owner.resources.as_mut() else {
                    continue;
                };
                if !resources.access_channel(binding) {
                    continue;
                }
                let previous = crate::platform::objects::act_for(owner.instance);
                let served = resources.serve_fault(space, *fault);
                crate::platform::objects::act_for(previous);
                match served {
                    Ok(crate::gpu::page_tables::demand::Served::Mapped) => {
                        puts(c"ROLE_GPU_FAULT placed instance=");
                    }
                    Ok(_) => continue,
                    Err(code) => {
                        puts(c"ROLE_GPU_FAULT place_refused code=");
                        role_hex(code as u64);
                        puts(c" instance=");
                    }
                }
                role_hex(owner.instance);
                puts(c" address=");
                role_hex(fault.address);
                puts(c"\n");
            }
        }
        for owner in &mut self.slots {
            let Some(resources) = owner.resources.as_mut() else {
                continue;
            };
            if let Err(code) = resources.replay_faults(space) {
                puts(c"ROLE_GPU_FAULT replay_refused code=");
                role_hex(code as u64);
                puts(c" instance=");
                role_hex(owner.instance);
                puts(c"\n");
            }
        }
    }
    /// Attribute through each original Resources owner's retained KV alias.
    /// No policy table is changed while its accepted Step is running.
    pub(crate) unsafe fn observe_access(
        &mut self,
        event: crate::gpu::access::Event,
        binding: &crate::gpu::fault::Binding,
        configuration: crate::gpu::access::Configuration,
        epoch: u64,
    ) {
        for owner in &mut self.slots {
            let Some(resources) = owner.resources.as_mut() else {
                continue;
            };
            if !resources.access_channel(binding) {
                continue;
            }
            let usage = resources.observe_access(event, binding, configuration, epoch);
            if let Ok(instance) = crate::engine::owner::registry::get(owner.instance) {
                if let Ok(Some(usage)) = usage {
                    instance.stage_kv_usage(usage);
                }
                instance.stage_state_access(event, binding, configuration, epoch);
            }
        }
    }
    /// A growth that found no backing asks for RAM through the one reclaim
    /// path (`request_room`, in `policy::budget::RAM_RECLAIM`'s order);
    /// true while a reclaim it started runs, and the growth retries once
    /// the free memory changed. When nothing is reclaimable, one
    /// `ROLE_STATE_GROWTH refused` line names it and the largest request
    /// waiting for it ends with an explicit error
    /// (`Instance::refuse_state_demand`, `server::stage::end_refused`)
    /// instead of waiting forever; with that demand gone it retries.
    /// # Safety
    /// Same serialized owner, registry and retained-stage table as poll.
    pub(crate) unsafe fn grow_room(&mut self, instance: u64) -> bool {
        let Some((tokens, bytes)) = self
            .slots
            .iter()
            .find(|owner| owner.instance == instance)
            .and_then(|owner| owner.growth_wait)
        else {
            return false;
        };
        if self.request_room(crate::memory::Tier::Ram, instance) {
            return true;
        }
        let Ok(registered) = crate::engine::owner::registry::get(instance) else {
            return false;
        };
        // A live Request still owns reusable KV capacity. This growth's
        // aggregate demand can wait for it; only an idle pool's refusal
        // establishes that the waiting demand needs an explicit error.
        if !registered.refuse_state_demand(u64::from(tokens)) {
            return false;
        }
        for owner in self.slots.iter_mut().filter(|o| o.instance == instance) {
            owner.growth_wait = None;
        }
        // The serial line is the guest's; a host test has none.
        #[cfg(not(all(target_os = "none", not(test))))]
        let _ = bytes;
        #[cfg(all(target_os = "none", not(test)))]
        {
            use crate::log::{puts, role_hex};
            puts(c"ROLE_STATE_GROWTH refused instance=");
            role_hex(instance);
            puts(c" tokens=");
            role_hex(u64::from(tokens));
            puts(c" bytes=");
            role_hex(bytes);
            for (tier, name) in [
                (crate::memory::Tier::Vram, c" vram_free="),
                (crate::memory::Tier::Ram, c" ram_free="),
            ] {
                puts(name);
                role_hex(crate::platform::objects::with_memory(|m| {
                    m.stats(tier).free_bytes
                }));
            }
            puts(c"; nothing_reclaimable_largest_waiting_request_ends_with_an_error\n");
        }
        false
    }
    /// The one path by which a need for memory in `tier` asks for it back:
    /// a failed admission, a wake's or a body's RAM, a park's saved state
    /// and a live Instance's KV growth (`grow_room`) all come here, and
    /// `exclude` is the asking Instance. Which memory may come back, and in
    /// which order, is the policy's table (`policy::budget::reclaim_order`,
    /// lowest value first); the first row that starts a change, or has one
    /// under way, answers. Every change to memory another Instance holds
    /// happens in that Instance's own pass, at its Step boundary
    /// (`at_step_boundary`): a pool shrink detaches there, a park drains
    /// first, and a RAM eviction frees only a parked body. Live Requests,
    /// their state, pending copies and anything a GPU reader maps are
    /// never taken. False: nothing is reclaimable, and the asker is refused
    /// (`policy::budget::admit_ram`, `grow_room`).
    /// # Safety
    /// Same serialized owner, registry and retained-stage table as poll.
    pub unsafe fn request_room(&mut self, tier: crate::memory::Tier, exclude: u64) -> bool {
        use crate::engine::policy::budget::{reclaim_order, Reclaim};
        for source in reclaim_order(tier) {
            let started = match source {
                Reclaim::IdleHolds => self.yield_holds(exclude),
                Reclaim::SavedPrefixes => self.shed_prefixes(exclude, false),
                Reclaim::PoolSurplus => self.shrink_surplus(exclude),
                Reclaim::OwnBodyCopy => self.drop_own_copy(exclude),
                Reclaim::OwnPrefixes => self.shed_prefixes(exclude, true),
                Reclaim::IdleNeighbour => self.yield_idle(exclude, tier),
            };
            if started {
                return true;
            }
        }
        false
    }
    /// `Reclaim::IdleHolds`: the wake hold of another Retained Instance with
    /// no demand pending yields, the one whose RAM is worth least per byte
    /// first, the least recently active among equals
    /// (`policy::budget::park_order` over the RAM its wake needs back). The
    /// hold is written as none until that Instance has demand again, when
    /// `write_holds` takes it back; its wake's need stays `wake_ram`. One
    /// hold yields per call, and one `ROLE_RAM_HOLD yielded` line names it.
    /// # Safety
    /// Same serialized owner, registry and retained-stage table as poll.
    unsafe fn yield_holds(&mut self, asker: u64) -> bool {
        use crate::engine::{owner::registry, policy::budget};
        let now = crate::platform::envelope::role_now_ns();
        let mut order = [budget::Candidate {
            slot: 0,
            last_active_ns: 0,
            value: None,
        }; 32];
        let mut found = 0usize;
        for (index, owner) in self.slots.iter().enumerate() {
            if owner.instance == asker
                || owner.hold() == 0
                || owner.failed.is_some()
                || found == order.len()
                || has_demand(owner.instance)
            {
                continue;
            }
            let Ok(instance) = registry::get(owner.instance) else {
                continue;
            };
            order[found] = budget::Candidate {
                slot: index,
                last_active_ns: instance.last_active_ns(),
                value: budget::value(instance.budget_measured(now).in_ram(owner.wake_ram)),
            };
            found += 1;
        }
        budget::park_order(&mut order[..found]);
        let Some(first) = order[..found].first() else {
            return false;
        };
        let owner = &mut self.slots[first.slot];
        owner.hold_yielded = true;
        // The serial line is the guest's; a host test has none.
        #[cfg(all(target_os = "none", not(test)))]
        {
            use crate::log::{puts, role_hex};
            puts(c"ROLE_RAM_HOLD yielded instance=");
            role_hex(owner.instance);
            puts(c" bytes=");
            role_hex(owner.wake_ram);
            puts(c" for=");
            role_hex(asker);
            puts(c"; no_demand_behind_it_taken_back_with_its_next_request\n");
        }
        true
    }
    /// `Reclaim::PoolSurplus`: a live neighbour's pool past its share gives
    /// chunks back while its Instance keeps running
    /// (`Completed::shrink_pool`), so the asker need not wait for that
    /// neighbour to idle. True while one gives chunks back; a shrink still
    /// waiting for its Step boundary leaves the later rows open.
    fn shrink_surplus(&mut self, exclude: u64) -> bool {
        let mut waiting = false;
        for owner in self.slots.iter().filter(|owner| owner.instance != exclude) {
            match owner.shrinking {
                Some((_, true)) => return true,
                Some((_, false)) => waiting = true,
                None => {}
            }
        }
        !waiting
            && self
                .slots
                .iter_mut()
                .any(|owner| owner.instance != exclude && owner.start_shrink())
    }
    /// `Reclaim::OwnBodyCopy`: the asker's own body copy, the weights its
    /// native body keeps in RAM only so a wake after a park copies them
    /// (`Completed::copy_bytes`), goes for its KV growth when that makes
    /// the growth fit. Its next park then evicts it, and its wake reads the
    /// body from the weight disk. Only the asker's own: a neighbour's copy
    /// goes only with that neighbour's eviction (`Reclaim::IdleNeighbour`).
    /// # Safety
    /// Same serialized owner and retained-stage table as poll.
    unsafe fn drop_own_copy(&mut self, asker: u64) -> bool {
        let free =
            crate::platform::objects::with_memory(|m| m.stats(crate::memory::Tier::Ram).free_bytes);
        let Some(owner) = self
            .slots
            .iter_mut()
            .find(|owner| owner.instance == asker && owner.failed.is_none())
        else {
            return false;
        };
        if owner.shedding {
            return true;
        }
        let Some((_, need)) = owner.growth_wait else {
            return false;
        };
        let copy = owner.copy_bytes();
        if copy == 0 || free.saturating_add(copy) < need {
            return false;
        }
        owner.shedding = true;
        match owner.drop_copy() {
            Ok(_) => true,
            Err(_) => {
                owner.shedding = false;
                false
            }
        }
    }
    /// `Reclaim::IdleNeighbour`: one idle Image yields its original VRAM
    /// and RAM, the one whose VRAM is worth least per byte and whose KV is
    /// coldest first: a parked one's RAM eviction starts, else a Ready one
    /// parks. A neighbour's park or eviction under way finishes before
    /// another victim is chosen. Live Requests, pending copies and the
    /// asker are excluded.
    /// # Safety
    /// Same serialized owner, registry and retained-stage table as poll.
    unsafe fn yield_idle(&mut self, exclude: u64, tier: crate::memory::Tier) -> bool {
        if self.settling(exclude) {
            return true;
        }
        let now = crate::platform::envelope::role_now_ns();
        let share = self.equal_share(tier);
        // The floor guards VRAM bytes. When the one ledger is short of Object
        // records, parking (and the RAM eviction after it) is what frees them,
        // so the floor yields: RQ1 count-12's setup left 25 records for an
        // Image whose code asks one per module (30), beside 14.2 GB of free
        // VRAM, and no in-share Instance parked (ROLE_NATIVE_CODE_WAIT tier=1
        // records=0x19, bench-rq1-count-12-modelos-1795870456823848527).
        // Growing the table instead doubles the range snapshots `room_query`
        // copies onto the stack.
        let records_short =
            crate::platform::objects::with_memory(|m| m.occupancy().1) < RECORD_RESERVE;
        let mut idle = [crate::engine::policy::budget::Candidate {
            slot: 0,
            last_active_ns: 0,
            value: None,
        }; 32];
        let mut found = 0usize;
        for index in 0..self.slots.len() {
            let owner = &mut *self.slots.as_mut_ptr().add(index);
            if owner.instance == exclude
                || owner.failed.is_some()
                || owner.operation.is_some()
                || owner.growing
                || owner.retiring
                || owner.body.is_none()
            {
                continue;
            }
            let Ok(instance) = crate::engine::owner::registry::get(owner.instance) else {
                continue;
            };
            if !instance.engine.prefix.is_idle() {
                continue;
            }
            // The same tier's equal-share floor guards both a Ready park
            // and a parked body's eviction. In particular a RAM wake does
            // not evict neighbours whose RAM fits their share merely
            // because their VRAM was protected by the other floor.
            let held = crate::platform::objects::with_memory(|m| m.owned(owner.instance, tier).1);
            if !crate::engine::policy::budget::may_displace(tier, held, share, records_short) {
                continue;
            }
            // A parked Image stands at its Step boundary for good: its RAM
            // eviction starts now, in its own pass (`evict_ram`).
            if instance.state() == crate::InstanceState::Retained
                && at_step_boundary(instance.step_in_flight(), instance.state())
                && owner.upload.is_none()
                && owner.code.as_ref().is_none_or(|code| code.parked())
                && owner
                    .resources
                    .as_ref()
                    .is_none_or(|resources| resources.parked_state())
                && owner.acceptance.is_none()
            {
                owner.pressure = true;
                owner.evicting_ram = true;
                crate::log::note(
                    b"ROLE_IMAGE room_reclaim instance=",
                    &[
                        (b"", owner.instance),
                        (b" for=", exclude),
                        (b" tier=", tier as u64),
                        (b" held=", held),
                        (b" share=", share),
                    ],
                );
                return true;
            }
            if let Some(c) = idle.get_mut(found) {
                *c = crate::engine::policy::budget::Candidate {
                    slot: index,
                    last_active_ns: instance.last_active_ns(),
                    value: crate::engine::policy::budget::value(
                        instance
                            .budget_measured(now)
                            .holding(owner.resources.as_ref().map_or(0, |r| r.kv_vram_bytes())),
                    ),
                };
                found += 1;
            }
        }
        // The VRAM budget's park order: the idle Instance whose VRAM is
        // worth least per byte yields first, the least recently active one
        // while nothing is measured (`policy::budget`), not the first slot.
        let idle = &mut idle[..found];
        crate::engine::policy::budget::park_order(idle);
        // The KV hot/cold table (`policy::kv`): a park moves the whole KV
        // to RAM, so among these the Instance whose KV the access counters
        // saw least, decayed by owner time, yields first and the hottest
        // KV stays in VRAM longest. Equal heat, and every Instance while
        // no counter is armed, keeps the budget's order.
        let mut heat = [0u64; 32];
        for (h, c) in heat.iter_mut().zip(idle.iter()) {
            *h = crate::engine::owner::registry::get(self.slots[c.slot].instance)
                .map_or(0, |instance| instance.kv_heat(now));
        }
        crate::engine::policy::kv::coldest_first(idle, &mut heat[..found]);
        for c in idle.iter() {
            let owner = &mut *self.slots.as_mut_ptr().add(c.slot);
            let Ok(instance) = crate::engine::owner::registry::get(owner.instance) else {
                continue;
            };
            if instance.park_idle().unwrap_or(false) {
                owner.pressure = true;
                let held =
                    crate::platform::objects::with_memory(|m| m.owned(owner.instance, tier).1);
                crate::log::note(
                    b"ROLE_IMAGE room_reclaim instance=",
                    &[
                        (b"", owner.instance),
                        (b" for=", exclude),
                        (b" tier=", tier as u64),
                        (b" held=", held),
                        (b" share=", share),
                    ],
                );
                return true;
            }
        }
        false
    }
    /// `Reclaim::SavedPrefixes` and `Reclaim::OwnPrefixes`: give back one
    /// Instance's idle saved prefixes (`Store::shed`), another Instance's,
    /// or with `own` the asker's own for its growth, the Instance whose RAM
    /// is worth least per byte first, the least recently active among
    /// equals (`policy::budget::park_order` over the RAM each holds); true
    /// when any RAM came back, named in one `ROLE_PREFIX_RAM reclaimed`
    /// line. A Store the RAM shares bound cannot take the RAM back while
    /// the asker's hold stands.
    /// # Safety
    /// Same serialized owner, registry and retained-stage table as poll.
    unsafe fn shed_prefixes(&self, exclude: u64, own: bool) -> bool {
        use crate::engine::{owner::registry, policy::budget};
        let now = crate::platform::envelope::role_now_ns();
        let mut order = [budget::Candidate {
            slot: 0,
            last_active_ns: 0,
            value: None,
        }; 32];
        let mut found = 0usize;
        for (index, owner) in self.slots.iter().enumerate() {
            if (owner.instance == exclude) != own || found == order.len() {
                continue;
            }
            if own && owner.growth_wait.is_none() {
                continue;
            }
            let Ok(instance) = registry::get(owner.instance) else {
                continue;
            };
            if instance.engine.prefix.ram_bytes() == 0 {
                continue;
            }
            let held = crate::platform::objects::with_memory(|m| {
                m.owned(owner.instance, crate::memory::Tier::Ram).1
            });
            order[found] = budget::Candidate {
                slot: index,
                last_active_ns: instance.last_active_ns(),
                value: budget::value(instance.budget_measured(now).in_ram(held)),
            };
            found += 1;
        }
        budget::park_order(&mut order[..found]);
        for candidate in &order[..found] {
            let id = self.slots[candidate.slot].instance;
            let Ok(instance) = registry::get(id) else {
                continue;
            };
            // The serial line is the guest's; a host test has none.
            match instance.engine.prefix.shed(0) {
                Ok(0) => {}
                Ok(_bytes) => {
                    #[cfg(all(target_os = "none", not(test)))]
                    {
                        use crate::log::{puts, role_hex};
                        puts(c"ROLE_PREFIX_RAM reclaimed instance=");
                        role_hex(id);
                        puts(c" bytes=");
                        role_hex(_bytes);
                        puts(c" for=");
                        role_hex(exclude);
                        puts(c"; idle_saved_prefixes_first\n");
                    }
                    return true;
                }
                Err(_error) => {
                    #[cfg(all(target_os = "none", not(test)))]
                    {
                        use crate::log::{puts, role_hex};
                        puts(c"ROLE_PREFIX_RAM reclaim_refused instance=");
                        role_hex(id);
                        puts(c" code=");
                        role_hex(_error as u64);
                        puts(c"\n");
                    }
                }
            }
        }
        false
    }
    /// Original fully evicted owners only. Engine chooses which registered
    /// Instance has an actual resident placement request; no registry is read
    /// or duplicated here.
    pub(crate) fn parked_instances(&self) -> impl Iterator<Item = u64> + '_ {
        self.slots
            .iter()
            .filter(|owner| owner.wakeable())
            .map(|owner| owner.instance)
            .chain(
                self.suspended
                    .iter()
                    .filter(|wake| wake.suspended.as_ref().is_some_and(|p| p.ready(wake)))
                    .filter_map(|wake| wake.image.instance()),
            )
    }
    /// State of the peer whose pressure park/eviction keeps the original
    /// reclaimer busy. Bit order: pressure, draining, RAM eviction, prefix
    /// enabled, prefix idle, live Request/Step, growing. Observational only.
    pub(crate) unsafe fn reclaim_wait(&self, asker: u64) -> Option<(u64, u64)> {
        let o = self.slots.iter().find(|o| {
            o.instance != asker
                && o.failed.is_none()
                && (o.pressure || o.yield_draining || o.evicting_ram)
        })?;
        let i = crate::engine::owner::registry::get(o.instance).ok()?;
        let flags = [
            o.pressure,
            o.yield_draining,
            o.evicting_ram,
            i.engine.prefix.enabled(),
            i.engine.prefix.is_idle(),
            i.holds_requests(),
            o.growing,
        ]
        .into_iter()
        .enumerate()
        .fold(0, |v, (n, b)| v | (u64::from(b) << n));
        Some((o.instance, flags))
    }
    /// A resident placement that the retained-owner safety checks cannot
    /// hand off yet. The mask follows wakeable's conditions in source order.
    pub(crate) unsafe fn blocked_wake(&self) -> Option<(u64, u64)> {
        self.slots.iter().find_map(|o| {
            let i = crate::engine::owner::registry::get(o.instance).ok()?;
            if !i.placement_request().is_some_and(|r| r.resident) || o.wakeable() {
                return None;
            }
            let flags = [
                o.failed.is_some(),
                o.yielded_for.is_some(),
                o.yield_draining,
                o.shrinking.is_some(),
                o.evicting_ram,
                o.pressure,
                o.retiring,
                o.operation.is_some(),
                o.returned.is_some(),
                o.acceptance.is_some(),
                !(o.upload.is_none() || (o.growing && o.copy_dropped())),
                !o.code.as_ref().is_none_or(|c| c.parked()),
                !o.resources.as_ref().is_none_or(|r| r.parked_state()),
                !(o.channel.is_some() || o.released_meta.is_some() || o.unbound),
            ]
            .into_iter()
            .enumerate()
            .fold(0, |v, (n, b)| v | (u64::from(b) << n));
            Some((o.instance, flags))
        })
    }
    pub(crate) fn reserve_suspended(&mut self) -> Result<()> {
        self.suspended.try_reserve(1).map_err(|_| Error::Capacity)
    }
    pub(crate) fn suspend(&mut self, wake: Wake) {
        let instance = wake.image.instance();
        self.waking.retain(|(id, _)| Some(*id) != instance);
        self.suspended.push(wake);
    }
    /// A yielded pipeline still requests the original reclaim paths. A
    /// neighbour that becomes idle can park even while no activation fits.
    pub(crate) unsafe fn reclaim_suspended(&mut self) -> bool {
        use crate::engine::policy::budget::{wake_next_within, Waiting};
        // Select the head before testing room. A fitting earlier wake must
        // not quiesce live neighbours on behalf of a later blocked Image.
        let waiting = |id| {
            let i = crate::engine::owner::registry::get(id).ok()?;
            if matches!(
                i.state(),
                crate::InstanceState::Failed | crate::InstanceState::Retired
            ) {
                return None;
            }
            Some(Waiting {
                instance: id,
                posted: i.placement_order(),
                deadline: i.waiting_deadline(),
            })
        };
        let cold = self.slots.iter().filter(|o| o.wakeable()).filter_map(|o| {
            crate::engine::owner::registry::get(o.instance)
                .ok()?
                .placement_request()
                .filter(|r| r.resident)?;
            waiting(o.instance)
        });
        let pending = self
            .suspended
            .iter()
            .filter_map(|w| waiting(w.image.instance()?));
        // In-share wakes first (`budget::wake_next_within`): a wake over
        // its equal share must not hold the floor's wakes behind it.
        let share = self.equal_share(crate::memory::Tier::Vram);
        let over = |id| {
            let need = self.vram_need(id);
            need != 0 && need > share
        };
        let Some(head) = wake_next_within(cold.chain(pending), over) else {
            return false;
        };
        let Some(wake) = self
            .suspended
            .iter()
            .find(|w| w.image.instance() == Some(head.instance))
        else {
            return false;
        };
        let Some(pause) = wake.suspended.as_ref() else {
            return false;
        };
        if pause.ready(wake) {
            return false;
        }
        let tier = if pause.site == super::owner::suspended::Site::Upload {
            match pause.room.upload_admission(head.instance) {
                Ok(crate::image::activation::upload::Admission::Reclaim(tier)) => tier,
                Ok(
                    crate::image::activation::upload::Admission::Fits
                    | crate::image::activation::upload::Admission::Retain(_),
                ) => return false,
                Err(_) => pause.tier,
            }
        } else {
            pause.tier
        };
        let shortfall = if tier == crate::memory::Tier::Vram {
            pause.room.vram_shortfall(wake).unwrap_or(0)
        } else {
            0
        };
        self.request_room(tier, head.instance)
            || (shortfall != 0 && self.yield_live(head.instance, shortfall))
    }
    /// The requested tier's model memory, free plus charged to bound
    /// Instances, over all registered viable Instances. Count suspended
    /// and currently activating owners too: moving an owner out of slots
    /// into the one wake pipeline cannot enlarge its neighbours' shares.
    unsafe fn equal_share(&self, tier: crate::memory::Tier) -> u64 {
        use crate::engine::owner::registry;
        let mut held = 0u64;
        let mut bound = 0u64;
        let mut after = 0;
        while let Ok(Some(info)) = registry::next(after) {
            after = info.id;
            let Ok(instance) = registry::get(info.id) else {
                continue;
            };
            if matches!(
                instance.state(),
                crate::InstanceState::Failed | crate::InstanceState::Retired
            ) {
                continue;
            }
            bound += 1;
            held = held.saturating_add(crate::platform::objects::with_memory(|m| {
                m.owned(info.id, tier).1
            }));
        }
        let free = crate::platform::objects::with_memory(|m| m.stats(tier).free_bytes);
        crate::engine::policy::budget::equal_share(free.saturating_add(held), bound)
    }
    /// The VRAM `instance` holds when Ready: its fixed device bytes and its
    /// KV; 0 when its resources are not known.
    fn vram_need(&self, instance: u64) -> u64 {
        self.slots
            .iter()
            .find(|owner| owner.instance == instance)
            .and_then(|owner| owner.resources.as_ref())
            .map_or(0, |r| {
                r.fixed_vram_bytes().saturating_add(r.kv_vram_bytes())
            })
    }
    /// A waiting Image chooses a cover table in the existing park order.
    /// All selected neighbours close admission, but none moves a live state.
    unsafe fn yield_live(&mut self, waiter: u64, shortfall: u64) -> bool {
        use crate::engine::{owner::registry, policy::budget};
        if !has_demand(waiter) {
            return false;
        }
        let now = crate::platform::envelope::role_now_ns();
        // Fixed shares are the floor (`budget::keeps_share`): a neighbour
        // within its equal share is never a cover, and a waiter within its
        // own share takes room from those over theirs without weighing worth.
        let share = self.equal_share(crate::memory::Tier::Vram);
        let need = self.vram_need(waiter);
        let within = need != 0 && need <= share;
        let mut candidates = [budget::Candidate {
            slot: 0,
            last_active_ns: 0,
            value: None,
        }; 32];
        let mut held_bytes = [(0usize, 0u64); 32];
        let mut worth = [None::<u128>; 32];
        let mut count = 0;
        for (slot, owner) in self.slots.iter().enumerate() {
            if count == candidates.len() {
                break;
            }
            if owner.instance == waiter
                || owner.failed.is_some()
                || owner.retiring
                || owner.operation.is_some()
                || owner.growing
                || owner.yield_draining
                || owner.yielded_for.is_some()
                || owner.body.is_none()
            {
                continue;
            }
            let Ok(instance) = registry::get(owner.instance) else {
                continue;
            };
            if instance.state() != crate::InstanceState::Ready || instance.accounting().live == 0 {
                continue;
            }
            let held = crate::platform::objects::with_memory(|m| {
                m.owned(owner.instance, crate::memory::Tier::Vram).1
            });
            if held == 0 || budget::keeps_share(held, share) {
                continue;
            }
            worth[count] = budget::worth(instance.budget_measured(now));
            held_bytes[count] = (slot, held);
            candidates[count] = budget::Candidate {
                slot,
                last_active_ns: instance.last_active_ns(),
                value: budget::value(
                    instance
                        .budget_measured(now)
                        .holding(owner.resources.as_ref().map_or(0, |r| r.kv_vram_bytes())),
                ),
            };
            count += 1;
        }
        let bytes_for = |slot| {
            held_bytes[..count]
                .iter()
                .find(|(owner, _)| *owner == slot)
                .map_or(0, |(_, bytes)| *bytes)
        };
        let chosen = budget::park_cover(&mut candidates[..count], shortfall, bytes_for);
        // The cover is drained only when the waiter is worth more than the
        // neighbours it displaces (`budget::drain_pays`); otherwise it waits
        // for idle room, and the neighbours keep serving.
        let worth_of = |slot| {
            held_bytes[..count]
                .iter()
                .position(|(owner, _)| *owner == slot)
                .and_then(|n| worth[n])
        };
        let waiter_worth = registry::get(waiter)
            .ok()
            .and_then(|i| budget::worth(i.budget_measured(now)));
        if chosen != 0
            && !within
            && !budget::drain_pays(
                waiter_worth,
                candidates[..chosen].iter().map(|c| worth_of(c.slot)),
            )
        {
            if DECLINED.swap(waiter, core::sync::atomic::Ordering::Relaxed) != waiter {
                let lost = candidates[..chosen]
                    .iter()
                    .map(|c| worth_of(c.slot).unwrap_or(0))
                    .fold(0u128, u128::saturating_add);
                let clip = |v: u128| u64::try_from(v).unwrap_or(u64::MAX - 1);
                crate::log::note(
                    b"ROLE_IMAGE room_declined instance=",
                    &[
                        (b"", waiter),
                        (b" cover=", chosen as u64),
                        (b" shortfall=", shortfall),
                        (b" waiter_worth=", waiter_worth.map_or(u64::MAX, clip)),
                        (b" cover_worth=", clip(lost)),
                    ],
                );
            }
            return false;
        }
        if chosen != 0 {
            DECLINED.store(0, core::sync::atomic::Ordering::Relaxed);
        }
        let mut moved = false;
        for c in &candidates[..chosen] {
            let owner = &mut self.slots[c.slot];
            if registry::get(owner.instance).is_ok_and(|i| i.yield_for_room().unwrap_or(false)) {
                let _ = registry::publish_resource_facts(owner.instance, None);
                owner.yielded_for = Some(waiter);
                owner.yield_draining = true;
                moved = true;
                crate::log::note(
                    b"ROLE_IMAGE room_yield instance=",
                    &[
                        (b"", owner.instance),
                        (b" for=", waiter),
                        (b" vram_bytes=", bytes_for(c.slot)),
                        (b" shortfall=", shortfall),
                    ],
                );
            }
        }
        moved
    }
    /// A waiting Image whose whole cover has parked and settled and that
    /// still does not fit was given room on numbers that changed under it.
    /// Its neighbours stay parked for nobody, so they go back to the wake
    /// order; the Image keeps waiting with its request, and its next cover is
    /// chosen on the table as it stands then (RQ1 count-6 on ffc11fa7e: the
    /// cover was chosen while the resident 8B re-placed its grown KV, the
    /// four parked 0.6B Images left the second 8B 3.7 GB short, and none of
    /// them woke for the rest of the run).
    pub(crate) fn release_unhelpful_rooms(&mut self) -> bool {
        let mut stale = [(0u64, 0u64); 32];
        let mut count = 0;
        for wake in &self.suspended {
            let (Some(waiter), Some(pause)) = (wake.image.instance(), wake.suspended.as_ref())
            else {
                continue;
            };
            let mut chosen = 0u64;
            let mut settled = true;
            for owner in self.slots.iter().filter(|o| o.yielded_for == Some(waiter)) {
                chosen += 1;
                settled &= owner.wakeable_but_for_room();
            }
            if chosen == 0 || !settled || pause.ready(wake) {
                continue;
            }
            if let Some(entry) = stale.get_mut(count) {
                *entry = (waiter, chosen);
                count += 1;
            }
        }
        for &(waiter, chosen) in &stale[..count] {
            self.release_room(waiter);
            crate::log::note(
                b"ROLE_IMAGE room_released instance=",
                &[(b"", waiter), (b" neighbours=", chosen)],
            );
        }
        count != 0
    }
    fn release_room(&mut self, waiter: u64) {
        for owner in &mut self.slots {
            if owner.yielded_for == Some(waiter) {
                owner.yielded_for = None;
            }
        }
    }
    #[cfg(test)]
    pub(crate) fn yield_reservation_fixture(&mut self, instance: u64, waiter: u64) {
        self.slots
            .iter_mut()
            .find(|o| o.instance == instance)
            .unwrap()
            .yielded_for = Some(waiter);
    }
    pub(crate) fn suspended_operation(&self, instance: u64) -> Option<u64> {
        self.suspended
            .iter()
            .find(|w| w.image.instance() == Some(instance))?
            .suspended
            .as_ref()?
            .operation
    }
    pub(crate) fn suspended_request(&self, instance: u64) -> Option<crate::step::PlacementRequest> {
        self.suspended
            .iter()
            .find(|w| w.image.instance() == Some(instance))
            .map(|w| w.request)
    }
    /// Move the same selected owner into the vacant common pipeline. Refusing
    /// a stale input leaves its Frame/channel in this original retained table.
    pub(crate) fn take_wake(
        &mut self,
        instance: u64,
        request: crate::step::PlacementRequest,
    ) -> Result<Wake> {
        if !request.resident {
            return Err(Error::State);
        }
        if let Some(index) = self.suspended.iter().position(|w| {
            w.image.instance() == Some(instance) && w.suspended.as_ref().is_some_and(|p| p.ready(w))
        }) {
            let wake = &self.suspended[index];
            if wake.request != request {
                return Err(Error::Stale);
            }
            let initial = wake.suspended.as_ref().unwrap().initial;
            unsafe { crate::engine::owner::registry::get(instance)? }
                .resume_activation((!initial).then_some(request.ticket))?;
            let wake = self.suspended.remove(index);
            self.release_room(instance);
            return Ok(wake);
        }
        let index = self
            .slots
            .iter()
            .position(|owner| owner.instance == instance && owner.wakeable())
            .ok_or(Error::Stale)?;
        if self.slots[index].graph.as_ref().is_some_and(|graph| {
            graph.residency.is_none()
                || graph._programs.is_none()
                || !matches!(graph.programs, crate::image::Programs::Bound { .. })
        }) {
            return Err(Error::State);
        }
        // Body takes the Image's returned reader and its next_step. A RAM
        // refusal can leave this cursor behind a later resident ticket even
        // though the common Owner cursor advances. Rebase only unposted work
        // before taking any channel or removing this retained owner.
        let owner = &mut self.slots[index];
        owner.next = owner.image.resume_steps(owner.next.max(request.ticket))?;
        // An unload left the channel on the engine (`Gpu::released`), its
        // metadata with this owner. A deferred first activation has none.
        if self.slots[index].channel.is_none() && !self.slots[index].unbound {
            let (id, rm_handle, compute) = self.slots[index].released_meta.ok_or(Error::State)?;
            // Serialized with the registry owner, as every read of it here.
            let channel = unsafe { crate::engine::owner::registry::get(instance) }?
                .engine
                .released
                .take()
                .ok_or(Error::State)?;
            self.slots[index].channel = Some(crate::gpu::device::channels::Taken {
                id,
                rm_handle,
                compute,
                channel,
            });
            self.slots[index].released_meta = None;
        }
        let mut owner = self.slots.remove(index);
        let channel = owner.channel.take();
        if channel.is_none() && !owner.unbound {
            self.slots.insert(index, owner);
            return Err(Error::State);
        }
        let graph = owner.graph.take().and_then(|graph| match graph {
            Graph {
                residency: Some(residency),
                _programs: Some(programs),
                programs: crate::image::Programs::Bound { list, .. },
                memory,
            } => Some(WakeGraph {
                residency,
                programs,
                bindings: list.len(),
                memory,
            }),
            _ => None,
        });
        // The wake still needs its RAM back; keep it held until it returns.
        if owner.wake_ram != 0 && self.waking.try_reserve(1).is_ok() {
            self.waking.push((instance, owner.wake_ram));
        }
        if self.refused.is_some_and(|(refused, _)| refused == instance) {
            self.refused = None;
        }
        self.release_room(instance);
        Ok(Wake {
            suspended: None,
            image: owner.image,
            source: owner.source,
            channel,
            request,
            next: owner.next,
            state_tokens: owner.state_tokens,
            growth: owner.growth.take(),
            upload: owner.upload.take(),
            body: owner.body.take(),
            code: owner.code.take(),
            resources: owner.resources.take(),
            graph,
        })
    }
    /// A new graph's capture addresses must not alias a Ready neighbour.
    /// Retire its actual conflicting mappings and body through the same
    /// pressure path before preparing this one's residency.
    pub(crate) unsafe fn request_graph_aliases(
        &mut self,
        exclude: u64,
        directory: &crate::image::Directory<'_>,
    ) -> bool {
        for owner in &self.slots {
            if owner.instance != exclude
                && owner.image.graph().is_some()
                && (owner.pressure || owner.evicting_ram)
            {
                return true;
            }
        }
        for owner in &mut self.slots {
            if owner.instance == exclude
                || owner.failed.is_some()
                || owner.operation.is_some()
                || owner.growing
                || owner.retiring
            {
                continue;
            }
            let conflict = owner
                .graph
                .as_ref()
                .and_then(|g| g.residency.as_ref())
                .is_some_and(|r| r.conflicts(directory));
            if !conflict {
                continue;
            }
            let Ok(instance) = crate::engine::owner::registry::get(owner.instance) else {
                continue;
            };
            if !instance.engine.prefix.is_idle() {
                continue;
            }
            if instance.park_idle().unwrap_or(false) {
                owner.pressure = true;
            }
            // A live neighbour must drain before its captured VAs can move;
            // continue serving it instead of failing a new reservation.
            return true;
        }
        false
    }
    pub fn len(&self) -> usize {
        self.slots.len() + self.suspended.len()
    }
}

/// Whether demand stands behind Instance `instance`: a placement request
/// it posted, or a request waiting for it (`Instance::pending_state_tokens`,
/// which counts every body waiting for it, parked or not).
/// # Safety
/// The serialized owner and registry.
/// The waiter whose last cover `yield_live` declined, so its
/// `ROLE_IMAGE room_declined` is noted once until a cover is drained.
static DECLINED: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// The stage a RAM eviction last waited at, noted once each time it changes
/// (`ROLE_IMAGE eviction_waits_stage`): the Instance shifted left by 8 over
/// 1 a refused cold Code's open Body Step, 2 Resources, 3 Code, 4 Upload,
/// 5 graph, 6 Body (RQ1 count-8 on fd5848bd4: Instance 6 stayed evicting with
/// no prefix wait noted).
static EVICTION_WAIT: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// The KV extents a retired Resources kept (`Resources::keep_kv`) join the
/// extending growth that asked for them (`ReservedState::adopt`); with no
/// such growth they are freed, as retirement frees them otherwise.
/// # Safety
/// `resources` retired and its frame is still live.
unsafe fn settle_kept_kv(
    growth: &mut Option<ReservedState>,
    resources: &mut Resources<'_>,
) -> Result<()> {
    let kept = resources.take_kept_kv();
    let Some(&first) = kept.iter().flatten().next() else {
        return Ok(());
    };
    let mut ids = [first; crate::memory::state::kv::KV_EXTENTS];
    let mut count = 0;
    for &id in kept.iter().flatten() {
        ids[count] = id;
        count += 1;
    }
    let held = &ids[..count];
    if let Some(growth) = growth.as_mut().filter(|growth| growth.extends()) {
        if growth.adopt(held).is_ok() {
            return Ok(());
        }
    }
    for &id in held {
        crate::platform::objects::with_memory(|m| m.free(id)).map_err(|_| Error::Engine)?;
    }
    if growth.as_ref().is_some_and(ReservedState::extends) {
        return Err(Error::Invalid);
    }
    Ok(())
}

fn note_eviction_wait(instance: u64, stage: u64) {
    let wait = (instance << 8) | stage;
    if EVICTION_WAIT.swap(wait, core::sync::atomic::Ordering::Relaxed) != wait {
        crate::log::note(
            b"ROLE_IMAGE eviction_waits_stage instance=",
            &[(b"", instance), (b" stage=", stage)],
        );
    }
}

/// The last eviction wait `ROLE_IMAGE eviction_waits_prefix` noted: the
/// Instance shifted left by 8 over `Gpu::prefix_wait`'s bits.
static PREFIX_WAIT: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

unsafe fn has_demand(instance: u64) -> bool {
    crate::engine::owner::registry::get(instance).is_ok_and(|registered| {
        registered.placement_request().is_some() || registered.pending_state_tokens() != 0
    })
}

/// The protocol every change to memory another Instance holds goes through
/// (its wake hold, its pool's shrink, reclaim and pressure, its park and RAM
/// eviction): it changes only at that Instance's Step boundary, no Step in
/// flight while it is Ready or Retained.
fn at_step_boundary(step_in_flight: bool, state: crate::InstanceState) -> bool {
    !step_in_flight
        && matches!(
            state,
            crate::InstanceState::Ready | crate::InstanceState::Retained
        )
}

/// `Retained::settling` over (instance, pressure, RAM eviction, failed)
/// rows: a failed owner settles nothing further.
fn neighbour_settling(owners: impl Iterator<Item = (u64, bool, bool, bool)>, exclude: u64) -> bool {
    owners
        .into_iter()
        .any(|(instance, pressure, evicting, failed)| {
            instance != exclude && !failed && (pressure || evicting)
        })
}

#[cfg(test)]
mod settling_tests {
    use super::neighbour_settling;
    #[test]
    fn residency_waits_while_a_neighbour_still_parks_or_evicts() {
        assert!(!neighbour_settling(core::iter::empty(), 2));
        assert!(
            neighbour_settling([(1, true, false, false)].into_iter(), 2),
            "a park under way"
        );
        assert!(
            neighbour_settling([(1, false, true, false)].into_iter(), 2),
            "its RAM eviction under way"
        );
        assert!(
            !neighbour_settling([(2, true, true, false)].into_iter(), 2),
            "the asking Instance itself"
        );
        assert!(
            !neighbour_settling([(1, true, true, true)].into_iter(), 2),
            "a failed owner settles nothing"
        );
        assert!(
            !neighbour_settling(
                [(1, false, false, false), (3, false, false, false)].into_iter(),
                2
            ),
            "every neighbour settled"
        );
    }
}

#[cfg(test)]
mod vram_footprint_tests {
    use super::*;
    use crate::engine::policy::budget::{self, Claim, Measured};
    use crate::image::activation::resources::Resources;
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
        slots[4] = Some(kv_a);
        slots[maps + 1] = Some(kv_b);
        slots[maps + memory::state::kv::KV_EXTENTS] = Some(local_b);
        let before = (
            memory.stats(Tier::Vram),
            memory.stats(Tier::Ram),
            memory.occupancy(),
        );
        let resident = Resources::fixed_vram_in(
            &memory,
            [weights, rotary, code, weights, metadata].into_iter(),
            slots.into_iter(),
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
        let claim = native_vram_claim(16 * MIB, resident, 8 * MIB, 8 * MIB, measured, None);
        assert_eq!(
            claim.floor,
            32 * MIB,
            "weights-only floor leaves mandatory Program objects outside the share"
        );
        assert_eq!(claim.value, budget::value(measured.holding(16 * MIB)));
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
        let explicit = native_vram_claim(
            16 * MIB,
            resident,
            8 * MIB,
            8 * MIB,
            measured,
            Some(5 * MIB),
        );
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
    }
}
