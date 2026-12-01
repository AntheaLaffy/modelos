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

#[cfg(test)]
mod tests;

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
    pub(crate) source: u64,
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
    /// wake needs back, held for it only once its wake starts
    /// (`Retained::write_holds`). Zero while resident.
    wake_ram: u64,
    /// A live pool giving chunks back (`shrink_pool`): the chunks it keeps,
    /// and whether the tier has stopped naming the rest.
    shrinking: Option<(usize, bool)>,
    pressure: bool,
    /// A failed owner pass reset the Instance: it parks once drained.
    draining: bool,
    retiring: bool,
    /// Channel metadata the retired stages held, for the rebuild after an
    /// `unload`, whose detached channel is bare (`Gpu::released`).
    released_meta: Option<(u32, u32, Option<crate::gpu::bootstrap::topology::Compute>)>,
    /// A first activation the RAM budget deferred (`Retained::keep`): no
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
    operation: Option<crate::step::PlacementRequest>,
    next: u64,
    instance: u64,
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
impl GraphMemory {
    pub(crate) const EMPTY: Self = Self {
        banks: [None; 16],
        cache: [None; crate::model::MAX_CACHE_CHUNKS],
        programs: None,
        pool: None,
        pool_published: false,
        pool_settled: false,
    };
    pub(crate) fn is_empty(&self) -> bool {
        self.banks.iter().all(Option::is_none)
            && self.cache.iter().all(Option::is_none)
            && self.programs.is_none()
            && self.pool.is_none()
    }
}
struct Graph {
    residency: Option<Residency>,
    _programs: Option<crate::memory::MemoryRegion<crate::memory::CoherentRam>>,
    programs: crate::image::Programs<'static>,
    memory: GraphMemory,
}
impl Graph {
    unsafe fn retire(
        &mut self,
        space: &mut crate::gpu::device::space::Space<'_>,
    ) -> Result<bool> {
        if let Some(pool) = self.memory.pool.as_mut() {
            if self.memory.pool_published {
                return Err(Error::State);
            }
            if !pool.retire(space)? {
                return Ok(false);
            }
            self.memory.pool = None;
        }
        if let Some(residency) = self.residency.as_mut() {
            if !residency.retire(space)? {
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
            }
        }
        crate::image::activation::retirement::buffer(&mut self._programs)?;
        Ok(true)
    }
}
impl Completed {
    /// Parked or fully evicted with nothing in flight: the one activation
    /// pipeline wakes it over whatever its park retained (`take_wake`).
    fn wakeable(&self) -> bool {
        !self.draining
            && self.shrinking.is_none()
            && !self.evicting_ram
            && !self.pressure
            && !self.retiring
            && self.operation.is_none()
            && self.returned.is_none()
            // A growth that keeps the weights mapped wakes over them
            // (`growth_keeps_weights`, `Upload::rejoin`).
            && (self.upload.is_none() || self.growth_keeps_weights())
            && self.stages_parked()
            && (self.channel.is_some() || self.released_meta.is_some() || self.unbound)
    }
    /// Whether every activation stage this Instance holds stands parked: no
    /// Acceptance, and Code and Resources each past their park. The one
    /// test both the wake and a RAM eviction ask.
    fn stages_parked(&self) -> bool {
        self.acceptance.is_none()
            && self.code.as_ref().is_none_or(|code| code.parked())
            && self.resources.as_ref().is_none_or(|resources| resources.parked_state())
    }
    /// Acceptance hands its Binding to the Engine on normal activation too.
    /// Only the Engine releasing that binding makes those stages recyclable.
    pub(crate) fn recycled_acceptance(
        acceptance: &Acceptance,
        engine: &crate::engine::Gpu<'_>,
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
        residency: Option<(Residency, crate::memory::MemoryRegion<crate::memory::CoherentRam>, GraphMemory)>,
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
            body: Some(body),
            upload,
            code: Some(code),
            graph,
            resources: Some(resources),
            acceptance: Some(acceptance),
            unbound: false,
            state_tokens,
            ..Self::deferred(image, 0, instance, 0, 0)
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
            shrinking: None,
            pressure: false,
            draining: false,
            retiring: false,
            released_meta: None,
            unbound: true,
            growth: None,
            growing: false,
            state_tokens: 0,
            growth_attempt: None,
            growth_wait: None,
            operation: None,
            next,
            instance,
        }
    }
    fn park_needs_ram(&self) -> bool {
        if self.pressure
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
    /// Whether a growth keeps the weights mapped for its wake
    /// (`Upload::rejoin`): when it extends the held KV in place (`ReservedState::in_place`), whose grown
    /// state was reserved beside them. A park that drops them lets another
    /// Instance take that VRAM first: RQ1-large count-2 on 0a24aac82 extended
    /// the 27B's 8.2 GB state by 0.68 GB in VRAM, parked it, and its wake then
    /// waited for room for 21 GB of weights with 2.5 GB of VRAM free beside
    /// Flash (ROLE_NATIVE_UPLOAD_WAIT, activation_room_deferred,
    /// bench-rq1-large-count-2-modelos-sample20-1795878738867071223).
    fn growth_keeps_weights(&self) -> bool {
        self.growing && self.growth.as_ref().is_some_and(ReservedState::in_place)
    }
    /// The original owner progresses this Image's placement once per pass.
    /// # Safety
    /// Serialized with the registry/model owner and the same GPU Space. All
    /// returned/refused backing stays in this charged table through recovery.
    unsafe fn poll(
        &mut self,
        space: &mut crate::gpu::device::space::Space<'_>,
    ) -> Result<bool> {
        let instance = crate::engine::owner::registry::get(self.instance)?;
        // Same Image Space, same resource mappings, and the original model
        // Device service one prefix transfer between other owner Steps.
        let maps = match self.resources.as_ref() {
            Some(r) => r.mappings().unwrap_or(&[]),
            None => &[],
        };
        let prefix_progress = instance.engine.service_prefix(
            space,
            maps,
            self.pressure || instance.state() == crate::InstanceState::Retired,
        )?;
        if self.draining {
            if instance.state() == crate::InstanceState::Drained
                && !instance.holds_requests()
                && !instance.step_in_flight()
            {
                instance.park()?;
                self.pressure = true;
                self.draining = false;
            } else if instance.state() == crate::InstanceState::Retired {
                self.draining = false;
            }
        }
        if !self.evicting_ram && !self.pressure && !self.retiring {
            self.map_pool(space);
            if self.operation.is_none() && !self.growing {
                let boundary = at_step_boundary(instance.step_in_flight(), instance.state());
                self.shrink_pool(space, boundary, instance.engine.serial)?;
            }
        }
        if self.evicting_ram {
            if instance.engine.prefix.enabled() {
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
                            self.log(b"ROLE_IMAGE state_growth_reserved instance=");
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
            self.operation = Some(request);
            self.next = request.ticket;
            let (id, rm_handle, compute) =
                self.code.as_ref().ok_or(Error::State)?.channel_metadata();
            let channel = instance.detach_placement_channel()?;
            self.channel = Some(crate::gpu::device::channels::Taken {
                id,
                rm_handle,
                compute,
                channel,
            });
            self.code.as_ref().ok_or(Error::State)?.model()?.retire();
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
        instance.complete_model_park(request.ticket)?;
        self.operation = None;
        self.evicting_ram = self.pressure;
        self.log(b"ROLE_IMAGE parked instance=");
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
                    crate::log::note(b"ROLE_GRAPH_RAM_TIER_MAP refused=", &[(b"", error as u64)]);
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
            }
            Ok(false) => {}
            Err(error) => {
                memory.pool_settled = true;
                crate::log::note(b"ROLE_GRAPH_RAM_TIER_MAP failed=", &[(b"", error as u64)]);
            }
        }
    }
    /// Begin giving back a live pool's chunks past its share of RAM now
    /// (`RamTier::surplus`), once its maps settled; true when one began.
    fn start_shrink(&mut self) -> bool {
        if self.shrinking.is_some()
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
                .is_some_and(|pool| pool.mappings().is_err())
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
                unsafe { pool.retire_to(keep, space) }?;
            }
            Shrink::Free(index) => unsafe { body.give_back_ram_tier(index) }?,
            Shrink::Done => {
                self.shrinking = None;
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
        let body = self
            .body
            .as_ref()
            .and_then(|body| body.retained_ram().ok())
            .map_or(0, |(_, bytes)| bytes);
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
                    return Ok(true);
                };
                self.channel = Some(channel);
                self.next = self.next.max(code.retry_next_step_id()?);
            }
        }
        // The same Down as a pressure park (`retire_stages`), then the body.
        if !self.retire_stages(space, false)? {
            return Ok(true);
        }
        if let Some(body) = self.body.as_mut() {
            if !body.retire()? {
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
        self.log(b"ROLE_IMAGE ram_evicted instance=");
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
            if !owner.retire(space)? {
                return Ok(false);
            }
            self.acceptance = None;
        }
        if keep_code && !self.growing {
            if !self.resources.as_mut().ok_or(Error::State)?.park_state(
                space,
                &mut self.channel,
                &mut self.next,
                crate::platform::envelope::role_now_ns(),
            )? {
                return Ok(false);
            }
        } else if let Some(owner) = self.resources.as_mut() {
            if !owner.retire(space)? {
                return Ok(false);
            }
            if let Some(owner) = self.resources.as_mut() {
                settle_kept_kv(&mut self.growth, owner)?;
            }
            self.resources = None;
        }
        if keep_code {
            self.code.as_mut().ok_or(Error::State)?.park()?;
        } else if let Some(owner) = self.code.as_mut() {
            if !owner.retire(space)? {
                return Ok(false);
            }
            self.code = None;
        }
        // A growth that keeps the weights mapped (`growth_keeps_weights`):
        // its wake rejoins them (`Upload::rejoin`).
        let keep_weights = keep_code && self.growth_keeps_weights();
        if let Some(owner) = self.upload.as_mut().filter(|_| !keep_weights) {
            if !owner.retire(space)? {
                return Ok(false);
            }
            self.upload = None;
        }
        if self.pressure || self.evicting_ram {
            self.take_pool_addresses();
            if let Some(graph) = self.graph.as_mut() {
                if !graph.retire(space)? {
                    return Ok(false);
                }
                self.graph = None;
                self.shrinking = None;
            }
        }
        Ok(true)
    }
    fn log(&self, label: &[u8]) {
        // Safety: the serialized owner, as every log line of this table.
        let free = |tier| unsafe { crate::platform::objects::with_memory(|m| m.stats(tier).free_bytes) };
        crate::log::note(
            label,
            &[
                (b"", self.instance),
                (b" next_step=", self.next),
                (b" state_tokens=", u64::from(self.state_tokens)),
                (b" pressure=", u64::from(self.pressure)),
                (b" reserved_state_bytes=", self.growth.as_ref().map_or(0, |growth| growth.bytes())),
                (b" vram_free=", free(crate::memory::Tier::Vram)),
                (b" ram_free=", free(crate::memory::Tier::Ram)),
            ],
        );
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
    pub programs: crate::memory::MemoryRegion<crate::memory::CoherentRam>,
    pub bindings: usize,
    pub memory: GraphMemory,
}

/// One exact charged table keeps the original completed stage owners alive.
/// No second object registry, allocation policy, model cache or device loop.
#[must_use = "Keep completed activations until all original users drain or actual reset"]
pub struct Retained {
    pub(crate) suspended: Vec<Wake>,
    slots: Vec<Completed>,
    /// Evicted Images taken for a wake, with the RAM they need back: held
    /// out of the RAM caches until the woken Image returns here (`push`).
    pub(crate) waking: Vec<(u64, u64)>,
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
        if let Err(error) = self.slots.try_reserve(1).map_err(|_| Error::Capacity)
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
    /// RAM held back for wakes in flight, each as its Instance's hold in
    /// the one ledger (`ObjectMemory::hold`): the RAM side of one budget
    /// across models. The RAM tier sizes its pool from the free RAM less
    /// every hold. Written each pass, between Steps. An evicted Image holds
    /// nothing until its wake starts.
    /// # Safety
    /// The serialized owner, as every `objects::with_memory` call.
    pub unsafe fn write_holds(&mut self) {
        let waking = &self.waking;
        crate::platform::objects::with_memory(|memory| {
            memory.release_holds();
            for &(instance, bytes) in waking {
                let _ = memory.hold(instance, bytes);
            }
        });
    }
    /// Whether a neighbour's pressure park or its RAM eviction is still
    /// under way. Its VRAM and RAM come back only once it finishes, so a
    /// placement decided before then sees a part of what it frees.
    pub fn settling(&self, exclude: u64) -> bool {
        self.slots.iter().any(|owner| {
            owner.instance != exclude && (owner.pressure || owner.draining || owner.evicting_ram)
        })
    }
    /// Source tokens follow catalogue slots, never the registry list head.
    pub unsafe fn fork_source(
        &self,
        source: u64,
        next: u64,
    ) -> core::result::Result<Activation, (Error, Option<Activation>)> {
        self.slots
            .iter()
            .find(|owner| owner.source == source)
            .ok_or((Error::Invalid, None))?
            .image
            .fork(next)
    }
    /// The same owner pass services park and retirement for retained Images.
    /// # Safety
    /// Original single owner, registry and GPU Space are serialized here.
    pub unsafe fn poll(
        &mut self,
        space: &mut crate::gpu::device::space::Space<'_>,
    ) -> bool {
        let mut moved = false;
        for i in 0..self.slots.len() {
            let exclude = (*self.slots.as_ptr().add(i)).instance;
            // What this owner's stages allocate is its Instance's (the ledger).
            let previous = crate::platform::objects::act_for(exclude);
            let (waiting_save, growth_wait) = {
                let owner = &mut *self.slots.as_mut_ptr().add(i);
                match owner.poll(space) {
                    Ok(progress) => moved |= progress,
                    Err(error) => {
                        if let Ok(instance) = crate::engine::owner::registry::get(owner.instance) {
                            instance.reset(b"ROLE_INSTANCE_FAILED step=owner image_layout=", error);
                        }
                        owner.draining = true;
                    }
                }
                // A Ready Instance's growth that found no backing waits for RAM.
                let growth_wait = owner.growth_wait.is_some()
                    && !owner.growing
                    && owner.operation.is_none()
                    && !owner.pressure
                    && !owner.evicting_ram
                    && !owner.retiring;
                (owner.park_needs_ram(), growth_wait)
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
    /// prefixes. The rest,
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
            if owner.retiring {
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
                floor: held.saturating_sub(prefixes),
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
            crate::log::note(
                b"ROLE_RAM_SHARE instance=",
                &[
                    (b"", ids[index] as u64),
                    (b" share=", share as u64),
                    (b" floor=", claims[index].floor as u64),
                    (b" divisible=", divisible as u64),
                ],
            );
        }
    }
    /// Hold an Image whose activation or wake stopped as a fully evicted
    /// one: the stages it took retire in its own passes (`evict_ram`), its
    /// channel and grown capacity stay for its wake, and `need` is the RAM
    /// held back for that wake (`write_holds`). A first activation the RAM
    /// budget deferred and a cold wake returned before its first read keep
    /// no stage; a failed or refused wake keeps the partial ones it built.
    /// `reserve` came first, so this cannot fail.
    pub(crate) fn keep(
        &mut self,
        image: Activation,
        source: u64,
        instance: u64,
        need: u64,
        next: u64,
        stages: (Option<Body>, Option<Upload<'static>>, Option<Code<'static>>),
        channel: Option<crate::gpu::device::channels::Taken<'static>>,
        growth: Option<ReservedState>,
        tokens: u32,
    ) {
        let mut owner = Completed::deferred(image, source, instance, need, next);
        let (body, upload, code) = stages;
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
        need: u64,
        free: u64,
    ) -> Result<()> {
        crate::engine::owner::registry::get(instance)?.refuse_wake();
        let _ = self.refusal(b"ROLE_RAM_REFUSED wake instance=", instance, need, free);
        Ok(())
    }
    /// One `ROLE_RAM_REFUSED` line for a wake or a first activation whose
    /// RAM need nothing reclaimable can meet; the same refusal repeated
    /// pass after pass stays one line. Whether this call wrote it.
    pub(crate) fn refusal(
        &mut self,
        label: &[u8],
        instance: u64,
        need: u64,
        free: u64,
    ) -> bool {
        if self.refused == Some((instance, need)) {
            return false;
        }
        self.refused = Some((instance, need));
        crate::log::note(
            label,
            &[
                (b"", instance),
                (b" need=", need),
                (b" free=", free),
                (b" held=", unsafe { crate::platform::objects::with_memory(|m| m.held()) }),
            ],
        );
        true
    }
    /// Room for one more owner, asked before a first activation is deferred
    /// so the deferral cannot fail once its body is given back.
    pub(crate) fn reserve(&mut self) -> Result<()> {
        self.slots.try_reserve(1).map_err(|_| Error::Capacity)
    }
    /// Hold `need`, the RAM a first activation's body reads into, out of the
    /// RAM caches while its admission waits and its body reads, as a wake's
    /// is (`write_holds`), until it returns here (`push`, `keep`).
    pub(crate) fn hold_activation(&mut self, instance: u64, need: u64) {
        if need != 0
            && !self.waking.iter().any(|&(id, _)| id == instance)
            && self.waking.try_reserve(1).is_ok()
        {
            self.waking.push((instance, need));
        }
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
            if owner.retiring {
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
    /// Serve the faults the GPU's ring drained this pass:
    /// each goes to the Instance whose channel its binding names, whose
    /// Resources place it in the KV tail they declared, owned by that
    /// Instance in the memory ledger; then every declared tail's replay
    /// advances one step. Each placement and each refusal is one line.
    /// # Safety
    /// Same serialized owner, Space and retained-stage table as poll.
    pub(crate) unsafe fn serve_faults(
        &mut self,
        space: &mut crate::gpu::device::space::Space<'_>,
        faults: &[Option<(crate::gpu::fault::Fault, crate::gpu::fault::Binding)>],
    ) {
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
                    Ok(crate::gpu::page_tables::demand::Served::Mapped) => crate::log::note(
                        b"ROLE_GPU_FAULT placed instance=",
                        &[(b"", owner.instance), (b" address=", fault.address)],
                    ),
                    Ok(_) => continue,
                    Err(code) => crate::log::note(
                        b"ROLE_GPU_FAULT place_refused code=",
                        &[(b"", code as u64), (b" instance=", owner.instance), (b" address=", fault.address)],
                    ),
                }
            }
        }
        for owner in &mut self.slots {
            let Some(resources) = owner.resources.as_mut() else {
                continue;
            };
            if let Err(code) = resources.replay_faults(space) {
                crate::log::note(b"ROLE_GPU_FAULT replay_refused code=", &[(b"", code as u64), (b" instance=", owner.instance as u64)]);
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
    ) {
        for owner in &mut self.slots {
            let Some(resources) = owner.resources.as_mut() else {
                continue;
            };
            if !resources.access_channel(binding) {
                continue;
            }
            let usage = resources.observe_access(event, binding, configuration);
            if let Ok(instance) = crate::engine::owner::registry::get(owner.instance) {
                if let Ok(Some(usage)) = usage {
                    instance.stage_kv_usage(usage);
                }
                instance.stage_state_access(event, binding, configuration);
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
        let free = |tier| crate::platform::objects::with_memory(|m| m.stats(tier).free_bytes);
        crate::log::note(
            b"ROLE_STATE_GROWTH refused instance=",
            &[
                (b"", instance),
                (b" tokens=", u64::from(tokens)),
                (b" bytes=", bytes),
                (b" vram_free=", free(crate::memory::Tier::Vram)),
                (b" ram_free=", free(crate::memory::Tier::Ram)),
            ],
        );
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
                Reclaim::SavedPrefixes => self.shed_prefixes(exclude),
                Reclaim::PoolSurplus => self.shrink_surplus(exclude),
                Reclaim::IdleNeighbour => self.yield_idle(exclude, tier),
            };
            if started {
                return true;
            }
        }
        false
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
                && owner.acceptance.is_none()
                && owner.stages_parked()
            {
                owner.pressure = true;
                owner.evicting_ram = true;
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
                return true;
            }
        }
        // No idle one parked: the share rule (`policy::budget`). Every
        // candidate here holds more than its equal share; a busy one closes
        // admission and parks once drained when the asker is within its own
        // share, or is worth more than it (`drain_pays`). RQ1 count-6: a
        // neighbour over its share that never idles otherwise starves a
        // waiter within its own.
        if tier != crate::memory::Tier::Vram {
            return false;
        }
        let need = self.vram_need(exclude);
        let within = need != 0 && need <= share;
        let worth = |id| {
            crate::engine::owner::registry::get(id)
                .ok()
                .and_then(|i| crate::engine::policy::budget::worth(i.budget_measured(now)))
        };
        for c in idle.iter() {
            let owner = &mut *self.slots.as_mut_ptr().add(c.slot);
            let Ok(instance) = crate::engine::owner::registry::get(owner.instance) else {
                continue;
            };
            if instance.state() == crate::InstanceState::Ready
                && (within
                    || crate::engine::policy::budget::drain_pays(
                        worth(exclude),
                        [worth(owner.instance)],
                    ))
                && instance.quiesce().is_ok()
            {
                owner.draining = true;
                return true;
            }
        }
        false
    }
    /// `Reclaim::SavedPrefixes`: give back another Instance's idle saved
    /// prefixes (`Store::shed`), the Instance whose RAM
    /// is worth least per byte first, the least recently active among
    /// equals (`policy::budget::park_order` over the RAM each holds); true
    /// when any RAM came back, named in one `ROLE_PREFIX_RAM reclaimed`
    /// line. A Store the RAM shares bound cannot take the RAM back while
    /// the asker's hold stands.
    /// # Safety
    /// Same serialized owner, registry and retained-stage table as poll.
    unsafe fn shed_prefixes(&self, exclude: u64) -> bool {
        use crate::engine::{owner::registry, policy::budget};
        let now = crate::platform::envelope::role_now_ns();
        let mut order = [budget::Candidate {
            slot: 0,
            last_active_ns: 0,
            value: None,
        }; 32];
        let mut found = 0usize;
        for (index, owner) in self.slots.iter().enumerate() {
            if owner.instance == exclude || found == order.len() {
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
                    crate::log::note(b"ROLE_PREFIX_RAM reclaimed instance=", &[(b"", id as u64), (b" bytes=", _bytes as u64), (b" for=", exclude as u64)]);
                    return true;
                }
                Err(_error) => {
                    crate::log::note(b"ROLE_PREFIX_RAM reclaim_refused instance=", &[(b"", id as u64), (b" code=", _error as u64)]);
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
                crate::InstanceState::Retired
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
        self.request_room(tier, head.instance)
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
                crate::InstanceState::Retired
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
    pub(crate) fn suspended_request(&self, instance: u64) -> Option<crate::step::PlacementRequest> {
        self.suspended
            .iter()
            .find(|w| w.image.instance() == Some(instance))
            .map(|w| w.request)
    }
    /// Move the same selected owner into the vacant common pipeline. Refusing
    /// an input leaves its Frame/channel in this original retained table.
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
            let initial = self.suspended[index].suspended.as_ref().unwrap().initial;
            unsafe { crate::engine::owner::registry::get(instance)? }.state = if initial {
                crate::InstanceState::Activating
            } else {
                crate::InstanceState::Restoring
            };
            let wake = self.suspended.remove(index);
            return Ok(wake);
        }
        let index = self
            .slots
            .iter()
            .position(|owner| owner.instance == instance && owner.wakeable())
            .ok_or(Error::Invalid)?;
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
