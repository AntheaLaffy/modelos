// SPDX-License-Identifier: MIT
//! Serialized Instance ports over the one runtime registry.
use crate::engine::objects::*;
/// The step engine a registered Instance drives.
pub use crate::step::Gpu as ModelGpu;
pub(crate) type RoleGpu = ModelGpu<'static>;
type Gpu = RoleGpu;
impl Engine for ModelGpu<'_> {
    unsafe fn bind_batch_storage(&mut self, storage: *mut Work, capacity: usize) {
        self.bind_batch_storage(storage, capacity);
    }
    fn load(&mut self, image: &Image) -> Result<()> {
        // The Image is the record. It carries its own key and format, so a
        // reload of the same Image is the only reload admitted, and a
        // different one is a caller error rather than a silent replacement.
        if self.image_key != 0 && self.image_key != image.identity().layout {
            return Err(Error::Invalid);
        }
        self.load_model(image)?;
        self.image_key = image.identity().layout;
        self.publishes_prefix = image.publishes_prefix();
        self.bounds = Some(image.bounds());
        self.quantum = image.bounds().prefill_quantum;
        self.identity = Some(image.identity());
        self.name = image.name();
        Ok(())
    }
    fn reserve(&mut self, w: Work, prompt: &[u32], budget: u32) -> Result<()> {
        self.native
            .as_mut()
            .ok_or(Error::State)?
            .reserve(w, prompt, budget)
    }
    fn resumed(&self, w: Work) -> u32 {
        self.native.as_ref().map_or(0, |native| native.resumed(w))
    }
    fn set_placement(&mut self, table: crate::engine::policy::Placement) {
        self.table = table;
        if let Some(native) = self.native.as_mut() {
            native.set_placement(table)
        }
    }
    fn join_policy(&self) -> Option<crate::model::join::Bank<'_>> {
        self.native.as_ref().and_then(|native| native.join_policy())
    }
    fn join_source(&self, layer: u32, key: u32) -> Result<crate::model::join::Eligibility> {
        self.native
            .as_ref()
            .ok_or(Error::State)?
            .join_source(layer, key)
    }
    fn access_view(
        &self,
        address: u64,
        bytes: u64,
    ) -> Result<Option<crate::memory::access::StateView<'_>>> {
        match self.native.as_ref() {
            Some(native) => native.access_view(address, bytes),
            None => Ok(None),
        }
    }
    fn state_counts(&self) -> Option<crate::memory::access::StateCounters<'_>> {
        self.native
            .as_ref()
            .and_then(|native| native.state_counts())
    }
    fn placement_counters(&self) -> Option<crate::engine::policy::Counters> {
        self.native
            .as_ref()
            .and_then(|native| native.placement_counters())
    }
    fn swap_table(&self) -> Option<&dyn crate::engine::policy::SwapTable> {
        self.native.as_ref().and_then(|native| native.swap_table())
    }
    fn draft_table(&mut self) -> Option<&mut dyn crate::engine::policy::DraftTable> {
        self.native.as_mut().and_then(|native| native.draft_table())
    }
    fn prefill_quantum(&mut self, requested: u32, _initial: u32, work: &[Work]) -> Result<u32> {
        // One row budget belongs to the entire Step. Decode consumes one row
        // per Request; divide the remaining rows among the prompt Requests.
        // The round's own bound comes first: a round advances a Request by
        // the quantum, so it must be what the round consumes. The round is
        // the selected model round for this Step.
        let prompts = work.iter().filter(|w| w.position < w.count).count() as u32;
        let decodes = work.len() as u32 - prompts;
        let left = work
            .iter()
            .filter(|w| w.position < w.count)
            .map(|w| w.count - w.position)
            .max()
            .unwrap_or(0);
        let shape = self
            .native
            .as_ref()
            .map_or(crate::engine::policy::Shape::OPEN, |native| native.shape());
        let (rows, each) = if work.len() > 1 && shape.slots > 0 {
            (shape.slots, 1)
        } else {
            match crate::engine::policy::prompt_round(
                self.table,
                shape.window,
                shape.prefill,
                prompts,
                decodes,
                left,
            ) {
                crate::engine::policy::PromptRound::Window => (shape.window, shape.each),
                crate::engine::policy::PromptRound::Prefill => (shape.prefill, shape.prefill),
            }
        };
        let rows = self
            .bounds
            .map(|b| b.prefill_quantum)
            .unwrap_or(0)
            .min(rows);
        let available = rows.checked_sub(decodes).ok_or(Error::Invalid)?;
        let quantum = if prompts == 0 {
            available
        } else {
            available / prompts
        };
        // A round takes no more of one Request's prompt than the plan's
        // `each` (one a Request in a slot round).
        let quantum = quantum.min(each);
        if requested == 0 || quantum == 0 {
            return Err(Error::Invalid);
        }
        let quantum = self.normalized_quantum(work, requested.min(quantum))?;
        self.quantum = quantum;
        Ok(quantum)
    }
    fn submit_batch(
        &mut self,
        instance: u64,
        live: u32,
        phase: Phase,
        work: &[Work],
        output: &mut [u32],
        ready: &mut [crate::engine::policy::batch::ReadyRequest],
    ) -> Result<bool> {
        // Use the bound native compiler/Channel and the one asynchronous Step.
        if self.native.is_none() {
            let _ = (phase, output);
            return if work.is_empty() || work.len() > u32::MAX as usize {
                Err(Error::Invalid)
            } else {
                Err(Error::Engine)
            };
        }
        if ready.len() != work.len() {
            return Err(Error::Invalid);
        }
        for (request, work) in ready.iter_mut().zip(work) {
            request.committed_version = self.request_version(*work)?;
        }
        let passes = self
            .native
            .as_ref()
            .ok_or(Error::State)?
            .program_pass_count();
        if passes != 0 {
            self.resize_program_facts(passes)?;
            // Planning borrows both slices only while it copies the selected
            // facts to the owner's Planner. Return their storage on every path.
            let mut demands = core::mem::take(&mut self.program_demands);
            let mut limits = core::mem::take(&mut self.program_limits);
            let planned: Result<Option<_>> = (|| {
                let Some((demand_count, budget, costs)) = self
                    .native
                    .as_ref()
                    .ok_or(Error::State)?
                    .program_facts(phase, work, ready, &mut demands, &mut limits)?
                else {
                    return Ok(None);
                };
                #[cfg(feature = "kernel")]
                {
                    use crate::engine::policy::batch::ReadySnapshot;
                    let resource = unsafe { crate::engine::owner::ready_facts(instance) }?;
                    let requirements = resource.grant.ok_or(Error::Stale)?.requirements;
                    let snapshot = ReadySnapshot::from_ready_facts(
                        &resource,
                        &requirements,
                        self.serial.checked_add(1).ok_or(Error::Capacity)?,
                        ready,
                        demands.get(..demand_count).ok_or(Error::Capacity)?,
                    )?;
                    let epoch = snapshot.epoch;
                    self.plan_program_batch(&snapshot, budget, &costs)?;
                    Ok(Some(epoch))
                }
                #[cfg(not(feature = "kernel"))]
                {
                    let _ = (demand_count, budget, costs);
                    Err(Error::State)
                }
            })();
            self.program_demands = demands;
            self.program_limits = limits;
            if let Some(epoch) = planned? {
                return self.post_planned_gpu(phase, work, epoch);
            }
        }
        let prompts = work.iter().filter(|w| w.position < w.count).count() as u32;
        let decodes = work.len() as u32 - prompts;
        let left = work
            .iter()
            .filter(|w| w.position < w.count)
            .map(|w| w.count - w.position)
            .max()
            .unwrap_or(0);
        let native = self.native.as_mut().ok_or(Error::State)?;
        let shape = native.shape();
        let round = if live > 1 && shape.slots > 0 {
            crate::engine::policy::StepRound::Slots
        } else {
            match crate::engine::policy::prompt_round(
                self.table,
                shape.window,
                shape.prefill,
                prompts,
                decodes,
                left,
            ) {
                crate::engine::policy::PromptRound::Window => {
                    crate::engine::policy::StepRound::Window
                }
                crate::engine::policy::PromptRound::Prefill => {
                    crate::engine::policy::StepRound::Prefill
                }
            }
        };
        native.plan_round(round);
        let _ = instance;
        self.post_gpu(phase, work)
    }
    fn poll_batch(&mut self, output: &mut [u32]) -> Result<bool> {
        self.poll_gpu(output)
    }
    fn mixed_steps(&self) -> bool {
        self.mixed
    }
    fn release(&mut self, w: Work) -> Result<()> {
        self.native.as_mut().ok_or(Error::State)?.release(w)
    }
    fn channel(&self) -> i32 {
        if let Some(loan) = self.copy_loan.as_ref() {
            return loan.id() as i32;
        }
        self.native
            .as_ref()
            .map_or(-1, |native| native.queue_id() as i32)
    }
    fn device_busy_ns(&self) -> u64 {
        self.device_busy_ns
    }
    fn dynamic_prefix(&self) -> bool {
        self.prefix.enabled()
    }
    fn preferred_prefix_tokens(&self, position: u32, maximum: u32) -> Result<Option<u32>> {
        match self.native.as_ref() {
            Some(native) => native.preferred_prefix_tokens(position, maximum),
            None => Ok(Some(maximum)),
        }
    }
    fn prefix_host_bytes(&self) -> u64 {
        self.prefix.bytes()
    }
    fn set_prefix_budget(&mut self, bytes: u64) {
        self.prefix.budget(bytes);
    }
    fn start_prefix_publish(&mut self, w: Work, scope: u64) -> Result<PrefixPublish> {
        let ticket = self.serial.checked_add(1).ok_or(Error::Capacity)?;
        let native = match self.native.as_ref() {
            Some(native) => native,
            None => {
                #[cfg(all(feature = "kernel", target_os = "none", not(test)))]
                {
                    use crate::log::{put, put_hex};
                    let mut line = [0u8; 96];
                    let mut at = put(&mut line, 0, b"ROLE_ENGINE_PUBLISH_NONATIVE ticket=");
                    at = put_hex(&mut line, at, ticket);
                    at = put(&mut line, at, b"\n");
                    unsafe { crate::log::write_bytes(&line[..at]) };
                }
                return Err(Error::State);
            }
        };
        let result = match self.prefix.start_save(native, w, scope, ticket) {
            Ok(result) => result,
            Err(Error::Capacity) => PrefixPublish::Skipped,
            Err(error) => return Err(error),
        };
        if matches!(result, PrefixPublish::Pending(_)) {
            self.serial = ticket;
        }
        Ok(result)
    }
    fn poll_prefix_publish(&mut self, ticket: u64) -> Result<PrefixPublish> {
        self.prefix.poll_save(ticket)
    }
    fn cancel_prefix_publish(&mut self, ticket: u64) -> Result<()> {
        self.prefix.cancel(ticket)
    }
    fn invalidate_prefix(&mut self) -> Result<()> {
        self.prefix.invalidate()
    }
    fn prefix_publications(&self) -> u64 {
        0
    }
    fn prefix_restore_serializes_steps(&self) -> bool {
        self.prefix.enabled() || !self.publishes_prefix
    }
    fn cancel_prefix_restore(&mut self, ticket: u64) -> Result<()> {
        self.prefix.cancel(ticket)
    }
    fn start_prefix_restore(
        &mut self,
        w: Work,
        prompt: &[u32],
        scope: u64,
    ) -> Result<PrefixRestore> {
        let ticket = self.serial.checked_add(1).ok_or(Error::Capacity)?;
        let result = self.prefix.start_restore(w, prompt, scope, ticket)?;
        if matches!(result, PrefixRestore::Pending(_)) {
            self.serial = ticket;
        }
        Ok(result)
    }
    fn poll_prefix_restore(&mut self, ticket: u64) -> Result<PrefixRestore> {
        self.prefix.poll_restore(ticket)
    }
    fn post_placement(&mut self, resident: bool) -> Result<u64> {
        self.post_placement(resident)
    }
    fn poll_placement(&mut self, ticket: u64) -> Result<bool> {
        self.poll_placement(ticket)
    }
    fn committed_output(&self, work: Work) -> Result<Option<u32>> {
        self.native
            .as_ref()
            .map_or(Ok(None), |native| native.committed_output(work))
    }
    fn unload(&mut self) -> Result<()> {
        self.prefix.invalidate()?;
        self.release_model()?;
        self.image_key = 0;
        self.bounds = None;
        self.identity = None;
        Ok(())
    }
}
pub(crate) mod loading;
/// Instance-lifetime registry, serialized by the model owner.
pub(crate) mod registry;

/// The first live Instance, or `None` while none is registered.
///
/// The registry's own cursor is (id, state, channel) tuples an Instance
/// manages; a caller that wants to serve the boot's Image asks this, not the
/// table.
pub unsafe fn first_instance() -> Option<u64> {
    match registry::next(0) {
        Ok(Some(info)) => Some(info.id),
        _ => None,
    }
}

/// The registered Instance `id`, borrowed for the caller's turn.
///
/// # Safety
/// The borrow is `'static` and the registry is the one `pass` drives; the
/// caller must not hold it across an owner-loop pass that may retire it.
pub unsafe fn instance_by_id(
    id: u64,
) -> crate::Result<&'static mut crate::Instance<ModelGpu<'static>>> {
    registry::get(id)
}

/// Workload intent of this logical Instance, independent of its model name.
/// # Safety
/// Serialized registry owner; no borrow crosses an owner pass.
pub unsafe fn instance_class(id: u64) -> Result<crate::engine::policy::schedule::Class> {
    registry::workload_class(id)
}
/// New channel assignments consume this intent. Accepted Steps and retained
/// park/wake bindings keep their actual channel; this does not migrate them.
/// # Safety
/// Serialized registry owner, as for instance_by_id.
pub unsafe fn set_instance_class(
    id: u64,
    class: crate::engine::policy::schedule::Class,
) -> Result<()> {
    registry::set_workload_class(id, class)
}
/// This Instance's VRAM share (0: none), as a policy or management wrote it.
/// # Safety
/// Serialized registry owner, as for instance_by_id.
pub unsafe fn instance_vram_share(id: u64) -> Result<u64> {
    registry::vram_share(id)
}
/// The share a later activation's placements beyond its demand stay inside;
/// what an activation already placed stays where it is.
/// # Safety
/// Serialized registry owner, as for instance_by_id.
pub unsafe fn set_instance_vram_share(id: u64, bytes: u64) -> Result<()> {
    registry::set_vram_share(id, bytes)
}

/// Allocation-free C7 facts for C4's ReadySnapshot.  This reads the same
/// registered Instance and retained activation binding that the owner will
/// launch; it does not enter or advance the activation state machine.
///
/// # Safety
/// The serialized owner excludes registry retirement or rebind while the
/// returned value is read.
#[cfg(feature = "kernel")]
pub unsafe fn ready_facts(
    instance: u64,
) -> crate::Result<crate::image::activation::resources::ReadyFacts> {
    if registry::get(instance)?.state() != InstanceState::Ready {
        return Err(Error::State);
    }
    let facts = registry::resource_facts(instance)?.ok_or(Error::State)?;
    if facts.instance != instance || facts.grant.is_none() || !facts.unmet.is_empty() {
        return Err(Error::Stale);
    }
    Ok(facts)
}

/// The header an Image is named from: a native Image's decoded envelope, or
/// a graph Image's own header. They differ in `publishes_prefix` alone, so
/// a native and a graph Image never satisfy each other's identity.
pub enum Header<'a> {
    Native(&'a crate::image::Envelope),
    Graph(&'a crate::image::Header),
}
/// Create an Instance from the Image alone: no C context, no source copy.
///
/// The boot knows three things about the Image - its header, its directory
/// and the bytes its weights occupy - and those are every word the envelope,
/// the identity and the name need. `weights` is what the model's weights
/// occupy in each tier; a caller that has parsed the model knows it.
///
/// # Safety
/// Serialized owner; a fresh registry entry is Activating until its own
/// activation completes. Runtime creation uses this same registration path.
pub unsafe fn create_from_image(
    header: Header<'_>,
    name: &[u8],
    weights: u64,
    policy: Policy,
) -> Result<u64> {
    create_from_image_kind(header, name, weights, policy, false)
}
unsafe fn create_from_image_kind(
    header: Header<'_>,
    name: &[u8],
    weights: u64,
    policy: Policy,
    copy: bool,
) -> Result<u64> {
    let mut image = match header {
        Header::Native(envelope) => Image::declared(envelope, weights, true)?,
        Header::Graph(header) => Image::from_header(header, weights, false)?,
    }
    .named(name)?;
    let identity = image.identity();
    image.validate(identity)?;
    let prepare = move |engine: &mut ModelGpu<'static>| {
        // The typed engine holds the Image it was loaded from, and no context.
        engine.load(&image)?;
        Ok((identity.layout, image))
    };
    if copy {
        registry::copy_instance(identity.layout, policy, prepare)
    } else {
        registry::prepare(identity.layout, policy, prepare)
    }
}
/// The same name as a `&str`, for a caller that writes it into a reply
/// rather than handing a C pointer on. Borrowed from the registry entry's
/// own bytes; invalid after retirement, like every other read of it.
///
/// # Safety
/// Serialized owner core, and the entry for `id` is registered.
pub unsafe fn instance_name(id: u64) -> Result<&'static str> {
    let p = registry::model_name(id)?;
    let mut bytes = 0;
    while *p.add(bytes) != 0 && bytes < 256 {
        bytes += 1;
    }
    let raw = core::slice::from_raw_parts(p.cast::<u8>(), bytes);
    core::str::from_utf8(raw).map_err(|_| crate::Error::State)
}
/// The Instance the model name `name` identifies.
///
/// # Safety
/// Serialized owner core, and every entry it walks is registered.
pub unsafe fn instance_id_by_name(name: &[u8]) -> Result<u64> {
    registry::id_by_name(name)
}
/// The Instance after `after`, or `None` at the end of the registry.
pub unsafe fn instance_next(after: u64) -> Result<Option<registry::Info>> {
    registry::next(after)
}
/// Destroy the retired Instance `id` and its entry.
pub unsafe fn instance_destroy(id: u64) -> Result<()> {
    registry::destroy(id)
}
/// One entry of an admission batch: prompt tokens and its output budget.
#[repr(C)]
pub struct Submission {
    prompt: *const u32,
    id: u32,
    count: u32,
    budget: u32,
}
/// Cancel every unsettled Request of one connection's session: its peer
/// is gone (`serve::cancel_gone`).
pub unsafe fn cancel_session_for(instance: u64, session: u64) -> Result<usize> {
    registry::get(instance)?.cancel_session(session)
}
/// Acknowledge one event of `h` at `now`.
pub unsafe fn ack_for(instance: u64, session: u64, h: Handle, now: u64) -> Result<()> {
    registry::get(instance)?.acknowledge(session, h, now)
}
/// Retire the Instance; `State` while any request is still live.
pub unsafe fn stop_for(instance: u64) -> Result<()> {
    let s = registry::get(instance)?;
    if s.accounting().live != 0 {
        return Err(Error::State);
    }
    if s.state() == InstanceState::Ready {
        s.quiesce()?;
    }
    // A runtime can refuse while its AP acknowledges stop. Its grant and
    // backing remain owned, so keep the facts until that same retire succeeds.
    s.retire()?;
    #[cfg(feature = "kernel")]
    registry::publish_resource_facts(instance, None)?;
    Ok(())
}
/// Flush every registered Instance's cached prefixes, which is what the
/// SGLang dialect's `POST /flush_cache` means to a single-service boot.
///
/// A C-era build served exactly one Instance and flushed it. A registry with
/// several Instances is flushed across all of them, so a client that resets
/// the cache before a batch gets one answer covering what it can address. An
/// Instance that is not `Ready` has nothing cached to hide and is skipped;
/// any other refusal is the caller's error.
pub unsafe fn flush_all_prefixes() -> Result<()> {
    let mut after = 0u64;
    while let Some(info) = registry::next(after)? {
        after = info.id;
        match registry::get(info.id)?.flush_prefix() {
            Ok(()) | Err(Error::State) => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

/// One catalogue source as the control plane reports it: the token a copy
/// request names (`slot + 1`), the device carrying the Image, and the bytes
/// the Image declares. The boot publishes these as it enumerates, so the
/// serving pass answers `GET /modelos/control/native-images` without holding
/// the catalogue, which lives behind the boot's own system pointer.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SourceRow {
    pub slot: u64,
    pub device: u64,
    pub bytes: u64,
}

pub const SOURCE_ROWS: usize = 8;
static mut SOURCES: [SourceRow; SOURCE_ROWS] = [SourceRow {
    slot: 0,
    device: 0,
    bytes: 0,
}; SOURCE_ROWS];
static mut SOURCE_COUNT: usize = 0;

/// Record one enumerated source. Called once per Image, in catalogue order.
pub unsafe fn publish_source(slot: u64, device: u64, bytes: u64) {
    let at = SOURCE_COUNT;
    if at >= SOURCE_ROWS {
        return;
    }
    SOURCES[at] = SourceRow {
        slot,
        device,
        bytes,
    };
    SOURCE_COUNT = at + 1;
}

/// The sources enumerated so far, in catalogue order.
pub fn sources() -> &'static [SourceRow] {
    unsafe { core::slice::from_raw_parts((&raw const SOURCES).cast::<SourceRow>(), SOURCE_COUNT) }
}

/// Existing Instance lifecycle commands, serialized by the serving owner.
#[derive(Clone, Copy)]
pub enum Management {
    State,
    Park,
    Activate,
    FlushPrefix,
}
/// Issue or inspect a placement operation. Success reports its CURRENT state;
/// accepting a command never reports an outstanding MMU/disk copy as complete.
pub fn manage(id: u64, action: Management) -> Result<registry::Info> {
    unsafe {
        let instance = registry::get(id)?;
        match action {
            Management::State => (),
            Management::FlushPrefix => instance.flush_prefix()?,
            Management::Park => match instance.state() {
                // The park pressure takes (`Instance::park_idle`): an idle
                // Ready Instance parks, one holding a Request is refused.
                InstanceState::Ready => {
                    if !instance.park_idle()? {
                        return Err(Error::State);
                    }
                    #[cfg(feature = "kernel")]
                    registry::publish_resource_facts(id, None)?;
                }
                InstanceState::Drained => {
                    #[cfg(feature = "kernel")]
                    registry::publish_resource_facts(id, None)?;
                    instance.park()?;
                }
                InstanceState::Parking | InstanceState::Retained => (),
                _ => return Err(Error::State),
            },
            Management::Activate => match instance.state() {
                InstanceState::Retained => instance.activate()?,
                InstanceState::Restoring | InstanceState::Ready => (),
                // An unloaded Instance keeps its entry, as the C's single
                // service did: its `0` state is "unloaded", not "gone", and the
                // scene reads that row before it loads again. `activate`
                // reloads it and posts the same resident placement a parked
                // model uses.
                InstanceState::Retired => instance.activate()?,
                _ => return Err(Error::State),
            },
        }
        Ok(registry::Info {
            id,
            image: registry::image_key(id)?,
            state: registry::state_code(instance.state()),
            live: instance.accounting().live,
            copy: registry::is_copy(id),
        })
    }
}

#[cfg(test)]
#[path = "budget_tests.rs"]
mod budget_tests;

/// Load, relocate and attach a policy shared object to a registered
/// Instance (`server::http::Route::PolicyObject`), between Steps.
///
/// The object is what the control port's body carried: built against
/// `policy::abi`, exporting `mos_policy_version` and `mos_policy`. The
/// Instance refuses while a Flight holds its tables, and a refusal retains
/// nothing.
///
/// # Safety
/// The owner core runs this between two engine passes, so the registry entry
/// is live and no Flight is being posted for it on another core.
pub unsafe fn attach_policy(
    instance: u64,
    bytes: &[u8],
) -> crate::Result<crate::server::stage::AttachedPolicy> {
    let object = alloc::boxed::Box::new(crate::engine::policy::loaded::Policy::new(bytes)?);
    let size = object.bytes() as u64;
    let version = object.version();
    let live = registry::get(instance)?;
    live.attach_policy(object)?;
    Ok(crate::server::stage::AttachedPolicy {
        instance,
        bytes: size,
        version,
        placement: live.policy_table(),
    })
}
