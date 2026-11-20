// SPDX-License-Identifier: MIT
//! Serialized Instance ports over the one runtime registry.
use crate::{engine::objects::*, image, memory};
/// The step engine a registered Instance drives.
pub use crate::step::Gpu as ModelGpu;
pub(crate) type RoleGpu = ModelGpu<'static>;
type Gpu = RoleGpu;
impl Engine for ModelGpu<'_> {
    fn prefix_uses_request_slot(&self) -> bool {
        false
    }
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
    fn run_batch(&mut self, _p: Phase, w: &[Work], _out: &mut [u32]) -> Result<()> {
        if w.is_empty() || w.len() > u32::MAX as usize {
            return Err(Error::Invalid);
        }
        // This Device accepts asynchronous Programs only; the same owner
        // submits and polls its native Step rather than spinning here.
        Err(Error::Engine)
    }
    /// How many prompt Requests this model takes in one Step; `u32::MAX`
    /// when it packs whatever the owner hands it.
    fn set_eviction(&mut self, lru: bool) {
        if let Some(native) = self.native.as_mut() { native.set_eviction(lru) }
    }
    fn prompt_batch(&self) -> u32 {
        self.native.as_ref().map_or(u32::MAX, |n| n.prompt_batch())
    }
    fn prefill_quantum(&mut self, requested: u32, _initial: u32, work: &[Work]) -> Result<u32> {
        // One row budget belongs to the entire Step. Decode consumes one row
        // per Request; divide the remaining rows among the prompt Requests.
        // The runtime's own bound on a round's prompt rows comes first: a
        // round advances a Request by the quantum, so it must be what the
        // round consumes.
        let rows = self.bounds.map(|b| b.prefill_quantum).unwrap_or(0)
            .min(self.native.as_ref().map_or(u32::MAX, |n| n.round_rows()));
        let prompts = work.iter().filter(|w| w.position < w.count).count() as u32;
        let decodes = work.len() as u32 - prompts;
        let available = rows.checked_sub(decodes).ok_or(Error::Invalid)?;
        let quantum = if prompts == 0 { available } else { available / prompts };
        // A model may take fewer of each Request's prompt tokens a round
        // than the rows divide to (one a Request in a slot window).
        let quantum = quantum.min(self.native.as_ref().map_or(u32::MAX, |n| n.prompt_rows()));
        #[cfg(all(feature="kernel",target_os="none",not(test)))]
        {
            use crate::log::{put,put_hex};
            let mut line=[0u8;256];let mut at=put(&mut line,0,b"ROLE_ENGINE_QUANTUM rows=");
            at=put_hex(&mut line,at,u64::from(rows));
            at=put(&mut line,at,b" prompts=");at=put_hex(&mut line,at,u64::from(prompts));
            at=put(&mut line,at,b" decodes=");at=put_hex(&mut line,at,u64::from(decodes));
            at=put(&mut line,at,b" q=");at=put_hex(&mut line,at,u64::from(quantum));
            at=put(&mut line,at,b" req=");at=put_hex(&mut line,at,u64::from(requested));
            at=put(&mut line,at,b" bounds=");at=put_hex(&mut line,at,u64::from(self.bounds.map(|b| b.prefill_quantum).unwrap_or(0)));
            at=put(&mut line,at,b" rr=");at=put_hex(&mut line,at,u64::from(self.native.as_ref().map_or(u32::MAX, |n| n.round_rows())));
            at=put(&mut line,at,b"\n");unsafe { crate::log::write_bytes(&line[..at]) };
        }
        if requested == 0 || quantum == 0 { return Err(Error::Invalid); }
        self.quantum = requested.min(quantum);
        Ok(self.quantum)
    }
    fn submit_batch(&mut self, phase: Phase, work: &[Work], output: &mut [u32]) -> Result<bool> {
        // Use the bound native compiler/Channel and the one asynchronous Step.
        if self.native.is_none() {
            self.run_batch(phase, work, output)?;
            return Ok(true);
        }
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
        self.native
            .as_ref()
            .map_or(-1, |native| native.queue_id() as i32)
    }
    fn device_busy_ns(&self) -> u64 {
        self.device_busy_ns
    }
    fn dynamic_prefix(&self)->bool{self.prefix.enabled()}
    fn preferred_prefix_tokens(&self,position:u32,maximum:u32)->Result<Option<u32>>{
        match self.native.as_ref(){Some(native)=>native.preferred_prefix_tokens(position,maximum),None=>Ok(Some(maximum))}
    }
    fn prefix_host_bytes(&self)->u64{self.prefix.bytes()}
    fn set_prefix_budget(&mut self,bytes:u64){self.prefix.budget(bytes);}
    fn start_prefix_publish(&mut self,w:Work,scope:u64)->Result<PrefixPublish>{
        let ticket=self.serial.checked_add(1).ok_or(Error::Capacity)?;
        let native=match self.native.as_ref(){
            Some(native)=>native,
            None=>{
                #[cfg(all(feature="kernel",target_os="none",not(test)))]
                {
                    use crate::log::{put,put_hex};
                    let mut line=[0u8;96];let mut at=put(&mut line,0,b"ROLE_ENGINE_PUBLISH_NONATIVE ticket=");
                    at=put_hex(&mut line,at,ticket);at=put(&mut line,at,b"\n");
                    unsafe { crate::log::write_bytes(&line[..at]) };
                }
                return Err(Error::State);
            }
        };
        let result=match self.prefix.start_save(native,w,scope,ticket){
            Ok(result)=>result,Err(Error::Capacity)=>PrefixPublish::Skipped,Err(error)=>return Err(error),
        };
        if matches!(result,PrefixPublish::Pending(_)){self.serial=ticket;}Ok(result)
    }
    fn poll_prefix_publish(&mut self,ticket:u64)->Result<PrefixPublish>{self.prefix.poll_save(ticket)}
    fn cancel_prefix_publish(&mut self,ticket:u64)->Result<()>{self.prefix.cancel(ticket)}
    fn invalidate_prefix(&mut self)->Result<()>{self.prefix.invalidate()}
    fn prefix_publications(&self)->u64{0}
    fn prefix_restore_serializes_steps(&self)->bool{self.prefix.enabled()||!self.publishes_prefix}
    fn cancel_prefix_restore(&mut self,ticket:u64)->Result<()>{self.prefix.cancel(ticket)}
    fn start_prefix_restore(&mut self,w:Work,prompt:&[u32],scope:u64)->Result<PrefixRestore>{
        let ticket=self.serial.checked_add(1).ok_or(Error::Capacity)?;
        let result=self.prefix.start_restore(w,prompt,scope,ticket)?;
        if matches!(result,PrefixRestore::Pending(_)){self.serial=ticket;}Ok(result)
    }
    fn poll_prefix_restore(&mut self,ticket:u64)->Result<PrefixRestore>{self.prefix.poll_restore(ticket)}
    fn prefix(&mut self, _op: PrefixOp, _w: Work) -> Result<()> {
        Ok(())
    }
    fn post_placement(&mut self,resident:bool)->Result<u64>{self.post_placement(resident)}
    fn poll_placement(&mut self,ticket:u64)->Result<bool>{self.poll_placement(ticket)}
    fn unload(&mut self) -> Result<()> {
        self.prefix.invalidate()?;
        self.release_model()?;
        self.image_key = 0;
        self.bounds = None;
        self.identity = None;
        Ok(())
    }
}
fn prefix_restore_receipt(
    status: i32,
    r: memory::prefix::snapshot::Receipt,
) -> Result<PrefixRestore> {
    match status {
        2 => Ok(PrefixRestore::Miss),
        0 if r.ticket != 0 => Ok(PrefixRestore::Pending(r.ticket)),
        1 if r.consumed != 0 => Ok(PrefixRestore::Restored(PrefixReceipt {
            consumed: r.consumed,
            source: match r.tier {
                0 => PrefixSource::Ram,
                1 => PrefixSource::Vram,
                2 => PrefixSource::Disk,
                _ => return Err(Error::Engine),
            },
        })),
        _ => Err(Error::Engine),
    }
}
/// Instance-lifetime registry, serialized by the model owner.
pub(crate) mod registry;
pub(crate) mod loading;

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
pub unsafe fn instance_by_id(id: u64) -> crate::Result<&'static mut crate::Instance<ModelGpu<'static>>> {
    registry::get(id)
}

/// Sum the free host/device request memory of every live Instance.
pub unsafe fn request_memory_headroom() -> [u64; 2] {
    let mut total = [0u64; 2];
    let mut after = 0;
    loop {
        let info = match registry::next(after) {
            Ok(Some(v)) => v,
            Ok(None) => break,
            Err(_) => break,
        };
        let Ok(s) = registry::get(info.id) else {
            after = info.id;
            continue;
        };
        let free = s.request_memory_headroom();
        total[0] += free[0];
        total[1] += free[1];
        after = info.id;
    }
    total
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
    create_from_image_kind(header,name,weights,policy,false)
}
unsafe fn create_from_image_kind(
    header:Header<'_>,name:&[u8],weights:u64,policy:Policy,copy:bool,
) -> Result<u64> {
    let mut image = match header {
        Header::Native(envelope) => Image::declared(envelope, weights, true)?,
        Header::Graph(header) => Image::from_header(header, weights, false)?,
    }
    .named(name)?;
    let identity = image.identity();
    image.validate(identity)?;
    let prepare = move |engine:&mut ModelGpu<'static>| {
        // The typed engine holds the Image it was loaded from, and no context.
        engine.load(&image)?;
        Ok((identity.layout, image))
    };
    if copy { registry::copy_instance(identity.layout,policy,prepare) }
    else { registry::prepare(identity.layout,policy,prepare) }
}
/// Queue a checked architecture-data plan for the current owner-selected Work.
/// # Safety
/// Same frozen-input and lifetime obligations as ModelGpu::queue_round.
pub unsafe fn prepare_model_round(
    id: u64,
    round: crate::model::runtime::Round<'_, 'static>,
) -> Result<()> {
    registry::get(id)?.queue_model_round(round)
}
/// The Instance's borrowed, NUL-terminated model name: retained by the
/// logical registry entry even while its backend is unloaded. Retirement is
/// the final boundary.
pub unsafe fn instance_model_name(id: u64) -> Result<*const core::ffi::c_char> {
    registry::model_name(id)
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
    while *p.add(bytes) != 0 && bytes < 256 { bytes += 1; }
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
/// The key of the Image the Instance loaded.
pub unsafe fn instance_image_key(id: u64) -> Result<u64> {
    registry::image_key(id)
}
/// A native Image carries no text component, so there is none to return.
pub unsafe fn instance_text(id: u64) -> Result<*mut core::ffi::c_void> {
    registry::get(id)?;
    Ok(core::ptr::null_mut())
}
/// A native Image reports no profile: `None` for a registered Instance.
pub unsafe fn instance_profile(id: u64) -> Result<Option<u64>> {
    match registry::get(id) {
        Ok(_) => Ok(None),
        Err(e) => Err(e),
    }
}
/// Read-only physical inventory; never publish a half-mapped placement. A
/// native Image reports no storage list.
pub unsafe fn instance_storage(id: u64) -> Result<Option<u64>> {
    match registry::get(id) {
        Ok(s) if !matches!(s.state(), InstanceState::Ready | InstanceState::Retained) => {
            Err(Error::State)
        }
        Ok(_) => Ok(None),
        Err(e) => Err(e),
    }
}
/// How long the owner may hold a lone ready prompt so prompts that arrive
/// together are read together (0: post at once).
pub unsafe fn instance_gather_ns(id: u64) -> u64 {
    match registry::get(id) {
        Ok(s) => s.engine.gather_ns,
        Err(_) => 0,
    }
}
/// Whether the Instance's gather window has passed for `ready` at `now`.
pub unsafe fn instance_gather_ready(id: u64, ready: &ReadyWork, now: u64) -> Result<bool> {
    let s = registry::get(id)?;
    let window = s.engine.gather_ns;
    Ok(s.gather_ready(*ready, window, now))
}
/// The Instance's native device queue id, or -1.
pub unsafe fn instance_channel(id: u64) -> i32 {
    match registry::get(id) {
        Ok(s) => <Gpu as Engine>::channel(&s.engine),
        Err(_) => -1,
    }
}
/// Routed, CPU and moved layer counts; a native Image runs every node where
/// it was placed, so all three stay zero.
pub unsafe fn instance_layer_routes(id: u64) -> Result<[u64; 3]> {
    registry::get(id)?;
    Ok([0; 3])
}
/// The policy table a native Image exposes: none, because the table was the
/// C ABI's shape and the policy is a Rust enum here.
pub unsafe fn instance_policy(id: u64) -> Result<Option<u64>> {
    match registry::get(id) {
        Ok(_) => Ok(None),
        Err(e) => Err(e),
    }
}
/// The policy's NUL-terminated name.
pub unsafe fn instance_policy_name(id: u64) -> Result<*const core::ffi::c_char> {
    Ok(registry::get(id)?.policy().name().as_ptr())
}
/// Policy knobs are not settable through a table: the policy is a Rust enum.
pub unsafe fn instance_policy_knob(id: u64) -> Result<()> {
    registry::get(id)?;
    Ok(())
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
/// Admit one request into the Instance and return its handle.
///
/// # Safety
/// `prompt` must hold `n` live tokens for this call.
pub unsafe fn admit_for(
    instance: u64,
    session: u64,
    id: u32,
    prompt: &[u32],
    budget: u32,
    now: u64,
) -> Result<Handle> {
    let s = registry::get(instance)?;
    if prompt.is_empty() {
        return Err(Error::Invalid);
    }
    let queue = s.queue();
    crate::engine::owner_loop::admit(s, session, id, prompt, budget, &queue, now)
}
/// Caller holds the Instance owner lock for this entire transaction. Existing
/// requests keep running between transactions; a single HTTP batch is admitted
/// before the next GPU advance, matching the reference engine's batch envelope.
pub unsafe fn admission_capacity_for(instance: u64) -> u32 {
    registry::get(instance)
        .map(|s| s.admission_capacity() as u32)
        .unwrap_or(0)
}
/// Admit `submissions` as one transaction into `handles`, withdrawing the
/// earlier ones if any fails. Returns how many were admitted.
///
/// # Safety
/// Each submission's `prompt` must hold `count` live tokens for this call.
pub unsafe fn admit_batch_for(
    instance: u64,
    session: u64,
    submissions: &[Submission],
    handles: &mut [Handle],
    now: u64,
) -> Result<usize> {
    let s = registry::get(instance)?;
    if submissions.is_empty() || handles.len() < submissions.len() {
        return Err(Error::Invalid);
    }
    if submissions.len() > s.admission_capacity() {
        return Err(Error::Invalid);
    }
    if submissions.len() > s.available_admissions() {
        return Err(Error::Capacity);
    }
    let mut admitted = 0;
    for item in submissions {
        if item.count == 0 || item.prompt.is_null() {
            withdraw(s, session, &handles[..admitted])?;
            return Err(Error::Invalid);
        }
        let prompt = core::slice::from_raw_parts(item.prompt, item.count as usize);
        match s.admit(
            Admission {
                session,
                sharing_scope: 1,
                request: item.id,
                output: item.budget,
                first_deadline: now.saturating_add(1_000_000_000),
                token_interval: 50_000_000,
            },
            prompt,
        ) {
            Ok(handle) => {
                handles[admitted] = handle;
                admitted += 1;
            }
            Err(e) => {
                withdraw(s, session, &handles[..admitted])?;
                return Err(e);
            }
        }
    }
    Ok(admitted)
}
/// Withdraw every handle a failed admission batch had already accepted.
unsafe fn withdraw(s: &mut Instance<Gpu>, session: u64, accepted: &[Handle]) -> Result<()> {
    for handle in accepted {
        s.withdraw_admission(session, *handle)
            .map_err(|_| Error::Engine)?;
    }
    Ok(())
}
/// Advance the Instance's Step and write its events in order into `out`,
/// returning how many.
pub unsafe fn advance_for(instance: u64, out: &mut [Event]) -> Result<usize> {
    let s = registry::get(instance)?;
    let (storage, capacity) = s.event_storage();
    // The Object-backed event interval is disjoint from Instance metadata and
    // Request/Work/Task intervals and retained through this serialized call.
    let events = core::slice::from_raw_parts_mut(storage, capacity);
    let n = s.advance(events)?;
    write_events(events, n, out)
}
/// Publish one step without waiting: whether it was submitted.
pub unsafe fn submit_for(instance: u64) -> Result<bool> {
    registry::get(instance)?.submit_step()
}
/// Whether a posted Step has not fenced yet.
pub unsafe fn in_flight_for(instance: u64) -> Result<bool> {
    Ok(registry::get(instance)?.step_in_flight())
}
/// Observe once and write the events that completed into `out`, returning how
/// many; zero while the Step is pending.
pub unsafe fn poll_for(instance: u64, out: &mut [Event]) -> Result<usize> {
    let s = registry::get(instance)?;
    let (storage, capacity) = s.event_storage();
    // Same Object-backed interval as `advance_for`.
    let events = core::slice::from_raw_parts_mut(storage, capacity);
    let Some(n) = s.poll_step(events)? else {
        return Ok(0);
    };
    write_events(events, n, out)
}
/// Copy the first `n` finished events out of an observation, and report `n`.
/// Every event in that window is `Some`, so a missing one means the count and
/// the window disagree and nothing is written.
fn write_events(events: &[Option<Event>], n: usize, out: &mut [Event]) -> Result<usize> {
    if n > out.len() || events[..n].iter().any(Option::is_none) {
        return Err(Error::Invalid);
    }
    for (at, event) in events[..n].iter().enumerate() {
        out[at] = event.expect("checked above");
    }
    Ok(n)
}
/// Set the Instance's next Step bounds.
pub unsafe fn step_budget_for(
    instance: u64,
    tokens: u32,
    prefill: u32,
    decode: u32,
) -> Result<()> {
    let s = registry::get(instance)?;
    s.configure_step_budget(StepBudget {
        prefill_tokens: tokens,
        prefill_batch: prefill as usize,
        decode_batch: decode as usize,
    })
}
/// The Instance's ready prompt and decode counts.
pub unsafe fn ready_work_for(instance: u64) -> Result<ReadyWork> {
    Ok(registry::get(instance)?.ready_work())
}
/// Cancel request `h` of `session` on this Instance.
pub unsafe fn cancel_for(instance: u64, session: u64, h: Handle) -> Result<()> {
    registry::get(instance)?.cancel(session, h)
}
/// Acknowledge one event of `h` at `now`.
pub unsafe fn ack_for(instance: u64, session: u64, h: Handle, now: u64) -> Result<()> {
    registry::get(instance)?.acknowledge(session, h, now)
}
/// The Instance's stable accounting snapshot.
pub unsafe fn stats_for(instance: u64) -> Result<Accounting> {
    Ok(registry::get(instance)?.accounting())
}
/// Stop admitting and drain; success when already quiescing, drained or
/// retained.
pub unsafe fn quiesce_for(instance: u64) -> Result<()> {
    let s = registry::get(instance)?;
    if matches!(
        s.state(),
        InstanceState::Quiescing | InstanceState::Drained | InstanceState::Retained
    ) {
        return Ok(());
    }
    s.quiesce()
}
/// Whether the placement Step completed; false while pending.
pub unsafe fn placement_poll_for(instance: u64) -> Result<bool> {
    registry::get(instance)?.poll_placement()
}
/// Reload the validated Image of a fully retired Instance.
pub unsafe fn reload_for(instance: u64) -> Result<()> {
    registry::get(instance)?.reload()
}
/// State, queued and running; separate from the stable accounting snapshot.
pub unsafe fn management_for(instance: u64) -> Result<[u64; 3]> {
    let s = registry::get(instance)?;
    let (queued, running) = s.request_counts();
    Ok([registry::state_code(s.state()), queued, running])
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
    s.retire()
}
/// Enable the prefix layout at these sizes and addresses.
pub unsafe fn prefix_layout_for(
    instance: u64,
    enabled: bool,
    tokens: u32,
    max_prompt: u32,
    host: u64,
    device: u64,
) -> Result<()> {
    registry::get(instance)?.configure_prefix_layout(enabled, tokens, max_prompt, host, device)
}
/// Flush the Instance's cached prefixes.
pub unsafe fn prefix_flush_for(instance: u64) -> Result<()> {
    registry::get(instance)?.flush_prefix()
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
/// Prefix statistics and the three source counts.
pub unsafe fn prefix_stats_for(instance: u64) -> Result<(PrefixStats, [u64; 3])> {
    let s = registry::get(instance)?;
    Ok((s.prefix_stats(), s.prefix_sources()))
}
/// Prefix statistics, or `None` for an Instance that is not registered.
pub unsafe fn prefix_stats_of(instance: u64) -> Option<PrefixStats> {
    registry::get(instance).ok().map(|s| s.prefix_stats())
}

/// One catalogue source as the control plane reports it: the token a copy
/// request names (`slot + 1`), the device carrying the Image, and the bytes
/// the Image declares. The boot publishes these as it enumerates, so the
/// serving pass answers `GET /modelos/control/native-images` without holding
/// the catalogue, which lives behind the boot's own system pointer.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SourceRow { pub slot: u64, pub device: u64, pub bytes: u64 }

pub const SOURCE_ROWS: usize = 8;
static mut SOURCES: [SourceRow; SOURCE_ROWS] = [SourceRow { slot: 0, device: 0, bytes: 0 }; SOURCE_ROWS];
static mut SOURCE_COUNT: usize = 0;

/// Record one enumerated source. Called once per Image, in catalogue order.
pub unsafe fn publish_source(slot: u64, device: u64, bytes: u64) {
    let at = SOURCE_COUNT;
    if at >= SOURCE_ROWS { return }
    SOURCES[at] = SourceRow { slot, device, bytes };
    SOURCE_COUNT = at + 1;
}

/// The sources enumerated so far, in catalogue order.
pub fn sources() -> &'static [SourceRow] {
    unsafe { core::slice::from_raw_parts((&raw const SOURCES).cast::<SourceRow>(), SOURCE_COUNT) }
}

/// Existing Instance lifecycle commands, serialized by the serving owner.
#[derive(Clone,Copy)]
pub enum Management{State,Park,Activate,FlushPrefix}
/// Issue or inspect a placement operation. Success reports its CURRENT state;
/// accepting a command never reports an outstanding MMU/disk copy as complete.
pub fn manage(id:u64,action:Management)->Result<registry::Info>{unsafe{
    let instance=registry::get(id)?;
    match action{
        Management::State=>(),
        Management::FlushPrefix=>instance.flush_prefix()?,
        Management::Park=>match instance.state(){
            InstanceState::Ready=>{
                if instance.accounting().live!=0||instance.step_in_flight(){return Err(Error::State)}
                instance.quiesce()?;instance.park()?;
            },
            InstanceState::Drained=>instance.park()?,
            InstanceState::Parking|InstanceState::Retained=>(),
            _=>return Err(Error::State),
        },
        Management::Activate=>match instance.state(){
            InstanceState::Retained=>instance.activate()?,
            InstanceState::Restoring|InstanceState::Ready=>(),
            // An unloaded Instance keeps its entry, as the C's single
            // service did: its `0` state is "unloaded", not "gone", and the
            // scene reads that row before it loads again. `activate`
            // reloads it and posts the same resident placement a parked
            // model uses.
            InstanceState::Retired=>instance.activate()?,
            _=>return Err(Error::State),
        },
    }
    Ok(registry::Info{id,image:registry::image_key(id)?,state:registry::state_code(instance.state()),live:instance.accounting().live,copy:registry::is_copy(id)})
}}

#[cfg(test)]
#[path = "budget_tests.rs"]
mod budget_tests;
