// SPDX-License-Identifier: MIT
//! Serialized Instance ports over the one runtime registry.
use crate::{image, memory, objects::*};
fn checked(status: i32) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(Error::Engine)
    }
}
#[path = "gpu-step/step.rs"]
pub(crate) mod gpu_step;
/// The step engine a registered Instance drives.
pub use gpu_step::Gpu as ModelGpu;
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
        self.format = image.format() as u32;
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
    fn prefill_quantum(&mut self, requested: u32, _initial: u32, _work: &[Work]) -> Result<u32> {
        // The Image declares its own row bound; a caller may narrow it but
        // never widen it past what the Image says one Step may hold.
        let rows = self.bounds.map(|b| b.prefill_quantum).unwrap_or(0);
        if requested == 0 || rows == 0 {
            return Err(Error::Invalid);
        }
        self.quantum = requested.min(rows);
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
            .map_or(-1, |native| native.queue_id as i32)
    }
    fn start_prefix_publish(&mut self, _w: Work, _scope: u64) -> Result<PrefixPublish> {
        // A private-KV Input publishes no shared prefix: the C answered
        // `Skipped` for exactly this case, and a typed engine is that case.
        Ok(PrefixPublish::Skipped)
    }
    fn invalidate_prefix(&mut self) -> Result<()> {
        Ok(())
    }
    fn prefix_publications(&self) -> u64 {
        0
    }
    fn prefix_restore_serializes_steps(&self) -> bool {
        self.format == image::ImageFormat::Graph as u32
    }
    fn cancel_prefix_restore(&mut self, _ticket: u64) -> Result<()> {
        Ok(())
    }
    fn start_prefix_restore(
        &mut self,
        _w: Work,
        _prompt: &[u32],
        _scope: u64,
    ) -> Result<PrefixRestore> {
        Ok(PrefixRestore::Miss)
    }
    fn poll_prefix_restore(&mut self, _ticket: u64) -> Result<PrefixRestore> {
        Ok(PrefixRestore::Miss)
    }
    fn prefix(&mut self, _op: PrefixOp, _w: Work) -> Result<()> {
        Ok(())
    }
    fn unload(&mut self) -> Result<()> {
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
#[path = "registry/registry.rs"]
/// Instance-lifetime registry, serialized by the model owner.
pub mod registry;

/// `mos_request_memory_headroom`: sum free host/device request memory over
/// live Instances into `out[0..2]`; 0 or an errno.
pub unsafe extern "C" fn mos_request_memory_headroom(out: *mut u64) -> i32 {
    if out.is_null() {
        return -22;
    }
    let mut total = [0u64; 2];
    let mut after = 0;
    loop {
        let info = match registry::next(after) {
            Ok(Some(v)) => v,
            Ok(None) => break,
            Err(e) => return errno::<()>(Err(e)),
        };
        let s = match registry::get(info.id) {
            Ok(s) => s,
            Err(e) => return errno::<()>(Err(e)),
        };
        let free = s.request_memory_headroom();
        total[0] += free[0];
        total[1] += free[1];
        after = info.id;
    }
    core::ptr::copy_nonoverlapping(total.as_ptr(), out, 2);
    0
}
/// Create an Instance from the Image alone: no C context, no source copy.
///
/// The boot knows three things about the Image - its header, its directory
/// and the bytes its weights occupy - and those are every word the envelope,
/// the identity and the name need. `weights` is what the model's weights
/// occupy in each tier; a caller that has parsed the model knows it.
///
/// # Safety
/// `directory` must be the Image directory the header locates, live for this
/// call; the envelope and name are copied out of it.
pub unsafe fn create_from_image(
    header: &crate::image::Envelope,
    name: &[u8],
    weights: u64,
    policy: Policy,
) -> Result<u64> {
    let mut image = Image::native(header, weights)?.named(name)?;
    let identity = image.identity();
    image.validate(identity)?;
    registry::prepare(identity.layout, policy, move |engine| {
        // The typed engine holds the Image it was loaded from, and no context.
        engine.load(&image)?;
        Ok((identity.layout, image))
    })
}
/// Deliver fenced model resources to the SAME Image Instance registered by boot.
/// No second Instance or metadata-only readiness is created. Failure returns
/// Binding unchanged so the caller retains its actual channel/mapping owners.
/// # Safety
/// This is called only by the serialized boot/model owner. Binding's retained
/// resources and the exact Step proof remain valid through retirement/recovery.
pub unsafe fn bind_image_activation(
    id: u64,
    binding: crate::engine::model::Binding<'static>,
    step: &dyn ActivationStep,
) -> core::result::Result<(), (Error, crate::engine::model::Binding<'static>)> {
    match registry::get(id) {
        Ok(instance) => instance.bind_model_activation(binding, step),
        Err(error) => Err((error, binding)),
    }
}
/// Queue a checked architecture-data plan for the current owner-selected Work.
/// # Safety
/// Same frozen-input and lifetime obligations as ModelGpu::queue_round.
pub unsafe fn prepare_model_round(
    id: u64,
    round: crate::engine::model::Round<'static>,
) -> Result<()> {
    registry::get(id)?.queue_model_round(round)
}
/// Owner-thread borrowed name, retained by the logical registry Instance even
/// while its backend/context is unloaded. Destroy is the final boundary.
pub unsafe extern "C" fn mos_instance_model_name(id: u64) -> *const core::ffi::c_char {
    registry::model_name(id).unwrap_or(core::ptr::null())
}
/// `mos_instance_image_key`: the key of the Image the Instance loaded, or 0.
pub unsafe extern "C" fn mos_instance_image_key(id: u64) -> u64 {
    registry::image_key(id).unwrap_or(0)
}
/// `mos_instance_text`: null; a native Image carries no text component.
pub unsafe extern "C" fn mos_instance_text(id: u64) -> *mut core::ffi::c_void {
    // Only a Graph Image carries a text component; a native engine has none.
    let _ = id;
    core::ptr::null_mut()
}
/// `mos_instance_profile`: -95 for a registered Instance; a native Image
/// reports no profile.
pub unsafe extern "C" fn mos_instance_profile(id: u64, op: u32, out: *mut u64) -> i32 {
    // A native Image has no profile to report.
    let _ = (op, out);
    match registry::get(id) {
        Ok(_) => -95,
        Err(e) => errno::<()>(Err(e)),
    }
}
/// Read-only physical inventory; never publish a half-mapped placement.
pub unsafe extern "C" fn mos_instance_storage(id: u64, out: *mut u64) -> i32 {
    if out.is_null() {
        return -22;
    }
    match registry::get(id) {
        Ok(s) if !matches!(s.state(), InstanceState::Ready | InstanceState::Retained) => -16,
        Ok(_) => -95,
        Err(e) => errno::<()>(Err(e)),
    }
}
/// How long the owner may hold a lone ready prompt so prompts that arrive together are read together (0: post at once).
pub unsafe extern "C" fn mos_instance_gather_ns(id: u64) -> u64 {
    match registry::get(id) {
        Ok(s) => s.engine.gather_ns,
        Err(_) => 0,
    }
}
/// `mos_instance_gather_ready`: 1 when the Instance's gather window has
/// passed for `ready` at `now`, else 0.
pub unsafe extern "C" fn mos_instance_gather_ready(
    id: u64,
    ready: *const ReadyWork,
    now: u64,
) -> i32 {
    if ready.is_null() {
        return -22;
    }
    match registry::get(id) {
        Ok(s) => {
            let window = s.engine.gather_ns;
            s.gather_ready(ready.read(), window, now) as i32
        }
        Err(e) => errno::<()>(Err(e)),
    }
}
/// `mos_instance_channel`: the Instance's native device queue id, or -1.
pub unsafe extern "C" fn mos_instance_channel(id: u64) -> i32 {
    match registry::get(id) {
        Ok(s) => <Gpu as Engine>::channel(&s.engine),
        Err(_) => -1,
    }
}
/// `mos_instance_layer_routes`: 0 routed layers; a native Image runs every
/// node where it was placed.
pub unsafe extern "C" fn mos_instance_layer_routes(
    id: u64,
    routed: *mut u64,
    cpu: *mut u64,
    n: u32,
    moves: *mut u64,
) -> i32 {
    // A native Image routes no layer: every node runs where it was placed.
    if routed.is_null() || cpu.is_null() || moves.is_null() {
        return -22;
    }
    let _ = n;
    match registry::get(id) {
        Ok(_) => 0,
        Err(e) => errno::<()>(Err(e)),
    }
}
/// `mos_instance_policy`: -95; the C policy-table ABI is unsupported.
pub unsafe extern "C" fn mos_instance_policy(id: u64, kind: u32) -> i32 {
    let _ = kind;
    match registry::get(id) {
        Ok(_) => -95,
        Err(e) => errno::<()>(Err(e)),
    }
}
/// `mos_instance_policy_get`: -95; the C policy-table ABI is unsupported.
pub unsafe extern "C" fn mos_instance_policy_get(id: u64, out: *mut u64, count: u32) -> i32 {
    if out.is_null() {
        return -22;
    }
    let _ = count;
    match registry::get(id) {
        Ok(_) => -95,
        Err(e) => errno::<()>(Err(e)),
    }
}
/// `mos_instance_policy_name`: the policy's NUL-terminated name, or null.
pub unsafe extern "C" fn mos_instance_policy_name(id: u64) -> *const core::ffi::c_char {
    // The policy is a Rust enum, so its name is a Rust answer; the C string
    // table it used to come from is gone with the C.
    match registry::get(id) {
        Ok(s) => s.policy().name().as_ptr(),
        Err(_) => core::ptr::null(),
    }
}
/// `mos_instance_policy_knob`: -95; policy knobs are not settable through
/// this ABI.
pub unsafe extern "C" fn mos_instance_policy_knob(id: u64, knob: u32, value: u64) -> i32 {
    let _ = (knob, value);
    match registry::get(id) {
        Ok(_) => -95,
        Err(e) => errno::<()>(Err(e)),
    }
}
/// `mos_instance_is_native`: whether the Instance's Image is native.
pub unsafe extern "C" fn mos_instance_is_native(id: u64) -> bool {
    matches!(
        registry::image_format(id),
        Ok(crate::image::ImageFormat::Native)
    )
}
/// `mos_instance_next`: write the Instance after `after` and return 1, or 0
/// at the end of the registry.
pub unsafe extern "C" fn mos_instance_next(after: u64, out: *mut registry::Info) -> i32 {
    if out.is_null() {
        return -22;
    }
    match registry::next(after) {
        Ok(Some(info)) => {
            out.write(info);
            1
        }
        Ok(None) => 0,
        Err(e) => errno::<()>(Err(e)),
    }
}
/// `mos_instance_destroy`: destroy the retired Instance `id` and its entry.
pub unsafe extern "C" fn mos_instance_destroy(id: u64) -> i32 {
    match registry::destroy(id) {
        Ok(()) => 0,
        Err(e) => errno::<()>(Err(e)),
    }
}
fn errno<T>(r: Result<T>) -> i32 {
    match r {
        Ok(_) => 0,
        Err(Error::Capacity) => -28,
        Err(Error::Stale) => -116,
        Err(Error::Invalid) => -22,
        Err(Error::State) => -16,
        Err(_) => -5,
    }
}
/// `mos_admit_for`: admit one request into the Instance and write its handle.
pub unsafe extern "C" fn mos_admit_for(
    instance: u64,
    session: u64,
    id: u32,
    prompt: *const u32,
    n: u32,
    budget: u32,
    now: u64,
    h: *mut Handle,
) -> i32 {
    let s = match registry::get(instance) {
        Ok(s) => s,
        Err(e) => return errno::<()>(Err(e)),
    };
    if n == 0 || prompt.is_null() || h.is_null() {
        return -22;
    }
    let queue = s.queue();
    match crate::engine::sched::admit(
        s,
        session,
        id,
        core::slice::from_raw_parts(prompt, n as usize),
        budget,
        &queue,
        now,
    ) {
        Ok(handle) => {
            h.write(handle);
            0
        }
        Err(e) => errno::<()>(Err(e)),
    }
}
/// One entry of an admission batch: prompt tokens and its output budget.
#[repr(C)]
pub struct Submission {
    prompt: *const u32,
    id: u32,
    count: u32,
    budget: u32,
}
/// Caller holds the Instance owner lock for this entire transaction. Existing
/// requests keep running between transactions; a single HTTP batch is admitted
/// before the next GPU advance, matching the reference engine's batch envelope.
pub unsafe extern "C" fn mos_admission_capacity_for(instance: u64) -> u32 {
    registry::get(instance)
        .map(|s| s.admission_capacity() as u32)
        .unwrap_or(0)
}
/// `mos_admit_batch_for`: admit `count` submissions as one transaction,
/// withdrawing the earlier ones if any fails.
pub unsafe extern "C" fn mos_admit_batch_for(
    instance: u64,
    session: u64,
    count: u32,
    submissions: *const Submission,
    now: u64,
    handles: *mut Handle,
) -> i32 {
    let s = match registry::get(instance) {
        Ok(s) => s,
        Err(e) => return errno::<()>(Err(e)),
    };
    if count == 0 || submissions.is_null() || handles.is_null() {
        return -22;
    }
    if count as usize > s.admission_capacity() {
        return -90;
    }
    if count as usize > s.available_admissions() {
        return -28;
    }
    for index in 0..count as usize {
        let item = &*submissions.add(index);
        let status = if item.count == 0 || item.prompt.is_null() {
            -22
        } else {
            match s.admit(
                Admission {
                    session,
                    sharing_scope: 1,
                    request: item.id,
                    output: item.budget,
                    first_deadline: now.saturating_add(1_000_000_000),
                    token_interval: 50_000_000,
                },
                core::slice::from_raw_parts(item.prompt, item.count as usize),
            ) {
                Ok(handle) => {
                    handles.add(index).write(handle);
                    0
                }
                Err(e) => errno::<()>(Err(e)),
            }
        };
        if status != 0 {
            let mut failed = false;
            for previous in 0..index {
                failed |= s
                    .withdraw_admission(session, *handles.add(previous))
                    .is_err();
            }
            return if failed { -5 } else { status };
        }
    }
    0
}
/// `mos_advance_for`: advance the Instance's Step and write its events in
/// order; returns how many were written.
pub unsafe extern "C" fn mos_advance_for(instance: u64, out: *mut Event) -> i32 {
    let s = match registry::get(instance) {
        Ok(s) => s,
        Err(e) => return errno::<()>(Err(e)),
    };
    if out.is_null() {
        return -22;
    }
    let (storage, capacity) = s.event_storage();
    // The Object-backed event interval is disjoint from Instance metadata and
    // Request/Work/Task intervals and retained through this serialized call.
    let events = core::slice::from_raw_parts_mut(storage, capacity);
    match s.advance(events) {
        Ok(0) => 0,
        Ok(1) => {
            out.write(events[0].unwrap());
            1
        }
        Ok(n) => {
            for (i, event) in events[..n].iter().enumerate() {
                out.add(i).write(event.unwrap());
            }
            n as i32
        }
        Err(e) => errno::<()>(Err(e)),
    }
}
/// `mos_submit_for`: publish one step without waiting; 1 submitted, 0 idle.
#[no_mangle]
pub unsafe extern "C" fn mos_submit_for(instance: u64) -> i32 {
    let s = match registry::get(instance) {
        Ok(s) => s,
        Err(e) => return errno::<()>(Err(e)),
    };
    match s.submit_step() {
        Ok(active) => active as i32,
        Err(e) => errno::<()>(Err(e)),
    }
}
/// `mos_in_flight_for`: 1 while a posted Step has not fenced, else 0.
pub unsafe extern "C" fn mos_in_flight_for(instance: u64) -> i32 {
    let s = match registry::get(instance) {
        Ok(s) => s,
        Err(e) => return errno::<()>(Err(e)),
    };
    s.step_in_flight() as i32
}
/// `mos_poll_for`: observe once; 0 while pending, else the event count.
#[no_mangle]
pub unsafe extern "C" fn mos_poll_for(instance: u64, out: *mut Event) -> i32 {
    let s = match registry::get(instance) {
        Ok(s) => s,
        Err(e) => return errno::<()>(Err(e)),
    };
    if out.is_null() {
        return -22;
    }
    let (storage, capacity) = s.event_storage();
    // The Object-backed event interval is disjoint from Instance metadata and
    // Request/Work/Task intervals and retained through this serialized call.
    let events = core::slice::from_raw_parts_mut(storage, capacity);
    match s.poll_step(events) {
        Ok(Some(n)) => {
            for (i, event) in events[..n].iter().enumerate() {
                out.add(i).write(event.unwrap());
            }
            n as i32
        }
        Ok(None) => 0,
        Err(e) => errno::<()>(Err(e)),
    }
}
/// `mos_step_budget_for`: set the Instance's next Step bounds.
pub unsafe extern "C" fn mos_step_budget_for(
    instance: u64,
    tokens: u32,
    prefill: u32,
    decode: u32,
) -> i32 {
    let s = match registry::get(instance) {
        Ok(s) => s,
        Err(e) => return errno::<()>(Err(e)),
    };
    errno(s.configure_step_budget(StepBudget {
        prefill_tokens: tokens,
        prefill_batch: prefill as usize,
        decode_batch: decode as usize,
    }))
}
/// `mos_ready_work_for`: write the Instance's ready prompt and decode counts.
pub unsafe extern "C" fn mos_ready_work_for(instance: u64, out: *mut ReadyWork) -> i32 {
    if out.is_null() {
        return -22;
    }
    match registry::get(instance) {
        Ok(s) => {
            out.write(s.ready_work());
            0
        }
        Err(e) => errno::<()>(Err(e)),
    }
}
/// `mos_cancel_for`: cancel request `h` of `session` on this Instance.
pub unsafe extern "C" fn mos_cancel_for(instance: u64, session: u64, h: Handle) -> i32 {
    let s = match registry::get(instance) {
        Ok(s) => s,
        Err(e) => return errno::<()>(Err(e)),
    };
    errno(s.cancel(session, h))
}
/// `mos_ack_for`: acknowledge one event of `h` at `now`.
pub unsafe extern "C" fn mos_ack_for(instance: u64, session: u64, h: Handle, now: u64) -> i32 {
    let s = match registry::get(instance) {
        Ok(s) => s,
        Err(e) => return errno::<()>(Err(e)),
    };
    errno(s.acknowledge(session, h, now))
}
/// `mos_stats_for`: write the Instance's stable accounting snapshot.
pub unsafe extern "C" fn mos_stats_for(instance: u64, out: *mut Accounting) -> i32 {
    let s = match registry::get(instance) {
        Ok(s) => s,
        Err(e) => return errno::<()>(Err(e)),
    };
    out.write(s.accounting());

    0
}
/// `mos_quiesce_for`: stop admitting and drain; 0 when already quiescing,
/// drained or retained.
pub unsafe extern "C" fn mos_quiesce_for(instance: u64) -> i32 {
    let s = match registry::get(instance) {
        Ok(s) => s,
        Err(e) => return errno::<()>(Err(e)),
    };

    if matches!(
        s.state(),
        InstanceState::Quiescing | InstanceState::Drained | InstanceState::Retained
    ) {
        return 0;
    }
    errno(s.quiesce())
}
/// `mos_park_for`: park a drained Instance by posting its placement Step.
pub unsafe extern "C" fn mos_park_for(instance: u64) -> i32 {
    let s = match registry::get(instance) {
        Ok(s) => s,
        Err(e) => return errno::<()>(Err(e)),
    };
    errno(s.park())
}
/// `mos_activate_for`: activate a retained or activating Instance.
pub unsafe extern "C" fn mos_activate_for(instance: u64) -> i32 {
    let s = match registry::get(instance) {
        Ok(s) => s,
        Err(e) => return errno::<()>(Err(e)),
    };
    errno(s.activate())
}
/// `mos_placement_poll_for`: 1 when the placement Step completed, 0 while
/// pending.
pub unsafe extern "C" fn mos_placement_poll_for(instance: u64) -> i32 {
    let s = match registry::get(instance) {
        Ok(s) => s,
        Err(e) => return errno::<()>(Err(e)),
    };
    match s.poll_placement() {
        Ok(true) => 1,
        Ok(false) => 0,
        Err(e) => errno::<()>(Err(e)),
    }
}
/// `mos_reload_for`: reload the validated Image of a fully retired Instance.
pub unsafe extern "C" fn mos_reload_for(instance: u64) -> i32 {
    let s = match registry::get(instance) {
        Ok(s) => s,
        Err(e) => return errno::<()>(Err(e)),
    };
    errno(s.reload())
}
/// `mos_management_for`: state, queued and running; separate from the stable
/// accounting ABI.
#[no_mangle]
pub unsafe extern "C" fn mos_management_for(instance: u64, out: *mut u64) -> i32 {
    if out.is_null() {
        return -22;
    }
    let s = match registry::get(instance) {
        Ok(s) => s,
        Err(e) => return errno::<()>(Err(e)),
    };
    let (queued, running) = s.request_counts();
    out.write(registry::state_code(s.state()));
    out.add(1).write(queued);
    out.add(2).write(running);
    0
}
/// `mos_stop_for`: retire the Instance; -16 while any request is still live.
pub unsafe extern "C" fn mos_stop_for(instance: u64) -> i32 {
    let s = match registry::get(instance) {
        Ok(s) => s,
        Err(e) => return errno::<()>(Err(e)),
    };

    if s.accounting().live != 0 {
        return -16;
    }
    if s.state() == InstanceState::Ready {
        if let Err(e) = s.quiesce() {
            return errno::<()>(Err(e));
        }
    }
    errno(s.retire())
}
/// `mos_prefix_layout_for`: enable the prefix layout at these sizes and
/// addresses.
pub unsafe extern "C" fn mos_prefix_layout_for(
    instance: u64,
    enabled: u32,
    tokens: u32,
    max_prompt: u32,
    host: u64,
    device: u64,
) -> i32 {
    let s = match registry::get(instance) {
        Ok(s) => s,
        Err(e) => return errno::<()>(Err(e)),
    };
    errno(s.configure_prefix_layout(enabled != 0, tokens, max_prompt, host, device))
}
/// `mos_prefix_flush_for`: flush the Instance's cached prefixes.
pub unsafe extern "C" fn mos_prefix_flush_for(instance: u64) -> i32 {
    let s = match registry::get(instance) {
        Ok(s) => s,
        Err(e) => return errno::<()>(Err(e)),
    };
    errno(s.flush_prefix())
}
/// `mos_prefix_stats_for`: write prefix statistics and the three source
/// counts.
pub unsafe extern "C" fn mos_prefix_stats_for(
    instance: u64,
    out: *mut PrefixStats,
    sources: *mut u64,
) -> i32 {
    if out.is_null() || sources.is_null() {
        return -22;
    }
    let s = match registry::get(instance) {
        Ok(s) => s,
        Err(e) => return errno::<()>(Err(e)),
    };
    out.write(s.prefix_stats());
    core::ptr::copy_nonoverlapping(s.prefix_sources().as_ptr(), sources, 3);
    0
}
/// `mos_prefix_stats_of`: write prefix statistics, ignoring a missing
/// Instance.
pub unsafe extern "C" fn mos_prefix_stats_of(instance: u64, out: *mut PrefixStats) {
    if out.is_null() {
        return;
    }
    let s = match registry::get(instance) {
        Ok(s) => s,
        Err(_) => return,
    };
    out.write(s.prefix_stats());
}
