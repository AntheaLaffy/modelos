// SPDX-License-Identifier: MIT
//! C ABI: an Instance owner serializes calls; submit/poll may leave a Task in flight.
#![no_std]
#[path = "src/objects.rs"]
mod objects;
#[path = "src/memory.rs"]
mod memory;
#[path = "src/step.rs"]
mod step;
use objects::*;
include!(env!("MODELOS_IMAGE_RS"));
extern "C" {
    fn mos_engine_instance_create(context: *mut *mut core::ffi::c_void) -> i32;
    fn mos_engine_instance_load(context: *mut core::ffi::c_void) -> i32;
    fn mos_engine_instance_reserve_budget(context: *mut core::ffi::c_void, w: *const Work, prompt: *const u32, budget: u32) -> i32;
    fn mos_engine_instance_batch(context: *mut core::ffi::c_void, phase: u32, count: u32, w: *const Work, out: *mut u32) -> i32;
    fn mos_engine_instance_release(context: *mut core::ffi::c_void, w: *const Work) -> i32;
    fn mos_engine_instance_prefix(context: *mut core::ffi::c_void, op: u32, w: *const Work) -> i32;
    fn mos_engine_instance_unload(context: *mut core::ffi::c_void) -> i32;
    fn mos_panic() -> !;
}
fn checked(status: i32) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(Error::Engine)
    }
}
#[path = "../gpu-l1/generic/gpu-step.rs"]
mod gpu_step;
use gpu_step::Gpu;
impl Engine for Gpu {
    fn load(&mut self, image: &Image) -> Result<()> {
        // This build has one qualified model descriptor. Never silently load
        // its payload for a different Image while registry wiring is pending.
        if image.identity() != IMAGE_ID { return Err(Error::Invalid); }
        if self.context.is_null() {
            checked(unsafe { mos_engine_instance_create(&mut self.context) })?;
        }
        let status = unsafe { mos_engine_instance_load(self.context) };
        if status != 0 {
            // A rejected load owns no Request. Retire a clean partial context;
            // uncertain GPU ownership keeps the context/backing quarantined.
            if unsafe { mos_engine_instance_unload(self.context) } == 0 {
                self.context = core::ptr::null_mut();
            }
        }
        checked(status)
    }
    fn reserve(&mut self, w: Work, prompt: &[u32], budget: u32) -> Result<()> {
        match unsafe { mos_engine_instance_reserve_budget(self.context, &w, prompt.as_ptr(), budget) } {
            -28 => Err(Error::Capacity),
            status => checked(status),
        }
    }
    fn run_batch(&mut self, p: Phase, w: &[Work], out: &mut [u32]) -> Result<()> {
        // The current AlpinDale native ABI is B1. Do not pretend a loop is a GPU batch.
        if w.is_empty() || w.len() > IMAGE_BOUNDS.max_batch as usize {
            return Err(Error::Invalid);
        }
        checked(unsafe { mos_engine_instance_batch(self.context, p as u32, w.len() as u32, w.as_ptr(), out.as_mut_ptr()) })
    }
    fn prefill_quantum(&mut self, requested:u32, _initial:u32, work:&[Work]) -> Result<u32> {
        extern "C" {fn mos_engine_instance_prefill_quantum(context:*mut core::ffi::c_void,requested:u32,count:u32,work:*const Work)->i32;}
        let n=unsafe {mos_engine_instance_prefill_quantum(self.context,requested,work.len() as u32,work.as_ptr())};
        if n<=0 {Err(Error::Invalid)} else {Ok(n as u32)}
    }
    fn submit_batch(&mut self, phase: Phase, work: &[Work], output: &mut [u32]) -> Result<bool> {
        extern "C" {fn mos_engine_async()->i32;}
        if unsafe {mos_engine_async()}==0 {self.run_batch(phase,work,output)?;return Ok(true);}
        self.post_gpu(phase,work)
    }
    fn poll_batch(&mut self, output: &mut [u32]) -> Result<bool> {self.poll_gpu(output)}
    fn release(&mut self, w: Work) -> Result<()> {
        checked(unsafe { mos_engine_instance_release(self.context, &w) })
    }
    fn try_publish_prefix(&mut self,w:Work)->Result<bool> {
        match unsafe {mos_engine_instance_prefix(self.context, PrefixOp::Publish as u32,&w)} {0=>Ok(true),1=>Ok(false),_=>Err(Error::Engine)}
    }
    fn prefix(&mut self, op: PrefixOp, w: Work) -> Result<()> {
        checked(unsafe { mos_engine_instance_prefix(self.context, op as u32, &w) })
    }
    fn post_placement(&mut self, resident: bool) -> Result<u64> { self.post_placement_step(resident) }
    fn poll_placement(&mut self, ticket: u64) -> Result<bool> { self.poll_placement_step(ticket) }
    fn unload(&mut self) -> Result<()> {
        checked(unsafe { mos_engine_instance_unload(self.context) })?;
        self.context = core::ptr::null_mut();
        Ok(())
    }
}
static mut SERVICE: core::mem::MaybeUninit<Instance<Gpu>> = core::mem::MaybeUninit::uninit();
static mut SERVICE_READY: bool = false;
unsafe fn service() -> &'static mut Instance<Gpu> {
    // SAFETY: C entrypoints are serialized by the Instance owner: a mutex in
    // the threaded transport, or the single-owner TCP event loop.
    assert!(*core::ptr::addr_of!(SERVICE_READY));
    &mut *core::ptr::addr_of_mut!(SERVICE).cast::<Instance<Gpu>>()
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
#[no_mangle]
pub unsafe extern "C" fn mos_init(round_robin: u32) -> i32 {
    if *core::ptr::addr_of!(SERVICE_READY) {
        return -16;
    }
    let mut image = Image::candidate(IMAGE_ID, IMAGE_BOUNDS);
    if image.validate(IMAGE_ID).is_err() {
        return -22;
    }
    match Instance::load_into(
        core::ptr::addr_of_mut!(SERVICE).cast::<Instance<Gpu>>(),
        image,
        Gpu::new(),
        if round_robin == 0 {
            Policy::Deadline
        } else {
            Policy::RoundRobin
        },
    ) {
        Ok(()) => {
            core::ptr::addr_of_mut!(SERVICE_READY).write(true);
            0
        }
        Err(_) => -5,
    }
}
#[no_mangle]
pub unsafe extern "C" fn mos_admit(
    session: u64,
    id: u32,
    prompt: *const u32,
    n: u32,
    budget: u32,
    now: u64,
    h: *mut Handle,
) -> i32 {
    if n == 0 || n > IMAGE_BOUNDS.max_prompt {
        return -22;
    }
    match service().admit(
        Admission {
            session,
            sharing_scope: 1, // one explicitly trusted service-wide sharing domain
            request: id,
            output: budget,
            first_deadline: now.saturating_add(1_000_000_000),
            token_interval: 50_000_000,
        },
        core::slice::from_raw_parts(prompt, n as usize),
    ) {
        Ok(handle) => {
            h.write(handle);
            0
        }
        Err(e) => errno::<()>(Err(e)),
    }
}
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
#[no_mangle]
pub unsafe extern "C" fn mos_admission_capacity() -> u32 {
    service().admission_capacity() as u32
}
#[no_mangle]
pub unsafe extern "C" fn mos_admit_batch(
    session: u64,
    count: u32,
    submissions: *const Submission,
    now: u64,
    handles: *mut Handle,
) -> i32 {
    if count == 0 || count as usize > SLOTS || count as usize > IMAGE_BOUNDS.max_batch {
        return -22;
    }
    if count as usize > service().admission_capacity() { return -90; }
    extern "C" { fn mos_engine_admit_check(count: u32, items: *const Submission) -> i32; }
    let status = mos_engine_admit_check(count, submissions);
    if status != 0 { return status; }
    if count as usize > service().available_admissions() { return -28; }
    for index in 0..count as usize {
        let item = &*submissions.add(index);
        let status = mos_admit(
            session,
            item.id,
            item.prompt,
            item.count,
            item.budget,
            now,
            handles.add(index),
        );
        if status != 0 {
            let mut rollback_failed = false;
            for previous in 0..index {
                rollback_failed |= service()
                    .withdraw_admission(session, *handles.add(previous))
                    .is_err();
            }
            return if rollback_failed { -5 } else { status };
        }
    }
    0
}
#[no_mangle]
pub unsafe extern "C" fn mos_advance(out: *mut Event) -> i32 {
    let mut events = [None; SLOTS];
    match service().advance(&mut events) {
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
/// Publish one step without waiting; 1 means submitted, 0 means idle.
#[no_mangle]
pub unsafe extern "C" fn mos_submit() -> i32 {
    match service().submit_step() {
        Ok(active) => active as i32,
        Err(e) => errno::<()>(Err(e)),
    }
}
#[no_mangle]
pub unsafe extern "C" fn mos_in_flight() -> i32 {
    service().step_in_flight() as i32
}
/// Observe once. Pending/idle return 0; events appear only after the fence.
#[no_mangle]
pub unsafe extern "C" fn mos_poll(out: *mut Event) -> i32 {
    let mut events = [None; SLOTS];
    match service().poll_step(&mut events) {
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
#[no_mangle]
pub unsafe extern "C" fn mos_step_budget(tokens: u32, prefill: u32, decode: u32) -> i32 {
    errno(service().configure_step_budget(StepBudget {
        prefill_tokens: tokens,
        prefill_batch: prefill as usize,
        decode_batch: decode as usize,
    }))
}
#[no_mangle]
pub unsafe extern "C" fn mos_ready_work(out: *mut ReadyWork) {
    out.write(service().ready_work());
}
#[no_mangle]
pub unsafe extern "C" fn mos_cancel(session: u64, h: Handle) -> i32 {
    errno(service().cancel(session, h))
}
#[no_mangle]
pub unsafe extern "C" fn mos_ack(session: u64, h: Handle, now: u64) -> i32 {
    errno(service().acknowledge(session, h, now))
}
#[no_mangle]
pub unsafe extern "C" fn mos_stats(out: *mut Accounting) {
    out.write(service().accounting());
}
#[no_mangle]
pub unsafe extern "C" fn mos_quiesce() -> i32 {
    let s = service();
    if matches!(s.state(), InstanceState::Quiescing | InstanceState::Drained | InstanceState::Retained) { return 0; }
    errno(s.quiesce())
}
#[no_mangle]
pub unsafe extern "C" fn mos_park() -> i32 { errno(service().park()) }
#[no_mangle]
pub unsafe extern "C" fn mos_activate() -> i32 { errno(service().activate()) }
#[no_mangle]
pub unsafe extern "C" fn mos_placement_poll() -> i32 {
    match service().poll_placement() { Ok(true) => 1, Ok(false) => 0, Err(e) => errno::<()>(Err(e)) }
}
#[no_mangle]
pub unsafe extern "C" fn mos_reload() -> i32 { errno(service().reload()) }
/// state, queued, running. Kept separate from the stable accounting ABI.
#[no_mangle]
pub unsafe extern "C" fn mos_management(out: *mut u64) {
    let s = service();
    let state = match s.state() {
        InstanceState::Retired => 0, InstanceState::Ready => 1,
        InstanceState::Quiescing => 2, InstanceState::Drained => 3,
        InstanceState::Failed => 4, InstanceState::Retained => 5,
        InstanceState::Restoring => 6, InstanceState::Parking => 7,
    };
    let (queued, running) = s.request_counts();
    out.write(state); out.add(1).write(queued); out.add(2).write(running);
}
#[no_mangle]
pub unsafe extern "C" fn mos_stop() -> i32 {
    let s = service();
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
#[no_mangle]
pub unsafe extern "C" fn mos_prefix_configure(enabled: u32) -> i32 {
    errno(service().configure_prefix(enabled != 0))
}
#[no_mangle]
pub unsafe extern "C" fn mos_prefix_layout(
    enabled: u32,
    tokens: u32,
    max_prompt: u32,
    host: u64,
    device: u64,
) -> i32 {
    errno(service().configure_prefix_layout(enabled != 0, tokens, max_prompt, host, device))
}
#[no_mangle]
pub unsafe extern "C" fn mos_prefix_flush() -> i32 {
    errno(service().flush_prefix())
}
#[no_mangle]
pub unsafe extern "C" fn mos_prefix_stats(out: *mut PrefixStats) {
    out.write(service().prefix_stats());
}
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    unsafe { mos_panic() }
}
