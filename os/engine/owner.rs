// SPDX-License-Identifier: MIT
//! Serialized Instance C ABI over the one runtime registry.
use crate::{objects::*, image, memory};
extern "C" {
    fn mos_engine_instance_create(context: *mut *mut core::ffi::c_void) -> i32;
    fn mos_engine_instance_load(context: *mut core::ffi::c_void) -> i32;
    fn mos_engine_instance_image(context:*mut core::ffi::c_void)->u64;
    fn mos_engine_native_model_key()->u64;
    fn mos_engine_instance_reserve_budget(context: *mut core::ffi::c_void, w: *const Work, prompt: *const u32, budget: u32) -> i32;
    fn mos_engine_instance_batch(context: *mut core::ffi::c_void, phase: u32, count: u32, w: *const Work, out: *mut u32) -> i32;
    fn mos_engine_instance_release(context: *mut core::ffi::c_void, w: *const Work) -> i32;
    fn mos_engine_instance_prefix(context: *mut core::ffi::c_void, op: u32, w: *const Work) -> i32;
    fn mos_engine_instance_unload(context: *mut core::ffi::c_void) -> i32;
}
fn checked(status: i32) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(Error::Engine)
    }
}
#[path = "gpu-step/step.rs"]
pub(crate) mod gpu_step;
use gpu_step::Gpu;
pub(crate) use gpu_step::Gpu as RoleGpu;
impl Engine for Gpu {
    fn prefix_uses_request_slot(&self) -> bool { false }
    unsafe fn bind_batch_storage(&mut self,storage:*mut Work,capacity:usize) {Gpu::bind_batch_storage(self,storage,capacity);}
    fn load(&mut self, image: &Image) -> Result<()> {
        // The Image is the record. It carries its own key and format, so a
        // reload of the same Image is the only reload admitted, and a
        // different one is a caller error rather than a silent replacement.
        if self.image_key != 0 && self.image_key != image.identity().layout {
            return Err(Error::Invalid);
        }
        self.image_key = image.identity().layout;
        self.format = image.format() as u32;
        Ok(())
    }
    fn reserve(&mut self, w: Work, prompt: &[u32], budget: u32) -> Result<()> {
        if self.context.is_null() {
            // A typed engine has no C budget ledger. Admission still sizes
            // through `plan`; this is the per-Request reservation the C kept.
            return if budget == 0 { Err(Error::Engine) } else { Ok(()) };
        }
        match unsafe { mos_engine_instance_reserve_budget(self.context, &w, prompt.as_ptr(), budget) } {
            -28 => Err(Error::Capacity),
            status => checked(status),
        }
    }
    fn run_batch(&mut self, p: Phase, w: &[Work], out: &mut [u32]) -> Result<()> {
        if w.is_empty() || w.len() > u32::MAX as usize {
            return Err(Error::Invalid);
        }
        if self.context.is_null() {
            // Nothing here executes a Program yet: the models' forward fills
            // this in, and until then a typed engine reports it rather than
            // calling a context it does not have.
            return Err(Error::Engine);
        }
        checked(unsafe { mos_engine_instance_batch(self.context, p as u32, w.len() as u32, w.as_ptr(), out.as_mut_ptr()) })
    }
    fn prefill_quantum(&mut self, requested:u32, _initial:u32, work:&[Work]) -> Result<u32> {
        extern "C" {fn mos_engine_instance_prefill_quantum(context:*mut core::ffi::c_void,requested:u32,count:u32,work:*const Work)->i32;}
        let n=unsafe {mos_engine_instance_prefill_quantum(self.context,requested,work.len() as u32,work.as_ptr())};
        if n<=0 {Err(Error::Invalid)} else {Ok(n as u32)}
    }
    fn submit_batch(&mut self, phase: Phase, work: &[Work], output: &mut [u32]) -> Result<bool> {
        // A Step is asynchronous exactly when a device will take it: the
        // native Channel when this Instance has one, and otherwise the C
        // context's own queue. There is no separate mode flag to ask for.
        if self.native.is_none() {self.run_batch(phase,work,output)?;return Ok(true);}
        self.post_gpu(phase,work)
    }
    fn poll_batch(&mut self, output: &mut [u32]) -> Result<bool> {self.poll_gpu(output)}
    fn mixed_steps(&self) -> bool {
        self.mixed
    }
    fn release(&mut self, w: Work) -> Result<()> {
        if self.context.is_null() { return Ok(()); }
        checked(unsafe { mos_engine_instance_release(self.context, &w) })
    }
    fn channel(&self) -> i32 {
        extern "C" {fn mos_engine_instance_channel(context:*mut core::ffi::c_void)->i32;}
        if self.context.is_null() {
            return -1;
        }
        let channel = unsafe { mos_engine_instance_channel(self.context) };
        if channel < 0 { -1 } else { channel }
    }
    fn start_prefix_publish(&mut self,w:Work,scope:u64)->Result<PrefixPublish> {
        extern "C" {fn mos_engine_instance_prefix_publish(context:*mut core::ffi::c_void,w:*const Work,scope:u64)->i32;}
        match unsafe {mos_engine_instance_prefix_publish(self.context,&w,scope)} {0=>Ok(PrefixPublish::Published),1=>Ok(PrefixPublish::Skipped),_=>Err(Error::Engine)}
    }
    fn invalidate_prefix(&mut self)->Result<()> {
        extern "C" {fn mos_engine_instance_prefix_invalidate(context:*mut core::ffi::c_void)->i32;}
        checked(unsafe {mos_engine_instance_prefix_invalidate(self.context)})
    }
    fn prefix_publications(&self)->u64 {
        extern "C" {fn mos_engine_instance_prefix_publications(context:*mut core::ffi::c_void)->u64;}
        unsafe {mos_engine_instance_prefix_publications(self.context)}
    }
    fn prefix_restore_serializes_steps(&self)->bool {
        self.format == image::ImageFormat::Graph as u32
    }
    fn cancel_prefix_restore(&mut self,ticket:u64)->Result<()> {
        extern "C" {fn mos_engine_instance_prefix_restore_cancel(context:*mut core::ffi::c_void,ticket:u64)->i32;}
        checked(unsafe {mos_engine_instance_prefix_restore_cancel(self.context,ticket)})
    }
    fn start_prefix_restore(&mut self,w:Work,prompt:&[u32],scope:u64)->Result<PrefixRestore> {
        extern "C" {fn mos_engine_instance_prefix_restore_start(context:*mut core::ffi::c_void,w:*const Work,
            prompt:*const u32,scope:u64,out:*mut memory::prefix::snapshot::Receipt)->i32;}
        let mut receipt=memory::prefix::snapshot::Receipt::default();
        let status=unsafe {mos_engine_instance_prefix_restore_start(self.context,&w,prompt.as_ptr(),scope,&mut receipt)};
        prefix_restore_receipt(status,receipt)
    }
    fn poll_prefix_restore(&mut self,ticket:u64)->Result<PrefixRestore> {
        extern "C" {fn mos_engine_instance_prefix_restore_poll(context:*mut core::ffi::c_void,ticket:u64,
            out:*mut memory::prefix::snapshot::Receipt)->i32;}
        let mut receipt=memory::prefix::snapshot::Receipt {ticket,..Default::default()};
        let status=unsafe {mos_engine_instance_prefix_restore_poll(self.context,ticket,&mut receipt)};
        prefix_restore_receipt(status,receipt)
    }
    fn prefix(&mut self, op: PrefixOp, w: Work) -> Result<()> {
        checked(unsafe { mos_engine_instance_prefix(self.context, op as u32, &w) })
    }
    fn post_placement(&mut self, resident: bool) -> Result<u64> { self.post_placement_step(resident) }
    fn poll_placement(&mut self, ticket: u64) -> Result<bool> { self.poll_placement_step(ticket) }
    fn unload(&mut self) -> Result<()> {
        // A typed engine has no C to unload; its Image is its own state, so
        // retirement frees nothing here.
        if self.context.is_null() {
            self.image_key = 0;
            return Ok(());
        }
        checked(unsafe { mos_engine_instance_unload(self.context) })?;
        self.context = core::ptr::null_mut();
        Ok(())
    }
}
fn prefix_restore_receipt(status:i32,r:memory::prefix::snapshot::Receipt)->Result<PrefixRestore> {
    match status {
        2=>Ok(PrefixRestore::Miss),
        0 if r.ticket!=0=>Ok(PrefixRestore::Pending(r.ticket)),
        1 if r.consumed!=0=>Ok(PrefixRestore::Restored(PrefixReceipt {consumed:r.consumed,
            source:match r.tier {0=>PrefixSource::Ram,1=>PrefixSource::Vram,2=>PrefixSource::Disk,_=>return Err(Error::Engine)}})),
        _=>Err(Error::Engine),
    }
}
#[path = "registry/registry.rs"]
pub mod registry;

#[no_mangle]
pub unsafe extern "C" fn mos_request_memory_headroom(out:*mut u64)->i32 {
    if out.is_null() {return -22;}
    let mut total=[0u64;2];let mut after=0;
    loop {
        let info=match registry::next(after) {Ok(Some(v))=>v,Ok(None)=>break,Err(e)=>return errno::<()>(Err(e))};
        let s=match registry::get(info.id) {Ok(s)=>s,Err(e)=>return errno::<()>(Err(e))};
        let free=s.request_memory_headroom();total[0]+=free[0];total[1]+=free[1];after=info.id;
    }
    core::ptr::copy_nonoverlapping(total.as_ptr(),out,2);0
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
/// Owner-thread borrowed name, retained by the logical registry Instance even
/// while its backend/context is unloaded. Destroy is the final boundary.
#[no_mangle]
pub unsafe extern "C" fn mos_instance_model_name(id:u64)->*const core::ffi::c_char {
    registry::model_name(id).unwrap_or(core::ptr::null())
}
#[no_mangle]
pub unsafe extern "C" fn mos_instance_image_key(id:u64)->u64 {
    registry::image_key(id).unwrap_or(0)
}
#[no_mangle]
pub unsafe extern "C" fn mos_instance_text(id:u64)->*mut core::ffi::c_void {
    extern "C" {fn mos_engine_instance_text(context:*mut core::ffi::c_void)->*mut core::ffi::c_void;}
    match registry::get(id) {Ok(s)=>mos_engine_instance_text(s.engine.context),Err(_)=>core::ptr::null_mut()}
}
#[no_mangle]
pub unsafe extern "C" fn mos_instance_profile(id:u64,op:u32,out:*mut u64)->i32 {
    extern "C" {fn mos_engine_instance_profile(context:*mut core::ffi::c_void,op:u32,out:*mut u64)->i32;}
    match registry::get(id) {Ok(s)=>mos_engine_instance_profile(s.engine.context,op,out),Err(e)=>errno::<()>(Err(e))}
}
/// Read-only physical inventory; never publish a half-mapped placement.
#[no_mangle]
pub unsafe extern "C" fn mos_instance_storage(id:u64,out:*mut u64)->i32 {
    if out.is_null() {return -22;}
    extern "C" {fn mos_engine_instance_storage(context:*mut core::ffi::c_void,out:*mut u64)->i32;}
    match registry::get(id) {
        Ok(s)=>if matches!(s.state(),InstanceState::Ready|InstanceState::Retained) {
            mos_engine_instance_storage(s.engine.context,out)
        } else {-16},
        Err(e)=>errno::<()>(Err(e)),
    }
}
/// How long the owner may hold a lone ready prompt so prompts that arrive together are read together (0: post at once).
#[no_mangle]
pub unsafe extern "C" fn mos_instance_gather_ns(id:u64)->u64 {
    match registry::get(id) {Ok(s)=>s.engine.gather_ns,Err(_)=>0}
}
#[no_mangle]
pub unsafe extern "C" fn mos_instance_gather_ready(id:u64,ready:*const ReadyWork,now:u64)->i32 {
    if ready.is_null() {return -22;}
    match registry::get(id) {
        Ok(s)=>{
            let window=s.engine.gather_ns;
            s.gather_ready(ready.read(),window,now) as i32
        },
        Err(e)=>errno::<()>(Err(e)),
    }
}
#[no_mangle]
pub unsafe extern "C" fn mos_instance_channel(id:u64)->i32 {
    match registry::get(id) {
        Ok(s) => <Gpu as Engine>::channel(&s.engine),
        Err(_) => -1,
    }
}
#[no_mangle]
pub unsafe extern "C" fn mos_instance_layer_routes(id:u64,routed:*mut u64,cpu:*mut u64,n:u32,moves:*mut u64)->i32 {
    extern "C" {fn mos_engine_instance_layer_routes(context:*mut core::ffi::c_void,routed:*mut u64,cpu:*mut u64,n:u32,moves:*mut u64)->i32;}
    match registry::get(id) {Ok(s)=>mos_engine_instance_layer_routes(s.engine.context,routed,cpu,n,moves),Err(e)=>errno::<()>(Err(e))}
}
#[no_mangle]
pub unsafe extern "C" fn mos_instance_policy(id:u64,kind:u32)->i32 {
    extern "C" {fn mos_engine_instance_policy(context:*mut core::ffi::c_void,kind:u32)->i32;}
    match registry::get(id) {Ok(s)=>mos_engine_instance_policy(s.engine.context,kind),Err(e)=>errno::<()>(Err(e))}
}
#[no_mangle]
pub unsafe extern "C" fn mos_instance_policy_get(id:u64,out:*mut u64,count:u32)->i32 {
    extern "C" {fn mos_engine_instance_policy_get(context:*mut core::ffi::c_void,out:*mut u64,count:u32)->i32;}
    match registry::get(id) {Ok(s)=>mos_engine_instance_policy_get(s.engine.context,out,count),Err(e)=>errno::<()>(Err(e))}
}
#[no_mangle]
pub unsafe extern "C" fn mos_instance_policy_name(id:u64)->*const core::ffi::c_char {
    // The policy is a Rust enum, so its name is a Rust answer; the C string
    // table it used to come from is gone with the C.
    match registry::get(id) {Ok(s)=>s.policy().name().as_ptr(),Err(_)=>core::ptr::null()}
}
#[no_mangle]
pub unsafe extern "C" fn mos_instance_policy_knob(id:u64,knob:u32,value:u64)->i32 {
    extern "C" {fn mos_engine_instance_policy_knob(context:*mut core::ffi::c_void,knob:u32,value:u64)->i32;}
    match registry::get(id) {Ok(s)=>mos_engine_instance_policy_knob(s.engine.context,knob,value),Err(e)=>errno::<()>(Err(e))}
}
#[no_mangle]
#[no_mangle]
pub unsafe extern "C" fn mos_instance_is_native(id:u64)->bool {
    matches!(registry::image_format(id),Ok(crate::image::ImageFormat::Native))
}
#[no_mangle]
pub unsafe extern "C" fn mos_instance_next(after:u64,out:*mut registry::Info)->i32 {
    if out.is_null() {return -22;}
    match registry::next(after) {Ok(Some(info))=>{out.write(info);1},Ok(None)=>0,Err(e)=>errno::<()>(Err(e))}
}
#[no_mangle]
pub unsafe extern "C" fn mos_instance_destroy(id:u64)->i32 {
    match registry::destroy(id) {
        Ok(())=>0,
        Err(e)=>errno::<()>(Err(e)),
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
#[no_mangle]
pub unsafe extern "C" fn mos_admit_for(instance:u64,session: u64,
    id: u32,
    prompt: *const u32,
    n: u32,
    budget: u32,
    now: u64,
    h: *mut Handle,)->i32 {
    let s=match registry::get(instance) {Ok(s)=>s,Err(e)=>return errno::<()>(Err(e))};
    if n==0||prompt.is_null()||h.is_null() {return -22;}
    let queue = s.queue();
    match crate::engine::sched::admit(
        s, session, id, core::slice::from_raw_parts(prompt, n as usize), budget, &queue, now,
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
pub unsafe extern "C" fn mos_admission_capacity_for(instance:u64) -> u32 {
    registry::get(instance).map(|s|s.admission_capacity() as u32).unwrap_or(0)
}
#[no_mangle]
pub unsafe extern "C" fn mos_admit_batch_for(instance:u64,session:u64,count:u32,
    submissions:*const Submission,now:u64,handles:*mut Handle)->i32 {
    let s=match registry::get(instance) {Ok(s)=>s,Err(e)=>return errno::<()>(Err(e))};
    if count==0||submissions.is_null()||handles.is_null() {return -22;}
    if count as usize>s.admission_capacity() {return -90;}
    extern "C" {fn mos_engine_instance_admit_check(context:*mut core::ffi::c_void,
        count:u32,items:*const Submission)->i32;}
    let status=mos_engine_instance_admit_check(s.engine.context,count,submissions);
    if status!=0 {return status;}
    if count as usize>s.available_admissions() {return -28;}
    for index in 0..count as usize {
        let item=&*submissions.add(index);
        let status=if item.count==0||item.prompt.is_null() {-22} else {
            match s.admit(Admission{session,sharing_scope:1,request:item.id,output:item.budget,
                first_deadline:now.saturating_add(1_000_000_000),token_interval:50_000_000},
                core::slice::from_raw_parts(item.prompt,item.count as usize)) {
                Ok(handle)=>{handles.add(index).write(handle);0},Err(e)=>errno::<()>(Err(e)),
            }
        };
        if status!=0 {
            let mut failed=false;
            for previous in 0..index {failed|=s.withdraw_admission(session,*handles.add(previous)).is_err();}
            return if failed {-5}else{status};
        }
    }
    0
}
#[no_mangle]
pub unsafe extern "C" fn mos_advance_for(instance:u64,out: *mut Event)->i32 {
    let s=match registry::get(instance) {Ok(s)=>s,Err(e)=>return errno::<()>(Err(e))};
    if out.is_null(){return -22;}
    let (storage,capacity)=s.event_storage();
    // The Object-backed event interval is disjoint from Instance metadata and
    // Request/Work/Task intervals and retained through this serialized call.
    let events=core::slice::from_raw_parts_mut(storage,capacity);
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
#[no_mangle]
/// Publish one step without waiting; 1 means submitted, 0 means idle.
#[no_mangle]
pub unsafe extern "C" fn mos_submit_for(instance:u64)->i32 {
    let s=match registry::get(instance) {Ok(s)=>s,Err(e)=>return errno::<()>(Err(e))};
    match s.submit_step() {
        Ok(active) => active as i32,
        Err(e) => errno::<()>(Err(e)),
    }
}
#[no_mangle]
#[no_mangle]
pub unsafe extern "C" fn mos_in_flight_for(instance:u64)->i32 {
    let s=match registry::get(instance) {Ok(s)=>s,Err(e)=>return errno::<()>(Err(e))};
    s.step_in_flight() as i32
}
#[no_mangle]
/// Observe once. Pending/idle return 0; events appear only after the fence.
#[no_mangle]
pub unsafe extern "C" fn mos_poll_for(instance:u64,out: *mut Event)->i32 {
    let s=match registry::get(instance) {Ok(s)=>s,Err(e)=>return errno::<()>(Err(e))};
    if out.is_null(){return -22;}
    let (storage,capacity)=s.event_storage();
    // The Object-backed event interval is disjoint from Instance metadata and
    // Request/Work/Task intervals and retained through this serialized call.
    let events=core::slice::from_raw_parts_mut(storage,capacity);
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
#[no_mangle]
#[no_mangle]
pub unsafe extern "C" fn mos_step_budget_for(instance:u64,tokens:u32,prefill:u32,decode:u32)->i32 {
    let s=match registry::get(instance) {Ok(s)=>s,Err(e)=>return errno::<()>(Err(e))};
    errno(s.configure_step_budget(StepBudget{prefill_tokens:tokens,prefill_batch:prefill as usize,decode_batch:decode as usize}))
}
#[no_mangle]
pub unsafe extern "C" fn mos_ready_work_for(instance:u64,out:*mut ReadyWork)->i32 {
    if out.is_null() {return -22;}
    match registry::get(instance) {Ok(s)=>{out.write(s.ready_work());0},Err(e)=>errno::<()>(Err(e))}
}
#[no_mangle]
pub unsafe extern "C" fn mos_cancel_for(instance:u64,session: u64, h: Handle)->i32 {
    let s=match registry::get(instance) {Ok(s)=>s,Err(e)=>return errno::<()>(Err(e))};
    errno(s.cancel(session, h))
}
#[no_mangle]
#[no_mangle]
pub unsafe extern "C" fn mos_ack_for(instance:u64,session: u64, h: Handle, now: u64)->i32 {
    let s=match registry::get(instance) {Ok(s)=>s,Err(e)=>return errno::<()>(Err(e))};
    errno(s.acknowledge(session, h, now))
}
#[no_mangle]
#[no_mangle]
pub unsafe extern "C" fn mos_stats_for(instance:u64,out: *mut Accounting)->i32 {
    let s=match registry::get(instance) {Ok(s)=>s,Err(e)=>return errno::<()>(Err(e))};
    out.write(s.accounting());

    0
}
#[no_mangle]
#[no_mangle]
pub unsafe extern "C" fn mos_quiesce_for(instance:u64)->i32 {
    let s=match registry::get(instance) {Ok(s)=>s,Err(e)=>return errno::<()>(Err(e))};
    
    if matches!(s.state(), InstanceState::Quiescing | InstanceState::Drained | InstanceState::Retained) { return 0; }
    errno(s.quiesce())
}
#[no_mangle]
#[no_mangle]
pub unsafe extern "C" fn mos_park_for(instance:u64)->i32 {
    let s=match registry::get(instance) {Ok(s)=>s,Err(e)=>return errno::<()>(Err(e))}; errno(s.park()) }
#[no_mangle]
#[no_mangle]
pub unsafe extern "C" fn mos_activate_for(instance:u64)->i32 {
    let s=match registry::get(instance) {Ok(s)=>s,Err(e)=>return errno::<()>(Err(e))}; errno(s.activate()) }
#[no_mangle]
#[no_mangle]
pub unsafe extern "C" fn mos_placement_poll_for(instance:u64)->i32 {
    let s=match registry::get(instance) {Ok(s)=>s,Err(e)=>return errno::<()>(Err(e))};
    match s.poll_placement() { Ok(true) => 1, Ok(false) => 0, Err(e) => errno::<()>(Err(e)) }
}
#[no_mangle]
pub unsafe extern "C" fn mos_reload_for(instance:u64)->i32 {
    let s=match registry::get(instance) {Ok(s)=>s,Err(e)=>return errno::<()>(Err(e))};
    errno(s.reload())
}
#[no_mangle]
/// state, queued, running. Kept separate from the stable accounting ABI.
#[no_mangle]
pub unsafe extern "C" fn mos_management_for(instance:u64,out:*mut u64)->i32 {
    if out.is_null() {return -22;}
    let s=match registry::get(instance) {Ok(s)=>s,Err(e)=>return errno::<()>(Err(e))};
    let (queued,running)=s.request_counts();
    out.write(registry::state_code(s.state()));
    out.add(1).write(queued);out.add(2).write(running);
    0
}
#[no_mangle]
pub unsafe extern "C" fn mos_stop_for(instance:u64)->i32 {
    let s=match registry::get(instance) {Ok(s)=>s,Err(e)=>return errno::<()>(Err(e))};
    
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
pub unsafe extern "C" fn mos_prefix_layout_for(instance:u64,
    enabled: u32,
    tokens: u32,
    max_prompt: u32,
    host: u64,
    device: u64,
) -> i32 {
    let s=match registry::get(instance) {Ok(s)=>s,Err(e)=>return errno::<()>(Err(e))};
    errno(s.configure_prefix_layout(enabled != 0, tokens, max_prompt, host, device))
}
#[no_mangle]
pub unsafe extern "C" fn mos_prefix_flush_for(instance:u64) -> i32 {
    let s=match registry::get(instance) {Ok(s)=>s,Err(e)=>return errno::<()>(Err(e))};
    errno(s.flush_prefix())
}
#[no_mangle]
pub unsafe extern "C" fn mos_prefix_stats_for(instance:u64,out:*mut PrefixStats,sources:*mut u64)->i32 {
    if out.is_null()||sources.is_null(){return -22;}
    let s=match registry::get(instance){Ok(s)=>s,Err(e)=>return errno::<()>(Err(e))};
    out.write(s.prefix_stats());core::ptr::copy_nonoverlapping(s.prefix_sources().as_ptr(),sources,3);0
}
#[no_mangle]
pub unsafe extern "C" fn mos_prefix_stats_of(instance:u64,out: *mut PrefixStats) {
    if out.is_null() {return;}
    let s=match registry::get(instance) {Ok(s)=>s,Err(_)=>return};
    out.write(s.prefix_stats());
}
