// SPDX-License-Identifier: MIT
//! Image-owned completed stages, park/wake and final retirement.
//! The same serialized owner pass progresses their original Steps; Engine
//! receives the fenced Binding while these exact Image/resource pins stay here.
use crate::image::activation::{
    acceptance::Acceptance, body::{Body, Placed}, residency::Residency, code::Code, resources::{Resources,ReservedState}, upload::Upload,
    Activation, Parts,
    timing::{Timing,Stage as TimedStage},
};
use crate::{
    engine::step::Status,
    image::{loading::NativeSources, BootCatalogue},
    Error, Result,
};
use alloc::vec::Vec;

/// All original stage owners after binding. Their references target pinned
/// charged frames, never the address of this movable collection of handles.
#[must_use = "Retain all source, payload, mapping and compiler pins through final users or reset"]
pub struct Completed {
    image:Activation,
    source:u64,
    body:Option<Body>,upload:Option<Upload<'static>>,code:Option<Code<'static>>,
    graph:Option<Graph>,
    resources:Option<Resources<'static>>,acceptance:Option<Acceptance>,
    channel:Option<crate::gpu::device::channels::Taken<'static>>,
    returned:Option<Parts>,
    evicting_ram: bool,
    pressure: bool,
    retiring: bool,
    /// Channel metadata the retired stages held, for the rebuild after an
    /// `unload`, whose detached channel is bare (`Gpu::released`).
    released_meta: Option<(u32,u32,Option<crate::gpu::bootstrap::topology::Compute>)>,
    growth:Option<ReservedState>,
    growing:bool,
    state_tokens:u32,
    growth_attempt:Option<(u64,u64,u64)>,
    operation:Option<crate::step::PlacementRequest>,
    timing:Timing,
    last:Option<crate::image::activation::retirement::Retirement>,
    next:u64,instance:u64,failed:Option<Error>,
}
/// A graph Image's loaded parts: its body, its arenas mapped for the GPU in
/// place, and the program list its Code reads. They stand where a native
/// Image's Body and Upload stand. It parks and re-activates over them: its
/// fast park retains its mapped banks. Pressure retires those aliases and
/// backings, then the shared activation owner reconstructs them on demand.
pub(crate) struct GraphMemory {
    pub banks:[Option<crate::memory::ObjectId>;16],
    pub cache:[Option<crate::memory::ObjectId>;crate::model::MAX_CACHE_CHUNKS],
    pub programs:Option<crate::memory::ObjectId>,
}
struct Graph {
    residency: Option<Residency>,
    _programs: Option<crate::platform::objects::RamBuffer>,
    programs: crate::image::Programs<'static>,
    memory:GraphMemory,
}
impl Graph {
    unsafe fn retire(&mut self,space:&mut crate::gpu::device::space::Space<'_>,next:&mut u64,
        last:&mut Option<crate::image::activation::retirement::Retirement>)->Result<bool> {
        if let Some(residency)=self.residency.as_mut() {
            if !residency.retire(space,next,last)? {return Ok(false)}
            self.residency=None;
        }
        for slot in self.memory.banks.iter_mut().chain(self.memory.cache.iter_mut())
            .chain(core::iter::once(&mut self.memory.programs)) {
            if let Some(object)=*slot {
                space.free(object).map_err(|_|Error::Engine)?;*slot=None;return Ok(false);
            }
        }
        crate::image::activation::retirement::buffer(&mut self._programs)?;
        Ok(true)
    }
}
/// These are sequential owner wall intervals, including scheduling gaps and
/// earlier-stage re-polls. Upload includes the body's streaming read work;
/// they are not CPU-only counters or an extra activation Step.
fn activation_stage(timing:&mut Timing,stage:TimedStage,instance:u64,ticket:u64){
    unsafe{
        let Some(row)=timing.enter(stage,crate::platform::envelope::role_now_ns()) else{return};
        use crate::log::{write_str,role_hex};
        write_str(c"ROLE_IMAGE activation_stage instance=".as_ptr().cast());role_hex(instance);
        write_str(c" ticket=".as_ptr().cast());role_hex(ticket);
        write_str(c" stage=".as_ptr().cast());write_str(row.stage.name().as_ptr().cast());
        write_str(c" start_ns=".as_ptr().cast());role_hex(row.start);
        write_str(c" end_ns=".as_ptr().cast());role_hex(row.end);
        write_str(c" elapsed_ns=".as_ptr().cast());role_hex(row.elapsed);
        write_str(c" step_elapsed_ns=".as_ptr().cast());role_hex(row.total);
        write_str(c"; owner_wall_interval_includes_poll_gaps\n".as_ptr().cast());
        if row.ready{
            write_str(c"ROLE_IMAGE activation_total instance=".as_ptr().cast());role_hex(instance);
            write_str(c" ticket=".as_ptr().cast());role_hex(ticket);
            write_str(c" elapsed_ns=".as_ptr().cast());role_hex(row.total);
            write_str(c"; prepare_through_ready_owner_wall\n".as_ptr().cast());
        }
    }
}
impl Completed {
    pub fn from_source(mut self,source:u64)->Self { self.source=source;self }
    fn cold(&self)->bool{
        self.failed.is_none() && !self.evicting_ram && !self.pressure
            && self.body.is_none() && self.returned.is_none()
            && self.code.is_none() && self.resources.is_none() && self.acceptance.is_none()
            && self.graph.is_none() && self.upload.is_none() && self.channel.is_some()
    }
    /// Acceptance hands its Binding to the Engine on normal activation too.
    /// Only the Engine releasing that binding makes those stages recyclable.
    pub(crate) fn recycled_acceptance(
        acceptance: &Acceptance, engine: &crate::engine::ModelGpu<'_>,
    ) -> bool {
        engine.native.is_none() && acceptance.is_prepared() && !acceptance.has_binding()
    }
    /// Retain the same original owners, without copying or reconstructing
    /// them. A native Image retains its tensor Upload; a graph Image retains
    /// its residency, programs and optional deferred cache Upload.
    pub(crate) fn new(image:Activation,body:Body,upload:Option<Upload<'static>>,code:Code<'static>,
        resources:Resources<'static>,acceptance:Acceptance,
        residency:Option<(Residency,crate::platform::objects::RamBuffer,GraphMemory)>)->Self {
        let instance=body.instance();let state_tokens=resources.kv_tokens();
        let graph=residency.map(|(residency,_programs,memory)|{
            Graph{residency:Some(residency),_programs:Some(_programs),programs:code.programs(),memory}
        });
        Self{image,source:0,body:Some(body),upload,code:Some(code),graph,resources:Some(resources),acceptance:Some(acceptance),
            channel:None,returned:None,evicting_ram:false,pressure:false,retiring:false,released_meta:None,growth:None,growing:false,state_tokens,growth_attempt:None,operation:None,timing:Timing::default(),last:None,next:0,instance,failed:None}
    }
    fn validate(&self)->Result<()> {
        let code=self.code.as_ref().ok_or(Error::State)?;
        let resources=self.resources.as_ref().ok_or(Error::State)?;
        let acceptance=self.acceptance.as_ref().ok_or(Error::State)?;
        // The loaded parts: a native body read from this Image and its
        // completed upload, or a graph body and its mapped residency.
        let loaded=match self.body.as_ref(){
            Some(body) if body.is_native()=>body.instance()==self.instance
                &&self.image.directory()?.metadata().key==body.native_directory()?.metadata().key
                &&self.upload.as_ref().ok_or(Error::State)?.completed_step().is_ok(),
            Some(body)=>body.instance()==self.instance
                &&self.graph.as_ref().is_some_and(|g| g.residency.as_ref().is_some_and(|r|r.count()!=0)),
            None=>false,
        };
        if self.instance==0||!loaded||code.instance()!=self.instance||resources.instance()!=self.instance
            ||acceptance.instance()!=self.instance||!acceptance.is_prepared()
            ||!core::ptr::eq(resources.model(),code.model()?)
            ||code.completed_step().is_err()||resources.completed_step().is_err(){return Err(Error::State)}
        Ok(())
    }
    /// A later stage can become ready in THIS pass. Derive its pending
    /// physical demand from the same retained owners, without a second plan.
    fn device_demand(&self)->Result<bool>{
        if self.code.is_none(){
            if let (Some(body),Some(upload))=(self.body.as_ref(),self.upload.as_ref()){
                if body.is_native()&&upload.completed_step().is_ok(){return Code::needs_room(body)}
            }
        }
        if let Some(code)=self.code.as_ref().filter(|code|code.completed_step().is_ok()){
            return match self.resources.as_ref(){
                None=>Resources::needs_room(code,self.state_tokens,&self.growth),
                Some(resources)if resources.parked_state()=>resources.restore_needs_room(),
                Some(resources)if self.acceptance.is_none()&&resources.completed_step().is_ok()=>Acceptance::needs_room(resources),
                _=>Ok(false),
            }
        }
        Ok(false)
    }
    fn park_needs_ram(&self)->bool{
        if self.failed.is_some() || self.pressure || self.growing || self.acceptance.is_some()
            || !self.operation.is_some_and(|request|!request.resident)
            || !self.body.as_ref().is_some_and(|body|body.is_native()){return false}
        self.resources.as_ref().is_some_and(Resources::park_needs_ram)
    }
    /// The original owner progresses this Image's placement once per pass.
    /// # Safety
    /// Serialized with the registry/model owner and the same GPU Space. All
    /// returned/refused backing stays in this charged table through recovery.
    unsafe fn poll(&mut self,space:&mut crate::gpu::device::space::Space<'_>,now:u64)->Result<bool>{
        if self.failed.is_some(){return Ok(false)}
        let instance=crate::engine::owner::registry::get(self.instance)?;
        // Same Image Space, same resource mappings, and the original model
        // Device service one prefix transfer between other owner Steps.
        let maps=match self.resources.as_ref(){Some(r)=>r.mappings().unwrap_or(&[]),None=>&[]};
        let prefix_progress=match instance.engine.service_prefix(space,maps,
            crate::engine::owner::registry::object(self.instance)?,self.pressure||instance.state()==crate::InstanceState::Retired){
            Ok(progress)=>progress,
            Err(error)=>{self.log(c"ROLE_IMAGE prefix_service_failed",space);return Err(error)}
        };
        if self.evicting_ram {
            if instance.engine.prefix.enabled(){return Ok(true)}
            return self.evict_ram(space);
        }
        // Every fully evicted Image needs the same complete cold pipeline as
        // first activation. Only its one outer owner may reconstruct Body;
        // otherwise parallel native wakes retain mutually blocking half-loads.
        if self.body.is_none()
            && !self.evicting_ram && instance.placement_request().is_some_and(|r|r.resident) {
            return Ok(prefix_progress);
        }
        // Demand is data from retained wires. Reserve the physical budget
        // before stopping admission; accepted Requests continue to drain.
        if !self.growing && self.operation.is_none() && instance.state()==crate::InstanceState::Ready{
            let pending=instance.pending_state_tokens();
            let stats=crate::platform::objects::with_memory(|m|m.stats(crate::memory::Tier::Vram));
            let stamp=(pending,stats.free_bytes,stats.largest_free);
            if pending==0{self.growth_attempt=None;}
            if pending!=0 && self.growth_attempt!=Some(stamp){
                self.growth_attempt=Some(stamp);
                if let Some(resources)=self.resources.as_ref(){
                    if let Some(growth)=resources.reserve_growth(instance.reserved_state_tokens(resources.kv_page_tokens())?,pending)?{
                        self.state_tokens=growth.tokens();self.growth=Some(growth);self.growing=true;
                        instance.quiesce()?;self.log(c"ROLE_IMAGE state_growth_reserved",space);
                    }
                }
            }
        }
        if self.growing{
            if instance.state()==crate::InstanceState::Drained{instance.park()?;}
            if instance.state()==crate::InstanceState::Retained{instance.activate()?;}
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
                && (self.acceptance.as_ref().is_some_and(|a|Self::recycled_acceptance(a,&instance.engine))
                    || instance.state()==crate::InstanceState::Retired))
        {
            // Retirement allocates its own MMU/VA serials above `next`, and
            // `Allocation::retire` refuses a zero one. Nothing has set
            // `next` on this path: an `unload` posts no placement of its
            // own, and this pass runs before the scene's `load`. Build on
            // the engine's own last serial, which every earlier activation
            // used, so no retirement step reuses a submitted id.
            self.retiring=true;
            // The four stages know this Instance's queue id, RM handle and
            // compute geometry; the engine's own detached channel does not.
            // Capture them here, while the stages are still whole, for the
            // rebuild that follows an unload.
            if self.released_meta.is_none() && instance.engine.released.is_some() {
                if let Some(code)=self.code.as_ref() { self.released_meta=Some(code.channel_metadata()); }
            }
            self.next=self.next.max(instance.engine.serial).max(1);
            if !self.retire_stages(space,false)? { return Ok(true) }
            self.retiring=false;
        }
        let Some(request)=instance.placement_request()else{return Ok(prefix_progress)};
        // A graph Instance parks and re-activates over its retained GraphBody
        // and residency: no Body or Upload, the same Code, Resources and
        // Acceptance retired and rebuilt.
        if self.operation.is_none(){
            self.operation=Some(request);self.next=request.ticket;self.last=None;
            if request.resident{self.timing.begin(crate::platform::envelope::role_now_ns());}
            if !request.resident{
                self.validate()?;
                let (id,rm_handle,compute)=self.code.as_ref().unwrap().channel_metadata();
                let channel=instance.detach_placement_channel(request.ticket)?;
                self.channel=Some(crate::gpu::device::channels::Taken{id,rm_handle,compute,channel});
                self.code.as_ref().unwrap().model()?.retire();
            }else if let Some(body) = self.body.as_mut().filter(|b| b.is_native()) {
                body.resume_ram(self.next, now)?;
            }else if self.body.is_none(){
                let mut parts=self.image.take_parts(self.instance)?;
                parts.next_step=parts.next_step.max(request.ticket);
                self.body=Some(match Placed::new(parts,now){Ok(body)=>body,Err((e,body))=>{self.body=Some(body);return Err(e)}});
            }
            self.log(if request.resident{c"ROLE_IMAGE activate_begin"}else{c"ROLE_IMAGE park_begin"},space);
        }
        if self.operation!=Some(request){return Err(Error::Stale)}
        if !request.resident{
            if !self.retire_stages(space,!self.pressure&&self.body.as_ref().is_some_and(|b|b.is_native()))?{return Ok(true)}
            // These immutable backings are already charged and pinned in
            // RAM. Parking releases GPU state, never spends the retained RAM
            // again, and sheds it only after actual allocation pressure.
            if let body=self.body.as_ref().ok_or(Error::State)?{ if body.is_native(){body.retained_ram()?;} }
            instance.complete_model_park(request.ticket,self.last.as_ref().ok_or(Error::State)?.completed_step()?)?;
            self.operation=None;
            self.evicting_ram=self.pressure;
            self.log(c"ROLE_IMAGE parked",space);Ok(true)
        }else{
            if let (Some(body),Some(graph))=(self.body.as_ref().filter(|b| !b.is_native()),self.graph.as_ref()){
                // The banks stayed mapped in place: Code is rebuilt over the
                // same residency, on the channel the park returned.
                if self.code.is_none(){
                    activation_stage(&mut self.timing,TimedStage::Code,self.instance,request.ticket);
                    let taken=self.channel.take().ok_or(Error::State)?;
                    let input=body.input();
                    let payload=crate::image::ProgramPayload::new(
                        crate::image::FileRange{offset:0,bytes:input.len() as u64},input).map_err(|_|Error::Invalid)?;
                    let operands=graph.residency.as_ref().ok_or(Error::State)?.mappings()?;
                    let id=self.next.max(request.ticket).checked_add(1).ok_or(Error::Capacity)?;
                    match Code::new_graph(graph.programs,payload,body.model(),operands,crate::image::activation::code::CodeChannel::Own(taken),id,self.instance,space,now,self.image.factory()){
                        Ok(owner)=>self.code=Some(owner),Err((e,owner))=>{self.code=owner;return Err(e)}}
                }
            }else{
                activation_stage(&mut self.timing,TimedStage::Upload,self.instance,request.ticket);
                let body=self.body.as_mut().ok_or(Error::State)? else {return Err(Error::State)};
                if !body.is_native(){return Err(Error::State)}
                let body_done=body.poll(now)?;
                if self.upload.is_none(){
                    if Upload::needs_room(body)? {return Ok(true)}
                    // A park hands the channel to this owner on
                    // `detach_placement_channel`; an unload leaves it on the
                    // engine (`Gpu::released`). Take whichever exists: the
                    // rebuild needs the same channel the retired stages used.
                    let channel=match self.channel.take(){
                        Some(taken)=>taken,
                        None=>{
                            let channel=instance.engine.released.take().ok_or(Error::State)?;
                            let (id,rm_handle,compute)=self.released_meta.ok_or(Error::State)?;
                            crate::gpu::device::channels::Taken{id,rm_handle,compute,channel}
                        }
                    };
                    self.released_meta=None;
                    match Upload::new(body,channel,space,now){Ok(owner)=>self.upload=Some(owner),Err((e,owner,channel))=>{self.upload=owner;self.channel=channel;return Err(e)}}
                }
                let upload=self.upload.as_mut().unwrap();
                if !upload.poll(body,space,now)? || !body_done {return Ok(true)}
                activation_stage(&mut self.timing,TimedStage::Code,self.instance,request.ticket);
                let reused=self.code.as_ref().is_some_and(|c|c.parked_native());
                if reused{self.code.as_mut().unwrap().resume_native(body,upload)?;}
                if self.code.is_none(){
                    if Code::needs_room(body)?{return Ok(true)}
                    match Code::new(body,upload,space,now,self.image.factory()){Ok(owner)=>self.code=Some(owner),Err((e,owner))=>{self.code=owner;return Err(e)}}
                }
                if reused{self.log(c"ROLE_IMAGE code_reused",space);}
            }
            let code=self.code.as_mut().unwrap();
            if !code.poll(self.body.as_mut(),space,now)?{return Ok(true)}
            activation_stage(&mut self.timing,TimedStage::State,self.instance,request.ticket);
            if self.resources.as_ref().is_some_and(|resources|resources.parked_state()){
                if self.resources.as_ref().unwrap().restore_needs_room()?{return Ok(true)}
                self.resources.as_mut().unwrap().resume_state(code,space,now)?;
            }
            if self.resources.is_none(){
                if Resources::needs_room(code,self.state_tokens,&self.growth)?{return Ok(true)}
                match Resources::new_for_tokens(code,space,now,self.state_tokens,&mut self.growth){Ok(owner)=>self.resources=Some(owner),Err((e,owner))=>{self.resources=owner;return Err(e)}}
            }
            let resources=self.resources.as_mut().unwrap();
            if !resources.poll(self.body.as_mut(),space,now)?{return Ok(true)}
            let restored=resources.restored_state()&&self.acceptance.is_none();
            if self.acceptance.is_none(){
                activation_stage(&mut self.timing,TimedStage::Acceptance,self.instance,request.ticket);
                if Acceptance::needs_room(resources)?{return Ok(true)}
            }
            if restored{self.log(c"ROLE_IMAGE state_restored",space);}
            let resources=self.resources.as_mut().unwrap();
            if self.acceptance.is_none(){
                match Acceptance::new(resources,space,now){Ok(owner)=>self.acceptance=Some(owner),Err((e,owner))=>{self.acceptance=owner;return Err(e)}}
            }
            if !self.acceptance.as_mut().unwrap().poll(resources,space,now)?{return Ok(true)}
            activation_stage(&mut self.timing,TimedStage::Bind,self.instance,request.ticket);
            // Return this exact prepared owner to Engine on its next pass.
            // Only its reply can finish this placement and report Ready.
            Ok(true)
        }
    }
    fn prepared_binding(&mut self) -> Option<crate::Result<crate::image::activation::registration::PreparedBinding<'_>>> {
        let request=self.operation.filter(|request|request.resident)?;
        if self.failed.is_some() {return None}
        let acceptance=self.acceptance.as_mut()?;
        if !acceptance.is_prepared() || !acceptance.has_binding() {return None}
        let resources=match self.resources.as_ref() {Some(resources)=>resources,None=>return Some(Err(Error::State))};
        Some(crate::image::activation::registration::PreparedBinding::new(acceptance,resources,Some(request.ticket)))
    }
    unsafe fn binding_completed(&mut self,result:Result<()>,space:&crate::gpu::device::space::Space<'_>) -> Result<()> {
        let result=result.and_then(|()| {
            self.validate()?;
            let request=self.operation.filter(|request|request.resident).ok_or(Error::State)?;
            self.operation=None;self.last=None;self.growing=false;self.growth_attempt=None;
            activation_stage(&mut self.timing,TimedStage::Ready,self.instance,request.ticket);
            self.log(c"ROLE_IMAGE activated",space);Ok(())
        });
        if let Err(error)=result {
            self.failed=Some(error);self.log(c"ROLE_IMAGE placement_failed",space);
        }
        result
    }
    /// Shed only an already-drained parked body's immutable staging. A new
    /// activation may queue meanwhile; it waits for this same retirement and
    /// then uses the returned original reader, never a partly freed body.
    unsafe fn evict_ram(&mut self, space:&mut crate::gpu::device::space::Space<'_>) -> Result<bool> {
        // A parked native body can shed its retained modules on real RAM
        // pressure too. Their payload borrows end before Body returns parts.
        if let Some(resources)=self.resources.as_mut(){
            if !resources.retire(space,&mut self.next,&mut self.last)?{return Ok(true)}
            self.resources=None;
        }
        if let Some(code)=self.code.as_mut(){
            if !code.retire(space,&mut self.next,&mut self.last)?{return Ok(true)}
            self.code=None;
        }
        if let Some(graph)=self.graph.as_mut() {
            if !graph.retire(space,&mut self.next,&mut self.last)? {return Ok(true)}
            self.graph=None;
        }
        if let Some(body) = self.body.as_mut() {
            if !body.retire()? { return Ok(true); }
            let body = self.body.take().unwrap();
            match body.into_parts(self.next) {
                Ok(parts) => self.returned = Some(parts),
                Err((error,body)) => { self.body = Some(body); return Err(error); }
            }
        }
        if let Some(parts) = self.returned.take() {
            if let Err((error,parts)) = self.image.return_parts(parts) {
                self.returned = Some(parts); return Err(error);
            }
        }
        if self.image.graph().is_some() {self.image.retire_graph_context()?;}
        crate::engine::owner::registry::get(self.instance)?.release_prefix_ram()?;
        self.evicting_ram = false;
        self.pressure = false;
        self.log(c"ROLE_IMAGE ram_evicted", space);
        Ok(true)
    }
    /// Retire the four stage owners over the Image, newest first, each
    /// reporting `true` only after every selected retirement fenced. Native
    /// park retains immutable module mappings and their original upload proof;
    /// unload, pressure/body eviction and graph park retire code as well. Private model
    /// views always end before tensors are unmapped.
    unsafe fn retire_stages(&mut self, space:&mut crate::gpu::device::space::Space<'_>,keep_native_code:bool) -> Result<bool> {
        if let Some(owner)=self.acceptance.as_mut(){
            match owner.retire(space,&mut self.next,&mut self.last){
                Ok(false)=>return Ok(false),Ok(true)=>{},
                Err(error)=>{self.log(c"ROLE_IMAGE retire_commands_failed",space);return Err(error)}
            }
            self.acceptance=None;
        }
        if keep_native_code && !self.growing {
            if !self.resources.as_mut().ok_or(Error::State)?.park_state(space,&mut self.channel,&mut self.next,&mut self.last,crate::platform::envelope::role_now_ns())?{return Ok(false)}
        }else if let Some(owner)=self.resources.as_mut(){
            match owner.retire(space,&mut self.next,&mut self.last){
                Ok(false)=>return Ok(false),Ok(true)=>{},
                Err(error)=>{self.log(c"ROLE_IMAGE retire_state_failed",space);return Err(error)}
            }
            self.resources=None;
        }
        if keep_native_code {
            self.code.as_mut().ok_or(Error::State)?.park_native()?;
        }else if let Some(owner)=self.code.as_mut(){
            match owner.retire(space,&mut self.next,&mut self.last){
                Ok(false)=>return Ok(false),Ok(true)=>{},
                Err(error)=>{self.log(c"ROLE_IMAGE retire_code_failed",space);return Err(error)}
            }
            self.code=None;
        }
        if let Some(owner)=self.upload.as_mut(){
            match owner.retire(space,&mut self.next,&mut self.last){
                Ok(false)=>return Ok(false),Ok(true)=>{},
                Err(error)=>{self.log(c"ROLE_IMAGE retire_tensors_failed",space);return Err(error)}
            }
            self.upload=None;
        }
        if self.pressure {
            if let Some(graph)=self.graph.as_mut() {
                if !graph.retire(space,&mut self.next,&mut self.last)? {return Ok(false)}
                self.graph=None;
            }
        }
        Ok(true)
    }
    fn log(&self,label:&core::ffi::CStr,_space:&crate::gpu::device::space::Space<'_>){
        unsafe{
            use crate::log::{write_str,role_hex};
            write_str(label.as_ptr().cast());write_str(c" instance=".as_ptr().cast());role_hex(self.instance);
            if let Some(error)=self.failed{write_str(c" code=".as_ptr().cast());role_hex(error as u64);}
            write_str(c" next_step=".as_ptr().cast());role_hex(self.next);
            write_str(c" state_tokens=".as_ptr().cast());role_hex(u64::from(self.state_tokens));
            write_str(c" pressure=".as_ptr().cast());role_hex(u64::from(self.pressure));
            if let Some(growth)=self.growth.as_ref(){write_str(c" reserved_state_bytes=".as_ptr().cast());role_hex(growth.bytes());}
            let phase=if self.operation.is_some_and(|r|r.resident){
                if self.acceptance.is_some(){c"acceptance"}else if self.resources.is_some(){c"resources"}else if self.code.is_some(){c"code"}else if self.upload.is_some(){c"upload"}else{c"body"}
            }else{
                if self.acceptance.is_some(){c"commands"}else if self.resources.is_some(){c"state"}else if self.code.is_some(){c"code"}else if self.upload.is_some(){c"tensors"}else if self.body.is_some(){c"source"}else{c"reader"}
            };
            write_str(c" phase=".as_ptr().cast());write_str(phase.as_ptr().cast());
            for(tier,name)in[(crate::memory::Tier::Vram,c" vram_free="),(crate::memory::Tier::Ram,c" ram_free=")]{
                let free=crate::platform::objects::with_memory(|m|m.stats(tier).free_bytes);
                write_str(name.as_ptr().cast());role_hex(free);
            }
            if let Some(upload)=self.upload.as_ref(){
                if let Some(error)=upload.mmu_error(){write_str(c" upload_memory_error=".as_ptr().cast());role_hex(error as u64);}
            }
            write_str(c" objects=".as_ptr().cast());role_hex(crate::platform::objects::with_memory(|m|m.objects().count()) as u64);
            if let Some(resources)=self.resources.as_ref(){
                let bytes=resources.retained_state_bytes();
                if bytes!=0{write_str(c" retained_state_ram_bytes=".as_ptr().cast());role_hex(bytes);}
            }
            if let Some(code)=self.code.as_ref(){
                if let Ok((objects,bytes))=code.resident_modules(){
                    write_str(c" resident_code_objects=".as_ptr().cast());role_hex(objects as u64);
                    write_str(c" resident_code_bytes=".as_ptr().cast());role_hex(bytes);
                }
            }
            if let Some(body) = self.body.as_ref() {
                if let Ok((objects,bytes)) = body.retained_ram() {
                    write_str(c" retained_ram_objects=".as_ptr().cast());role_hex(objects as u64);
                    write_str(c" retained_ram_bytes=".as_ptr().cast());role_hex(bytes);
                }
            }
            write_str(c"; original_image_and_instance\n".as_ptr().cast());
        }
    }
}
/// Exclusive handoff of a fully evicted Instance to the one activation pipeline.
/// Owns its original Image/channel and any already reserved state; no new queue,
/// registry identity, model selection or device completion is manufactured.
pub(crate) struct ColdWake {
    pub image:Activation,
    pub source:u64,
    pub channel:crate::gpu::device::channels::Taken<'static>,
    pub request:crate::step::PlacementRequest,
    pub next:u64,
    pub state_tokens:u32,
    pub growth:Option<ReservedState>,
}

/// One exact charged table keeps the original completed stage owners alive.
/// No second object registry, allocation policy, model cache or device loop.
#[must_use = "Keep completed activations until all original users drain or actual reset"]
pub struct Retained { slots:Vec<Completed> }
impl Retained {
    /// # Safety
    /// The serialized owner; every handle points into its own pinned frame.
    pub unsafe fn new(catalogue: &BootCatalogue<'_>) -> Result<Self> {
        let mut slots=Vec::new();
        slots.try_reserve_exact(NativeSources::count(catalogue)?).map_err(|_|Error::Capacity)?;
        Ok(Self {slots})
    }
    /// Admit table growth before transferring any original stage owner.
    pub fn push(&mut self,completed:Completed)->core::result::Result<(),(Error,Completed)> {
        if let Err(error)=completed.validate().and_then(|()|self.slots.try_reserve(1).map_err(|_|Error::Capacity)) {
            return Err((error,completed));
        }
        self.slots.push(completed);Ok(())
    }
    #[cfg(test)]
    pub(crate) fn evicted_fixture(wakes:Vec<ColdWake>)->Self {
        Self{slots:wakes.into_iter().map(|wake|Completed{
            instance:wake.image.instance().unwrap(),image:wake.image,source:wake.source,
            body:None,upload:None,code:None,graph:None,resources:None,acceptance:None,
            channel:Some(wake.channel),returned:None,evicting_ram:false,pressure:false,retiring:false,
            released_meta:None,growth:wake.growth,growing:false,state_tokens:wake.state_tokens,
            growth_attempt:None,operation:None,timing:Timing::default(),last:None,next:wake.next,failed:None,
        }).collect()}
    }
    /// Source tokens follow catalogue slots, never the registry list head.
    pub unsafe fn fork_source(&self,source:u64,next:u64,now:u64)
        ->core::result::Result<Activation,(Error,Option<Activation>)>
    {
        self.slots.iter().find(|owner|owner.source==source).ok_or((Error::Stale,None))?
            .image.fork(next,now)
    }
    /// The same owner pass services park and re-activation for retained Images.
    /// # Safety
    /// Original single owner, registry and GPU Space are serialized here.
    pub unsafe fn poll(&mut self,space:&mut crate::gpu::device::space::Space<'_>,now:u64)->bool{
        let mut moved=false;
        for i in 0..self.slots.len(){
            // A wake can need the same weight extents as first activation.
            // Keep its original owner intact while another idle Image drains.
            let current=&*self.slots.as_ptr().add(i);
            let waiting=current.failed.is_none()&&!current.evicting_ram&&!current.pressure
                &&current.body.is_some()&&current.upload.is_none()&&current.image.header().is_ok_and(|header|
                    Upload::retained_demand(header).unwrap_or(false))
                &&crate::engine::owner::registry::get(current.instance).is_ok_and(|instance|
                    instance.placement_request().is_some_and(|request|request.resident));
            let exclude=current.instance;
            if waiting {
                // No idle victim in THIS pass is not an allocation grant.
                // Keep the original cold owner/channel intact until another
                // activation or live Request drains and yields its backing.
                moved|=self.request_pressure(exclude);continue;
            }
            let (waiting_device,waiting_ram,waiting_save)={
                let owner=&mut*self.slots.as_mut_ptr().add(i);
                match owner.poll(space,now){Ok(progress)=>moved|=progress,Err(error)=>{
                    owner.failed=Some(error);
                    if let Ok(instance)=crate::engine::owner::registry::get(owner.instance){instance.fail_model_placement(error);}
                    owner.log(c"ROLE_IMAGE placement_failed",space);
                }}
                let restoring=owner.failed.is_none()&&owner.operation.is_some_and(|r|r.resident);
                (restoring&&owner.device_demand().unwrap_or(false),
                 restoring&&owner.body.as_ref().is_some_and(|body|body.ram_demand().is_some()),
                 owner.park_needs_ram())
            };
            // Release the current owner borrow before selecting a different
            // victim in this same table. A stage with no idle victim refuses;
            // it never waits forever or reports a fabricated completion.
            if waiting_device {
                if self.request_pressure(exclude){moved=true;}else{
                    let owner=&mut*self.slots.as_mut_ptr().add(i);
                    owner.failed=Some(Error::Capacity);
                    if let Ok(instance)=crate::engine::owner::registry::get(exclude){instance.fail_model_placement(Error::Capacity);}
                    owner.log(c"ROLE_IMAGE placement_failed",space);
                }
            }
            // Saving retained state has the same real RAM admission as a
            // Body. Keep this Image's original state/channel while an OTHER
            // idle Image drains; a still-activating neighbour may become that
            // victim on a later pass. Prefix/device work keeps progressing.
            if waiting_save {moved|=self.request_pressure(exclude);}
            if waiting_ram && !self.request_ram_reclaim() {
                if let Some(body) = (*self.slots.as_mut_ptr().add(i)).body.as_mut() { body.refuse_ram(); }
            }
        }moved
    }
    pub(crate) fn prepared_binding(&mut self) -> Option<(u64,Result<crate::image::activation::registration::PreparedBinding<'_>>)> {
        for owner in &mut self.slots {
            let instance=owner.instance;
            if let Some(result)=owner.prepared_binding() {return Some((instance,result))}
        }
        None
    }
    pub(crate) unsafe fn binding_completed(&mut self,instance:u64,result:Result<()>,
        space:&crate::gpu::device::space::Space<'_>) -> Result<()> {
        self.slots.iter_mut().find(|owner|owner.instance==instance).ok_or(Error::Stale)?
            .binding_completed(result,space)
    }
    /// A failed RAM admission asks the same owner for one parked body or an
    /// idle Instance. Accepted Request, copy and DMA users drain first.
    /// # Safety
    /// Serialized with this retained table and the canonical registry.
    pub unsafe fn request_ram_reclaim(&mut self) -> bool {
        self.request_pressure(0)
    }
    /// One idle Image yields its original VRAM and RAM. Existing
    /// pressure retirement runs to completion before selecting another victim.
    /// Live Requests, pending copies and the requesting Instance are excluded.
    /// # Safety
    /// Same serialized owner, registry and retained-stage table as poll.
    pub unsafe fn request_pressure(&mut self,exclude:u64) -> bool {
        for index in 0..self.slots.len() {
            let owner=&*self.slots.as_ptr().add(index);
            if owner.instance!=exclude&&(owner.evicting_ram||owner.pressure){return true;}
        }
        for index in 0..self.slots.len() {
            let owner = &mut *self.slots.as_mut_ptr().add(index);
            if owner.instance==exclude||owner.failed.is_some()||owner.operation.is_some()
                ||owner.growing||owner.retiring||owner.body.is_none(){continue}
            let Ok(instance)=crate::engine::owner::registry::get(owner.instance)else{continue};
            if !instance.engine.prefix.is_idle(){continue}
            if instance.state()==crate::InstanceState::Retained&&owner.upload.is_none()
                &&owner.code.as_ref().is_none_or(|code|code.parked_native())
                &&owner.resources.as_ref().is_none_or(|resources|resources.parked_state())&&owner.acceptance.is_none(){
                owner.pressure=true;owner.evicting_ram=true;return true;
            }
            if instance.park_idle().unwrap_or(false){owner.pressure=true;return true;}
        }
        false
    }
    /// Original fully evicted owners only. Engine chooses which registered
    /// Instance has an actual resident placement request; no registry is read
    /// or duplicated here.
    pub(crate) fn cold_instances(&self)->impl Iterator<Item=u64>+'_ {
        self.slots.iter().filter(|owner|owner.cold()).map(|owner|owner.instance)
    }
    /// Move the same selected owner into the vacant common pipeline. Refusing
    /// a stale input leaves its Frame/channel in this original retained table.
    pub(crate) fn take_cold_wake(&mut self,instance:u64,request:crate::step::PlacementRequest)->Result<ColdWake> {
        if !request.resident{return Err(Error::State)}
        let index=self.slots.iter().position(|owner|owner.instance==instance&&owner.cold()).ok_or(Error::Stale)?;
        let mut owner=self.slots.remove(index);
        Ok(ColdWake{image:owner.image,source:owner.source,channel:owner.channel.take().unwrap(),request,
            next:owner.next,state_tokens:owner.state_tokens,growth:owner.growth.take()})
    }
    /// A new graph's capture addresses must not alias a Ready neighbour.
    /// Retire its actual conflicting mappings and body through the same
    /// pressure path before preparing this one's residency.
    pub(crate) unsafe fn request_graph_aliases(&mut self,exclude:u64,directory:&crate::image::Directory<'_>)->bool {
        for owner in &self.slots {
            if owner.instance!=exclude && owner.image.graph().is_some() && (owner.pressure||owner.evicting_ram) {return true}
        }
        for owner in &mut self.slots {
            if owner.instance==exclude || owner.failed.is_some() || owner.operation.is_some()
                || owner.growing || owner.retiring {continue}
            let conflict=owner.graph.as_ref().and_then(|g|g.residency.as_ref())
                .is_some_and(|r|r.conflicts(directory));
            if !conflict {continue}
            let Ok(instance)=crate::engine::owner::registry::get(owner.instance)else{continue};
            if !instance.engine.prefix.is_idle(){continue}
            if instance.park_idle().unwrap_or(false) {owner.pressure=true;}
            // A live neighbour must drain before its captured VAs can move;
            // continue serving it instead of failing a new reservation.
            return true;
        }
        false
    }
    pub fn len(&self) -> usize {
        self.slots.len()
    }
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }
}
