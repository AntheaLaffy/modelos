// SPDX-License-Identifier: MIT
//! Catalogue iteration and retained completed Image activations.
//! These own data and pins only; the original boot/Engine pass progresses every
//! disk, mapping, upload and binding through its existing stages.
use crate::image::activation::{
    acceptance::Acceptance, body::Body, code::Code, resources::Resources, upload::Upload,
    Activation, Parts,
};
use crate::{
    engine::step::Status,
    image::{loading::NativeSources, BootCatalogue},
    platform::objects::RamBuffer,
    Error, Result,
};
use core::{
    mem::{align_of, size_of},
    ptr,
};

/// All original stage owners after binding. Their references target pinned
/// charged frames, never the address of this movable collection of handles.
#[must_use = "Retain all source, payload, mapping and compiler pins through final users or reset"]
pub struct Completed {
    image:Activation,
    body:Option<Body>,upload:Option<Upload<'static>>,code:Option<Code<'static>>,
    resources:Option<Resources<'static>>,acceptance:Option<Acceptance>,
    channel:Option<crate::gpu::device::channels::Taken<'static>>,
    returned:Option<Parts>,
    operation:Option<crate::step::PlacementRequest>,
    last:Option<crate::gpu::device::space::Retirement>,
    next:u64,instance:u64,failed:Option<Error>,
}
impl Completed {
    /// Retain the same original owners, without copying or reconstructing them.
    pub fn new(image:Activation,body:Body,upload:Upload<'static>,code:Code<'static>,resources:Resources<'static>,acceptance:Acceptance)->Self {
        let instance=body.instance();
        Self{image,body:Some(body),upload:Some(upload),code:Some(code),resources:Some(resources),acceptance:Some(acceptance),
            channel:None,returned:None,operation:None,last:None,next:0,instance,failed:None}
    }
    fn validate(&self)->Result<()> {
        let body=self.body.as_ref().ok_or(Error::State)?;
        let code=self.code.as_ref().ok_or(Error::State)?;
        let resources=self.resources.as_ref().ok_or(Error::State)?;
        let acceptance=self.acceptance.as_ref().ok_or(Error::State)?;
        if self.instance==0||body.instance()!=self.instance||code.instance()!=self.instance||resources.instance()!=self.instance
            ||acceptance.instance()!=self.instance||!acceptance.is_prepared()
            ||self.image.directory()?.metadata().key!=body.directory()?.metadata().key
            ||!core::ptr::eq(resources.model(),code.model()?)
            ||self.upload.as_ref().ok_or(Error::State)?.completed_step()?.status()!=Status::Complete
            ||code.completed_step()?.status()!=Status::Complete||resources.completed_step()?.status()!=Status::Complete{return Err(Error::State)}
        Ok(())
    }
    /// The original owner progresses this Image's placement once per pass.
    /// # Safety
    /// Serialized with the registry/model owner and the same GPU Space. All
    /// returned/refused backing stays in this charged table through recovery.
    unsafe fn poll(&mut self,space:&mut crate::gpu::device::space::Space<'_>,now:u64,tokenizer:&[u8])->Result<bool>{
        if self.failed.is_some(){return Ok(false)}
        let instance=crate::engine::owner::registry::get(self.instance)?;
        let Some(request)=instance.placement_request()else{return Ok(false)};
        if self.operation.is_none(){
            self.operation=Some(request);self.next=request.ticket;self.last=None;
            if !request.resident{
                self.validate()?;
                let (id,rm_handle,compute)=self.code.as_ref().unwrap().channel_metadata();
                let channel=instance.detach_placement_channel(request.ticket)?;
                self.channel=Some(crate::gpu::device::channels::Taken{id,rm_handle,compute,channel});
                self.code.as_ref().unwrap().model()?.retire();
            }else{
                let mut parts=self.image.take_parts(tokenizer)?;
                parts.next_step=parts.next_step.max(request.ticket);
                self.body=Some(match Body::new(parts,now){Ok(body)=>body,Err((e,body))=>{self.body=Some(body);return Err(e)}});
            }
            self.log(if request.resident{c"ROLE_IMAGE activate_begin"}else{c"ROLE_IMAGE park_begin"},space);
        }
        if self.operation!=Some(request){return Err(Error::Stale)}
        if !request.resident{
            if let Some(owner)=self.acceptance.as_mut(){
                if !owner.retire(space,&mut self.next,&mut self.last)?{return Ok(true)}
                self.acceptance=None;
            }
            if let Some(owner)=self.resources.as_mut(){
                if !owner.retire(space,&mut self.next,&mut self.last)?{return Ok(true)}
                self.resources=None;
            }
            if let Some(owner)=self.code.as_mut(){
                if !owner.retire(space,&mut self.next,&mut self.last)?{return Ok(true)}
                self.code=None;
            }
            if let Some(owner)=self.upload.as_mut(){
                if !owner.retire(space,&mut self.next,&mut self.last)?{return Ok(true)}
                self.upload=None;
            }
            if let Some(owner)=self.body.as_mut(){
                if !owner.retire()?{return Ok(true)}
                let body=self.body.take().unwrap();
                match body.into_parts(self.next){Ok(parts)=>self.returned=Some(parts),Err((e,body))=>{self.body=Some(body);return Err(e)}}
            }
            if let Some(parts)=self.returned.take(){
                if let Err((e,parts))=self.image.return_parts(parts){self.returned=Some(parts);return Err(e)}
            }
            instance.complete_model_park(request.ticket,self.last.as_ref().ok_or(Error::State)?.completed_step()?)?;
            self.operation=None;self.log(c"ROLE_IMAGE parked",space);Ok(true)
        }else{
            let body=self.body.as_mut().ok_or(Error::State)?;
            if !body.poll(now)?{return Ok(true)}
            if self.upload.is_none(){
                let channel=self.channel.take().ok_or(Error::State)?;
                match Upload::new(body,channel,space,now){Ok(owner)=>self.upload=Some(owner),Err((e,owner,channel))=>{self.upload=owner;self.channel=channel;return Err(e)}}
            }
            let upload=self.upload.as_mut().unwrap();
            if !upload.poll(space,now)?{return Ok(true)}
            if self.code.is_none(){
                match Code::new(body,upload,space,now,self.image.factory()){Ok(owner)=>self.code=Some(owner),Err((e,owner))=>{self.code=owner;return Err(e)}}
            }
            let code=self.code.as_mut().unwrap();
            if !code.poll(space,now)?{return Ok(true)}
            if self.resources.is_none(){
                match Resources::new(code,space,now){Ok(owner)=>self.resources=Some(owner),Err((e,owner))=>{self.resources=owner;return Err(e)}}
            }
            let resources=self.resources.as_mut().unwrap();
            if !resources.poll(space,now)?{return Ok(true)}
            if self.acceptance.is_none(){
                match Acceptance::new(resources,space,now){Ok(owner)=>self.acceptance=Some(owner),Err((e,owner))=>{self.acceptance=owner;return Err(e)}}
            }
            if !self.acceptance.as_mut().unwrap().poll(resources,space,now)?{return Ok(true)}
            bind_image(self.acceptance.as_mut().unwrap(), resources, Some(request.ticket))?;
            self.validate()?;self.operation=None;self.last=None;
            self.log(c"ROLE_IMAGE activated",space);Ok(true)
        }
    }
    fn log(&self,label:&core::ffi::CStr,_space:&crate::gpu::device::space::Space<'_>){
        unsafe{
            use crate::log::{write_str,role_hex};
            write_str(label.as_ptr().cast());write_str(c" instance=".as_ptr().cast());role_hex(self.instance);
            if let Some(error)=self.failed{write_str(c" code=".as_ptr().cast());role_hex(error as u64);}
            write_str(c" next_step=".as_ptr().cast());role_hex(self.next);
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
            write_str(c"; original_image_and_instance\n".as_ptr().cast());
        }
    }
}
/// One exact charged table keeps the original completed stage owners alive.
/// No second object registry, allocation policy, model cache or device loop.
#[must_use = "Keep completed activations until all original users drain or actual reset"]
pub struct Retained {
    _metadata: Option<RamBuffer>,
    slots: *mut Completed,
    len: usize,
    capacity: usize,
}
impl Retained {
    /// # Safety
    /// The serialized original owner, after Memory/direct-map initialization.
    /// All sources/frames must remain pinned; dropping this table grants no free.
    pub unsafe fn new(catalogue: &BootCatalogue<'_>) -> Result<Self> {
        let capacity = NativeSources::count(catalogue)?;
        if capacity == 0 {
            return Ok(Self {
                _metadata: None,
                slots: ptr::null_mut(),
                len: 0,
                capacity,
            });
        }
        let bytes = capacity
            .checked_mul(size_of::<Completed>())
            .filter(|n| *n <= isize::MAX as usize)
            .ok_or(Error::Capacity)?;
        let metadata = RamBuffer::allocate(4, bytes as u64, align_of::<Completed>() as u64)
            .map_err(|_| Error::Capacity)?;
        let slots = metadata.pointer().cast();
        Ok(Self {
            _metadata: Some(metadata),
            slots,
            len: 0,
            capacity,
        })
    }
    /// Transfer successful owners only. Any refusal returns every original
    /// resource handle intact so the caller can retain it for recovery.
    pub fn push(&mut self, completed: Completed) -> core::result::Result<(), (Error, Completed)> {
        let admitted = completed.validate().and_then(|()| {
            if self.len >= self.capacity {
                Err(Error::Capacity)
            } else {
                Ok(())
            }
        });
        if let Err(e) = admitted {
            return Err((e, completed));
        }
        unsafe {
            self.slots.add(self.len).write(completed);
        }
        self.len += 1;
        Ok(())
    }
    /// The same owner pass services park and re-activation for retained Images.
    /// # Safety
    /// Original single owner, registry and GPU Space are serialized here.
    pub unsafe fn poll(&mut self,space:&mut crate::gpu::device::space::Space<'_>,now:u64,tokenizer:&[u8])->bool{
        let mut moved=false;
        for i in 0..self.len{
            let owner=&mut*self.slots.add(i);
            match owner.poll(space,now,tokenizer){Ok(progress)=>moved|=progress,Err(error)=>{
                owner.failed=Some(error);
                if let Ok(instance)=crate::engine::owner::registry::get(owner.instance){instance.fail_model_placement(error);}
                owner.log(c"ROLE_IMAGE placement_failed",space);
            }}
        }moved
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Consume Image's fenced Binding for the same registered Instance. Refusals
/// return to that Image owner; no channel or operand lease is dropped here.
/// # Safety
/// The single Engine/boot owner retains all Image stages and the exact
/// resource Step through model drainage, placement or reset recovery.
pub unsafe fn bind_image(
    acceptance: &mut Acceptance,
    resources: &Resources<'static>,
    reactivation: Option<u64>,
) -> Result<()> {
    if acceptance.instance() != resources.instance() { return Err(Error::Stale); }
    let step = resources.completed_step()?;
    let binding = acceptance.take_binding()?;
    let result = match crate::engine::owner::registry::get(acceptance.instance()) {
        Ok(instance) => match reactivation {
            Some(ticket) => instance.bind_model_reactivation(binding, step, ticket),
            None => instance.bind_model_activation(binding, step),
        },
        Err(error) => Err((error, binding)),
    };
    match result {
        Ok(()) => Ok(()),
        Err((error, binding)) => {
            acceptance.refuse_binding(error, binding);
            Err(error)
        }
    }
}
