// SPDX-License-Identifier: MIT
//! Instance-lifetime metadata in ObjectMemory, serialized by the model owner.
use super::{checked,Gpu};
use crate::{memory::ObjectId, Engine, Error, Image, Instance, InstanceState, InstanceWorkspace, InstanceWorkspaceLayout, Policy, Result};
use core::{mem::{align_of, size_of, MaybeUninit}, ptr::{addr_of, addr_of_mut, null_mut}};
extern "C" {
    fn mos_role_ram_alloc(kind:u32, bytes:u64, alignment:u64, id:*mut ObjectId)->i32;
    fn mos_role_object_free(id:ObjectId)->i32;
    fn mos_owner_ram_address(id:ObjectId, bytes:u64)->*mut core::ffi::c_void;
}
struct Entry {
    owner: ObjectId,
    workspace_owner:ObjectId,
    workspace_bytes:u64,
    id: u64,
    image: u64,
    format: u32,
    next: *mut Entry,
    ready: bool,
    // Public model identity belongs to the logical Instance, including its
    // Retired state. It must not borrow the unloaded backend's directory.
    name: [u8;256],
    failed: MaybeUninit<Gpu>,
    instance: MaybeUninit<Instance<Gpu>>,
}
static mut HEAD:*mut Entry = null_mut();
static mut NEXT:u64 = 0;
#[repr(C)]
pub struct Info { pub id:u64, pub image:u64, pub state:u64, pub live:u64 }
pub fn state_code(state:InstanceState)->u64 {
    match state {
        InstanceState::Retired=>0, InstanceState::Ready=>1,
        InstanceState::Quiescing=>2, InstanceState::Drained=>3,
        InstanceState::Failed=>4, InstanceState::Retained=>5,
        InstanceState::Restoring=>6, InstanceState::Parking=>7,
    }
}
unsafe fn find(id:u64)->Result<*mut Entry> {
    if id==0 {return Err(Error::Stale);}
    let mut p=*addr_of!(HEAD);
    while !p.is_null() {
        if (*p).id==id {return Ok(p);}
        p=(*p).next;
    }
    Err(Error::Stale)
}
pub unsafe fn get(id:u64)->Result<&'static mut Instance<Gpu>> {
    let p=find(id)?;
    if !(*p).ready {return Err(Error::Quarantined);}
    Ok((*p).instance.assume_init_mut())
}
unsafe fn owned_name(context:*mut core::ffi::c_void)->Result<[u8;256]> {
    extern "C" {fn mos_engine_instance_name(context:*mut core::ffi::c_void)->*const u8;}
    let source=mos_engine_instance_name(context);
    if source.is_null(){return Err(Error::Invalid);}
    let mut name=[0;256];
    // Match the existing posted-text name ABI. Source is a caller-held C
    // string, copied while the admitted descriptor/context remains alive.
    for i in 0..name.len(){
        name[i]=source.add(i).read();
        if name[i]==0{return if i!=0{Ok(name)}else{Err(Error::Invalid)};}
    }
    Err(Error::Invalid)
}
pub unsafe fn model_name(id:u64)->Result<*const core::ffi::c_char> {
    let p=find(id)?;if !(*p).ready{return Err(Error::Quarantined);}
    Ok(core::ptr::addr_of!((*p).name).cast())
}
pub unsafe fn image_key(id:u64)->Result<u64> {
    let p=find(id)?;if !(*p).ready{return Err(Error::Quarantined);}
    Ok((*p).image)
}
pub unsafe fn image_format(id:u64)->Result<crate::image::ImageFormat> {
    let p=find(id)?;if !(*p).ready{return Err(Error::Quarantined);}
    crate::image::ImageFormat::try_from((*p).format).map_err(|_|Error::Invalid)
}
unsafe fn owned_format(context:*mut core::ffi::c_void)->Result<u32> {
    extern "C" {fn mos_engine_instance_format(context:*mut core::ffi::c_void)->u32;}
    let format=mos_engine_instance_format(context);
    crate::image::ImageFormat::try_from(format).map_err(|_|Error::Invalid)?;
    Ok(format)
}
unsafe fn workspace(entry:*mut Entry,image:&Image)->Result<InstanceWorkspace> {
    let layout=InstanceWorkspaceLayout::for_image(image)?;
    let mut id=ObjectId{namespace:0,slot:0,generation:0};
    checked(mos_role_ram_alloc(4,layout.bytes as u64,8,&mut id))?;
    // Publish ownership before inspecting the address. Failed admission still
    // has the original registry Entry, never an unreachable accepted Object.
    (*entry).workspace_owner=id;(*entry).workspace_bytes=layout.bytes as u64;
    let raw=mos_owner_ram_address(id,layout.bytes as u64).cast::<u8>();
    InstanceWorkspace::bind(image,raw,layout.bytes)
}
unsafe fn free_workspace(p:*mut Entry)->Result<()> {
    if (*p).workspace_bytes!=0 {
        checked(mos_role_object_free((*p).workspace_owner))?;(*p).workspace_bytes=0;
    }Ok(())
}
pub unsafe fn prepare(image_hint:u64, policy:Policy,
    prepare:impl FnOnce(&mut Gpu)->Result<(u64,Image)>)->Result<u64> {
    let id=(*addr_of!(NEXT)).checked_add(1).ok_or(Error::Capacity)?;
    let mut owner=ObjectId{namespace:0,slot:0,generation:0};
    checked(mos_role_ram_alloc(4,size_of::<Entry>() as u64,align_of::<Entry>() as u64,&mut owner))?;
    let p=mos_owner_ram_address(owner,size_of::<Entry>() as u64).cast::<Entry>();
    if p.is_null() {let _=mos_role_object_free(owner);return Err(Error::Engine);}
    addr_of_mut!((*p).owner).write(owner);addr_of_mut!((*p).id).write(id);
    addr_of_mut!((*p).workspace_owner).write(ObjectId{namespace:0,slot:0,generation:0});
    addr_of_mut!((*p).workspace_bytes).write(0);
    addr_of_mut!((*p).format).write(0);addr_of_mut!((*p).image).write(image_hint);addr_of_mut!((*p).next).write(*addr_of!(HEAD));
    addr_of_mut!((*p).ready).write(false);addr_of_mut!(NEXT).write(id);
    let mut engine=Gpu::new();
    let prepared=prepare(&mut engine).and_then(|(key,image)| {
        let format=if engine.context.is_null() {
            image.format() as u32
        } else {
            owned_format(engine.context)?
        };
        let name=if engine.context.is_null() {
            image.name()
        } else {
            owned_name(engine.context)?
        };
        engine.format = format;
        // A model's Step builder says whether one Step may carry prompts and
        // decode rows together; record it once, at creation.
        extern "C" {fn mos_engine_instance_mixed(context:*mut core::ffi::c_void)->i32;}
        engine.mixed = !engine.context.is_null()
            && unsafe { mos_engine_instance_mixed(engine.context) } == 1;
        extern "C" {fn mos_engine_instance_gather_ns(context:*mut core::ffi::c_void)->u64;}
        engine.gather_ns = if engine.context.is_null() {
            0
        } else {
            unsafe { mos_engine_instance_gather_ns(engine.context) }
        };
        let storage=workspace(p,&image)?;Ok((key,image,name,format,storage))
    });
    let (image_key,image,name,format,storage)=match prepared {Ok(prepared)=>prepared,Err(error)=> {
        if engine.context.is_null() && free_workspace(p).is_ok() && mos_role_object_free(owner)==0 {return Err(error);}
        // Accepted/uncertain hardware still has an explicit owner even though
        // no usable Instance was published. Management can see and retire it.
        if !engine.context.is_null() {
            extern "C" {fn mos_engine_instance_image(context:*mut core::ffi::c_void)->u64;}
            addr_of_mut!((*p).image).write(mos_engine_instance_image(engine.context));
        }
        addr_of_mut!((*p).failed).write(MaybeUninit::new(engine));
        addr_of_mut!(HEAD).write(p);
        return Err(Error::Quarantined);
    }};
    addr_of_mut!((*p).format).write(format);addr_of_mut!((*p).image).write(image_key);
    addr_of_mut!((*p).name).write(name);
    Instance::loaded_into((*p).instance.as_mut_ptr(),image,engine,policy,storage);
    addr_of_mut!((*p).ready).write(true);addr_of_mut!(HEAD).write(p);
    Ok(id)
}
/// The caller retains the prepared engine unless this succeeds. Its Image
/// activation and device/CPU fences finished before this ownership transfer.
pub unsafe fn adopt(image_key:u64,image:Image,engine:Gpu,policy:Policy)->Result<u64> {
    let format=owned_format(engine.context)?;
    let name=owned_name(engine.context)?; // rejection leaves the caller's context owned
    let id=(*addr_of!(NEXT)).checked_add(1).ok_or(Error::Capacity)?;
    let mut owner=ObjectId{namespace:0,slot:0,generation:0};
    checked(mos_role_ram_alloc(4,size_of::<Entry>() as u64,align_of::<Entry>() as u64,&mut owner))?;
    let p=mos_owner_ram_address(owner,size_of::<Entry>() as u64).cast::<Entry>();
    if p.is_null() {let _=mos_role_object_free(owner);return Err(Error::Engine);}
    addr_of_mut!((*p).owner).write(owner);addr_of_mut!((*p).id).write(id);
    addr_of_mut!((*p).workspace_owner).write(ObjectId{namespace:0,slot:0,generation:0});
    addr_of_mut!((*p).workspace_bytes).write(0);
    addr_of_mut!((*p).format).write(format);addr_of_mut!((*p).image).write(image_key);addr_of_mut!((*p).next).write(*addr_of!(HEAD));
    addr_of_mut!((*p).name).write(name);
    let storage=match workspace(p,&image) {Ok(storage)=>storage,Err(error)=> {
        if free_workspace(p).is_ok()&&mos_role_object_free(owner)==0 {return Err(error);}
        (*p).ready=false;(*p).failed=MaybeUninit::new(Gpu::new());
        addr_of_mut!(NEXT).write(id);addr_of_mut!(HEAD).write(p);
        return Err(Error::Quarantined);
    }};
    Instance::loaded_into((*p).instance.as_mut_ptr(),image,engine,policy,storage);
    addr_of_mut!((*p).ready).write(true);addr_of_mut!(NEXT).write(id);addr_of_mut!(HEAD).write(p);
    Ok(id)
}
pub unsafe fn next(after:u64)->Result<Option<Info>> {
    let p=if after==0 {*addr_of!(HEAD)} else {(*find(after)?).next};
    if p.is_null() {return Ok(None);}
    let (state,live)=if (*p).ready {
        let s=(*p).instance.assume_init_ref();(state_code(s.state()),s.accounting().live)
    } else {(4,0)};
    Ok(Some(Info{id:(*p).id,image:(*p).image,state,live}))
}
pub unsafe fn destroy(id:u64)->Result<()> {
    let p=find(id)?;
    if (*p).ready {
        if (*p).instance.assume_init_ref().state()!=InstanceState::Retired {return Err(Error::State);}
    } else {
        let engine=(*p).failed.assume_init_mut();
        if !engine.context.is_null() {engine.unload()?;}
    }
    free_workspace(p)?;
    // The workspace may now be gone even if freeing the Entry is refused.
    // Reject get/reload rather than exposing retired tables that no longer
    // have backing. Retry destruction keeps this metadata-only owner reachable.
    (*p).ready=false;(*p).failed=MaybeUninit::new(Gpu::new());
    let mut previous=null_mut::<Entry>();let mut at=*addr_of!(HEAD);
    while at!=p {previous=at;at=(*at).next;}
    let next=(*p).next;let owner=(*p).owner;
    // A rejected free keeps the entry reachable, including its quarantine.
    checked(mos_role_object_free(owner))?;
    if previous.is_null() {addr_of_mut!(HEAD).write(next);} else {(*previous).next=next;}
    Ok(())
}

#[cfg(test)]
#[path="registry_tests.rs"]
mod tests;
