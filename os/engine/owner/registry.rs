// SPDX-License-Identifier: MIT
//! Instance-lifetime metadata in ObjectMemory, serialized by the model owner.
use super::Gpu;
#[cfg(any(not(feature="kernel"),test))]
use super::checked;
use crate::{memory::ObjectId, Engine, Error, Image, Instance, InstanceState, InstanceWorkspace, InstanceWorkspaceLayout, Policy, Result};
use core::{mem::{align_of, size_of, MaybeUninit}, ptr::{addr_of, addr_of_mut, null_mut}};
#[cfg(any(not(feature="kernel"),test))]
extern "C" {
    fn mos_role_ram_alloc(kind:u32, bytes:u64, alignment:u64, id:*mut ObjectId)->i32;
    fn mos_role_object_free(id:ObjectId)->i32;
    fn mos_owner_ram_address(id:ObjectId, bytes:u64)->*mut core::ffi::c_void;
}
/// Production uses the canonical typed Rust ObjectMemory port. Host fixtures
/// retain their injected allocation failures without adding a runtime ABI.
unsafe fn allocate(bytes:u64,alignment:u64)->Result<ObjectId>{
    #[cfg(all(feature="kernel",not(test)))]
    {crate::platform::objects::ram_alloc(4,bytes,alignment).map_err(|_|Error::Engine)}
    #[cfg(any(not(feature="kernel"),test))]
    {let mut id=ObjectId{namespace:0,slot:0,generation:0};
     checked(mos_role_ram_alloc(4,bytes,alignment,&mut id))?;Ok(id)}
}
unsafe fn free_object(id:ObjectId)->Result<()>{
    #[cfg(all(feature="kernel",not(test)))]
    {crate::platform::objects::object_free(id).map_err(|_|Error::Engine)}
    #[cfg(any(not(feature="kernel"),test))]
    {checked(mos_role_object_free(id))}
}
// The original ABI returns a PHYSICAL address. Production writes require the
// validated direct-map CPU alias. Host fixtures supply real Box aliases via
// their existing mock port; that seam never adds a kernel identity mapping.
unsafe fn cpu_address(id:ObjectId,bytes:u64)->*mut u8{
    // A kernel-feature test build has no provisioned pool, and its tests
    // supply the address callback themselves, so it takes that path too.
    #[cfg(all(feature="kernel",not(test)))]
    {crate::platform::objects::ram_cpu_address(id,bytes)}
    #[cfg(any(not(feature="kernel"),test))]
    {mos_owner_ram_address(id,bytes).cast()}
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
/// One Instance's identity and live accounting, as management reads it.
#[repr(C)]
pub struct Info { pub id:u64, pub image:u64, pub state:u64, pub live:u64 }
/// The numeric state code the management ABI reports for `state`.
pub fn state_code(state:InstanceState)->u64 {
    match state {
        InstanceState::Retired=>0, InstanceState::Ready=>1,
        InstanceState::Quiescing=>2, InstanceState::Drained=>3,
        InstanceState::Failed=>4, InstanceState::Retained=>5,
        InstanceState::Restoring=>6, InstanceState::Parking=>7,
        InstanceState::Activating=>8,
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
/// The registered Instance `id` names; `Quarantined` if it is not ready.
pub unsafe fn get(id:u64)->Result<&'static mut Instance<Gpu>> {
    let p=find(id)?;
    if !(*p).ready {return Err(Error::Quarantined);}
    Ok((*p).instance.assume_init_mut())
}
/// Borrowed NUL-terminated model name, owned by the registry entry.
pub unsafe fn model_name(id:u64)->Result<*const core::ffi::c_char> {
    let p=find(id)?;if !(*p).ready{return Err(Error::Quarantined);}
    Ok(core::ptr::addr_of!((*p).name).cast())
}
/// The Image key the Instance was loaded from.
pub unsafe fn image_key(id:u64)->Result<u64> {
    let p=find(id)?;if !(*p).ready{return Err(Error::Quarantined);}
    Ok((*p).image)
}
/// The Image format the Instance was loaded from.
pub unsafe fn image_format(id:u64)->Result<crate::image::ImageFormat> {
    let p=find(id)?;if !(*p).ready{return Err(Error::Quarantined);}
    crate::image::ImageFormat::try_from((*p).format).map_err(|_|Error::Invalid)
}
unsafe fn workspace(entry:*mut Entry,image:&Image)->Result<InstanceWorkspace> {
    let layout=InstanceWorkspaceLayout::for_image(image)?;
    let id=allocate(layout.bytes as u64,8)?;
    // Publish ownership before inspecting the address. Failed admission still
    // has the original registry Entry, never an unreachable accepted Object.
    (*entry).workspace_owner=id;(*entry).workspace_bytes=layout.bytes as u64;
    let raw=cpu_address(id,layout.bytes as u64);
    InstanceWorkspace::bind(image,raw,layout.bytes)
}
unsafe fn free_workspace(p:*mut Entry)->Result<()> {
    if (*p).workspace_bytes!=0 {
        free_object((*p).workspace_owner)?;(*p).workspace_bytes=0;
    }Ok(())
}
/// Allocate and publish one Instance: metadata, GPU engine and workspace.
pub unsafe fn prepare(image_hint:u64, policy:Policy,
    prepare:impl FnOnce(&mut Gpu)->Result<(u64,Image)>)->Result<u64> {
    let id=(*addr_of!(NEXT)).checked_add(1).ok_or(Error::Capacity)?;
    let owner=allocate(size_of::<Entry>() as u64,align_of::<Entry>() as u64)?;
    let p=cpu_address(owner,size_of::<Entry>() as u64).cast::<Entry>();
    if p.is_null() {let _=free_object(owner);return Err(Error::Engine);}
    addr_of_mut!((*p).owner).write(owner);addr_of_mut!((*p).id).write(id);
    addr_of_mut!((*p).workspace_owner).write(ObjectId{namespace:0,slot:0,generation:0});
    addr_of_mut!((*p).workspace_bytes).write(0);
    addr_of_mut!((*p).format).write(0);addr_of_mut!((*p).image).write(image_hint);addr_of_mut!((*p).next).write(*addr_of!(HEAD));
    addr_of_mut!((*p).ready).write(false);addr_of_mut!(NEXT).write(id);
    let mut engine=Gpu::new();
    let prepared=prepare(&mut engine).and_then(|(key,image)| {
        // Format and name are the Image's own; nothing is asked of a context.
        let format=image.format() as u32;
        let name=image.name();
        engine.format = format;
        // One Step carries ready prompts and ready decode rows together on a
        // native device; the C answered exactly "not Graph and a GPU exists".
        // Without a device there is no joint Step to carry them.
        engine.mixed = engine.native.as_ref().is_some_and(|native|native.mixed());
        let storage=workspace(p,&image)?;Ok((key,image,name,format,storage))
    });
    let (image_key,image,name,format,storage)=match prepared {Ok(prepared)=>prepared,Err(error)=> {
        if free_workspace(p).is_ok() && free_object(owner).is_ok() {return Err(error);}
        // Accepted/uncertain hardware still has an explicit owner even though
        // no usable Instance was published. Management can see and retire it.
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
/// The entry after `after` in registry order; `None` at the end of the list.
pub unsafe fn next(after:u64)->Result<Option<Info>> {
    let p=if after==0 {*addr_of!(HEAD)} else {(*find(after)?).next};
    if p.is_null() {return Ok(None);}
    let (state,live)=if (*p).ready {
        let s=(*p).instance.assume_init_ref();(state_code(s.state()),s.accounting().live)
    } else {(4,0)};
    Ok(Some(Info{id:(*p).id,image:(*p).image,state,live}))
}
/// Retire and free a retired Instance's workspace and its registry entry.
pub unsafe fn destroy(id:u64)->Result<()> {
    let p=find(id)?;
    if (*p).ready {
        if (*p).instance.assume_init_ref().state()!=InstanceState::Retired {return Err(Error::State);}
    } else {
        (*p).failed.assume_init_mut().unload()?;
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
    free_object(owner)?;
    if previous.is_null() {addr_of_mut!(HEAD).write(next);} else {(*previous).next=next;}
    Ok(())
}

#[cfg(test)]
#[path = "registry_tests.rs"]
mod tests;
