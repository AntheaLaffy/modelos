// SPDX-License-Identifier: MIT
//! Engine grants registered Stores RAM and rotates the one admitted medium.
//! Image supplies its actual queue owner; Memory keeps every disk Object.
use crate::{disk::virtio_blk::ModelDisk,memory::tier::Medium};
use crate::platform::envelope::role_hex;
fn puts(text:&core::ffi::CStr){unsafe{crate::log::write_str(text.as_ptr().cast())}}

pub(in crate::engine) struct PrefixCache {
    medium:Option<Medium<ModelDisk>>,bytes:u64,
}
impl PrefixCache {
    pub(in crate::engine) fn new()->Self{Self{medium:None,bytes:0}}
    /// The one engine pass, after binding and before retained Image work.
    pub(in crate::engine) unsafe fn poll(&mut self,admitted:Option<(u64,Medium<ModelDisk>)>){
        if let Some((bytes,medium))=admitted {self.bytes=bytes;self.medium=Some(medium);}
        let mut after=0;
        while let Ok(Some(info))=crate::engine::owner::registry::next(after) {
            after=info.id;
            let Ok(instance)=crate::engine::owner::registry::get(info.id)else{continue};
            if !instance.engine.prefix.enabled(){continue}
            if instance.state()==crate::InstanceState::Ready && !instance.prefix_ram_granted() {
                let available=crate::platform::objects::free_bytes();
                match instance.grant_prefix_ram(available) {
                    Ok(true)=>{puts(c"ROLE_PREFIX_RAM grant instance=");role_hex(info.id);puts(c" bytes=");role_hex(available);puts(c"; original_object_pool_ceiling\n");},
                    Ok(false)=>{},
                    Err(error)=>{puts(c"ROLE_PREFIX_RAM refused code=");role_hex(error as u64);puts(c"\n");},
                }
            }
            instance.engine.prefix.disk_budget(self.bytes);
            if self.medium.is_none(){
                self.medium=instance.engine.prefix.lend_cache();
            }
        }
        if self.medium.is_none(){return}
        // Round-robin only among Stores asking for this medium. A Store can
        // retain disk Snapshots while another uses the same admitted namespace;
        // the canonical ObjectMemory still owns every distinct disk extent.
        let selected=self.medium.as_ref().unwrap().next_store(
            |after|crate::engine::owner::registry::next(after).ok().flatten().map(|info|info.id),
            |id|crate::engine::owner::registry::get(id).is_ok_and(|instance|instance.engine.prefix.needs_cache()));
        if let Some(id)=selected {
            let Ok(instance)=crate::engine::owner::registry::get(id)else{return};
            let Some(medium)=self.medium.take()else{return};
            match instance.engine.prefix.bind_cache(medium,id) {
                Ok(())=>{puts(c"ROLE_PREFIX_CACHE bound instance=");role_hex(id);puts(c"\n");},
                Err((_,medium))=>self.medium=Some(medium),
            }
        }
    }
}
