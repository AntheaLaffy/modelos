// SPDX-License-Identifier: MIT
//! Engine grants registered Stores RAM and rotates the one admitted medium.
//! Image supplies its actual queue owner; Memory keeps every disk Object.
use crate::{disk::virtio_blk::ModelDisk,memory::tier::Medium};
use crate::platform::envelope::role_hex;
fn puts(text:&core::ffi::CStr){unsafe{crate::log::write_str(text.as_ptr().cast())}}

pub(in crate::engine) struct PrefixCache {
    medium:Option<Medium<ModelDisk>>,bytes:u64,cursor:u64,
}
impl PrefixCache {
    pub(in crate::engine) fn new()->Self{Self{medium:None,bytes:0,cursor:0}}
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
        let selected=next_prefix_store(self.cursor,
            |after|crate::engine::owner::registry::next(after).ok().flatten().map(|info|info.id),
            |id|crate::engine::owner::registry::get(id).is_ok_and(|instance|instance.engine.prefix.needs_cache()));
        if let Some(id)=selected {
            let Ok(instance)=crate::engine::owner::registry::get(id)else{return};
            let Some(medium)=self.medium.take()else{return};
            match instance.engine.prefix.bind_cache(medium,id) {
                Ok(())=>{self.cursor=id;puts(c"ROLE_PREFIX_CACHE bound instance=");role_hex(id);puts(c"\n");},
                Err((_,medium))=>self.medium=Some(medium),
            }
        }
    }
}

/// Registry links define traversal order; IDs only identify entries. A new
/// registration may prepend a larger ID while the previous Store keeps a disk
/// Snapshot. Include that cursor last after wrapping, regardless of its value.
fn next_prefix_store(cursor:u64,mut next:impl FnMut(u64)->Option<u64>,mut waiting:impl FnMut(u64)->bool)->Option<u64>{
    for wrap in [false,true] {
        if wrap && cursor==0{break}
        let mut after=if wrap{0}else{cursor};
        while let Some(id)=next(after) {
            after=id;
            if waiting(id){return Some(id)}
            if wrap && id==cursor{break}
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::next_prefix_store;
    #[test]
    fn cache_readback_reaches_its_previous_store_after_a_new_registry_head(){
        // Boot registered0.6B=1 and8B=2; while2 retained its disk Snapshot,
        // Flash=3 became the newest head. next() follows these actual links.
        let links=[3,2,1];
        let next=|after|if after==0{links.first().copied()}else{
            links.iter().position(|id|*id==after).and_then(|at|links.get(at+1)).copied()
        };
        assert_eq!(next_prefix_store(2,next,|id|id==2),Some(2),"pending8B readback cannot be skipped by newer Flash3");
        assert_eq!(next_prefix_store(2,next,|id|id!=2),Some(1),"registry successor goes before wrapped head");
        assert_eq!(next_prefix_store(1,next,|_|true),Some(3),"end wraps to actual head");
        assert_eq!(next_prefix_store(3,next,|_|true),Some(2));
        assert_eq!(next_prefix_store(99,next,|id|id==2),Some(2),"retired cursor wraps from head");
        let mut visited=alloc::vec::Vec::new();
        assert_eq!(next_prefix_store(2,next,|id|{visited.push(id);false}),None);
        assert_eq!(visited,[1,3,2],"each registered Store visited once; cursor is last");
        visited.clear();
        assert_eq!(next_prefix_store(0,next,|id|{visited.push(id);false}),None);
        assert_eq!(visited,links,"an initial idle scan visits the head only once");
        assert_eq!(next_prefix_store(0,|_|None,|_|true),None);
    }

}
