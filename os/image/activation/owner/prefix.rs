// SPDX-License-Identifier: MIT
//! Bind the one Memory tier's medium between this owner's Image Stores.
use super::*;

impl Owner {
    pub(super) unsafe fn bind_prefix_cache(&mut self) {
        if !self.cache_probed && self.retained_activations.is_some() && !self.system_ptr.is_null() {
            if let Ok(catalogue)=(&*self.system_ptr).catalogue() {
                let mut after=0;
                for index in 0..catalogue.segment_count() {
                    if let Ok(segment)=catalogue.segment(index){after=after.max(segment.device).max(segment.source_device);}
                }
                self.cache_probed=true;
                let cache=match u16::try_from(after).map_err(|_|crate::Error::Invalid)
                    .and_then(|ordinal|crate::disk::virtio_blk::ModelDisk::appended_cache(ordinal)) {
                    Ok(cache)=>cache,
                    Err(error)=>{puts(c"ROLE_PREFIX_CACHE probe_failed code=");envelope::role_hex(error as u64);puts(c"\n");None},
                };
                if let Some(queue)=cache {
                    let bytes=queue.bytes();
                    match crate::platform::objects::with_memory(|memory|
                        crate::memory::tier::Medium::admit(queue,crate::memory::Range{address:2<<48,bytes},memory,4<<20)) {
                        Ok(medium)=>{self.prefix_disk_bytes=bytes;self.prefix_cache=Some(medium);puts(c"ROLE_PREFIX_CACHE admitted bytes=");envelope::role_hex(bytes);puts(c"; original_writable_queue\n");},
                        Err(error)=>{puts(c"ROLE_PREFIX_CACHE refused code=");envelope::role_hex(error as u64);puts(c"\n");},
                    }
                }
            }
        }
        let mut after=0;
        while let Ok(Some(info))=crate::engine::owner::registry::next(after) {
            after=info.id;
            let Ok(instance)=crate::engine::owner::registry::get(info.id)else{continue};
            if !instance.engine.prefix.enabled(){continue}
            if instance.state()==crate::InstanceState::Ready && !instance.prefix_ram_granted() {
                let available=crate::platform::objects::free_bytes();
                match instance.grant_prefix_ram(available) {
                    Ok(true)=>{puts(c"ROLE_PREFIX_RAM grant instance=");envelope::role_hex(info.id);puts(c" bytes=");envelope::role_hex(available);puts(c"; original_object_pool_ceiling\n");},
                    Ok(false)=>{},
                    Err(error)=>{puts(c"ROLE_PREFIX_RAM refused code=");envelope::role_hex(error as u64);puts(c"\n");},
                }
            }
            instance.engine.prefix.disk_budget(self.prefix_disk_bytes);
            if self.prefix_cache.is_none(){
                self.prefix_cache=instance.engine.prefix.lend_cache();
            }
        }
        if self.prefix_cache.is_none(){return}
        // Round-robin only among Stores asking for this medium. A Store can
        // retain disk Snapshots while another uses the same admitted namespace;
        // the canonical ObjectMemory still owns every distinct disk extent.
        let selected=next_prefix_store(self.prefix_cache_after,
            |after|crate::engine::owner::registry::next(after).ok().flatten().map(|info|info.id),
            |id|crate::engine::owner::registry::get(id).is_ok_and(|instance|instance.engine.prefix.needs_cache()));
        if let Some(id)=selected {
            let Ok(instance)=crate::engine::owner::registry::get(id)else{return};
            let Some(medium)=self.prefix_cache.take()else{return};
            match instance.engine.prefix.bind_cache(medium,id) {
                Ok(())=>{self.prefix_cache_after=id;puts(c"ROLE_PREFIX_CACHE bound instance=");envelope::role_hex(id);puts(c"\n");},
                Err((_,medium))=>self.prefix_cache=Some(medium),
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
