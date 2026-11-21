// SPDX-License-Identifier: MIT
//! Return the admitted original cache medium to the Engine.
use super::*;

impl Owner {
    pub(crate) unsafe fn prefix_medium(&mut self)
        -> Option<(u64,crate::memory::tier::Medium<crate::disk::virtio_blk::ModelDisk>)> {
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
                        Ok(medium)=>{puts(c"ROLE_PREFIX_CACHE admitted bytes=");envelope::role_hex(bytes);puts(c"; original_writable_queue\n");return Some((bytes,medium))},
                        Err(error)=>{puts(c"ROLE_PREFIX_CACHE refused code=");envelope::role_hex(error as u64);puts(c"\n");},
                    }
                }
            }
        }
        None
    }
}
