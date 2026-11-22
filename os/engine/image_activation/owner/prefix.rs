// SPDX-License-Identifier: MIT
//! The prefix tier's one disk medium: the Image owner probes and admits the
//! cache disk appended after the catalogue's devices, and the engine grants
//! registered Stores RAM and rotates that one medium among the Stores that
//! ask for it. Memory keeps every disk Object.
use super::*;
use crate::{disk::virtio_blk::ModelDisk, memory::tier::Medium};

impl Owner {
    pub(crate) unsafe fn prefix_medium(
        &mut self,
    ) -> Option<(
        u64,
        crate::memory::tier::Medium<crate::disk::virtio_blk::ModelDisk>,
    )> {
        if !self.cache_probed && self.retained_activations.is_some() && !self.system_ptr.is_null() {
            if let Ok(catalogue) = (&*self.system_ptr).catalogue() {
                let mut after = 0;
                for index in 0..catalogue.segment_count() {
                    if let Ok(segment) = catalogue.segment(index) {
                        after = after.max(segment.device).max(segment.source_device);
                    }
                }
                self.cache_probed = true;
                let cache = match u16::try_from(after)
                    .map_err(|_| crate::Error::Invalid)
                    .and_then(|ordinal| crate::disk::virtio_blk::ModelDisk::appended_cache(ordinal))
                {
                    Ok(cache) => cache,
                    Err(error) => {
                        puts(c"ROLE_PREFIX_CACHE probe_failed code=");
                        envelope::role_hex(error as u64);
                        puts(c"\n");
                        None
                    }
                };
                if let Some(queue) = cache {
                    let bytes = queue.bytes();
                    match crate::platform::objects::with_memory(|memory| {
                        crate::memory::tier::Medium::admit(
                            queue,
                            crate::memory::Range {
                                address: 2 << 48,
                                bytes,
                            },
                            memory,
                            4 << 20,
                        )
                    }) {
                        Ok(medium) => {
                            puts(c"ROLE_PREFIX_CACHE admitted bytes=");
                            envelope::role_hex(bytes);
                            puts(c"; original_writable_queue\n");
                            return Some((bytes, medium));
                        }
                        Err(error) => {
                            puts(c"ROLE_PREFIX_CACHE refused code=");
                            envelope::role_hex(error as u64);
                            puts(c"\n");
                        }
                    }
                }
            }
        }
        None
    }
}

pub(in crate::engine) struct PrefixCache {
    medium: Option<Medium<ModelDisk>>,
    bytes: u64,
}
impl PrefixCache {
    pub(in crate::engine) fn new() -> Self {
        Self {
            medium: None,
            bytes: 0,
        }
    }
    /// The one engine pass, after binding and before retained Image work.
    pub(in crate::engine) unsafe fn poll(&mut self, admitted: Option<(u64, Medium<ModelDisk>)>) {
        if let Some((bytes, medium)) = admitted {
            self.bytes = bytes;
            self.medium = Some(medium);
        }
        let mut after = 0;
        while let Ok(Some(info)) = crate::engine::owner::registry::next(after) {
            after = info.id;
            let Ok(instance) = crate::engine::owner::registry::get(info.id) else {
                continue;
            };
            if !instance.engine.prefix.enabled() {
                continue;
            }
            if instance.state() == crate::InstanceState::Ready && !instance.prefix_ram_granted() {
                let available = crate::platform::objects::free_bytes();
                match instance.grant_prefix_ram(available) {
                    Ok(true) => {
                        puts(c"ROLE_PREFIX_RAM grant instance=");
                        envelope::role_hex(info.id);
                        puts(c" bytes=");
                        envelope::role_hex(available);
                        puts(c"; original_object_pool_ceiling\n");
                    }
                    Ok(false) => {}
                    Err(error) => {
                        puts(c"ROLE_PREFIX_RAM refused code=");
                        envelope::role_hex(error as u64);
                        puts(c"\n");
                    }
                }
            }
            instance.engine.prefix.disk_budget(self.bytes);
            if self.medium.is_none() {
                self.medium = instance.engine.prefix.lend_cache();
            }
        }
        if self.medium.is_none() {
            return;
        }
        // Round-robin only among Stores asking for this medium. A Store can
        // retain disk Snapshots while another uses the same admitted namespace;
        // the canonical ObjectMemory still owns every distinct disk extent.
        let selected = self.medium.as_ref().unwrap().next_store(
            |after| {
                crate::engine::owner::registry::next(after)
                    .ok()
                    .flatten()
                    .map(|info| info.id)
            },
            |id| {
                crate::engine::owner::registry::get(id)
                    .is_ok_and(|instance| instance.engine.prefix.needs_cache())
            },
        );
        if let Some(id) = selected {
            let Ok(instance) = crate::engine::owner::registry::get(id) else {
                return;
            };
            let Some(medium) = self.medium.take() else {
                return;
            };
            match instance.engine.prefix.bind_cache(medium, id) {
                Ok(()) => {
                    puts(c"ROLE_PREFIX_CACHE bound instance=");
                    envelope::role_hex(id);
                    puts(c"\n");
                }
                Err((_, medium)) => self.medium = Some(medium),
            }
        }
    }
}
