// SPDX-License-Identifier: MIT
//! One retained channel registry after the actual original bootstrap fence.
//! Hardware FIFO capacity sizes metadata in canonical pinned Objects. No
//! duplicate transport, BAR owner, fixed model table or implicit retirement.
use super::Restore;
use crate::{
    disk::BlockQueue,
    gpu::{
        self,
        bootstrap::PendingStorage,
        channel::{Channel, Engine, Pending},
    },
    platform::objects::{self, RamBuffer},
};
use alloc::vec::Vec;
use core::{
    mem::{align_of, size_of},
    ptr,
};
struct Slot<'a> {
    backing: Option<RamBuffer>,
    channel: Option<Channel<'a>>,
    rm_handle: u32,
    /// Original inherited capability, retained after the first view leaves.
    /// An alias does not confer compute capability on a copy-only context.
    engine: Option<Engine>,
    /// What every view of this channel shares, and the aliases and FIFO
    /// depth a further view is built on once the first is taken.
    share: crate::gpu::channel::Share,
    aliases: Option<crate::gpu::channel::Aliases>,
    entries: usize,
}
/// Original context set's transport owners, including every partial refusal.
/// Drop never releases DMA, MMIO, FIFO metadata or the bootstrap claim.
#[must_use = "Retain original channels and backing through last work or actual reset"]
pub struct Channels<'a> {
    compute: Option<crate::gpu::bootstrap::topology::Compute>,
    runlists: crate::gpu::runlist::Runlists,
    metadata: RamBuffer,
    slots: *mut Slot<'a>,
    count: usize,
    failed: Option<gpu::Error>,
    /// The pending tables of the views lent beyond each channel's first.
    views: Vec<RamBuffer>,
}
/// An owner-assigned queue ID and the actual inherited channel. The ID is a
/// registry slot, not the RM handle, model ordinal, role or doorbell token.
pub use crate::gpu::copy::Taken;
impl<'a> Channels<'a> {
    pub(super) unsafe fn new<S: BlockQueue>(
        restore: &Restore<'a, S>,
    ) -> core::result::Result<Self, (gpu::Error, Option<Self>)> {
        let count = restore.context_count().map_err(|e| (e, None))?;
        let bytes = count
            .checked_mul(size_of::<Slot>())
            .filter(|n| *n > 0 && *n <= isize::MAX as usize)
            .ok_or((gpu::Error::Bounds, None))?;
        if count > i32::MAX as usize {
            return Err((gpu::Error::Bounds, None));
        }
        let metadata = RamBuffer::allocate(4, bytes as u64, align_of::<Slot>() as u64)
            .map_err(|_| (gpu::Error::Bounds, None))?;
        let slots = metadata.pointer().cast::<Slot>();
        for at in 0..count {
            slots.add(at).write(Slot {
                backing: None,
                channel: None,
                rm_handle: 0,
                engine: None,
                share: crate::gpu::channel::Share::default(),
                aliases: None,
                entries: 0,
            });
        }
        let mut owner = Self {
            metadata,
            compute: restore.booted().and_then(|b| b.compute().ok()),
            runlists: restore
                .booted()
                .ok_or((gpu::Error::Missing, None))?
                .runlists(),
            slots,
            count,
            failed: None,
            views: Vec::new(),
        };
        match owner.prepare(restore) {
            Ok(()) => Ok(owner),
            Err(e) => {
                owner.failed = Some(e);
                Err((e, Some(owner)))
            }
        }
    }
    unsafe fn prepare<S: BlockQueue>(&mut self, restore: &Restore<'a, S>) -> gpu::Result<()> {
        for at in 0..self.count {
            let context = restore.context(at)?;
            let entries = context
                .fifo_entries()
                .checked_sub(1)
                .ok_or(gpu::Error::Invalid)?;
            let bytes = entries
                .checked_mul(size_of::<Pending>())
                .filter(|n| *n > 0 && *n <= isize::MAX as usize)
                .ok_or(gpu::Error::Bounds)?;
            let held = RamBuffer::allocate(4, bytes as u64, align_of::<Pending>() as u64)
                .map_err(|_| gpu::Error::Bounds)?;
            let cpu = held.pointer().cast::<Pending>();
            for slot in 0..entries {
                cpu.add(slot).write(Pending::FREE);
            }
            let record = self.slots.add(at);
            ptr::addr_of_mut!((*record).backing).write(Some(held));
            // All references below derive from the SAME immovable pinned frame.
            // Do not form &mut Slot: its backing pin is borrowed by the channel.
            let backing: &'a RamBuffer = (&*ptr::addr_of!((*record).backing)).as_ref().unwrap();
            let lease = backing.lease().map_err(|_| gpu::Error::Invalid)?;
            let pending = objects::with_memory(|memory| {
                PendingStorage::after_mapping(
                    memory,
                    lease,
                    core::slice::from_raw_parts_mut(cpu, entries),
                )
            })?;
            let mut channel = restore.inherit_channel(at, pending)?;
            ptr::addr_of_mut!((*record).engine).write(Some(channel.engine()));
            ptr::addr_of_mut!((*record).share).write(crate::gpu::channel::Share {
                outstanding: 0,
                views: 1,
            });
            let object = backing.object();
            channel.attach(ptr::addr_of_mut!((*record).share), Some((object, object)));
            ptr::addr_of_mut!((*record).aliases).write(Some(channel.aliases()));
            ptr::addr_of_mut!((*record).entries).write(entries);
            ptr::addr_of_mut!((*record).rm_handle).write(context.channel());
            ptr::addr_of_mut!((*record).channel).write(Some(channel));
        }
        Ok(())
    }
    /// Number of actual contexts, not an admission or model count.
    pub fn len(&self) -> usize {
        self.count
    }
    /// An original set always has at least one context; exposed for readers.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
    /// Transfer a checked owner-assigned queue slot exactly once. Refusal
    /// leaves its original channel/backing untouched; no alias is recreated.
    pub fn take(&mut self, id: u32) -> gpu::Result<Taken<'a>> {
        if let Some(e) = self.failed {
            return Err(e);
        }
        if id as usize >= self.count {
            return Err(gpu::Error::Bounds);
        }
        let record = unsafe { self.slots.add(id as usize) };
        let channel = unsafe { (&mut *ptr::addr_of_mut!((*record).channel)).take() }
            .ok_or(gpu::Error::Busy)?;
        let rm_handle = unsafe { ptr::read(ptr::addr_of!((*record).rm_handle)) };
        Ok(Taken {
            id,
            rm_handle,
            compute: self.compute,
            channel,
        })
    }
    /// Compute units of the static GR geometry the bootstrap acknowledged;
    /// `None` while no reply named it.
    pub fn compute_units(&self) -> Option<u32> {
        self.compute.map(|c| c.units())
    }
    /// First still-owned actual compute context; never infer engine role from
    /// a model ordinal. Copy-only queues cannot enter the native model binding.
    pub fn take_compute(&mut self) -> gpu::Result<Taken<'a>> {
        if let Some(e) = self.failed {
            return Err(e);
        }
        for at in 0..self.count {
            let compute = unsafe {
                (&*ptr::addr_of!((*self.slots.add(at)).channel))
                    .as_ref()
                    .is_some_and(|c| c.engine() == Engine::Compute)
            };
            if compute {
                return self.take(at as u32);
            }
        }
        // Every compute channel is taken: the Instance shares one, as a new
        // view, rather than parking another to free a channel. The channel
        // with the fewest views lends it.
        let mut best: Option<usize> = None;
        for at in 0..self.count {
            let record = unsafe { self.slots.add(at) };
            // Taking the first view emptied `channel`, not its actual role.
            // A copy FIFO's aliases must never be relabelled as compute.
            if unsafe { ptr::read(ptr::addr_of!((*record).engine)) } != Some(Engine::Compute) {
                continue;
            }
            let (aliases, views) = unsafe {
                (
                    ptr::read(ptr::addr_of!((*record).aliases)),
                    ptr::read(ptr::addr_of!((*record).share)).views,
                )
            };
            let Some(aliases) = aliases else { continue };
            let _ = aliases;
            if best.is_none_or(|b| {
                views < unsafe { ptr::read(ptr::addr_of!((*self.slots.add(b)).share)).views }
            }) {
                best = Some(at);
            }
        }
        let at = best.ok_or(gpu::Error::Missing)?;
        unsafe { self.share(at) }
    }
    /// Use the actual acknowledged compute runlist of this priority, sharing
    /// that same context when taken. A one-compute device uses its one list.
    /// COPY contexts and another queue's idle status cannot change the choice.
    pub fn take_compute_for(
        &mut self,
        priority: crate::gpu::runlist::Priority,
    ) -> gpu::Result<Taken<'a>> {
        if let Some(e) = self.failed {
            return Err(e);
        }
        let compute = |at| {
            self.runlists
                .get(at)
                .filter(|l| l.engine == crate::gpu::runlist::Engine::Compute)
        };
        let at = (0..self.count)
            .find(|&at| compute(at).is_some_and(|l| l.priority == priority))
            .or_else(|| (0..self.count).find(|&at| compute(at).is_some()))
            .ok_or(gpu::Error::Missing)?;
        let slot = unsafe { &*self.slots.add(at) };
        if slot.engine != Some(Engine::Compute) {
            return Err(gpu::Error::Invalid);
        }
        if slot.channel.is_some() {
            self.take(at as u32)
        } else {
            unsafe { self.share(at) }
        }
    }
    /// First still-owned copy-engine context (`COPY4`, then `COPY5`). A copy
    /// channel never enters a model binding; only copies post on it.
    pub fn take_copy(&mut self) -> gpu::Result<Taken<'a>> {
        if let Some(e) = self.failed {
            return Err(e);
        }
        for at in 0..self.count {
            let copy = unsafe {
                (&*ptr::addr_of!((*self.slots.add(at)).channel))
                    .as_ref()
                    .is_some_and(|c| c.engine() == Engine::Copy)
            };
            if copy {
                return self.take(at as u32);
            }
        }
        Err(gpu::Error::Missing)
    }
    /// One more view of channel `at` (already taken), with its own pending
    /// table, attached to the channel's share record.
    unsafe fn share(&mut self, at: usize) -> gpu::Result<Taken<'a>> {
        if at >= self.count {
            return Err(gpu::Error::Bounds);
        }
        let record = self.slots.add(at);
        if ptr::read(ptr::addr_of!((*record).engine)) != Some(Engine::Compute) {
            return Err(gpu::Error::Invalid);
        }
        // Each Instance owns its pending table. The inherited context count
        // does not impose an eight-Instance limit: RAM backs further views.
        self.views.try_reserve(1).map_err(|_| gpu::Error::Bounds)?;
        let views = (*ptr::addr_of!((*record).share))
            .views
            .checked_add(1)
            .ok_or(gpu::Error::Bounds)?;
        let aliases = ptr::read(ptr::addr_of!((*record).aliases)).ok_or(gpu::Error::Missing)?;
        let entries = ptr::read(ptr::addr_of!((*record).entries));
        let bytes = entries
            .checked_mul(size_of::<Pending>())
            .filter(|n| *n > 0)
            .ok_or(gpu::Error::Bounds)?;
        let held = RamBuffer::allocate(4, bytes as u64, align_of::<Pending>() as u64)
            .map_err(|_| gpu::Error::Bounds)?;
        let cpu = held.pointer().cast::<Pending>();
        for slot in 0..entries {
            cpu.add(slot).write(Pending::FREE);
        }
        let table = crate::gpu::channel::Table::from_raw_parts(cpu, entries);
        let mut channel =
            Channel::inherit_engine(aliases, table, crate::gpu::channel::Engine::Compute)?;
        let binding_objects = (&*ptr::addr_of!((*record).backing))
            .as_ref()
            .map(|context| (context.object(), held.object()));
        channel.attach(ptr::addr_of_mut!((*record).share), binding_objects);
        (*ptr::addr_of_mut!((*record).share)).views = views;
        self.views.push(held);
        Ok(Taken {
            id: at as u32,
            rm_handle: ptr::read(ptr::addr_of!((*record).rm_handle)),
            compute: self.compute,
            channel,
        })
    }
    /// Exact canonical metadata owner identity for diagnostic accounting only.
    pub fn metadata_object(&self) -> crate::memory::ObjectId {
        self.metadata.object()
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::boxed::Box;

    #[test]
    fn shared_compute_views_never_consume_or_relabel_copy_contexts() {
        unsafe {
            let _pool = objects::HostPool::new(16384 * 8);
            let metadata =
                RamBuffer::allocate(4, (4 * size_of::<Slot>()) as u64, align_of::<Slot>() as u64)
                    .unwrap();
            let slots = metadata.pointer().cast::<Slot>();
            for (at, engine) in [Engine::Compute, Engine::Compute, Engine::Copy, Engine::Copy]
                .into_iter()
                .enumerate()
            {
                let fifo = Box::leak(Box::new([0u64; 4]));
                let userd = Box::leak(Box::new([0u32; 40]));
                let doorbell = Box::leak(Box::new([0u32; 40]));
                let aliases = crate::gpu::channel::Aliases {
                    fifo: fifo.as_mut_ptr(),
                    entries: 4,
                    userd: userd.as_mut_ptr(),
                    userd_bytes: 160,
                    doorbell: doorbell.as_mut_ptr(),
                    doorbell_bytes: 160,
                    token: at as u32 + 1,
                };
                let backing = RamBuffer::allocate(
                    4,
                    (3 * size_of::<Pending>()) as u64,
                    align_of::<Pending>() as u64,
                )
                .unwrap();
                let pending = backing.pointer().cast::<Pending>();
                pending.cast::<[Pending; 3]>().write([Pending::FREE; 3]);
                let mut channel = Channel::inherit_engine(
                    aliases,
                    crate::gpu::channel::Table::from_raw_parts(pending, 3),
                    engine,
                )
                .unwrap();
                let object = backing.object();
                let record = slots.add(at);
                record.write(Slot {
                    backing: Some(backing),
                    channel: None,
                    rm_handle: at as u32 + 7,
                    engine: Some(engine),
                    share: crate::gpu::channel::Share {
                        outstanding: 0,
                        views: 1,
                    },
                    aliases: Some(aliases),
                    entries: 3,
                });
                channel.attach(ptr::addr_of_mut!((*record).share), Some((object, object)));
                ptr::addr_of_mut!((*record).channel).write(Some(channel));
            }
            let mut channels = Channels {
                compute: None,
                runlists: crate::gpu::runlist::Runlists::provisioned(),
                metadata,
                slots,
                count: 4,
                failed: None,
                views: Vec::new(),
            };
            use crate::engine::policy::schedule::{Class, Table};
            // Select High first even though the original Low context is idle.
            let b = channels
                .take_compute_for(Table::DEFAULT.priority(Class::Latency))
                .unwrap();
            let a = channels
                .take_compute_for(Table::DEFAULT.priority(Class::Batch))
                .unwrap();
            assert_eq!((a.id, b.id), (0, 1));
            let low = (*slots).backing.as_ref().unwrap().object();
            let high = (*slots.add(1)).backing.as_ref().unwrap().object();
            assert_eq!(a.channel.binding_objects(), Some((low, low)));
            assert_eq!(b.channel.binding_objects(), Some((high, high)));
            assert!((*slots).channel.is_none() && (*slots.add(1)).channel.is_none());
            let c = channels.take_compute().unwrap();
            assert_eq!(
                c.id, 0,
                "the least-used copy queue cannot become a compute context"
            );
            let d = channels.take_compute().unwrap();
            assert_eq!(d.id, 1);
            let c_object = channels.views[0].object();
            let d_object = channels.views[1].object();
            assert_ne!(c_object, low);
            assert_ne!(d_object, high);
            assert_eq!(c.channel.binding_objects(), Some((low, c_object)));
            assert_eq!(d.channel.binding_objects(), Some((high, d_object)));
            // Two originals, a Graph view and a native copy consumed four
            // compute views. The fifth model must still share compute, even
            // though an unused copy context has fewer views.
            let e = channels.take_compute().unwrap();
            assert_eq!(e.id, 0);
            let f = channels.take_compute().unwrap();
            assert_eq!(f.id, 1);
            let latency = channels
                .take_compute_for(Table::DEFAULT.priority(Class::Latency))
                .unwrap();
            let batch = channels
                .take_compute_for(Table::DEFAULT.priority(Class::Batch))
                .unwrap();
            assert_eq!((latency.id, latency.rm_handle), (b.id, b.rm_handle));
            assert_eq!((batch.id, batch.rm_handle), (a.id, a.rm_handle));
            let off = Table {
                priority: false,
                ..Table::DEFAULT
            };
            let disabled = channels
                .take_compute_for(off.priority(Class::Latency))
                .unwrap();
            assert_eq!(
                (disabled.id, disabled.rm_handle),
                (batch.id, batch.rm_handle)
            );
            // Updating intent never moves an already lent High context.
            assert_eq!((latency.id, latency.rm_handle), (b.id, b.rm_handle));
            // Count-12/16 reached Busy at the tenth registered Instance:
            // one original High compute view plus eight fixed array entries.
            // More independent tables share the SAME inherited capability.
            let mut many = Vec::new();
            for _ in 0..16 {
                let lent = channels.take_compute_for(Table::DEFAULT.priority(Class::Latency));
                assert!(
                    lent.is_ok(),
                    "RAM-backed pending tables must not stop at eight views"
                );
                let view = lent.unwrap();
                assert_eq!((view.id, view.rm_handle), (b.id, b.rm_handle));
                assert_eq!(view.channel.engine(), Engine::Compute);
                let pending = channels.views.last().unwrap().object();
                assert_eq!(view.channel.binding_objects(), Some((high, pending)));
                many.push(view);
            }
            assert!(channels.views.len() > 8);
            for i in 0..channels.views.len() {
                for j in 0..i {
                    assert_ne!(channels.views[i].object(), channels.views[j].object());
                }
            }
            channels.runlists = crate::gpu::runlist::Runlists::of([Engine::Compute].into_iter());
            let single = channels
                .take_compute_for(crate::gpu::runlist::Priority::High)
                .unwrap();
            assert_eq!(
                (single.id, single.rm_handle),
                (a.id, a.rm_handle),
                "a one-compute boot uses its actual Low context without relabelling it"
            );
            assert_eq!(
                (
                    c.channel.engine(),
                    d.channel.engine(),
                    e.channel.engine(),
                    f.channel.engine()
                ),
                (
                    Engine::Compute,
                    Engine::Compute,
                    Engine::Compute,
                    Engine::Compute
                )
            );
            assert_eq!(
                ((*slots.add(2)).share.views, (*slots.add(3)).share.views),
                (1, 1)
            );
            let before = objects::free_bytes();
            assert!(matches!(channels.share(2), Err(gpu::Error::Invalid)));
            assert_eq!(
                objects::free_bytes(),
                before,
                "a refused copy view allocates no new pending table"
            );
            let ce = channels.take(2).unwrap();
            assert_eq!(ce.channel.engine(), Engine::Copy);
            assert_eq!(
                ce.rm_handle, 9,
                "the original copy context remains available to its owner"
            );
            let cf = channels.take_copy().unwrap();
            assert_eq!((cf.id, cf.channel.engine()), (3, Engine::Copy));
            assert!(
                matches!(channels.take_copy(), Err(gpu::Error::Missing)),
                "both copy contexts are taken"
            );
        }
    }
}
