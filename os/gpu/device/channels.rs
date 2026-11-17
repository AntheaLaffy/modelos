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
use core::{
    mem::{align_of, size_of},
    ptr,
};
struct Slot<'a> {
    backing: Option<RamBuffer>,
    channel: Option<Channel<'a>>,
    rm_handle: u32,
    /// What every view of this channel shares, and the aliases and FIFO
    /// depth a further view is built on once the first is taken.
    share: crate::gpu::channel::Share,
    aliases: Option<crate::gpu::channel::Aliases>,
    entries: usize,
}
/// Views a channel may lend beyond its first: each is one more Instance on
/// the same compute context, with its own pending table.
const VIEWS: usize = 8;
/// Original context set's transport owners, including every partial refusal.
/// Drop never releases DMA, MMIO, FIFO metadata or the bootstrap claim.
#[must_use = "Retain original channels and backing through last work or actual reset"]
pub struct Channels<'a> {
    compute: Option<crate::gpu::bootstrap::topology::Compute>,
    metadata: RamBuffer,
    slots: *mut Slot<'a>,
    count: usize,
    failed: Option<gpu::Error>,
    /// The pending tables of the views lent beyond each channel's first.
    views: [Option<RamBuffer>; VIEWS],
}
/// An owner-assigned queue ID and the actual inherited channel. The ID is a
/// registry slot, not the RM handle, model ordinal, role or doorbell token.
#[must_use = "Keep this exclusive channel through accepted work drainage"]
pub struct Taken<'a> {
    pub id: u32,
    pub rm_handle: u32,
    /// Live geometry of the same boot device, absent if no static control replied.
    pub compute: Option<crate::gpu::bootstrap::topology::Compute>,
    pub channel: Channel<'a>,
}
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
                share: crate::gpu::channel::Share::default(),
                aliases: None,
                entries: 0,
            });
        }
        let mut owner = Self {
            metadata,
            compute: restore.booted().and_then(|b| b.compute().ok()),
            slots,
            count,
            failed: None,
            views: [const { None }; VIEWS],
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
            ptr::addr_of_mut!((*record).share).write(crate::gpu::channel::Share { outstanding: 0, views: 1 });
            channel.attach(ptr::addr_of_mut!((*record).share));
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
            let (aliases, views) = unsafe {
                (ptr::read(ptr::addr_of!((*record).aliases)), ptr::read(ptr::addr_of!((*record).share)).views)
            };
            let Some(aliases) = aliases else { continue };
            let _ = aliases;
            if best.is_none_or(|b| views < unsafe { ptr::read(ptr::addr_of!((*self.slots.add(b)).share)).views }) {
                best = Some(at);
            }
        }
        let at = best.ok_or(gpu::Error::Missing)?;
        unsafe { self.share(at) }
    }
    /// One more view of channel `at` (already taken), with its own pending
    /// table, attached to the channel's share record.
    unsafe fn share(&mut self, at: usize) -> gpu::Result<Taken<'a>> {
        let free = self.views.iter().position(Option::is_none).ok_or(gpu::Error::Busy)?;
        let record = self.slots.add(at);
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
        let mut channel = Channel::inherit_engine(aliases, table, crate::gpu::channel::Engine::Compute)?;
        channel.attach(ptr::addr_of_mut!((*record).share));
        (*ptr::addr_of_mut!((*record).share)).views += 1;
        self.views[free] = Some(held);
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
