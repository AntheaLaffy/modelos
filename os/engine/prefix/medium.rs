// SPDX-License-Identifier: MIT
//! One caller-owned writable medium, lent to the original prefix Store.
//! Its queue and Migration remain stationary across owner/Store handoffs.
use super::{Store,Kind};
use alloc::boxed::Box;
use core::pin::Pin;
use crate::{disk::{BlockQueue,CacheQueue,MoveStatus},memory::{ObjectId,ObjectMemory,Range,Lease,prefix::Migration},Error,Result};

/// The Image owner retains this binding through all frames and accepted I/O.
/// This is an owned transport port, not another cache index or service loop.
#[must_use="Retain the queue, pinned Migration and original Store through data/flush drainage or reset"]
pub(crate) struct Medium<Q> {
    namespace:Range,
    io:Pin<Box<Migration<CacheQueue<Q>>>>,
    active:Option<ObjectId>,
}
impl<Q:BlockQueue> Medium<Q> {
    /// Validate transport geometry before adding its exclusive namespace to
    /// the same ObjectMemory used by RAM frames. No command is posted here.
    pub fn admit<const O:usize,const R:usize>(queue:Q,namespace:Range,
        memory:&mut ObjectMemory<O,R>,max_bytes:u32)->Result<Self> {
        if max_bytes==0 || queue.max_in_flight()==0 {return Err(Error::Invalid)}
        let queue=CacheQueue::admit(queue,namespace,memory).map_err(|(error,_)|error)?;
        let io=Box::pin(Migration::new(queue,max_bytes)?);
        Ok(Self{namespace,io,active:None})
    }
    pub fn namespace(&self)->Range {self.namespace}
    pub fn active_owner(&self)->Option<ObjectId> {self.active}
    fn available(&self)->Result<()> {
        if self.active.is_some(){Err(Error::State)}else{Ok(())}
    }
    /// The caller retired the original GPU mapping and detached its same RAM
    /// pin. Refusal leaves that pin with the caller; accepted uncertainty keeps
    /// the binding and Store paired until their original ownership is known.
    /// # Safety
    /// The same original Store/Snapshot/Entry and memory table stay live and
    /// serialized with all model users until the terminal Move/reset.
    pub unsafe fn spill<const O:usize,const R:usize>(&mut self,store:&mut Store,
        memory:&mut ObjectMemory<O,R>,object:ObjectId,pin:&mut Option<Lease>,step:u64)->Result<()> {
        self.available()?;
        store.disk_budget(self.namespace.bytes);
        let result=store.begin_spill(self.io.as_mut(),memory,object,pin,self.namespace,step);
        if store.moving.is_some(){self.active=Some(store.owner);}
        result
    }
    /// Use the exact pending disk lookup reader; no second lookup or new
    /// model restore is introduced by binding the queue.
    /// # Safety
    /// Same original-owner contract as spill.
    pub unsafe fn readback<const O:usize,const R:usize>(&mut self,store:&mut Store,
        memory:&mut ObjectMemory<O,R>,within:Option<Range>,step:u64)->Result<()> {
        self.available()?;
        let result=store.begin_readback(self.io.as_mut(),memory,within,step);
        if store.moving.is_some(){self.active=Some(store.owner);}
        result
    }
    /// One pass of the existing Image owner. A different Store cannot poll,
    /// cancel or take over this queue while an earlier Store still owns I/O.
    /// # Safety
    /// Same originals/serialized table as the accepted operation.
    pub unsafe fn poll<const O:usize,const R:usize>(&mut self,store:&mut Store,
        memory:&mut ObjectMemory<O,R>)->Result<MoveStatus> {
        if self.active!=Some(store.owner){return Err(Error::State)}
        let status=store.poll_migration(self.io.as_mut(),memory)?;
        if !matches!(status,MoveStatus::Pending|MoveStatus::Quarantined){self.active=None;}
        Ok(status)
    }
    /// Cancellation requests drainage; it does not hand the binding to another
    /// Store or release the original reader before the terminal data fence.
    pub fn cancel(&mut self,store:&Store)->Result<()> {
        if self.active!=Some(store.owner){return Err(Error::State)}
        self.io.as_mut().cancel()
    }
    /// The owner's next readback demand, not a reconstructed memory alias.
    pub fn restore_object(store:&Store)->Option<ObjectId> {
        let op=store.pending.as_ref()?;
        if op.kind!=Kind::Restore || op.done || op.cancelled || op.step.is_some(){return None}
        let f=&store.frames[op.slot];
        (f.entry.backing.tier==crate::memory::Tier::Disk as u32)
            .then(||f.snapshot.as_ref().map(|s|s.object())).flatten()
    }
}
#[cfg(feature="kernel")]
impl Medium<crate::disk::virtio_blk::ModelDisk> {
    /// Bind the explicitly selected writable cache device through the original
    /// virtio transport. Never pass an Image disk ordinal or infer free sectors.
    /// Namespace geometry is a logical Disk-tier address range, not a copy of
    /// the immutable model disk. The boot retains this handle for its lifetime.
    /// # Safety
    /// Exclusive boot/owner core; this is the job's actual writable cache device.
    /// Keep all PCI BAR/ring/staging owners live through every accepted user.
    pub unsafe fn open(ordinal:u16,base:u64,max_bytes:u32)->Result<Self> {
        if max_bytes==0{return Err(Error::Invalid)}
        let queue=crate::disk::virtio_blk::ModelDisk::bring_up_cache(ordinal)?;
        let namespace=Range{address:base,bytes:queue.bytes()};
        crate::platform::objects::with_memory(|memory|Self::admit(queue,namespace,memory,max_bytes))
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use alloc::{collections::VecDeque,vec::Vec};
    use std::{cell::Cell,rc::Rc};
    use crate::{memory::{Kind as ObjectKind,Tier,prefix::{self as index,PrefixRestore}},step::Posted,Work,Handle};
    const BASE:u64=2<<48;
    struct Queue {pending:VecDeque<bool>,flush:Rc<Cell<bool>>,polls:Rc<Cell<u32>>}
    impl BlockQueue for Queue {
        fn max_in_flight(&self)->usize {4}
        fn validate_write(&self,at:u64,bytes:u64)->Result<()> {
            if bytes!=0 && at.checked_add(bytes).is_some_and(|end|end<=1<<17){Ok(())}else{Err(Error::Invalid)}
        }
        fn post(&mut self,_:u64,_:u64,_:u32)->Result<Posted> {self.pending.push_back(false);Ok(Posted::Accepted)}
        fn post_write(&mut self,_:u64,_:u64,_:u32)->Result<Posted> {self.pending.push_back(false);Ok(Posted::Accepted)}
        fn post_flush(&mut self)->Result<Posted> {self.pending.push_back(true);Ok(Posted::Accepted)}
        fn max_write_bytes(&self,_:u64,_:u64,n:u32)->u32 {n}
        fn poll(&mut self)->Result<Option<Result<()>>> {
            self.polls.set(self.polls.get()+1);
            if self.pending.front().is_some_and(|flush|*flush&&!self.flush.get()){return Ok(None)}
            Ok(self.pending.pop_front().map(|_|Ok(())))
        }
    }
    fn queue(flush:Rc<Cell<bool>>,polls:Rc<Cell<u32>>)->Queue {Queue{pending:VecDeque::new(),flush,polls}}
    #[test]
    fn bound_medium_preserves_queue_owner_and_reader_through_flush_and_readback(){unsafe{
        let(mut store,mut memory,slot)=super::super::tests::saved();
        let other_owner=memory.allocate(ObjectKind::Program,Tier::Ram,4096,4096).unwrap();
        let mut other=Store::new();other.enable(other_owner,9,store.identity.unwrap()).unwrap();
        let flush=Rc::new(Cell::new(false));let polls=Rc::new(Cell::new(0));
        let mut medium=Medium::admit(queue(flush.clone(),polls.clone()),Range{address:BASE,bytes:1<<17},&mut memory,4096).unwrap();
        let original_address=&*medium.io as *const _ as usize;
        let object=store.frames[slot].snapshot.as_ref().unwrap().object();
        let version=store.frames[slot].snapshot.as_ref().unwrap().version();
        let mut pin=Some(memory.pin(object).unwrap());
        medium.spill(&mut store,&mut memory,object,&mut pin,71).unwrap();assert!(pin.is_none());
        assert_eq!(medium.active_owner(),Some(store.owner));
        assert_eq!(medium.namespace(),Range{address:BASE,bytes:1<<17});
        let mut other_pin=Some(memory.pin(other_owner).unwrap());
        let count=polls.get();
        assert_eq!(medium.spill(&mut other,&mut memory,other_owner,&mut other_pin,72),Err(Error::State));
        assert!(other_pin.is_some());assert_eq!(medium.poll(&mut other,&mut memory),Err(Error::State));
        assert_eq!(medium.cancel(&other),Err(Error::State));assert_eq!(polls.get(),count);
        for _ in 0..12 {assert_eq!(medium.poll(&mut store,&mut memory),Ok(MoveStatus::Pending));}
        assert_eq!(memory.get(object).unwrap().location.tier,Tier::Ram);
        assert_eq!(medium.active_owner(),Some(store.owner));
        // Move the containing handle while original pinned Step metadata lives.
        let mut holders=Vec::new();holders.push(medium);holders.reserve(12);
        let medium=&mut holders[0];assert_eq!(&*medium.io as *const _ as usize,original_address);
        flush.set(true);
        for _ in 0..32 {if medium.poll(&mut store,&mut memory)==Ok(MoveStatus::Committed){break}}
        assert_eq!(medium.active_owner(),None);assert_eq!(memory.get(object).unwrap().location.tier,Tier::Disk);
        let work=Work{handle:Handle{slot:0,generation:1},request:31,position:0,count:3,token:0};
        assert_eq!(store.start_restore(work,&[9,10,11],7,81),Ok(PrefixRestore::Pending(81)));
        assert_eq!(Medium::<Queue>::restore_object(&store),Some(object));
        let entry=store.pending.as_ref().unwrap().lease.entry;let epoch=store.pending.as_ref().unwrap().lease.epoch;
        medium.readback(&mut store,&mut memory,None,82).unwrap();
        assert!(store.pending.as_ref().unwrap().lease.entry.is_null());
        assert_eq!(medium.poll(&mut other,&mut memory),Err(Error::State));
        for _ in 0..32 {if medium.poll(&mut store,&mut memory)==Ok(MoveStatus::Committed){break}}
        assert_eq!(medium.active_owner(),None);assert_eq!(memory.get(object).unwrap().location.tier,Tier::Ram);
        assert_eq!(Medium::<Queue>::restore_object(&store),None,"current physical backing decides, not original hit source");
        assert_eq!(store.frames[slot].snapshot.as_ref().unwrap().version(),version);
        let op=store.pending.as_mut().unwrap();assert_eq!(op.lease.entry,entry);assert!(op.lease.epoch>epoch);
        assert_eq!(op.source,Tier::Disk);assert_eq!(store.poll_restore(81),Ok(PrefixRestore::Pending(81)));
        let op=store.pending.as_mut().unwrap();assert_eq!(index::mos_prefix_release(&mut op.lease),0);op.done=true;
        assert!(matches!(store.poll_restore(81),Ok(PrefixRestore::Restored(_))));
        memory.unpin(other_pin.take().unwrap()).unwrap();
        store.invalidate().unwrap();memory.free(object).unwrap();memory.free(other_owner).unwrap();memory.free(store.owner).unwrap();
    }}
    #[test]
    fn refused_geometry_changes_no_namespace_and_failed_move_admission_keeps_exact_pin(){unsafe{
        let(mut store,mut memory,slot)=super::super::tests::saved();
        let flush=Rc::new(Cell::new(true));let polls=Rc::new(Cell::new(0));
        let before=memory.stats(Tier::Disk);
        assert!(matches!(Medium::admit(queue(flush.clone(),polls.clone()),Range{address:BASE,bytes:1<<17},&mut memory,0),Err(Error::Invalid)));
        assert_eq!(memory.stats(Tier::Disk),before);assert_eq!(polls.get(),0);
        let mut medium=Medium::admit(queue(flush,polls.clone()),Range{address:BASE,bytes:1<<17},&mut memory,4096).unwrap();
        let blocker=memory.allocate(ObjectKind::KvBlock,Tier::Disk,1<<17,4096).unwrap();
        let object=store.frames[slot].snapshot.as_ref().unwrap().object();
        let mut pin=Some(memory.pin(object).unwrap());
        assert_eq!(medium.spill(&mut store,&mut memory,object,&mut pin,71),Err(Error::Capacity));
        assert_eq!(memory.pinned(pin.as_ref().unwrap()).unwrap().id,object);assert_eq!(medium.active_owner(),None);
        assert!(store.moving.is_none());assert_eq!(polls.get(),0);
        memory.free(blocker).unwrap();medium.spill(&mut store,&mut memory,object,&mut pin,72).unwrap();
        assert!(pin.is_none());medium.cancel(&store).unwrap();assert_eq!(medium.active_owner(),Some(store.owner));
        for _ in 0..32 {if medium.poll(&mut store,&mut memory)==Ok(MoveStatus::Cancelled){break}}
        assert_eq!(medium.active_owner(),None);assert_eq!(memory.get(object).unwrap().location.tier,Tier::Ram);
        store.invalidate().unwrap();memory.free(object).unwrap();memory.free(store.owner).unwrap();
    }}
}
