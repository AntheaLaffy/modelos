// SPDX-License-Identifier: MIT
//! Image-owned retained state over original allocations, CE and whole Steps.
//! No independent tier, allocator, model runtime or completion authority.
use super::*;
use crate::memory::state::{Region,transfer::{CopyPlan,Direction,MappedRange}};

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub(super) enum Phase {Active,SaveMap,SaveCopy,Detach,Parked,RestoreMap,RestoreCopy}
#[derive(Clone,Copy,Debug,Default)]
struct Span {slot:usize,offset:u64,bytes:u64}
#[derive(Clone,Copy,Debug)]
pub(super) struct Layout {spans:[Span;3],count:usize,pub bytes:u64,pub copies:usize}
impl Layout {
    /// resume_state allocates the KV pool before the local/metadata loop.
    pub(super) fn requests(&self)->impl Iterator<Item=memory::Result<(u64,u64)>>+'_{
        let spans=&self.spans[..self.count];
        spans.iter().filter(|span|span.slot==4).chain(spans.iter().filter(|span|span.slot!=4))
            .map(|span|Ok((span.bytes,if span.slot==8{4096}else{ZERO_BYTES})))
    }
    pub fn new(local:u64,kv:u64,metadata:u64)->Result<Self>{
        if local==0||kv==0{return Err(Error::Invalid)}
        let mut plan=Self{spans:[Span::default();3],count:0,bytes:0,copies:0};
        for (slot,bytes) in [(1,local),(4,kv),(8,metadata)]{
            if bytes==0{continue}
            plan.spans[plan.count]=Span{slot,offset:plan.bytes,bytes};plan.count+=1;
            plan.bytes=plan.bytes.checked_add(bytes).ok_or(Error::Capacity)?;
            plan.copies=plan.copies.checked_add(usize::try_from(bytes.div_ceil(ZERO_BYTES)).map_err(|_|Error::Capacity)?).ok_or(Error::Capacity)?;
        }
        Ok(plan)
    }
    fn backup_request(&self)->Result<(u64,u64)>{
        let bytes=self.bytes.checked_add(ZERO_BYTES-1).map(|b|b&!(ZERO_BYTES-1)).ok_or(Error::Capacity)?;
        Ok((bytes,ZERO_BYTES))
    }
    /// A missing RAM extent is pressure, not a lost state or a completed park.
    /// No state/command owner is changed until this actual allocation succeeds.
    unsafe fn admit_backup(&self,backup:&mut Option<RamBuffer>)->Result<bool>{
        if backup.is_some(){return Ok(true)}
        let(bytes,alignment)=self.backup_request()?;
        match RamBuffer::allocate(4,bytes,alignment){
            Ok(buffer)=>{*backup=Some(buffer);Ok(true)},
            Err(memory::Error::NoSpace|memory::Error::Capacity)=>Ok(false),
            Err(_)=>Err(Error::Engine),
        }
    }
    /// Resource slots describe geometry only; Memory's CopyPlan validates
    /// actual Mappings and owns the single descriptor-generation path.
    fn regions(&self,gpu:[u64;3])->[Region;3]{
        core::array::from_fn(|i| {
            let span=self.spans[i];Region{address:gpu[i],bytes:span.bytes,offset:span.offset,
                mirror:0,role:span.slot as u32,layer:0}
        })
    }

}
impl<'c> Resources<'c>{
    fn state_layout(&self)->Result<Layout>{Layout::new(self.local_bytes,self.kv_bytes,
        if self.native_bytes==0{0}else{page(self.native_bytes)?})}
    pub(crate) fn parked_state(&self)->bool{self.state_phase==Phase::Parked}
    pub(crate) fn restore_needs_room(&self)->Result<bool>{
        let plan=self.state_layout()?;
        unsafe{objects::with_memory(|memory|memory.needs_room_for(Tier::Vram,plan.requests())).map_err(|_|Error::Capacity)}
    }
    /// After park_state was called, Active with no backup means its actual
    /// RAM grant refused. Derive demand from that owner, not a second ledger.
    pub(crate) fn park_needs_ram(&self)->bool{
        self.state_phase==Phase::Active && self.backup.is_none()
    }
    pub(crate) fn restored_state(&self)->bool{self.state_restored}
    pub(crate) fn retained_state_bytes(&self)->u64{self.backup.as_ref().map_or(0,|r|r.physical().bytes)}
    unsafe fn map_slot(&mut self,index:usize,space:&mut Space<'_>)->Result<bool>{
        let slot=&mut*self.slots.add(index);
        if slot.mapped.is_some(){return Ok(true)}
        if let Some(pending)=slot.pending.take(){
            return match pending.finish(space){Ok(mapped)=>{slot.mapped=Some(mapped);Ok(true)},
                Err((memory::Error::Busy,pending))=>{slot.pending=Some(pending);Ok(false)},
                Err((error,pending))=>{slot.pending=Some(pending);self.mmu_error=Some(error);Err(Error::Engine)}}
        }
        let reservation=slot.reservation.take().ok_or(Error::State)?;
        match space.map(slot.id.ok_or(Error::State)?,reservation){Ok(pending)=>slot.pending=Some(pending),
            Err((error,reservation))=>{slot.reservation=Some(reservation);self.mmu_error=Some(error);return Err(Error::Engine)}}
        Ok(false)
    }
    /// Native park only, after Engine detach and Model::retire. The same
    /// channel stays in Image/Resources through actual save and map drainage.
    pub(crate) unsafe fn park_state(&mut self,space:&mut Space<'_>,channel:&mut Option<Taken<'c>>,
        next:&mut u64,last:&mut Option<super::super::retirement::Retirement>,now:u64)->Result<bool>{
        if self.state_phase==Phase::Parked{return Ok(true)}
        if self.state_phase==Phase::Active{
            if !self.done||self.failed.is_some()||self.device.is_some()||self.taken.is_some(){return Err(Error::State)}
            let plan=self.state_layout()?;
            if !plan.admit_backup(&mut self.backup)?{return Ok(false)}
            let slot=&mut*self.slots.add(MAPS);let buffer=self.backup.as_ref().unwrap();
            if slot.id.is_none(){slot.id=Some(buffer.object());}
            if slot.reservation.is_none(){
                slot.reservation=Some(space.reserve_object(buffer.object(),ZERO_BYTES).map_err(|_|Error::Capacity)?);
            }
            self.mapped=MAPS+1;
            self.done=false;self.state_phase=Phase::SaveMap;self.started=now;self.state_restored=false;
        }
        if self.state_phase==Phase::SaveMap{
            if !self.map_slot(MAPS,space)?{return Ok(false)}
            self.mapped=MAPS+1;
            self.id=(*next).max(self.id).checked_add(1).ok_or(Error::Capacity)?;
            *next=self.id.checked_add(1).ok_or(Error::Capacity)?;
            self.taken=channel.take();
            self.prepare_state_copy(Direction::Save)?;self.state_phase=Phase::SaveCopy;
        }
        if self.state_phase==Phase::SaveCopy{
            if !self.poll_state_copy()?{return Ok(false)}
            *channel=Some(self.detach_completed_channel()?);
            // No Request survives park. End the old broker/pool and every
            // current Program reference BEFORE retiring their physical VRAM.
            self.source.write(None);self.pool.write(None);self.tensors=&[];
            self.state_cursor=0;self.state_phase=Phase::Detach;
        }
        if self.state_phase!=Phase::Detach{return Err(Error::State)}
        let plan=self.state_layout()?;
        if let Some(span)=plan.spans.get(self.state_cursor).filter(|_|self.state_cursor<plan.count){
            if (*self.slots.add(span.slot)).retire(space,next,last)?{self.state_cursor+=1;}
            return Ok(false)
        }
        self.state_phase=Phase::Parked;Ok(true)
    }
    /// Rebind fresh immutable tensor views, then allocate only the VRAM
    /// extents that park freed. Original templates/windows/RAM data stay held.
    pub(crate) unsafe fn resume_state(&mut self,code:&mut Code<'c>,space:&mut Space<'_>,now:u64)->Result<()>{
        if !self.parked_state()||self.instance!=code.instance(){return Err(Error::State)}
        let model=code.model()?;let state=model.state_layout_for_tokens(self.kv_tokens)?;
        if state.kv_tokens!=self.kv_tokens||state.kv_stride!=self.kv_stride
            ||state.kv_bytes.checked_add(ZERO_BYTES-1).map(|v|v&!(ZERO_BYTES-1)).ok_or(Error::Capacity)?!=self.kv_bytes||state.input_bytes!=self.input_bytes||state.metadata_bytes!=self.native_bytes{return Err(Error::Stale)}
        let buffer=self.backup.as_ref().ok_or(Error::State)?;
        let object=objects::with_memory(|m|m.get(buffer.object())).map_err(|_|Error::Stale)?;
        if object.location.tier!=Tier::Ram||object.location.address!=buffer.physical().address||object.bytes<self.state_layout()?.bytes{return Err(Error::Stale)}
        self.model=model;self.uploaded=code.uploaded()?;self.upstream=code.mappings()?;self.tensors=code.tensors();
        let pool=objects::with_memory(|m|Pool::allocate(m,Tier::Vram,self.kv_bytes,ZERO_BYTES,self.kv_tokens,self.kv_page_tokens)).map_err(|_|Error::Capacity)?;
        // Record the pool's original allocation before another allocation or
        // reservation can refuse. Full retirement must still own that VRAM.
        (*self.slots.add(4)).id=Some(pool.object());
        self.pool.write(Some(pool));
        let plan=self.state_layout()?;
        for span in plan.spans[..plan.count].iter(){
            let id=if span.slot==4{(&*self.pool).as_ref().unwrap().object()}
                else{space.allocate(if span.slot==1{Kind::Program}else{Kind::Tensor},Tier::Vram,span.bytes,if span.slot==1{ZERO_BYTES}else{4096}).map_err(|_|Error::Capacity)?};
            let slot=&mut*self.slots.add(span.slot);slot.id=Some(id);
            slot.reservation=Some(space.reserve_object(id,if span.slot==8{4096}else{ZERO_BYTES}).map_err(|_|Error::Capacity)?);
        }
        self.id=code.next_step_id()?;self.taken=Some(code.take_channel()?);
        self.step=None;self.state_cursor=0;self.state_phase=Phase::RestoreMap;self.started=now;Ok(())
    }
    pub(super) unsafe fn advance_restore(&mut self,space:&mut Space<'_>)->Result<bool>{
        if self.state_phase==Phase::RestoreMap{
            let plan=self.state_layout()?;
            if self.state_cursor<plan.count{
                if self.map_slot(plan.spans[self.state_cursor].slot,space)?{self.state_cursor+=1;}
                return Ok(false)
            }
            self.prepare_state_copy(Direction::Restore)?;self.state_phase=Phase::RestoreCopy;
        }
        if self.state_phase!=Phase::RestoreCopy{return Err(Error::State)}
        if !self.poll_state_copy()?{return Ok(false)}
        self.attach_model_views()?;
        self.state_restored=true;self.state_phase=Phase::Active;self.done=true;Ok(true)
    }
    unsafe fn prepare_state_copy(&mut self,direction:Direction)->Result<()>{
        self.fill_refs()?;
        let maps=core::slice::from_raw_parts(self.refs,self.own()+MAPS);
        let backup=self.mapping(MAPS)?;
        self.refs.add(self.own()+MAPS).write(backup);
        let retained=core::slice::from_raw_parts(self.refs,self.own()+MAPS+1);
        let command=self.command.as_ref().ok_or(Error::State)?;
        let offset=command.physical().bytes-4;
        let signal=&*command.pointer().add(offset as usize).cast::<UnsafeCell<u32>>();ptr::write_volatile(signal.get(),0);
        let plan=self.state_layout()?;let mut addresses=[0;3];
        for(index,span)in plan.spans[..plan.count].iter().enumerate(){
            let mapping=self.mapping(span.slot)?;
            if mapping.bytes()<span.bytes{return Err(Error::State)}
            addresses[index]=mapping.virtual_address();
        }
        let regions=plan.regions(addresses);
        let transfer=CopyPlan::new_chunked(&regions[..plan.count],maps,
            MappedRange::new(backup,0,plan.bytes).map_err(|_|Error::Invalid)?,direction,ZERO_BYTES)
            .map_err(|_|Error::Invalid)?;
        self.copy_count=transfer.descriptors(
            core::slice::from_raw_parts_mut(self.copies,self.copy_capacity),
            MappedRange::new(maps[self.own()+3],offset,4).map_err(|_|Error::Invalid)?,1)
            .map_err(|_|Error::Invalid)?;
        let words=dma::batch(core::slice::from_raw_parts(self.copies,self.copy_count),
            core::slice::from_raw_parts_mut(command.pointer().cast::<u32>(),offset as usize/4)).map_err(|_|Error::Invalid)?;
        self.state_copy_started=0;
        self.submit_copy(retained,words as u32,signal)
    }
    unsafe fn poll_state_copy(&mut self)->Result<bool>{
        let device=self.device.as_mut().ok_or(Error::State)?;let step=self.step.as_mut().ok_or(Error::State)?;
        if let Some(completion)=device.poll()?{step.complete(0,completion)?;}
        if step.status()!=Status::Complete{
            if self.state_copy_started==0{self.state_copy_started=crate::platform::envelope::role_now_ns();}
            step.post_ready(&mut[device])?;return Ok(false)
        }
        device.clear_prepared()?;
        self.record_state_copy();Ok(true)
    }
    fn record_state_copy(&self){
        #[cfg(all(feature="kernel",target_os="none",not(test)))]
        unsafe{
            use crate::log::{write_str,role_hex};
            write_str(c"ROLE_IMAGE state_copy completed instance=".as_ptr().cast());role_hex(self.instance);
            write_str(c" direction=".as_ptr().cast());
            write_str(if self.state_phase==Phase::SaveCopy{c"save"}else{c"restore"}.as_ptr().cast());
            write_str(c" step=".as_ptr().cast());role_hex(self.id);
            write_str(c" bytes=".as_ptr().cast());role_hex(self.state_layout().map_or(0,|p|p.bytes));
            write_str(c" elapsed_ns=".as_ptr().cast());role_hex(crate::platform::envelope::role_now_ns().saturating_sub(self.state_copy_started));
            write_str(c"; actual_copy_step_complete_includes_owner_poll_gaps\n".as_ptr().cast());
        }
    }

}


#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn park_backup_waits_for_actual_idle_ram_release_and_reuses_its_original_object(){unsafe{
        extern crate std;
        use std::{boxed::Box,vec};
        use crate::memory::{ObjectMemory,Range};
        struct Pool{
            saved:Option<ObjectMemory<{objects::OBJECTS},{objects::RANGES}>>,
            _backing:Box<[u64]>,_serial:std::sync::MutexGuard<'static,()>,
        }
        impl Drop for Pool{fn drop(&mut self){unsafe{objects::with_memory(|m|*m=self.saved.take().unwrap());}}}
        let serial=objects::SERIAL.lock().unwrap_or_else(|e|e.into_inner());
        let saved=objects::with_memory(|m|core::mem::replace(m,ObjectMemory::new(objects::NAMESPACE)));
        let mut backing=vec![0u64;(36<<20)/8].into_boxed_slice();
        let base=((backing.as_mut_ptr()as u64)+ZERO_BYTES-1)&!(ZERO_BYTES-1);
        objects::add_ram(Range{address:base,bytes:32<<20}).unwrap();
        let _pool=Pool{saved:Some(saved),_backing:backing,_serial:serial};
        let source=RamBuffer::allocate(4,8<<20,ZERO_BYTES).unwrap();
        let mut victim=Some(RamBuffer::allocate(4,8<<20,ZERO_BYTES).unwrap());
        source.pointer().write(0x5a);source.pointer().add((8<<20)-1).write(0xa5);
        let plan=Layout::new(12<<20,6<<20,4096).unwrap();
        assert_eq!(plan.backup_request().unwrap(),(20<<20,ZERO_BYTES));
        let mut backup=None;let before=objects::with_memory(|m|m.stats(Tier::Ram));
        assert!(!plan.admit_backup(&mut backup).unwrap(),"scarce RAM defers park instead of failing its Instance");
        assert!(backup.is_none());assert_eq!(objects::with_memory(|m|m.stats(Tier::Ram)),before);
        // Another original user still owns the victim. A refused retirement
        // cannot turn its bytes into an admission or a fabricated save fence.
        let lease=objects::with_memory(|m|m.pin(victim.as_ref().unwrap().object())).unwrap();
        assert!(objects::retire_buffer(&mut victim).is_err());assert!(victim.is_some());
        assert!(!plan.admit_backup(&mut backup).unwrap());
        assert!(objects::with_memory(|m|m.try_unpin(lease)).is_ok());
        objects::retire_buffer(&mut victim).unwrap();
        assert!(plan.admit_backup(&mut backup).unwrap());
        let id=backup.as_ref().unwrap().object();let charged=objects::free_bytes();
        assert!(plan.admit_backup(&mut backup).unwrap());
        assert_eq!(backup.as_ref().unwrap().object(),id);assert_eq!(objects::free_bytes(),charged);
        assert_eq!(source.pointer().read(),0x5a);assert_eq!(source.pointer().add((8<<20)-1).read(),0xa5);
        assert_eq!(objects::with_memory(|m|m.get(source.object())).unwrap().bytes,8<<20);
        objects::retire_buffer(&mut backup).unwrap();
        let mut source=Some(source);objects::retire_buffer(&mut source).unwrap();
        assert_eq!(objects::free_bytes(),32<<20);
    }}
    #[test]
    fn retained_state_geometry_is_opaque_regions_for_the_shared_copy_plan(){
        assert!(matches!(Layout::new(0,4096,0),Err(Error::Invalid)));
        assert!(matches!(Layout::new(u64::MAX,4096,0),Err(Error::Capacity)));
        let plan=Layout::new(ZERO_BYTES+4096,ZERO_BYTES,0).unwrap();
        assert_eq!((plan.count,plan.copies),(2,3));
        let regions=plan.regions([0x100000,0x800000,0]);
        assert_eq!((regions[0].offset,regions[0].bytes,regions[0].role),(0,ZERO_BYTES+4096,1));
        assert_eq!((regions[1].offset,regions[1].bytes,regions[1].role),(ZERO_BYTES+4096,ZERO_BYTES,4));
        assert_eq!(regions[2].bytes,0);assert_eq!(plan.bytes,2*ZERO_BYTES+4096);
    }
}
