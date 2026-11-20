// SPDX-License-Identifier: MIT
//! Image-owned retained state over original allocations, CE and whole Steps.
//! No independent tier, allocator, model runtime or completion authority.
use super::*;

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub(super) enum Phase {Active,SaveMap,SaveCopy,Detach,Parked,RestoreMap,RestoreCopy}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub(super) enum Direction {Save,Restore}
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
    fn encode(&self,direction:Direction,gpu:[u64;3],ram:u64,release:u64,out:&mut[DmaCopy])->Result<usize>{
        if out.len()<self.copies{return Err(Error::Capacity)}
        let mut next=0;
        for (index,span) in self.spans[..self.count].iter().enumerate(){
            gpu[index].checked_add(span.bytes).ok_or(Error::Capacity)?;
            ram.checked_add(span.offset).and_then(|v|v.checked_add(span.bytes)).ok_or(Error::Capacity)?;
            let mut offset=0;
            while offset<span.bytes{
                let bytes=(span.bytes-offset).min(ZERO_BYTES)as u32;
                let device=gpu[index]+offset;let host=ram+span.offset+offset;
                let(source,destination)=match direction{Direction::Save=>(device,host),Direction::Restore=>(host,device)};
                out[next]=DmaCopy{source,destination,release,bytes,value:1};
                next+=1;offset+=u64::from(bytes);
            }
        }
        Ok(next)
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
            if self.backup.is_none(){
                let bytes=plan.bytes.checked_add(ZERO_BYTES-1).map(|b|b&!(ZERO_BYTES-1)).ok_or(Error::Capacity)?;
                self.backup=Some(RamBuffer::allocate(4,bytes,ZERO_BYTES).map_err(|_|Error::Capacity)?);
                let slot=&mut*self.slots.add(MAPS);let buffer=self.backup.as_ref().unwrap();
                slot.id=Some(buffer.object());slot.reservation=Some(space.reserve_object(buffer.object(),ZERO_BYTES).map_err(|_|Error::Capacity)?);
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
        let release=maps[self.own()+3].virtual_address()+offset;
        let plan=self.state_layout()?;let mut addresses=[0;3];
        for(index,span)in plan.spans[..plan.count].iter().enumerate(){
            let mapping=self.mapping(span.slot)?;
            if mapping.bytes()<span.bytes{return Err(Error::State)}
            addresses[index]=mapping.virtual_address();
        }
        self.copy_count=plan.encode(direction,addresses,backup.virtual_address(),release,
            core::slice::from_raw_parts_mut(self.copies,self.copy_capacity))?;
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
    extern crate std;
    use std::{cell::Cell,vec,vec::Vec};
    use crate::resources::{Completion,Posted,Ticket};
    struct CopyFence<'a>{copies:&'a[DmaCopy],memory:&'a mut[(u64,Vec<u8>)],ready:&'a Cell<bool>,ticket:Option<Ticket>}
    impl Device for CopyFence<'_>{
        fn post(&mut self,ticket:Ticket,_:&Op<'_>,batch:&[crate::Work])->Result<Posted>{
            assert!(batch.is_empty());self.ticket=Some(ticket);
            for copy in self.copies {
                let(base,source)=self.memory.iter().find(|(base,data)|copy.source>=*base&&copy.source+u64::from(copy.bytes)<=*base+data.len()as u64).unwrap();
                let at=(copy.source-base)as usize;let bytes=source[at..at+copy.bytes as usize].to_vec();
                let(base,destination)=self.memory.iter_mut().find(|(base,data)|copy.destination>=*base&&copy.destination+u64::from(copy.bytes)<=*base+data.len()as u64).unwrap();
                let at=(copy.destination-*base)as usize;destination[at..at+bytes.len()].copy_from_slice(&bytes);
            }
            Ok(Posted::Accepted)
        }
        fn poll(&mut self)->Result<Option<Completion>>{
            Ok(if self.ready.get(){self.ticket.take().map(|ticket|Completion{ticket,result:Ok(()),busy_ns:0})}else{None})
        }
    }
    #[test]
    fn park_state_copy_and_restore_preserve_all_three_regions_at_the_real_step_boundary(){
        let plan=Layout::new(4096,8192,4096).unwrap();
        assert_eq!((plan.count,plan.bytes,plan.copies),(3,16384,3));
        let gpu=[0x10000,0x20000,0x30000];let ram=0x40000;
        let mut memory=vec![(gpu[0],vec![0x17;4096]),(gpu[1],vec![0x83;8192]),(gpu[2],vec![0xe9;4096]),(ram,vec![0;16384])];
        let expected:Vec<_>=memory[..3].iter().map(|(_,data)|data.clone()).collect();
        let mut copies:Vec<_>=(0..plan.copies).map(|_|DmaCopy{source:0,destination:0,release:0,bytes:0,value:0}).collect();
        for (direction,id) in [(Direction::Save,19),(Direction::Restore,31)]{
            let count=plan.encode(direction,gpu,ram,0x50000,&mut copies).unwrap();assert_eq!(count,3);
            let mut words=vec![0;count*11+6];assert!(dma::batch(&copies,&mut words).is_ok());
            let ready=Cell::new(false);
            let mut device=CopyFence{copies:&copies,memory:&mut memory,ready:&ready,ticket:None};
            let mut step=Step::<1>::new(id,&[Node{device:0,op:Op::Gpu{program:9,segment:0,bindings:id},after:&[]}],&[]).unwrap();
            step.post_ready(&mut[&mut device]).unwrap();assert_eq!(step.status(),Status::Running);
            assert!(device.poll().unwrap().is_none(),"neither park nor Ready can use accepted copies as a fence");
            ready.set(true);step.complete(0,device.poll().unwrap().unwrap()).unwrap();
            assert_eq!(step.status(),Status::Complete);assert!(step.batch().is_empty());
            drop(device);
            if direction==Direction::Save{
                // Emulate releasing/reallocating the VRAM backing after its
                // save fence. RAM remains the exact data authority.
                for(_,data)in &mut memory[..3]{data.fill(0);}
            }
        }
        for(index,(_,actual))in memory[..3].iter().enumerate(){assert_eq!(actual,&expected[index]);}
    }
    #[test]
    fn retained_state_geometry_is_checked_before_any_copy_is_submitted(){
        assert!(matches!(Layout::new(0,4096,0),Err(Error::Invalid)));
        assert!(matches!(Layout::new(u64::MAX,4096,0),Err(Error::Capacity)));
        let plan=Layout::new(ZERO_BYTES+4096,ZERO_BYTES,0).unwrap();
        assert_eq!((plan.count,plan.copies),(2,3));
        let mut copies=core::array::from_fn::<_,3,_>(|_|DmaCopy{source:0,destination:0,release:0,bytes:0,value:0});
        assert_eq!(plan.encode(Direction::Save,[0x100000,0x800000,0],0x1000000,0x2000000,&mut copies),Ok(3));
        assert_eq!(copies.iter().map(|c|u64::from(c.bytes)).sum::<u64>(),plan.bytes);
        assert!(matches!(plan.encode(Direction::Restore,[0x100000,0x800000,0],u64::MAX,0,&mut copies),Err(Error::Capacity)));
        assert!(matches!(plan.encode(Direction::Save,[0x100000,0x800000,0],0x1000000,0,&mut copies[..2]),Err(Error::Capacity)));
    }
}
