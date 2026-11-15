// SPDX-License-Identifier: MIT
//! Real Step/Channel/ObjectMemory/PTE adapters, CPU-emulated GPU releases only.
use modelos_core::{engine::{Device,Node,Op,Posted,Status,Step,Ticket},gpu::{
    channel::{Aliases,Channel,Pending,Table}, execution::{Flight,GpuDevice,Key,Submission},
    page_tables::{Hardware,Mapping,PageTables,Quiescent}},memory::{self,Kind,Location,
    ObjectMemory,Range,Tier},Error};
use std::{cell::UnsafeCell,collections::BTreeMap};
#[derive(Default)]struct Mmu{pte:BTreeMap<u64,u64>,fenced:bool}
impl Hardware for Mmu {
    type Fence=u64;
    fn read(&mut self,p:Location)->memory::Result<u64>{Ok(*self.pte.get(&p.address).unwrap_or(&0))}
    fn write(&mut self,p:Location,v:u64)->memory::Result<()>{self.pte.insert(p.address,v);Ok(())}
    fn flush(&mut self)->memory::Result<()>{Ok(())}
    fn invalidate(&mut self,_:Location)->memory::Result<u64>{Ok(1)}
    fn completed(&mut self,_:&u64)->memory::Result<bool>{Ok(self.fenced)}
}
struct Owner{memory:ObjectMemory<64,64>,tables:PageTables<64>,hw:Mmu,q:Quiescent}
impl Owner {
    fn new()->Self {
        let mut memory=ObjectMemory::new(19);
        memory.add_range(Tier::Ram,Range{address:0x100000,bytes:8<<20}).unwrap();
        Self{memory,tables:PageTables::new_in(Location{tier:Tier::Ram,address:0x1000},
            Range{address:0x10000,bytes:1<<30},Tier::Ram).unwrap(),hw:Mmu::default(),
            q:unsafe{Quiescent::after_work_fence()}}
    }
    fn map(&mut self)->Mapping {
        let object=self.memory.allocate(Kind::Program,Tier::Ram,4096,4096).unwrap();
        let pending=self.tables.map(&mut self.memory,&mut self.hw,object,0x10000,&self.q).unwrap();
        let(error,pending)=pending.finish(&mut self.tables,&mut self.hw).err().unwrap();
        assert_eq!(error,memory::Error::Busy);self.hw.fenced=true;
        pending.finish(&mut self.tables,&mut self.hw).ok().unwrap()
    }
    fn retire(&mut self,mapping:Mapping){
        let id=mapping.object();let pending=self.tables.unmap(&mut self.memory,&mut self.hw,mapping,&self.q).ok().unwrap();
        pending.finish(&mut self.memory,&mut self.tables,&mut self.hw).ok().unwrap();self.memory.free(id).unwrap();
    }
}
struct Registers{fifo:[u64;4],userd:[u32;36],doorbell:[u32;37],pending:[Pending;3]}
impl Registers {
    fn new()->Self{Self{fifo:[0;4],userd:[0;36],doorbell:[0;37],pending:[Pending::FREE;3]}}
    unsafe fn inherit(&mut self)->Channel{Channel::inherit_fenced(Aliases{
        fifo:self.fifo.as_mut_ptr(),entries:4,userd:self.userd.as_mut_ptr(),userd_bytes:144,
        doorbell:self.doorbell.as_mut_ptr(),doorbell_bytes:148,token:7},
        Table::from_raw_parts(self.pending.as_mut_ptr(),3)).unwrap()}
}
fn key(i:usize)->Key{Key{program:30+i as u64,segment:2,bindings:99}}
fn op(i:usize)->Op<'static>{let k=key(i);Op::Gpu{program:k.program,segment:k.segment,bindings:k.bindings}}
unsafe fn release(word:&UnsafeCell<u32>,v:u32){core::ptr::write_volatile(word.get(),v);}
#[test]
fn exact_step_tickets_fifo_credit_and_wrap_follow_only_program_release(){
    let mut owner=Owner::new();let mapping=owner.map();let mappings=[&mapping];
    let words:[UnsafeCell<u32>;4]=std::array::from_fn(|_|UnsafeCell::new(7));
    let submissions:Vec<_>=(0..4).map(|i|unsafe{Submission::new(key(i),0x10000+i as u64*32,8,&words[i],7,&mappings)}.unwrap()).collect();
    let mut registers=Registers::new();let channel=unsafe{registers.inherit()};let mut flights=[Flight::FREE;3];
    let mut device=GpuDevice::new(channel,&submissions,&mut flights).ok().unwrap();
    let nodes:Vec<_>=(0..4).map(|i|Node{device:0,op:op(i),after:&[]}).collect();
    let mut step=Step::<4>::new(81,&nodes,&[]).unwrap();
    assert_eq!(device.depth(),3);assert_eq!(step.post_ready(&mut[&mut device]),Ok(3));
    assert_eq!(device.in_flight(),3);assert_eq!(device.poll(),Ok(None));
    assert_eq!(registers.userd[35],3);assert_eq!(registers.doorbell[36],7);
    assert_eq!(registers.fifo[0],0x10000|(8<<42)|(1<<41));
    assert_eq!(owner.memory.free(mapping.object()),Err(memory::Error::Busy));
    // Returning a Channel with accepted work is refused and preserves it.
    device=device.into_channel().err().unwrap();
    unsafe{release(&words[0],7)};
    let completion=device.poll().unwrap().unwrap();assert_eq!(completion.ticket,Ticket{step:81,op:0});
    step.complete(0,completion).unwrap();assert_eq!(step.complete(0,completion),Err(Error::Stale));
    assert_eq!(step.post_ready(&mut[&mut device]),Ok(1));assert_eq!(registers.userd[35],0);
    assert_eq!(device.release_word(),(words[1].get(),7));
    for(i,word)in words.iter().enumerate().skip(1){
        unsafe{release(word,7)};let done=device.poll().unwrap().unwrap();
        assert_eq!(done.ticket,Ticket{step:81,op:i as u16});step.complete(0,done).unwrap();
    }
    assert_eq!(step.status(),Status::Complete);assert_eq!(device.poll(),Ok(None));
    let channel=device.into_channel().ok().unwrap();assert!(!channel.in_flight());assert_eq!(channel.put(),0);
    drop(channel);drop(submissions);owner.retire(mapping);
}
#[test]
fn cancellation_keeps_accepted_program_and_refuses_unposted_success(){
    let mut owner=Owner::new();let mapping=owner.map();let mappings=[&mapping];
    let words=[UnsafeCell::new(0),UnsafeCell::new(0)];
    let submissions:Vec<_>=(0..2).map(|i|unsafe{Submission::new(key(i),0x10000+i as u64*32,8,&words[i],11,&mappings)}.unwrap()).collect();
    let mut registers=Registers::new();let channel=unsafe{registers.inherit()};let mut flights=[Flight::FREE;3];
    let mut device=GpuDevice::new(channel,&submissions,&mut flights).ok().unwrap();
    let nodes=[Node{device:0,op:op(0),after:&[]},Node{device:0,op:op(1),after:&[0]}];
    let mut step=Step::<2>::new(8,&nodes,&[]).unwrap();assert_eq!(step.post_ready(&mut[&mut device]),Ok(1));
    step.cancel();assert_eq!(step.status(),Status::Draining);assert_eq!(step.post_ready(&mut[&mut device]),Ok(0));
    assert_eq!(device.poll(),Ok(None));assert!(step.complete(0,modelos_core::engine::Completion{
        ticket:Ticket{step:8,op:1},result:Ok(())}).is_err());
    unsafe{release(&words[0],11)};step.complete(0,device.poll().unwrap().unwrap()).unwrap();
    assert_eq!(step.status(),Status::Cancelled);assert_eq!(registers.userd[35],1);
    assert!(device.into_channel().is_ok());drop(submissions);owner.retire(mapping);
}
#[test]
fn admission_preserves_original_channel_and_never_guesses_a_program_mapping(){
    let mut owner=Owner::new();let mapping=owner.map();let mappings=[&mapping];let word=UnsafeCell::new(0);
    assert!(unsafe{Submission::new(key(0),0x11000,8,&word,1,&mappings)}.is_err());
    assert!(unsafe{Submission::new(key(0),0x10ffc,2,&word,1,&mappings)}.is_err());
    assert!(unsafe{Submission::new(key(0),0x10000,0,&word,1,&mappings)}.is_err());
    let a=unsafe{Submission::new(key(0),0x10000,8,&word,1,&mappings)}.unwrap();
    let b=unsafe{Submission::new(key(0),0x10040,8,&word,1,&mappings)}.unwrap();
    let mut registers=Registers::new();let mut flights=[Flight::FREE;3];let channel=unsafe{registers.inherit()};
    let(error,channel)=GpuDevice::new(channel,&[],&mut flights[..2]).err().unwrap();assert_eq!(error,Error::Invalid);
    let(error,channel)=GpuDevice::new(channel,&[a,b],&mut flights).err().unwrap();assert_eq!(error,Error::Invalid);
    let submissions=[unsafe{Submission::new(key(0),0x10000,8,&word,1,&mappings)}.unwrap()];
    let mut device=GpuDevice::new(channel,&submissions,&mut flights).ok().unwrap();
    assert_eq!(device.post(Ticket{step:1,op:0},&op(1),&[]),Err(Error::Invalid));
    assert_eq!(registers.userd[35],0);assert_eq!(registers.doorbell[36],0);
    assert_eq!(device.post(Ticket{step:1,op:0},&op(0),&[]),Ok(Posted::Accepted));
    assert_eq!(device.post(Ticket{step:1,op:0},&op(0),&[]),Err(Error::Stale));
    // Same linked Program/release cannot be concurrently reused by another Op.
    assert_eq!(device.post(Ticket{step:2,op:0},&op(0),&[]),Ok(Posted::Busy));
    unsafe{release(&word,1)};assert_eq!(device.poll().unwrap().unwrap().ticket,Ticket{step:1,op:0});
    assert_eq!(device.post(Ticket{step:2,op:0},&op(0),&[]),Ok(Posted::Accepted));
    assert_eq!(device.poll(),Ok(None));unsafe{release(&word,1)};device.poll().unwrap().unwrap();
    assert!(device.into_channel().is_ok());drop(submissions);owner.retire(mapping);
}
