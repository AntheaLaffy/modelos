// SPDX-License-Identifier: MIT
//! Counter attribution against actual ObjectMemory and retained PageTables maps.
extern crate std;
use super::*;
use crate::memory::{Kind,Location,ObjectMemory,Range,Tier};
use crate::gpu::page_tables::{Hardware,PageTables,Quiescent};
use std::collections::BTreeMap;
#[derive(Default)]
struct Mmu {words:BTreeMap<u64,u64>,fence:u64}
impl Hardware for Mmu {
    type Fence=u64;
    fn read(&mut self,at:Location)->Result<u64>{Ok(*self.words.get(&at.address).unwrap_or(&0))}
    fn write(&mut self,at:Location,value:u64)->Result<()> {self.words.insert(at.address,value);Ok(())}
    fn flush(&mut self)->Result<()>{Ok(())}
    fn invalidate(&mut self,_:Location)->Result<u64>{self.fence+=1;Ok(self.fence)}
    fn completed(&mut self,ticket:&u64)->Result<bool>{Ok(*ticket!=0&&*ticket<=self.fence)}
}
#[test]
fn only_the_exact_retained_kv_object_receives_a_whole_granule() {unsafe {
    let mut memory=ObjectMemory::<32,32>::new(57);
    memory.add_range(Tier::Ram,Range{address:0x100000,bytes:0x1000000}).unwrap();
    memory.add_range(Tier::Vram,Range{address:0x200000,bytes:0x400000}).unwrap();
    let first=memory.allocate(Kind::KvBlock,Tier::Vram,0x200000,0x200000).unwrap();
    let second=memory.allocate(Kind::KvBlock,Tier::Vram,0x200000,0x200000).unwrap();
    let root=Location{tier:Tier::Ram,address:0x1000};let mut tables=PageTables::<16>::new_in(root,Range{address:0x40000000,bytes:0x400000},Tier::Ram).unwrap();
    let mut mmu=Mmu::default();let quiet=Quiescent::after_work_fence();
    let first_map=match tables.map(&mut memory,&mut mmu,first,0x40000000,&quiet).unwrap().finish(&mut tables,&mut mmu){Ok(m)=>m,Err((e,_))=>panic!("{e:?}")};
    let second_map=match tables.map(&mut memory,&mut mmu,second,0x40200000,&quiet).unwrap().finish(&mut tables,&mut mmu){Ok(m)=>m,Err((e,_))=>panic!("{e:?}")};
    let mappings=[&first_map,&second_map];let mut usage=[KvUsage::new(memory.get(first).unwrap()).unwrap(),KvUsage::new(memory.get(second).unwrap()).unwrap()];
    let binding=Binding{version:1,channel:9,instance:0x20000,bytes:4096,aperture:2,roots:1,owned:1,reserved:0};
    let event=Event{address:0x40210000,instance:0x20000,instance_aperture:2,aperture:0,physical:false,count:37,subregions:5,bank:1,tag:3,engine:0,peer:0};
    assert_eq!(observe(event,&binding,65536,&mappings,&mut usage,&memory),Ok(true));
    assert_eq!(usage[0].counts().notifications,0);assert_eq!(usage[1].counts().accesses,37);
    let mut alien=event;alien.instance+=4096;assert_eq!(observe(alien,&binding,65536,&mappings,&mut usage,&memory),Ok(false));
    assert_eq!(observe(event,&binding,0x400000,&mappings,&mut usage,&memory),Err(Error::Invalid));assert_eq!(usage[1].counts().accesses,37);
    assert_eq!(memory.begin_move(second,Tier::Ram,4096).err(),Some(Error::Busy)); // actual retained Mapping lease excludes relocation
    usage.swap(0,1);assert_eq!(observe(event,&binding,65536,&mappings,&mut usage,&memory),Err(Error::Stale));
}}
