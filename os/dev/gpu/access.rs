// SPDX-License-Identifier: MIT
//! C365 access notifications and attribution to retained KV mappings.
//! Fields follow NVIDIA clc365.h and the UVM Turing/Blackwell access-counter
//! path. The caller supplies the actual RM buffer registers and granularity;
//! no support flag, register offset or threshold is inferred from a GPU name.
use crate::memory::{Error,Kind,ObjectMemory,Result,placement::KvUsage};
use super::{fault::Binding,notification::DmaRing,page_tables::Mapping};
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct Event {pub address:u64,pub instance:u64,pub subregions:u32,pub tag:u32,pub engine:u16,pub count:u16,
    pub bank:u8,pub aperture:u8,pub instance_aperture:u8,pub peer:u8,pub physical:bool}
pub fn decode(words:[u32;8])->Result<Event> {
    if words[7]&(1<<31)==0||words[0]&1==0||!matches!((words[0]>>10)&3,0|2|3){return Err(Error::Invalid);}
    Ok(Event{address:(words[3] as u64)<<32|words[2] as u64,instance:(words[1] as u64)<<32|(words[0]&!4095) as u64,
        subregions:words[4],tag:words[5]&0xfffff,engine:((words[7]>>20)&511) as u16,count:words[6] as u16,
        bank:((words[0]>>2)&15) as u8,aperture:((words[0]>>8)&3) as u8,instance_aperture:((words[0]>>10)&3) as u8,
        peer:(words[7]&7) as u8,physical:words[0]&2!=0})
}
#[derive(Clone,Copy)]
pub struct Registers {pub get:u64,pub put:u64,pub index_mask:u32,pub error_mask:u32}
pub trait Io {
    fn read32(&mut self,offset:u64)->Result<u32>;
    fn write32(&mut self,offset:u64,value:u32)->Result<()>;
    fn disable_counter(&mut self)->Result<()>;
    fn counter_dma_stopped(&mut self)->Result<bool>;
}
/// Ring and source device remain owned independently of compute work. A GET
/// acknowledgement releases a notification slot, not the hardware counter.
pub struct Buffer<'a> {ring:DmaRing<'a>,registers:Registers,stopping:bool,stopped:bool}
impl<'a> Buffer<'a> {
    /// # Safety
    /// Actual C365 RM buffer/register descriptor, exclusive handed-off polling
    /// ownership with interrupts disabled, and coherent pinned Object bytes.
    /// The original device and storage are retained through stop/DMA drain.
    pub unsafe fn inherit(words:&'a mut[[u32;8]],get:usize,registers:Registers)
        ->core::result::Result<Self,(Error,&'a mut[[u32;8]])> {
        if registers.get==registers.put||(registers.get|registers.put)&3!=0||registers.index_mask==0
            ||registers.index_mask&registers.error_mask!=0||!((registers.index_mask as u64)+1).is_power_of_two()
            ||words.len() as u64>registers.index_mask as u64+1{return Err((Error::Invalid,words));}
        Ok(Self{ring:DmaRing::bind(words,get)?,registers,stopping:false,stopped:false})
    }
    pub fn pending(&self)->Option<[u32;8]>{self.ring.pending()}
    pub fn poll(&mut self,io:&mut impl Io)->Result<Option<Event>> {
        if self.stopping||self.stopped{return Err(Error::Busy);}
        let r=self.registers;
        let result=(|| {
            let put=io.read32(r.put)?;let Some(words)=self.ring.peek(put,r.index_mask,r.error_mask)? else{return Ok(None);};
            let event=decode(words)?;
            self.ring.acknowledge(|get|{io.write32(r.get,get)?;if io.read32(r.get)?&r.index_mask!=get{return Err(Error::Uncertain);}Ok(())})?;
            Ok(Some(event))
        })();if result.is_err(){self.ring.hold();}result
    }
    pub fn stop(&mut self,io:&mut impl Io)->Result<bool> {
        if self.stopped{return Ok(true);}
        if !self.stopping{if let Err(error)=io.disable_counter(){self.ring.hold();return Err(error);}self.stopping=true;}
        if io.counter_dma_stopped()?{self.stopped=true;}Ok(self.stopped)
    }
    pub fn release(self)->core::result::Result<&'a mut[[u32;8]],Self> {
        if self.stopped{Ok(self.ring.into_storage())}else{Err(self)}
    }
}
/// Attribute an entire sampled granule to ONE currently retained KV mapping.
/// A granule crossing Objects is ambiguous; its aggregate count is never
/// duplicated or guessed per subregion. Original subregion bits stay recorded.
/// # Safety
/// Binding and mappings belong to the same actual inherited channel/PDB; caller
/// retains the mapping leases and serializes this with its existing owner.
/// Before replacing a mapping/placement version, the owner must drain old
/// notifications and fence its counter clear; a GVA packet has no Object epoch.
pub unsafe fn observe<const O:usize,const R:usize>(event:Event,binding:&Binding,granule:u64,
    mappings:&[&Mapping],usage:&mut[KvUsage],memory:&ObjectMemory<O,R>)->Result<bool> {
    binding.validate()?;
    if !granule.is_power_of_two()||granule<4096||mappings.len()!=usage.len(){return Err(Error::Invalid);}
    if event.physical||binding.roots==0||event.instance!=binding.instance||event.instance_aperture as u32!=binding.aperture{return Ok(false);}
    let start=event.address&!(granule-1);let end=start.checked_add(granule).ok_or(Error::Invalid)?;
    let mut selected=None;
    for (i,map) in mappings.iter().enumerate(){
        let map_end=map.virtual_address().checked_add(map.bytes()).ok_or(Error::Invalid)?;
        if start<map_end&&map.virtual_address()<end {
            if selected.is_some()||start<map.virtual_address()||end>map_end{return Err(Error::Invalid);}selected=Some(i);
        }
    }
    let Some(i)=selected else{return Ok(false);};let map=mappings[i];let object=memory.get(map.object())?;
    if object.kind!=Kind::KvBlock||object.bytes!=map.bytes(){return Err(Error::Stale);}
    usage[i].record(object,event.count,event.subregions)?;Ok(true)
}
/// Original host MEM_OP_A..D counter clear. This is command encoding, not
/// submission or completion. Owner must select an actual privileged channel,
/// serialize required clear types, and retain it through a SYS release. GB100
/// multi-buffer all-clear selection belongs to its actual capability receipt.
pub fn clear(event:Option<Event>)->Result<[u32;5]> {
    let (tag,mode)=match event {None=>(0,2),Some(event)=>{
        if event.bank>15||event.tag>0xfffff{return Err(Error::Invalid);}(event.tag,3|((event.bank as u32)<<3))
    }};
    Ok([0x2004000a,0,0,tag,(0x16<<27)|mode])
}
#[cfg(test)]
mod tests {
    use super::*;
    #[derive(Default)]
    struct Port{get:u32,put:u32,failed:bool,disabled:bool,drained:bool}
    impl Io for Port {
        fn read32(&mut self,at:u64)->Result<u32>{match at{0x10=>Ok(self.get),0x14=>Ok(self.put),_=>Err(Error::Invalid)}}
        fn write32(&mut self,at:u64,value:u32)->Result<()>{if at!=0x10{return Err(Error::Invalid);}if self.failed{return Err(Error::Uncertain);}self.get=value;Ok(())}
        fn disable_counter(&mut self)->Result<()> {self.disabled=true;Ok(())}
        fn counter_dma_stopped(&mut self)->Result<bool>{Ok(self.disabled&&self.drained)}
    }
    #[test]
    fn inherited_registers_acknowledge_only_complete_notifications_and_retain_errors() {unsafe {
        let mut words=[[0u32;8];2];words[0]=[1|(2<<10),1,0x200000,0,3,5,7,1<<31];
        let config=Registers{get:0x10,put:0x14,index_mask:3,error_mask:0xc0000000};
        let mut buffer=Buffer::inherit(&mut words,0,config).map_err(|e|e.0).unwrap();let mut port=Port::default();
        port.failed=true;assert_eq!(buffer.poll(&mut port),Err(Error::Uncertain));assert_eq!(buffer.pending().unwrap()[6],7);
        port.failed=false;assert_eq!(buffer.poll(&mut port),Err(Error::Uncertain));assert!(!buffer.stop(&mut port).unwrap());
        buffer=match buffer.release(){Err(held)=>held,Ok(_)=>panic!("counter DMA still live")};port.drained=true;assert!(buffer.stop(&mut port).unwrap());assert!(buffer.release().is_ok());
    }}
    #[test]
    fn original_packet_fields_and_privileged_clear_operands_are_preserved() {
        let words=[0xdeadb800|1|(7<<2)|(2<<8),0x12,0x34567000,0x23,0xf03,0xabcde,321,0x80000000|(47<<20)|5];
        let event=decode(words).unwrap();assert_eq!(event.address,0x2334567000);assert_eq!(event.instance,0x12deadb000);assert_eq!(event.instance_aperture,2);
        assert_eq!((event.bank,event.aperture,event.peer,event.engine,event.count,event.subregions,event.tag),(7,2,5,47,321,0xf03,0xabcde));
        assert_eq!(clear(Some(event)).unwrap(),[0x2004000a,0,0,0xabcde,(0x16<<27)|3|(7<<3)]);
        assert_eq!(clear(None).unwrap(),[0x2004000a,0,0,0,(0x16<<27)|2]);
        let mut cpu=words;cpu[0]&=!1;assert_eq!(decode(cpu),Err(Error::Invalid));
    }
}

#[cfg(test)]
#[path="../../../tests/gpu_access.rs"]
mod mapping_tests;
