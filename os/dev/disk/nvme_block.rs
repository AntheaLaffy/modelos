// SPDX-License-Identifier: MIT
//! NVMe uses the same BlockQueue -> DiskDevice -> Step -> ObjectMove path.
//! Direct aligned transfers retain caller Object leases through CQ completion.
//! Byte-granular Image reads must be planned via an owned RAM staging extent.
use super::{BlockQueue,nvme::{self,Namespace,PrpLists,Controller,ControllerRegisters,Submitted}};
use crate::{Error,Result,step::Posted};
/// Resolve an admitted pinned RAM range to a real contiguous DMA bus extent.
/// A later peer mapper may expose an actual BAR mapping through this same
/// transport; it must never treat a device-local physical offset as a bus PA.
pub trait DmaAddress {fn bus(&self,address:u64,bytes:u32,device_writes:bool)->Result<u64>;}
pub struct NvmeBlockQueue<'a,R:ControllerRegisters,A:DmaAddress> {
    controller:Controller<'a,R>,namespace:Namespace,prps:PrpLists<'a>,address:A,next:u64,
}
fn status(error:nvme::Error)->Error {match error {nvme::Error::Invalid=>Error::Invalid,nvme::Error::Capacity=>Error::Capacity,nvme::Error::Uncertain=>Error::Quarantined,nvme::Error::Io(_)=>Error::Engine}}
impl<'a,R:ControllerRegisters,A:DmaAddress> NvmeBlockQueue<'a,R,A> {
    /// Failed admission returns every owner, including the live controller.
    pub fn new(controller:Controller<'a,R>,prps:PrpLists<'a>,address:A)
        ->core::result::Result<Self,(Error,Controller<'a,R>,PrpLists<'a>,A)> {
        let Some(namespace)=controller.namespace() else{return Err((Error::State,controller,prps,address));};
        if prps.slots()<controller.io_depth()||prps.page_bytes()!=controller.page_bytes(){return Err((Error::Capacity,controller,prps,address));}
        Ok(Self{controller,namespace,prps,address,next:1})
    }
    /// Ownership stays reachable for explicit controller stop and DMA drain.
    /// Caller must first resolve or cancel its Step and retain all Move leases.
    pub fn into_parts(self)->(Controller<'a,R>,PrpLists<'a>,A) {(self.controller,self.prps,self.address)}
    pub fn active(&self)->usize {self.controller.active()}
    pub fn uncertain(&self)->bool {self.controller.uncertain()}
    fn limit(&self,disk:u64,memory:u64,bytes:u32,write:bool)->u32 {
        let n=self.namespace.limit(disk,bytes);if n==0{return 0;}
        let bus=match self.address.bus(memory,n,!write){Ok(bus)=>bus,Err(_)=>return 0};
        (self.prps.max_bytes(bus).min(n as u64)&!(self.namespace.alignment()-1)) as u32
    }
    fn post_data(&mut self,disk:u64,memory:u64,bytes:u32,write:bool)->Result<Posted> {
        self.namespace.validate(disk,bytes as u64,write).map_err(status)?;
        if self.limit(disk,memory,bytes,write)!=bytes{return Err(Error::Invalid);}
        let bus=self.address.bus(memory,bytes,!write)?;let next=self.next.checked_add(1).ok_or(Error::Capacity)?;
        let namespace=self.namespace;let prps=&mut self.prps;
        let (queue,registers)=self.controller.io().map_err(status)?;
        let result=queue.submit(registers,self.next,|cid|namespace.command(disk,bytes,prps.prepare(cid,bus,bytes)?,write)).map_err(status)?;
        match result {Submitted::Busy=>Ok(Posted::Busy),Submitted::Accepted=>{self.next=next;Ok(Posted::Accepted)}}
    }
}
impl<R:ControllerRegisters,A:DmaAddress> BlockQueue for NvmeBlockQueue<'_,R,A> {
    fn validate(&self,source:u64,bytes:u64)->Result<()> {self.namespace.validate(source,bytes,false).map_err(status)}
    fn max_bytes(&self,source:u64,destination:u64,bytes:u32)->u32 {self.limit(source,destination,bytes,false)}
    fn post(&mut self,source:u64,destination:u64,bytes:u32)->Result<Posted> {self.post_data(source,destination,bytes,false)}
    fn validate_write(&self,destination:u64,bytes:u64)->Result<()> {self.namespace.validate(destination,bytes,true).map_err(status)}
    fn max_write_bytes(&self,source:u64,destination:u64,bytes:u32)->u32 {if !self.namespace.writable(){0}else{self.limit(destination,source,bytes,true)}}
    fn post_write(&mut self,source:u64,destination:u64,bytes:u32)->Result<Posted> {self.post_data(destination,source,bytes,true)}
    fn post_flush(&mut self)->Result<Posted> {
        let command=self.namespace.flush().map_err(status)?;if self.controller.active()!=0{return Ok(Posted::Busy);}
        let next=self.next.checked_add(1).ok_or(Error::Capacity)?;
        let (queue,registers)=self.controller.io().map_err(status)?;
        match queue.submit(registers,self.next,|_|Ok(command)).map_err(status)? {
            Submitted::Busy=>Ok(Posted::Busy),Submitted::Accepted=>{self.next=next;Ok(Posted::Accepted)}
        }
    }
    fn poll(&mut self)->Result<Option<Result<()>>> {
        let (queue,registers)=self.controller.io().map_err(status)?;
        Ok(queue.poll(registers).map_err(status)?.map(|done|if done.succeeded(){Ok(())}else{Err(Error::Engine)}))
    }
}
