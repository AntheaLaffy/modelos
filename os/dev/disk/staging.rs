// SPDX-License-Identifier: MIT
//! Byte-granular immutable Image reads through one charged RAM scratch Object.
//! Physical reads enclose complete LBAs; only the requested bytes reach the
//! destination. Writes never use a read/modify/write or this scratch buffer.
use super::BlockQueue;
use crate::{Error,Result,step::Posted};
/// The platform resolves a retained RAM Object, including its generation and
/// complete writable interval. Neither method may allocate or remap it.
pub trait RamWrite {
    fn validate(&self,address:u64,bytes:u32)->Result<()>;
    fn write(&mut self,address:u64,bytes:&[u8])->Result<()>;
}
#[derive(Clone,Copy)]
enum Flight {Read{destination:u64,skip:usize,bytes:usize},Forward}
pub struct ReadStaging<'a,Q,C> {queue:Q,copy:C,scratch:&'a mut[u8],address:u64,lba:u64,flight:Option<Flight>,held:bool}
impl<'a,Q:BlockQueue,C:RamWrite> ReadStaging<'a,Q,C> {
    /// # Safety
    /// Scratch is one retained, pinned DMA RAM Object at address. Its CPU view
    /// is coherent and exclusive, disjoint from queues/PRPs/all destinations.
    /// The owner retains it and all destination Objects through every accepted
    /// command or an explicit device reset/drain after uncertain publication.
    pub unsafe fn bind(queue:Q,copy:C,scratch:&'a mut[u8],address:u64,lba:u64)
        ->core::result::Result<Self,(Error,Q,C,&'a mut[u8])> {
        if !lba.is_power_of_two()||address==0||address&(lba-1)!=0||(scratch.len() as u64)<lba
            ||scratch.len()>u32::MAX as usize||address.checked_add(scratch.len() as u64).is_none() {
            return Err((Error::Invalid,queue,copy,scratch));
        }
        Ok(Self{queue,copy,scratch,address,lba,flight:None,held:false})
    }
    pub fn uncertain(&self)->bool {self.held}
    /// Returns every transport/buffer owner for recovery. Accepted DMA still
    /// owns all those bytes; this does not grant permission to free/reuse them.
    pub fn into_parts(self)->(Q,C,&'a mut[u8]) {(self.queue,self.copy,self.scratch)}
    fn enclosing(&self,source:u64,bytes:u64)->Result<(u64,u64)> {
        if bytes==0{return Err(Error::Invalid);}
        let start=source&!(self.lba-1);
        let end=source.checked_add(bytes).and_then(|end|end.checked_add(self.lba-1)).ok_or(Error::Invalid)?&!(self.lba-1);
        Ok((start,end-start))
    }
    fn available(&self,source:u64,bytes:u32)->u32 {
        if self.held||bytes==0{return 0;}
        let base=source&!(self.lba-1);let skip=source-base;
        let scratch=self.scratch.len() as u64&!(self.lba-1);
        let available=self.queue.max_bytes(base,self.address,scratch as u32) as u64&!(self.lba-1);
        available.min(scratch).saturating_sub(skip).min(bytes as u64) as u32
    }
    fn retain(&mut self)->Error {self.held=true;Error::Quarantined}
}
impl<Q:BlockQueue,C:RamWrite> BlockQueue for ReadStaging<'_,Q,C> {
    fn validate(&self,source:u64,bytes:u64)->Result<()> {
        if self.held{return Err(Error::Quarantined);}let (base,bytes)=self.enclosing(source,bytes)?;self.queue.validate(base,bytes)
    }
    fn max_bytes(&self,source:u64,_destination:u64,bytes:u32)->u32 {self.available(source,bytes)}
    fn post(&mut self,source:u64,destination:u64,bytes:u32)->Result<Posted> {
        if self.held{return Err(Error::Quarantined);}if self.flight.is_some(){return Ok(Posted::Busy);}
        self.validate(source,bytes as u64)?;
        let end=destination.checked_add(bytes as u64).ok_or(Error::Invalid)?;
        if self.available(source,bytes)!=bytes||destination<self.address+self.scratch.len() as u64&&self.address<end{return Err(Error::Invalid);}
        self.copy.validate(destination,bytes)?;
        let (base,physical)=self.enclosing(source,bytes as u64)?;
        let pending=Flight::Read{destination,skip:(source-base) as usize,bytes:bytes as usize};
        match self.queue.post(base,self.address,physical as u32) {
            Ok(Posted::Busy)=>Ok(Posted::Busy),Ok(Posted::Accepted)=>{self.flight=Some(pending);Ok(Posted::Accepted)},
            Err(_)=>{self.flight=Some(pending);Err(self.retain())}
        }
    }
    fn validate_write(&self,destination:u64,bytes:u64)->Result<()> {if self.held{return Err(Error::Quarantined);}self.queue.validate_write(destination,bytes)}
    fn max_write_bytes(&self,source:u64,destination:u64,bytes:u32)->u32 {if self.held{0}else{self.queue.max_write_bytes(source,destination,bytes)}}
    fn post_write(&mut self,source:u64,destination:u64,bytes:u32)->Result<Posted> {
        if self.held{return Err(Error::Quarantined);}if self.flight.is_some(){return Ok(Posted::Busy);}
        self.validate_write(destination,bytes as u64)?;
        source.checked_add(bytes as u64).ok_or(Error::Invalid)?;
        match self.queue.post_write(source,destination,bytes) {
            Ok(Posted::Busy)=>Ok(Posted::Busy),Ok(Posted::Accepted)=>{self.flight=Some(Flight::Forward);Ok(Posted::Accepted)},
            Err(_)=>{self.flight=Some(Flight::Forward);Err(self.retain())}
        }
    }
    fn post_flush(&mut self)->Result<Posted> {
        if self.held{return Err(Error::Quarantined);}if self.flight.is_some(){return Ok(Posted::Busy);}
        match self.queue.post_flush() {
            Ok(Posted::Busy)=>Ok(Posted::Busy),Ok(Posted::Accepted)=>{self.flight=Some(Flight::Forward);Ok(Posted::Accepted)},
            Err(_)=>{self.flight=Some(Flight::Forward);Err(self.retain())}
        }
    }
    fn poll(&mut self)->Result<Option<Result<()>>> {
        if self.held{return Err(Error::Quarantined);}let Some(flight)=self.flight else{return Ok(None);};
        match self.queue.poll() {
            Ok(None)=>Ok(None),Err(_)=>Err(self.retain()),Ok(Some(result))=>{
                self.flight=None;
                if result.is_err(){return Ok(Some(result));}
                let result=match flight {Flight::Forward=>Ok(()),Flight::Read{destination,skip,bytes}=>self.copy.write(destination,&self.scratch[skip..skip+bytes])};
                Ok(Some(result))
            }
        }
    }
}

#[cfg(test)]
#[path="staging_tests.rs"]
mod tests;
