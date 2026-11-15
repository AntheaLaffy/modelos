// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use std::vec::Vec;
struct Queue {scratch:*mut u8,posts:Vec<(u64,u64,u32)>,done:Option<Result<()>>,uncertain:bool,busy:bool}
impl BlockQueue for Queue {
    fn validate(&self,source:u64,bytes:u64)->Result<()> {if source&511!=0||bytes&511!=0||source.checked_add(bytes).is_none_or(|n|n>8192){Err(Error::Invalid)}else{Ok(())}}
    fn max_bytes(&self,_:u64,_:u64,bytes:u32)->u32 {bytes.min(1024)}
    fn post(&mut self,source:u64,destination:u64,bytes:u32)->Result<Posted> {
        if self.busy{return Ok(Posted::Busy);}self.validate(source,bytes as u64)?;self.posts.push((source,destination,bytes));
        unsafe {for i in 0..bytes as usize{core::ptr::write_volatile(self.scratch.add(i),(source as usize+i) as u8);}}Ok(Posted::Accepted)
    }
    fn validate_write(&self,destination:u64,bytes:u64)->Result<()> {self.validate(destination,bytes)}
    fn max_write_bytes(&self,_:u64,_:u64,bytes:u32)->u32{bytes&!511}
    fn post_write(&mut self,source:u64,destination:u64,bytes:u32)->Result<Posted>{self.validate_write(destination,bytes as u64)?;self.posts.push((source,destination,bytes));Ok(Posted::Accepted)}
    fn post_flush(&mut self)->Result<Posted>{self.posts.push((0,0,0));Ok(Posted::Accepted)}
    fn poll(&mut self)->Result<Option<Result<()>>>{if self.uncertain{Err(Error::Quarantined)}else{Ok(self.done.take())}}
}
struct Copy {output:[u8;2048],count:usize}
impl RamWrite for Copy {
    fn validate(&self,address:u64,bytes:u32)->Result<()> {if address<0x9000||address.checked_add(bytes as u64).is_none_or(|end|end>0x9800){Err(Error::Invalid)}else{Ok(())}}
    fn write(&mut self,address:u64,bytes:&[u8])->Result<()> {self.validate(address,bytes.len() as u32)?;let at=(address-0x9000) as usize;self.output[at..at+bytes.len()].copy_from_slice(bytes);self.count+=1;Ok(())}
}
fn queue(scratch:*mut u8)->Queue {Queue{scratch,posts:Vec::new(),done:None,uncertain:false,busy:false}}
fn copy()->Copy {Copy{output:[0xa5;2048],count:0}}
#[test]
fn unaligned_read_copies_only_requested_bytes_after_the_fence() {unsafe {
    let mut scratch=[0u8;2048];let q=queue(scratch.as_mut_ptr());
    let mut stage=ReadStaging::bind(q,copy(),&mut scratch,0x1000,512).map_err(|e|e.0).unwrap();
    assert_eq!(stage.max_bytes(511,0x9001,1600),513); // actual transport limit, not scratch size
    assert_eq!(stage.post(511,0x9001,513),Ok(Posted::Accepted));
    assert_eq!(stage.queue.posts,[(0,0x1000,1024)]);assert_eq!(stage.copy.count,0);assert_eq!(stage.poll(),Ok(None));
    assert_eq!(stage.post(0,0x9000,512),Ok(Posted::Busy));stage.queue.done=Some(Ok(()));assert_eq!(stage.poll(),Ok(Some(Ok(()))));
    assert_eq!(stage.copy.count,1);assert_eq!(stage.copy.output[0],0xa5);assert_eq!(stage.copy.output[514],0xa5);
    for i in 0..513 {assert_eq!(stage.copy.output[i+1],(511+i) as u8);}
    assert_eq!(stage.post(8191,0x9000,2),Err(Error::Invalid));assert_eq!(stage.post(0,0x1000,1),Err(Error::Invalid));assert_eq!(stage.queue.posts.len(),1);
}}
#[test]
fn failed_or_uncertain_dma_never_copies_or_reuses_staging() {unsafe {
    let mut scratch=[0u8;512];let q=queue(scratch.as_mut_ptr());
    let mut stage=ReadStaging::bind(q,copy(),&mut scratch,0x1000,512).map_err(|e|e.0).unwrap();
    stage.queue.busy=true;assert_eq!(stage.post(1,0x9000,10),Ok(Posted::Busy));assert!(stage.flight.is_none());
    stage.queue.busy=false;stage.post(1,0x9000,10).unwrap();stage.queue.done=Some(Err(Error::Engine));assert_eq!(stage.poll(),Ok(Some(Err(Error::Engine))));assert_eq!(stage.copy.count,0);
    stage.post(1,0x9000,10).unwrap();stage.queue.uncertain=true;assert_eq!(stage.poll(),Err(Error::Quarantined));assert!(stage.flight.is_some());
    assert_eq!(stage.post(1,0x9000,10),Err(Error::Quarantined));assert_eq!(stage.copy.count,0);assert_eq!(stage.queue.posts.len(),2);
}}
#[test]
fn writes_and_flush_stay_on_original_transport_without_scratch_rmw() {unsafe {
    let mut scratch=[0x55u8;512];let q=queue(scratch.as_mut_ptr());
    let mut stage=ReadStaging::bind(q,copy(),&mut scratch,0x1000,512).map_err(|e|e.0).unwrap();
    assert_eq!(stage.post_write(0x9000,1,512),Err(Error::Invalid));
    assert!(!stage.uncertain());assert!(stage.queue.posts.is_empty());
    stage.validate_write(512,512).unwrap();stage.post_write(0x9000,512,512).unwrap();assert_eq!(stage.post_flush(),Ok(Posted::Busy));
    stage.queue.done=Some(Ok(()));assert_eq!(stage.poll(),Ok(Some(Ok(()))));stage.post_flush().unwrap();stage.queue.done=Some(Ok(()));assert_eq!(stage.poll(),Ok(Some(Ok(()))));
    assert_eq!(stage.queue.posts,[(0x9000,512,512),(0,0,0)]);assert!(stage.scratch.iter().all(|b|*b==0x55));assert_eq!(stage.copy.count,0);
}}
