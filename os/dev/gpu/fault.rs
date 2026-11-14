// SPDX-License-Identifier: MIT
//! C369 DMA notifications. The device's VALID store releases an entry; PUT is
//! only a cursor/error report, never proof that all entry words are visible.
//! This consumes metadata, not a placement, work, mapping or replay fence.
use core::{ptr,sync::atomic::{fence,Ordering}};
use crate::memory::state::{storage,overlap};
#[repr(C)]
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub struct Ring {pub physical:u64,pub entries:u32,pub get:u32}
#[repr(C)]
#[derive(Clone,Copy,Debug,Default,PartialEq,Eq)]
pub struct Fault {
    pub address:u64,pub instance:u64,pub timestamp:u64,pub info:u32,pub engine:u32,
    pub instance_aperture:u32,pub address_aperture:u32,
}
impl Fault {
    /// Classification only. A service must additionally prove the actual
    /// instance/aperture, Object generation, declared role and owned VA range,
    /// then fence placement/mapping before it can post a hardware replay.
    pub fn missing_translation(&self)->bool {
        self.info&(1<<7)!=0 && self.info&(1<<30)!=0 && self.info&(1<<29)==0
            && matches!(self.info&31,0|2)
    }
}
/// # Safety
/// Stable disjoint ring metadata/output and coherent pinned DMA backing of
/// entries*32 bytes. The owner serializes CPU consumers and retains backing
/// until the producer is disabled AND all device users fence. No free/reset
/// or replay is implied by success. Caller writes the real GET doorbell after1.
#[no_mangle]
pub unsafe extern "C" fn mos_gpu_fault_take(ring:*mut Ring,words:*mut u32,put:u32,out:*mut Fault)->i32 {
    if storage(ring,1).is_err()||storage(out,1).is_err(){return -22;}
    let r=ptr::read(ring);
    if r.entries==0||r.entries>0xfffff||r.get>=r.entries||r.physical==0||r.physical&4095!=0||r.physical>>52!=0
        ||r.physical.checked_add(r.entries as u64*32).is_none_or(|end|end>1u64<<52)
        ||storage(words,r.entries as u64*8).is_err(){return -22;}
    let regions=[(ring as usize as u64,core::mem::size_of::<Ring>() as u64),
        (words as usize as u64,r.entries as u64*32),(out as usize as u64,core::mem::size_of::<Fault>() as u64)];
    for i in 0..regions.len(){for j in 0..i{if overlap(regions[i].0,regions[i].1,regions[j].0,regions[j].1){return -22;}}}
    if put&0xc0000000!=0||put&0xfffff>=r.entries{return -75;}
    let entry=words.add(r.get as usize*8);let info=ptr::read_volatile(entry.add(7));
    if info&(1<<31)==0{return 0;}
    fence(Ordering::Acquire);
    let mut w=[0u32;7];for i in 0..7{w[i]=ptr::read_volatile(entry.add(i));}
    let result=Fault {address:(w[3] as u64)<<32|(w[2]&!4095) as u64,
        instance:(w[1] as u64)<<32|(w[0]&!4095) as u64,
        timestamp:(w[5] as u64)<<32|w[4] as u64,info,engine:w[6],
        instance_aperture:(w[0]>>8)&3,address_aperture:w[2]&3};
    ptr::write(out,result);
    ptr::write_volatile(entry.add(7),info&!(1<<31));fence(Ordering::Release);
    (*ring).get=(r.get+1)%r.entries;1
}
/// Optional producer binding (record43/boot32). NativeContextv2 stays intact.
/// roots==0 explicitly records identity only, with no replay permission.
#[repr(C)]
#[derive(Clone,Copy,Debug,Default,PartialEq,Eq)]
pub struct Binding {pub version:u64,pub channel:u64,pub instance:u64,pub bytes:u64,
    pub aperture:u32,pub roots:u32,pub owned:u32,pub reserved:u32}
impl Binding {
    pub fn validate(&self)->Result<(),i32> {
        if self.version!=1||self.channel==0||self.channel>u32::MAX as u64
            ||self.instance==0||self.instance&4095!=0||self.bytes<0x208
            ||self.instance.checked_add(self.bytes).is_none_or(|n|n>1u64<<52)
            ||!matches!(self.aperture,0|2|3)||self.roots>65||self.owned!=1||self.reserved!=0 {return Err(-22);}Ok(())
    }
    pub fn accepts(&self,fault:&Fault)->Result<(),i32> {
        self.validate()?;
        if self.roots==0||!fault.missing_translation(){return Err(-95);}
        if fault.instance!=self.instance||fault.instance_aperture!=self.aperture{return Err(-116);}Ok(())
    }
}
/// # Safety
/// One initialized immutable descriptor, disjoint from device DMA writers.
#[no_mangle]
pub unsafe extern "C" fn mos_gpu_fault_binding_validate(binding:*const Binding)->i32 {
    if storage(binding,1).is_err(){return -22;}match (*binding).validate(){Ok(())=>0,Err(rc)=>rc}
}

#[cfg(test)]
mod tests {
    use super::*;
    fn ring()->Ring {Ring{physical:0x200000,entries:2,get:1}}
    #[test]
    fn valid_release_controls_consumption_and_wrap_preserves_apertures() {unsafe {
        let mut r=ring();let mut words=[0u32;16];let mut out=Fault::default();
        // A leading PUT is insufficient; a lagging PUT does not hide VALID.
        assert_eq!(mos_gpu_fault_take(&mut r,words.as_mut_ptr(),0,&mut out),0);
        words[8..].copy_from_slice(&[0xdeadb200,0x12,0xcdef0003,0x23,0x456,0x789,0x100,0xc0000082]);
        let before=words;assert_eq!(mos_gpu_fault_take(&mut r,words.as_mut_ptr(),1,&mut out),1);
        assert_eq!(out,Fault{address:0x23cdef0000,instance:0x12deadb000,timestamp:0x78900000456,
            info:0xc0000082,engine:0x100,instance_aperture:2,address_aperture:3});
        assert!(out.missing_translation());assert_eq!(r.get,0);assert_eq!(&words[..15],&before[..15]);
        assert_eq!(words[15],0x40000082);assert_eq!(mos_gpu_fault_take(&mut r,words.as_mut_ptr(),0,&mut out),0);
    }}
    #[test]
    fn corrupted_overflowed_and_aliased_outputs_do_not_consume() {unsafe {
        let mut r=ring();let mut words=[0u32;16];words[15]=0xc0000082;
        let before=words;let saved=r;let mut out=Fault{address:123,..Fault::default()};let original=out;
        for put in [0x40000000,0x80000000,2] {
            assert_eq!(mos_gpu_fault_take(&mut r,words.as_mut_ptr(),put,&mut out),-75);
            assert_eq!(r,saved);assert_eq!(words,before);assert_eq!(out,original);
        }
        assert_eq!(mos_gpu_fault_take(&mut r,words.as_mut_ptr(),0,words.as_mut_ptr().cast()),-22);
        assert_eq!(words,before);assert_eq!(r,saved);
        r.physical=(1u64<<52)-4096;r.entries=256;
        assert_eq!(mos_gpu_fault_take(&mut r,words.as_mut_ptr(),0,&mut out),-22);
        assert_eq!(words,before);r=saved;r.get=2;
        assert_eq!(mos_gpu_fault_take(&mut r,words.as_mut_ptr(),0,&mut out),-22);
    }}
    #[test]
    fn actual_channel_aperture_is_required_and_identity_only_is_not_replay() {
        let mut binding=Binding{version:1,channel:9,instance:0x400000,bytes:4096,aperture:0,roots:1,owned:1,reserved:0};
        let fault=Fault{instance:0x400000,instance_aperture:0,info:0xc0000082,..Fault::default()};
        assert_eq!(binding.accepts(&fault),Ok(()));
        binding.aperture=2;assert_eq!(binding.accepts(&fault),Err(-116));
        binding.aperture=0;binding.instance+=4096;assert_eq!(binding.accepts(&fault),Err(-116));
        binding.instance=fault.instance;binding.roots=0;assert_eq!(binding.accepts(&fault),Err(-95));
        binding.owned=0;assert_eq!(binding.validate(),Err(-22));
        assert_eq!(core::mem::size_of::<Binding>(),48);
    }
    #[test]
    fn permissions_nonreplayable_and_protected_faults_are_not_first_touch() {
        let fault=|info|Fault{info,..Fault::default()};
        assert!(fault(0xc0000080).missing_translation());assert!(fault(0xc0000082).missing_translation());
        for info in [0x80000082,0xc0000002,0xe0000082,0xc0000081,0xc0000086] {assert!(!fault(info).missing_translation());}
    }
}
