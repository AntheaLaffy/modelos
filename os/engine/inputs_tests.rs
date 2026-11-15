//! Step inputs: what a Step is given and what it refuses.
use super::*;
use crate::memory::placement::{Group,Residency,MoveItem,MoveOp,mos_move_begin,mos_move_finish};
fn group(rows:&mut [Residency])->Group {Group {image:ptr::null(),table:rows.as_mut_ptr(),count:rows.len() as u64,table_va:0}}
#[test]
fn cpu_gpu_and_disk_operands_block_move_until_full_fence() {unsafe {
 let mut rows=[Residency {flags:2,gpu_va:0x40000,slot:0,bytes:4096,epoch:7,..Default::default()},
  Residency {flags:1,cpu:0x50000,epoch:8,..Default::default()},
  Residency {flags:4,epoch:9,..Default::default()}];
 let mut g=group(&mut rows);let mut records=[Lease::default();3];let mut s=Inputs::default();
 assert_eq!(mos_inputs_begin(&mut s,&mut g,[0,1,2].as_ptr(),3,0,records.as_mut_ptr(),3),0);
 assert_eq!(rows.map(|r|r.readers),[1,1,1]);assert_eq!(records.map(|r|r.epoch),[7,8,9]);
 assert_eq!(rows.map(|r|r.observed),[0,0,0]);
 let mut target=rows[0];target.readers=0;
 let mut item=MoveItem {group:&mut g,key:0,target};
 let mut movement=MoveOp {items:ptr::null_mut(),count:0,active:0,result:0};
 assert_eq!(mos_move_begin(&mut movement,&mut item,1),-16);
 assert_eq!(mos_inputs_end(&mut s,0),-16); // partial flush/timeout is not retirement
 assert_eq!(rows.map(|r|r.readers),[1,1,1]);
 assert_eq!(mos_inputs_end(&mut s,1),0);assert_eq!(rows.map(|r|r.readers),[0,0,0]);
 assert_eq!(mos_move_begin(&mut movement,&mut item,1),0);
 assert_eq!(mos_move_finish(&mut movement,0),0);
 assert_eq!(mos_inputs_end(&mut s,1),0);
}}
#[test]
fn admission_rollback_and_bad_storage_publish_no_reader() {unsafe {
 let mut rows=[Residency::default();3];rows[1].moving=1;
 let mut g=group(&mut rows);let mut records=[Lease::default();3];let mut s=Inputs::default();
 assert_eq!(mos_inputs_begin(&mut s,&mut g,[0,1].as_ptr(),2,0,records.as_mut_ptr(),3),-11);
 assert!(s.group.is_null());assert_eq!(rows.map(|r|r.readers),[0,0,0]);rows[1].moving=0;
 for (count,base,cap) in [(2,0,1),(1,u64::MAX,3),(1,3,3)] {
  assert_eq!(mos_inputs_begin(&mut s,&mut g,[1,2].as_ptr(),count,base,records.as_mut_ptr(),cap),-22);
  assert!(s.group.is_null());assert_eq!(rows.map(|r|r.readers),[0,0,0]);
 }
 assert_eq!(mos_inputs_begin(&mut s,&mut g,[0].as_ptr(),1,0,rows.as_mut_ptr().cast(),1),-22);
 assert_eq!(rows[0].readers,0);
 rows[0].readers=u32::MAX;
 assert_eq!(mos_inputs_begin(&mut s,&mut g,[0].as_ptr(),1,0,records.as_mut_ptr(),3),-28);
 assert!(s.group.is_null());assert_eq!(rows[0].readers,u32::MAX);
}}
#[test]
fn exact_epochs_and_duplicate_entries_retain_uncertain_leases() {unsafe {
 let mut rows=[Residency {epoch:14,..Default::default()};1];let mut g=group(&mut rows);
 let mut records=[Lease::default();2];let mut s=Inputs::default();
 assert_eq!(mos_inputs_begin(&mut s,&mut g,[0,0].as_ptr(),2,0,records.as_mut_ptr(),2),0);
 assert_eq!(rows[0].readers,2);
 assert_eq!(mos_inputs_begin(&mut s,&mut g,[0].as_ptr(),1,0,records.as_mut_ptr(),2),-16);
 rows[0].epoch=15;
 assert_eq!(mos_inputs_end(&mut s,1),-116);assert_eq!(s.count,2);assert_eq!(rows[0].readers,2);
 rows[0].epoch=14;
 assert_eq!(mos_inputs_end(&mut s,1),0);assert_eq!(rows[0].readers,0);
}}
