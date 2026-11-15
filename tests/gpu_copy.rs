// SPDX-License-Identifier: MIT
//! Actual Rust checkpoint copy -> Channel. CPU release emulation only.
#[path = "../os/mem/table.rs"] pub mod table;
#[path = "../os/mem/state/mod.rs"] pub mod state;
mod memory { pub use crate::table; }
#[path = "../os/dev/gpu/error.rs"] mod error;
#[path = "../os/dev/gpu/channel.rs"] pub mod channel;
#[path = "../os/dev/gpu/dma.rs"] pub mod dma;
#[path = "../os/dev/gpu/checkpoint.rs"] mod checkpoint;
mod gpu {pub use crate::{channel,dma,state};pub use crate::error::{Error,Result};}
use channel::{Channel,Aliases,Pending};
use checkpoint::{Copy,Io,mos_checkpoint_copy_start,mos_checkpoint_copy_poll,mos_checkpoint_copy_cancel};
fn main() {
    let mut fifo=[0;8];let mut userd=[0;64];let mut doorbell=[0;64];
    let mut pending=[Pending::FREE;7];
    let p=pending.as_mut_ptr();
    let aliases=Aliases {fifo:fifo.as_mut_ptr(),entries:8,userd:userd.as_mut_ptr(),userd_bytes:256,
        doorbell:doorbell.as_mut_ptr(),doorbell_bytes:256,token:7,pending:p,pending_len:7};
    let mut channel=unsafe {Channel::inherit_fenced(aliases,table::Table::from_raw_parts(p,7))}.unwrap();
    let regions=[state::Region {address:0x100000,bytes:4096,offset:0,mirror:0x200000,role:0,layer:0}];
    let mut commands=[0;64];let mut copies: [dma::DmaCopy;4]=unsafe {core::mem::zeroed()};let mut release=0;
    let io=Io {copies:copies.as_mut_ptr(),copy_capacity:4,commands:commands.as_mut_ptr(),command_capacity:64,
        push:0x300000,release:0x400000,release_cpu:&mut release,value:9};
    let mut job:Copy=unsafe {core::mem::zeroed()};
    unsafe {
        assert_eq!(mos_checkpoint_copy_start(&mut job,&mut channel,regions.as_ptr(),1,0x500000,4096,1,&io),0);
        assert_eq!(job.copies,2);assert_eq!(job.transfer_bytes,8192);assert!(channel.in_flight());
        assert_eq!(mos_checkpoint_copy_poll(&mut job),0);
        mos_checkpoint_copy_cancel(&mut job);assert!(channel.in_flight());
        assert_eq!(mos_checkpoint_copy_poll(&mut job),0);
        core::ptr::write_volatile(&mut release,9);
        assert_eq!(mos_checkpoint_copy_poll(&mut job),-125);assert!(!channel.in_flight());
        assert_eq!(job.completed_bytes,8192);assert_eq!(mos_checkpoint_copy_poll(&mut job),-125);
    }
    println!("PASS actual Rust copy/Channel SAVE-RESTORE command plan and cancellation drain; CPU only");
}
