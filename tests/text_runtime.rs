// SPDX-License-Identifier: MIT
//! Freestanding host service census: the production staticlib, support and heap.
#![no_std]
use core::{alloc::Layout, arch::{asm,global_asm}, ptr};
#[derive(Debug)] pub enum Error { Invalid }
pub type Result<T> = core::result::Result<T,Error>;
#[path="../os/memory/heap.rs"] mod heap;
#[path="../os/platform/support.rs"] mod support;
mod platform {
    pub mod envelope {
        pub unsafe fn write_byte(b:u8) {super::super::raw_write(core::slice::from_ref(&b));}
        pub unsafe fn write_str(mut p:*const u8) {while *p!=0 {write_byte(*p);p=p.add(1);}}
    }
    pub mod tls {
        pub unsafe fn address(offset:usize)->*mut u8 {(super::super::TLS_BASE+offset) as *mut u8}
    }
}
// Only the harness loader uses Linux: raw file read, TLS installation and exit.
// Calls made by std resolve to the actual role support, never Linux libc.
unsafe fn host(n:usize,a:usize,b:usize,c:usize)->isize {
    let r:isize;asm!("syscall",inlateout("rax") n=>r,in("rdi") a,in("rsi") b,in("rdx") c,
        lateout("rcx") _,lateout("r11") _,options(nostack));r
}
fn raw_write(bytes:&[u8]) {unsafe {host(1,2,bytes.as_ptr() as usize,bytes.len());}}
fn number(mut v:usize) {let mut b=[0u8;20];let mut i=20;loop {i-=1;b[i]=b'0'+(v%10)as u8;v/=10;if v==0 {break;}}raw_write(&b[i..]);}
fn field(name:&[u8],value:usize) {raw_write(name);number(value);raw_write(b"\n");}
fn leave(code:usize)->! {unsafe{host(231,code,0,0);}loop{}}
#[panic_handler]
fn panic(_: &core::panic::PanicInfo)->! {raw_write(b"fatal=harness_panic\n");stats();leave(81)}
static mut ARENA:heap::Heap=heap::Heap::new();
static mut LIVE:usize=0;
static mut PEAK:usize=0;
static mut CALLS:usize=0;
static mut CAPACITY:usize=0;
static mut TLS_BASE:usize=0;
fn stats() {unsafe {field(b"heap_capacity=",CAPACITY);field(b"heap_peak_payload=",PEAK);field(b"heap_live_payload=",LIVE);
    field(b"heap_free_payload=",(&*ptr::addr_of!(ARENA)).stats().1);field(b"allocation_calls=",CALLS);}}
unsafe fn allocate(bytes:usize,alignment:usize)->*mut u8 {
    CALLS+=1;
    let Ok(layout)=Layout::from_size_align(bytes.max(1),alignment) else{return ptr::null_mut()};
    let p=(&mut *ptr::addr_of_mut!(ARENA)).allocate(layout);
    if p.is_null(){field(b"allocation_refused=",bytes);stats();}
    else {LIVE+=heap::Heap::usable_size(p);PEAK=PEAK.max(LIVE);}
    p
}
#[no_mangle] pub unsafe extern "C" fn malloc(bytes:usize)->*mut u8 {allocate(bytes,16)}
#[no_mangle] pub unsafe extern "C" fn free(p:*mut u8) {if !p.is_null(){LIVE-=heap::Heap::usable_size(p);(&mut *ptr::addr_of_mut!(ARENA)).release(p);}}
#[no_mangle] pub unsafe extern "C" fn calloc(n:usize,bytes:usize)->*mut u8 {
    let Some(total)=n.checked_mul(bytes)else{return ptr::null_mut()};let p=malloc(total);
    if !p.is_null(){p.write_bytes(0,total);}p
}
#[no_mangle] pub unsafe extern "C" fn realloc(p:*mut u8,bytes:usize)->*mut u8 {
    if p.is_null(){return malloc(bytes)}if bytes==0{free(p);return ptr::null_mut()}
    let fresh=malloc(bytes);if !fresh.is_null(){ptr::copy_nonoverlapping(p,fresh,heap::Heap::usable_size(p).min(bytes));free(p);}fresh
}
#[no_mangle] pub unsafe extern "C" fn posix_memalign(out:*mut *mut u8,alignment:usize,bytes:usize)->i32 {
    if !alignment.is_power_of_two()||alignment%8!=0{return 22}let p=allocate(bytes,alignment);
    if p.is_null(){return 12}out.write(p);0
}
// No privileged halt on the host. Log the exact fatal boundary and terminate.
#[no_mangle] pub extern "C" fn __wrap_abort()->!{raw_write(b"fatal=abort\n");stats();leave(70)}
#[no_mangle] pub extern "C" fn __wrap_pause()->!{raw_write(b"fatal=pause\n");stats();leave(71)}
include!(concat!(env!("MODELOS_CENSUS_OUT"),"/names.rs"));
#[no_mangle] pub extern "C" fn census_call(index:usize,argument:usize) {
    raw_write(b"call=");raw_write(NAMES[index].as_bytes());raw_write(b" arg0=");number(argument);raw_write(b"\n");
}
extern "C" {
    static __tdata_start:u8;static __tdata_end:u8;static __tls_end:u8;static __tls_alignment:u8;
    fn mos_text_init(p:*const u8,n:usize,slots:usize,binding:usize,name:*const u8,name_bytes:usize)->i32;
    fn mos_text_encode(p:*const u8,n:usize,out:*mut u32,capacity:usize,binding:usize)->i32;
    fn mos_text_reset(slot:usize,binding:usize)->i32;
    fn mos_text_step(slot:usize,token:u32,final_token:u32,out:*mut u8,capacity:usize)->i32;
}
unsafe fn map(bytes:usize)->*mut u8 {
    let p:isize;asm!("syscall",inlateout("rax") 9usize=>p,in("rdi") 0usize,in("rsi") bytes,
        in("rdx") 3usize,in("r10") 0x22usize,in("r8") usize::MAX,in("r9") 0usize,
        lateout("rcx") _,lateout("r11") _,options(nostack));
    if p<0{raw_write(b"fatal=host_mmap\n");leave(72)}p as *mut u8
}
unsafe fn argument(mut p:*const u8)->usize {let mut n=0;while *p>=b'0'&&*p<=b'9'{n=n*10+(*p-b'0')as usize;p=p.add(1);}n}
#[no_mangle] pub unsafe extern "C" fn census_main(stack:*const usize)->! {
    if *stack!=4{raw_write(b"usage: census tokenizer.bin bytes heap-bytes\n");leave(64)}
    let length=argument(*stack.add(3)as *const u8);CAPACITY=argument(*stack.add(4)as *const u8);
    raw_write(b"phase=loader\n");
    let data=map(length);let fd=host(2,*stack.add(2),0,0);if fd<0{leave(73)}
    let mut at=0;while at<length{let n=host(0,fd as usize,data.add(at) as usize,length-at);if n<=0{leave(74)}at+=n as usize;}
    host(3,fd as usize,0,0);
    let base=map(CAPACITY);(&mut *ptr::addr_of_mut!(ARENA)).add_region(core::slice::from_raw_parts_mut(base,CAPACITY)).unwrap();
    let start=ptr::addr_of!(__tdata_start) as usize;let initialized=ptr::addr_of!(__tdata_end) as usize-start;
    let memory=ptr::addr_of!(__tls_end) as usize-start;let alignment=ptr::addr_of!(__tls_alignment) as usize;
    let payload=(memory+alignment-1)&!(alignment-1);let tls=map(payload+24);ptr::copy_nonoverlapping(start as *const u8,tls,initialized);
    TLS_BASE=tls as usize;let thread=tls.add(payload);thread.cast::<usize>().write(thread as usize);thread.add(16).cast::<usize>().write(thread as usize);
    field(b"tls_memory=",memory);if host(158,0x1002,thread as usize,0)!=0{leave(75)}
    raw_write(b"phase=from_bytes\n");let r=mos_text_init(data,length,1,1,b"Qwen3-0.6B".as_ptr(),10);field(b"init_result=",r as usize);if r!=0{stats();leave(76)}
    // A second Image binding of the same original tokenizer must not repeat
    // its cold parse. Allocation count is data, never a threshold/pass gate.
    let before=CALLS;
    let r=mos_text_init(data,length,1,2,b"Qwen3-8B".as_ptr(),8);
    field(b"shared_init_result=",r as usize);
    field(b"shared_init_allocation_calls=",CALLS-before);
    if r!=0{stats();leave(76)}
    raw_write(b"phase=encode\n");let text=b"Hello, world!";let mut ids=[0u32;128];let count=mos_text_encode(text.as_ptr(),text.len(),ids.as_mut_ptr(),ids.len(),1);
    field(b"encode_count=",count as usize);if count<0{stats();leave(77)}for id in &ids[..count as usize]{field(b"token=",*id as usize);}
    raw_write(b"phase=decode\n");if mos_text_reset(0,1)!=0{leave(78)}let mut decoded=[0u8;4096];let mut used=0;
    for i in 0..count as usize{let n=mos_text_step(0,ids[i],(i+1==count as usize)as u32,decoded.as_mut_ptr().add(used),decoded.len()-used);
        if n<0{stats();leave(79)}used+=n as usize;}
    raw_write(b"decoded=");raw_write(&decoded[..used]);raw_write(b"\n");stats();
    if &decoded[..used]!=text{leave(80)}raw_write(b"pass=encode_decode\n");leave(0)
}
global_asm!(".global _start", ".type _start,@function", "_start:", "mov rdi,rsp", "and rsp,-16", "call census_main", "ud2");
