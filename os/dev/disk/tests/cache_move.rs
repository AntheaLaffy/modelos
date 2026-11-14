// Production role cache bridge plus the real shared ObjectMemory.
#[path = "CACHE_SOURCE"] mod cache_moves;
static mut MEMORY:modelos_core::memory::ObjectMemory<32,32>=modelos_core::memory::ObjectMemory::new(93);
unsafe fn memory()->&'static mut modelos_core::memory::ObjectMemory<32,32>{&mut *core::ptr::addr_of_mut!(MEMORY)}
#[no_mangle]unsafe extern "C" fn mos_owner_ram_address(id:modelos_core::memory::ObjectId,n:u64)->*mut core::ffi::c_void{
    let o=memory().get(id).unwrap();assert!(o.bytes>=n);assert_eq!(o.location.tier,modelos_core::memory::Tier::Ram);
    o.location.address as *mut core::ffi::c_void
}
extern "C" {fn cache_complete_if_pending()->u32;fn cache_pending_bytes()->u32;}
#[no_mangle]pub unsafe extern "C" fn cache_move_fixture(ram:u64,bytes:u64){
    use modelos_core::memory::{Kind,Tier,Range,Error as MemoryError};
    use cache_moves::*;
    memory().add_range(Tier::Ram,Range{address:ram,bytes}).unwrap();
    memory().add_range(Tier::Disk,Range{address:0,bytes:4096}).unwrap(); // immutable source namespace gaps
    let immutable=memory().import(Kind::Program,Tier::Disk,Range{address:512,bytes:512}).unwrap();
    assert_eq!(mos_role_cache_open(b"cache-vda\0".as_ptr().cast()),-16); // live source owns vda
    assert_eq!(mos_role_cache_open(b"cache-vdb\0".as_ptr().cast()),0);
    assert_eq!(mos_role_cache_bytes(),6<<30);
    let id=memory().allocate(Kind::KvBlock,Tier::Ram,8192,4096).unwrap();let old=memory().get(id).unwrap();
    for n in 0..8192{(old.location.address as *mut u8).add(n).write((n%251) as u8);}
    let lease=memory().pin(id).unwrap();let mut ticket=99;
    assert_eq!(mos_role_cache_move_post(id,2,&mut ticket),-16);assert_eq!(ticket,99);memory().unpin(lease).unwrap();
    assert_eq!(mos_role_cache_move_post(id,2,&mut ticket),0);let first=ticket;let mut result=37;let mut saw_flush=false;
    for _ in 0..24 {
        let rc=mos_role_cache_move_poll(ticket,&mut result);assert!(rc==0||rc==1);
        if rc==1 {break;}
        assert_eq!(memory().get(id).unwrap(),old);assert_eq!(memory().free(id),Err(MemoryError::Busy));
        if cache_complete_if_pending()==4{saw_flush=true;}
    }
    assert_eq!(result,0);assert!(saw_flush);assert_eq!(memory().get(id).unwrap().location.tier,Tier::Disk);
    assert!(memory().get(id).unwrap().location.address>=2<<48);
    assert_eq!(memory().get(immutable).unwrap().location.address,512);
    assert_eq!(mos_role_cache_move_poll(first,&mut result),1); // exact terminal receipt is stable
    let blocker=memory().allocate(Kind::Tensor,Tier::Ram,8192,4096).unwrap();
    assert_eq!(memory().get(blocker).unwrap().location.address,old.location.address);
    core::ptr::write_bytes(old.location.address as *mut u8,0xdd,8192);
    assert_eq!(mos_role_cache_move_post(id,0,&mut ticket),0);
    let stale=mos_role_cache_move_poll(ticket+1,&mut result);assert_eq!(stale,-116);
    result=37;
    for _ in 0..24 {let rc=mos_role_cache_move_poll(ticket,&mut result);assert!(rc==0||rc==1);if rc==1{break;}cache_complete_if_pending();}
    assert_eq!(result,0);let restored=memory().get(id).unwrap();
    assert_eq!(restored.id,old.id);assert_ne!(restored.location.address,old.location.address);
    assert_eq!(restored.version,old.version+2);
    for n in 0..8192{assert_eq!((restored.location.address as *const u8).add(n).read(),(n%251) as u8);}
    assert_eq!(mos_role_cache_move_post(id,2,&mut ticket),0);
    assert_eq!(mos_role_cache_move_cancel(ticket),0);
    assert_eq!(mos_role_cache_move_poll(ticket,&mut result),1);assert_eq!(result,-125);
    assert_eq!(memory().get(id).unwrap(),restored); // cancellation before posting accepted no DMA
    memory().free(id).unwrap();memory().free(blocker).unwrap();memory().free(immutable).unwrap();
    assert_eq!(memory().objects().count(),0); // every completed/cancelled job retired
    // Large-object geometry uses the ACTUAL role segment limit, before any
    // emulated data access. A five-GiB logical RAM range has no host backing;
    // inspect its first real descriptor, do not emulate that DMA. The fixture
    // then acknowledges device reset; unresolved Rust ownership stays held.
    memory().add_range(Tier::Ram,Range{address:1<<47,bytes:5<<30}).unwrap();
    let large=memory().allocate(Kind::KvBlock,Tier::Ram,5<<30,4096).unwrap();
    let disk_free=memory().stats(Tier::Disk).free_bytes;
    assert_eq!(mos_role_cache_move_post(large,2,&mut ticket),0);
    assert_eq!(mos_role_cache_move_poll(ticket,&mut result),0); // Step accepts Move
    assert_eq!(mos_role_cache_move_poll(ticket,&mut result),0); // first data command
    assert_eq!(cache_pending_bytes(),1<<20); // original u32::MAX path quarantines here
    assert_eq!(memory().get(large).unwrap().location.tier,Tier::Ram);
    assert_eq!(memory().free(large),Err(MemoryError::Busy));
    assert_eq!(memory().stats(Tier::Disk).free_bytes,disk_free-(5<<30));
}
