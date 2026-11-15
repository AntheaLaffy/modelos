// SPDX-License-Identifier: MIT
//! Registry metadata ownership only; RAM address/free callbacks are emulated.
use super::*;
extern crate std;
use self::std::{boxed::Box,collections::BTreeMap,vec,vec::Vec,sync::Mutex};
struct Ram {objects:BTreeMap<u32,Box<[u64]>>,next:u32,alloc_fail:bool,address_fail:bool,free_fail:bool,refuse_slot:Option<u32>,frees:u32}
/// The registry is one process-wide list and `NEXT`, so a test that publishes
/// an Entry and a test that asserts the list is empty cannot interleave.
static SERIAL:Mutex<()>=Mutex::new(());
static RAM:Mutex<Ram>=Mutex::new(Ram{objects:BTreeMap::new(),next:0,alloc_fail:false,address_fail:false,free_fail:false,refuse_slot:None,frees:0});
#[no_mangle]
unsafe extern "C" fn mos_role_ram_alloc(kind:u32,n:u64,alignment:u64,out:*mut ObjectId)->i32 {
    let mut ram=RAM.lock().unwrap();assert_eq!((kind,alignment),(4,8));
    if ram.alloc_fail{return -28;}ram.next+=1;let slot=ram.next;
    ram.objects.insert(slot,vec![0;(n as usize+7)/8].into_boxed_slice());
    *out=ObjectId{namespace:19,slot,generation:1};0
}
#[no_mangle]
unsafe extern "C" fn mos_owner_ram_address(id:ObjectId,n:u64)->*mut core::ffi::c_void {
    let mut ram=RAM.lock().unwrap();if ram.address_fail{return null_mut();}
    let object=ram.objects.get_mut(&id.slot).unwrap();assert!(object.len()*8>=n as usize);object.as_mut_ptr().cast()
}
#[no_mangle]
unsafe extern "C" fn mos_role_object_free(id:ObjectId)->i32 {
    let mut ram=RAM.lock().unwrap();if ram.free_fail||ram.refuse_slot==Some(id.slot){return -16;}
    assert_eq!(id.generation,1);assert!(ram.objects.remove(&id.slot).is_some());ram.frees+=1;0
}
#[no_mangle]
unsafe extern "C" fn mos_engine_instance_name(_context:*mut core::ffi::c_void)->*const u8 {b"registry-test\0".as_ptr()}
#[no_mangle]
unsafe extern "C" fn mos_engine_instance_format(_context:*mut core::ffi::c_void)->u32 {crate::image::ImageFormat::Native as u32}
#[no_mangle]
unsafe extern "C" fn mos_engine_instance_unload(_context:*mut core::ffi::c_void)->i32 {0}
#[no_mangle]
unsafe extern "C" fn mos_engine_instance_prefix(_context:*mut core::ffi::c_void,_op:u32,_work:*const crate::Work)->i32 {-95}
fn image()->Image {
    use crate::{Envelope,Identity};
    let id=Identity{weights:[1;32],code:[2;32],layout:1,platform:1,adapter:0};
    let b=Envelope{host:2590,device:2590,weights_host:20,weights_device:20,request_host:10,request_device:10,
        max_prompt:16,max_output:16,max_sequence:32,vocab:100,max_batch:257,prefill_quantum:16};
    let mut image=Image::candidate(id,b);image.validate(id).unwrap();image
}
#[test]
fn workspace_charge_survives_failed_address_and_rejected_free() {unsafe {
    let _serial=SERIAL.lock().unwrap_or_else(|e|e.into_inner());
    // Never construct/use an uninitialized Instance/Gpu; only the registry's
    // two explicitly initialized allocation fields participate in these ports.
    let mut entry=Box::new(MaybeUninit::<Entry>::zeroed());let p=entry.as_mut_ptr();
    (*p).workspace_bytes=0;let image=image();let expected=InstanceWorkspaceLayout::for_image(&image).unwrap();
    assert_eq!(expected.slots,257);
    let storage=workspace(p,&image).unwrap();assert_eq!((*p).workspace_bytes,expected.bytes as u64);
    let allocations:Vec<usize>=RAM.lock().unwrap().objects.values().map(|v|v.len()*8).collect();
    assert_eq!(allocations.len(),1);assert!(allocations[0]>=expected.bytes&&allocations[0]<expected.bytes+8);
    drop(storage);RAM.lock().unwrap().free_fail=true;
    assert_eq!(free_workspace(p),Err(Error::Engine));assert_eq!((*p).workspace_bytes,expected.bytes as u64);
    assert_eq!(RAM.lock().unwrap().objects.len(),1);RAM.lock().unwrap().free_fail=false;
    free_workspace(p).unwrap();assert_eq!((*p).workspace_bytes,0);let frees=RAM.lock().unwrap().frees;
    free_workspace(p).unwrap();assert_eq!(RAM.lock().unwrap().frees,frees);
    RAM.lock().unwrap().address_fail=true;assert!(matches!(workspace(p,&image),Err(Error::Capacity)));
    assert_eq!((*p).workspace_bytes,expected.bytes as u64);assert_eq!(RAM.lock().unwrap().objects.len(),1);
    RAM.lock().unwrap().address_fail=false;free_workspace(p).unwrap();
    RAM.lock().unwrap().alloc_fail=true;assert!(matches!(workspace(p,&image),Err(Error::Engine)));
    assert_eq!((*p).workspace_bytes,0);assert!(RAM.lock().unwrap().objects.is_empty());RAM.lock().unwrap().alloc_fail=false;
    // Actual prepare/destroy: workspace free succeeds, Entry free is refused.
    // No reachable Instance may be reloaded with dangling dynamic table views.
    let img=self::image();
    let id=prepare(1,Policy::Deadline,move |engine| {
        engine.load(&img)?;Ok((1,img))
    }).unwrap();
    let p=find(id).unwrap();
    get(id).unwrap().quiesce().unwrap();get(id).unwrap().retire().unwrap();
    RAM.lock().unwrap().refuse_slot=Some((*p).owner.slot);
    assert_eq!(destroy(id),Err(Error::Engine));assert_eq!((*p).workspace_bytes,0);
    assert!(matches!(get(id),Err(Error::Quarantined)));assert_eq!(RAM.lock().unwrap().objects.len(),1);
    RAM.lock().unwrap().refuse_slot=None;destroy(id).unwrap();assert!(next(0).unwrap().is_none());
    assert!(RAM.lock().unwrap().objects.is_empty());
}}

#[test]
fn a_typed_instance_is_created_with_no_context_at_all() {
    // The engine has no C context. Everything the registry needs - format,
    // envelope, name - must come from the Image itself.
    unsafe {
        let _serial=SERIAL.lock().unwrap_or_else(|e|e.into_inner());
        let img = image();
        let identity = img.identity();
        let img = img.named(b"typed-image").unwrap();
        assert_eq!(img.format(), crate::image::ImageFormat::Native);
        let id = prepare(0, Policy::Deadline, |engine| {
            assert!(engine.context.is_null(), "the typed path has no context");
            Ok((identity.layout, img))
        })
        .expect("a typed Instance must be creatable");
        let instance = get(id).expect("it is ready, not quarantined");
        assert!(instance.engine.context.is_null());
        assert_eq!(instance.engine.format, crate::image::ImageFormat::Native as u32);
        let entry = find(id).unwrap();
        let name = core::slice::from_raw_parts(
            core::ptr::addr_of!((*entry).name) as *const u8, 12);
        assert_eq!(name, b"typed-image\0");
        // The registry is process-wide, so leave it as this test found it:
        // with no live Requests a typed Instance drains at once, then retires.
        let instance = get(id).unwrap();
        assert_eq!(instance.state(), InstanceState::Ready);
        instance.quiesce().unwrap();
        instance.retire().unwrap();
        destroy(id).expect("a retired typed Instance is destroyable");
    }
}

// The specific engine queries `prepare` reaches on a context path. The typed
// path never calls them, but the reference is compiled either way.
#[no_mangle]
unsafe extern "C" fn mos_engine_instance_mixed(_context:*mut core::ffi::c_void)->i32 { 0 }
#[no_mangle]
unsafe extern "C" fn mos_engine_instance_gather_ns(_context:*mut core::ffi::c_void)->u64 { 0 }
#[no_mangle]
unsafe extern "C" fn mos_engine_instance_image(_context:*mut core::ffi::c_void)->u64 { 0 }

#[test]
fn an_instance_created_from_an_image_alone_is_ready() {
    // The boot's typed path: header, name and weight bytes in; a ready
    // Instance out, with no context anywhere in between.
    let header = crate::image::Envelope {
        key:17,bytes: 1 << 20, layers: 8, hidden: 512, kv_heads: 2, vocab: 1000,
        family: 1, programs: 12, sequence: 32, output: 16, batch: 2, rows: 4,
    };
    unsafe {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let id = crate::engine::owner::create_from_image(
            &header, b"typed-from-image", 1 << 18, Policy::Deadline)
            .expect("the Image alone must be enough");
        let instance = get(id).unwrap();
        assert!(instance.engine.context.is_null());
        assert_eq!(instance.image().bounds().max_batch, 2);
        assert_eq!(instance.image().format(), crate::image::ImageFormat::Native);
        assert_eq!(instance.policy(), Policy::Deadline);
        instance.quiesce().unwrap();
        instance.retire().unwrap();
        destroy(id).unwrap();
        assert!(next(0).unwrap().is_none(), "the typed Instance left nothing behind");
    }
}

// The context path of the owner's factory. A typed Instance never takes it,
// but the reference is compiled into this binary either way.
#[no_mangle]
unsafe extern "C" fn mos_engine_instance_bounds(_c:*mut core::ffi::c_void,_out:*mut u64)->i32 { -19 }
#[no_mangle]
unsafe extern "C" fn mos_engine_instance_identity(_c:*mut core::ffi::c_void,_out:*mut u64)->i32 { -19 }
#[no_mangle]
unsafe extern "C" fn mos_engine_instance_create(_c:*mut *mut core::ffi::c_void)->i32 { -19 }
#[no_mangle]
unsafe extern "C" fn mos_engine_instance_load(_c:*mut core::ffi::c_void)->i32 { 0 }
#[no_mangle]
unsafe extern "C" fn mos_engine_instance_ready(_c:*mut core::ffi::c_void)->bool { false }
