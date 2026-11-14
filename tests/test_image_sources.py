"""Actual role Image adapter keeps immutable geometry per selected device."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]

class ImageSources(unittest.TestCase):
    def test_actual_boot_and_external_bindings_keep_separate_geometry(self):
        code=r'''#![allow(dead_code,static_mut_refs)]
use core::{ffi::c_void,ptr::addr_of_mut};
use modelos_core::memory::{ObjectMemory,Range,Tier};
#[path="NATIVE"] mod offload;
#[path="MOVES"] mod image_moves;
static mut MEMORY:ObjectMemory<32,64>=ObjectMemory::new(71);
unsafe fn memory()->&'static mut ObjectMemory<32,64>{&mut *addr_of_mut!(MEMORY)}
#[no_mangle] extern "C" fn mos_strata_disk_bytes(d:*mut c_void)->u64{unsafe{*(d as *const u64)}}
#[no_mangle] extern "C" fn role_runtime_fault()->!{std::process::abort()}
#[no_mangle] extern "C" fn mos_strata_disk_read_limit(_: *mut c_void)->u32{4096}
fn main(){unsafe{
 use image_moves::*;
 use modelos_core::disk::Extent;
 let mut boot=8192u64;let mut model=108071489536u64;
 let b=(&mut boot as *mut u64).cast();let m=(&mut model as *mut u64).cast();
 assert_eq!(mos_offload_image_bind(b),0);assert_eq!(mos_offload_image_unbind(),0);
 let extent=Extent{logical:0,physical:0,bytes:model};
 // The old adapter rejects this exact production-sized external model at source0.
 assert_eq!(mos_offload_image_bind_view(m,0,&extent,1),-22);
 assert_eq!(mos_offload_image_bind_view(m,5,&extent,1),0);
 assert_eq!(mos_offload_image_bind(b),0); // Another immutable source can remain bound.
 assert_eq!(mos_offload_image_bind_view(m,2,&extent,1),-22); // Writable cache owns source2.
 assert_eq!(mos_offload_image_unbind_view(2),-22);
 assert_eq!(mos_offload_image_unbind(),0);assert_eq!(mos_offload_image_unbind_view(5),0);
 assert_eq!(mos_offload_image_bind_view(m,5,&extent,1),0); // Reopen same device geometry.
 assert_eq!(mos_offload_image_unbind_view(5),0);
 model+=512;let changed=Extent{bytes:model,..extent};
 assert_eq!(mos_offload_image_bind_view(m,5,&changed,1),-22);
 assert_eq!(memory().stats(Tier::Disk).free_bytes,8192+extent.bytes);
 assert!(memory().add_range(Tier::Ram,Range{address:0x100000,bytes:8192}).is_ok());
 // Reservations carry the selected source namespace through their original Move.
 assert_eq!(mos_offload_image_reserve(7,(5u64<<48)+4096,0,4096),0);
 assert_eq!(mos_offload_image_reserve(6,(2u64<<48)+4096,0,4096),-22);
}}
'''.replace('NATIVE',str(ROOT/'os/engine/role/native.rs')).replace('MOVES',str(ROOT/'serve/offload/image-moves.rs'))
        with tempfile.TemporaryDirectory() as directory:
            d=Path(directory);(d/'check.rs').write_text(code)
            subprocess.run(['rustc','--edition=2021','--crate-name=modelos_core','--crate-type=rlib',
                '--cfg','feature="role-block"','-Copt-level=2',str(ROOT/'os/lib.rs'),
                '-o',str(d/'libmodelos_core.rlib')],check=True)
            subprocess.run(['rustc','--edition=2021','-Copt-level=2','--extern',
                'modelos_core='+str(d/'libmodelos_core.rlib'),str(d/'check.rs'),'-o',str(d/'check')],check=True)
            subprocess.run([str(d/'check')],check=True)
